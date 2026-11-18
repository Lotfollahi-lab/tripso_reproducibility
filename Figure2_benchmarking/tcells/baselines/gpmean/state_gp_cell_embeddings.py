#!/usr/bin/env python
# coding: utf-8
"""
state_gp_cell_embeddings.py

The State-model analogue of `scgpt_gp_cell_embeddings.py`.

It takes an AnnData through Arc Institute's State embedding model (the `SE-600M`
checkpoint used by `state emb transform`) and returns **cell-level Gene Program (GP)
embeddings**, defined -- exactly as in tripso's `AverageNonZero` baseline --
as the **average of a cell's per-gene embeddings over the genes that belong to the GP**:

        gp_emb(cell) = mean_{g in GP and g in the cell's sentence}  gene_emb(cell, g)

--------------------------------------------------------------------------------------
Where the gene-level embeddings come from
--------------------------------------------------------------------------------------
`StateEmbeddingModel.forward` (src/state/emb/nn/model.py) already returns the per-gene
embeddings as its FIRST output:

        gene_output, embedding, dataset_emb = self.forward(...)
        #              (B, seq_len, output_dim) per-gene ("token") embeddings
        #              gene_output[:, 0, :] is the CLS token -> the cell embedding

The stock `state emb transform` path keeps only `embedding` (the normalized CLS token)
and DISCARDS `gene_output` -- see `_compute_embedding_for_batch`, which does
`_, embedding, dataset_emb = self.forward(...)`. The only "modification" needed is to
stop throwing `gene_output` away. This script does that by subclassing `Inference` and
adding a batch step that captures `gene_output`, then averaging it per GP -- so the
installed `state` package does not need to be edited.

Which gene sits at which sequence position:
  * `batch[0]` (cell_sentences) holds, per position, the GLOBAL protein-embedding index
    of the gene there. Position 0 is the CLS slot.
  * A gene name's global index == its position in `list(protein_embeds.keys())`
    (see loader.py: `global_pos = {g: i for i, g in enumerate(valid_genes_list)}`).
  * `batch[7]` (cell_sentence_counts) is > 0 only at EXPRESSED genes; padded/sampled
    unexpressed genes are 0. We use this to average over expressed GP genes only
    (matching the scGPT script, where the sentence contained only expressed genes).

The GP gene selection + packing is done with tripso's `build_gp_input_matrix`
(imported, with a bundled identical fallback), and reduced with a mean:

        result_matrix, _, num_genes_per_cell, _ = build_gp_input_matrix(
                                        gene_output, input_ids, gp_tokens)
        gp_cell_emb = result_matrix.sum(dim=1) / num_genes_per_cell     # the AVERAGE

--------------------------------------------------------------------------------------
Usage (mirrors `state emb transform`)
--------------------------------------------------------------------------------------
    python state_gp_cell_embeddings.py \
        --state-root    /path/to/state-main \
        --tripso-root   /path/to/tripso-main \
        --model-folder  SE-600M \
        --input         processed.h5ad \
        --output        processed_gp_emb.h5ad \
        --gp-database    gpdb.csv

`--gp-database` is a CSV with one COLUMN per gene program and gene NAMES as the rows
(blank/NaN padding) -- the same `gpdb` format tripso uses. Gene names must match the
model's protein-embedding keys (gene symbols). If omitted, a tiny demo GP dict is used.

Each GP's cell embeddings are written to `adata.obsm["X_gp_<GPNAME>"]` and to an .npz.
"""

import argparse
import glob
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("state_gp")


# ======================================================================================
# CLI
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state-root", required=True,
                   help="Path to the state-main repo, so `import state` works "
                        "(the repo's `src` dir is added to sys.path).")
    p.add_argument("--tripso-root", default=None,
                   help="Path to tripso-main (for build_gp_input_matrix); bundled copy used if omitted.")
    p.add_argument("--model-folder", default=None,
                   help="State model folder containing a *.ckpt (e.g. SE-600M).")
    p.add_argument("--checkpoint", default=None,
                   help="Explicit path to a .ckpt (alternative to --model-folder).")
    p.add_argument("--config", default=None,
                   help="Optional config override; default uses the config in the checkpoint.")
    p.add_argument("--protein-embeddings", default=None,
                   help="Optional protein_embeddings.pt override.")
    p.add_argument("--input", required=True, help="Input AnnData (.h5ad).")
    p.add_argument("--output", default=None,
                   help="Output AnnData (.h5ad) with GP embeddings (single-file mode). "
                        "Not used in --split-embeddings-dir (jiang HF) mode.")
    p.add_argument("--gp-database", default=None,
                   help="CSV of gene programs (one column per GP, gene NAMES as rows).")

    # --- jiang / HF-output mode (mirrors scgpt_gp_cell_embeddings.py) -----------------
    # When --split-embeddings-dir is given, --input is streamed in contiguous cell
    # chunks and the output is written as HuggingFace datasets under --out-dir/embeddings/
    # {train_set,test_set}, matching the tripso FM-baseline layout. The train/test split
    # and all non-embedding columns are copied verbatim (joined on `idx` == obs_names).
    p.add_argument("--split-embeddings-dir", default=None,
                   help="[jiang] Dir of a tripso FM run holding train_set/ and test_set/ "
                        "HF datasets; their 'idx' column defines the split + metadata.")
    p.add_argument("--out-dir", default=None,
                   help="[jiang] Output dir; datasets are written to "
                        "<out-dir>/embeddings/{train_set,test_set}.")
    p.add_argument("--chunk-size", type=int, default=8192,
                   help="[jiang] Cells read into memory per streaming chunk.")
    p.add_argument("--max-cells-per-split", type=int, default=0,
                   help="[jiang] If >0, process only the first N cells of each split "
                        "(smoke test). 0 = all cells.")
    p.add_argument("--embed-key-prefix", default="X_gp_",
                   help="obsm key prefix; each GP is stored as <prefix><GPNAME>.")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Forward-pass batch size (overrides config).")
    p.add_argument("--expressed-only", dest="expressed_only", action="store_true",
                   help="Average over EXPRESSED GP genes only (default).")
    p.add_argument("--all-sentence-genes", dest="expressed_only", action="store_false",
                   help="Average over every GP gene present in the sentence, "
                        "including sampled unexpressed padding genes.")
    p.set_defaults(expressed_only=True)
    p.add_argument("--also-cls", action="store_true",
                   help="Also store the model's standard CLS cell embedding under "
                        "<prefix>CLS for comparison.")
    return p.parse_args()


# ======================================================================================
# tripso's build_gp_input_matrix (imported, with a bundled identical fallback)
# ======================================================================================
def load_build_gp_input_matrix(tripso_root: Optional[str]):
    import torch
    if tripso_root is not None:
        sys.path.insert(0, str(tripso_root))
        try:
            from tripso.Utils.utils import build_gp_input_matrix  # noqa
            logger.info("[gp] using build_gp_input_matrix from the installed tripso package")
            return build_gp_input_matrix
        except Exception as e:
            logger.warning(f"[gp] could not import tripso ({e}); using bundled copy")

    def build_gp_input_matrix(gf, input_ids, gp_tokens, crop_to_gp_len: bool = True):
        gp_tokens = gp_tokens.long()
        b1, s1 = input_ids.shape
        b2, s2, e2 = gf.shape
        if s1 != s2:
            input_ids = input_ids[:, :s2]
        mask = (input_ids.unsqueeze(2) == gp_tokens.unsqueeze(0)).to(torch.int)
        mask_expanded = mask.sum(dim=-1).unsqueeze(2)
        result_matrix = gf * mask_expanded
        masked_labels_output = torch.where(
            mask.sum(axis=-1) == 0, torch.zeros_like(input_ids), input_ids
        )
        if crop_to_gp_len:
            nz = masked_labels_output != 0
            labels_nz = masked_labels_output[nz]
            result_nz = result_matrix[nz]
            num_genes = nz.int().sum(-1)
            max_num_genes = int(num_genes.max()) if num_genes.numel() else 0
            row_idx = torch.repeat_interleave(
                torch.arange(len(num_genes), device=labels_nz.device), num_genes)
            col_idx = (torch.cat([torch.arange(int(n), device=labels_nz.device) for n in num_genes])
                       if len(num_genes) else torch.tensor([], dtype=torch.long))
            idxs = torch.stack([row_idx, col_idx], dim=0)
            masked_labels_output = torch.sparse_coo_tensor(
                idxs, labels_nz, (len(num_genes), max_num_genes)).to_dense()
            result_matrix = torch.sparse_coo_tensor(
                idxs, result_nz, (len(num_genes), max_num_genes, e2)).to_dense()
        num_genes_per_cell = mask.sum(axis=-1).sum(axis=-1)
        attn_mask = torch.zeros_like(masked_labels_output)
        attn_mask[masked_labels_output != 0] = 1
        attn_mask = torch.cat(
            [torch.ones_like(attn_mask)[:, 0].unsqueeze(-1), attn_mask], dim=-1)
        return result_matrix, masked_labels_output, num_genes_per_cell, attn_mask

    logger.info("[gp] using the bundled copy of build_gp_input_matrix")
    return build_gp_input_matrix


# ======================================================================================
# Gene program loading
# ======================================================================================
def load_gene_programs(gp_database: Optional[str]) -> Dict[str, List[str]]:
    if gp_database is None:
        logger.info("[gp] no --gp-database; using a small built-in demo GP dict")
        return {
            "GP_demo_immune": ["CD3D", "CD3E", "CD8A", "PTPRC", "IL7R", "CCL5"],
            "GP_demo_myeloid": ["LYZ", "CD14", "FCGR3A", "CST3", "AIF1", "FCN1"],
        }
    import pandas as pd
    df = pd.read_csv(gp_database)
    gp_dict = {c: list(df[c].dropna().astype(str)) for c in df.columns}
    logger.info(f"[gp] loaded {len(gp_dict)} gene programs from {gp_database}")
    return gp_dict


# ======================================================================================
# jiang / HF-output driver (mirrors scgpt_gp_cell_embeddings.run_jiang_hf)
# ======================================================================================
def run_jiang_hf(args, inferer, gp_dict, build_gp_input_matrix):
    """Stream --input in contiguous cell chunks through State, average per GP, and write
    HF datasets under --out-dir/embeddings/{train_set,test_set} that mirror the tripso
    FM-baseline layout.

    * Split + every non-embedding column are copied verbatim from the tripso FM run at
      --split-embeddings-dir, joined on `idx` (== adata obs_names).
    * Only the embedding columns are recomputed with State:
        <GP>            : mean over the GP genes present in the cell's sentence of
                          State's per-gene embeddings (AverageNonZero), (n, output_dim).
        <GP>_prop_genes : (# GP genes present in cell) / (# GP genes in protein embs).
        length          : # expressed genes in the cell's sentence (excl. CLS).
      (gene_encoder_cls / cell_token are omitted, as for the scGPT baseline.)
    """
    import torch
    import anndata as ad
    from datasets import load_from_disk, Sequence, Value

    if not args.out_dir:
        raise ValueError("--out-dir is required together with --split-embeddings-dir")

    # ---- GP gene names -> GLOBAL protein-embedding indices ---------------------------
    pe = inferer.protein_embeds
    if not isinstance(pe, dict):
        raise ValueError("protein_embeds must be a dict of {gene_name: embedding}.")
    global_pos = {g: i for i, g in enumerate(pe.keys())}
    gp_tokens_dict = {}
    for gp_name, genes in gp_dict.items():
        idxs = [global_pos[g] for g in genes if g in global_pos]
        gp_tokens_dict[gp_name] = torch.tensor(sorted(set(idxs)), dtype=torch.long)
        logger.info(f"[gp] {gp_name}: {len(gp_tokens_dict[gp_name])}/{len(genes)} genes "
                    f"in the model's protein embeddings")
    gp_names = list(gp_tokens_dict.keys())
    gp_sizes = {gp: max(int(gp_tokens_dict[gp].numel()), 1) for gp in gp_names}

    # ---- split idx + passthrough metadata from the tripso FM run ---------------------
    split_dir = Path(args.split_embeddings_dir)
    emb_drop = (set(gp_names) | {f"{gp}_prop_genes" for gp in gp_names}
                | {"gene_encoder_cls", "cell_token", "length"})
    split_meta, idx_to_slot, n_split = {}, {}, {}
    for split in ["train", "test"]:
        split_path = split_dir / f"{split}_set"
        if not split_path.exists():
            logger.info(f"[split] {split}_set not present in {split_dir}; skipping")
            continue
        ds = load_from_disk(str(split_path))
        if args.max_cells_per_split and args.max_cells_per_split < len(ds):
            ds = ds.select(range(args.max_cells_per_split))
        for pos, cell_id in enumerate(str(x) for x in ds["idx"]):
            idx_to_slot[cell_id] = (split, pos)
        split_meta[split] = ds.remove_columns([c for c in ds.column_names if c in emb_drop])
        n_split[split] = len(ds)
        logger.info(f"[split] {split}: {len(ds)} cells | metadata cols kept: "
                    f"{split_meta[split].column_names}")

    # ---- output arrays (allocated lazily once the model's output_dim is known) -------
    out_emb = out_prop = out_len = out_filled = None

    def _alloc(out_dim):
        return (
            {sp: {gp: np.zeros((n_split[sp], out_dim), np.float32) for gp in gp_names}
             for sp in n_split},
            {sp: {gp: np.zeros((n_split[sp],), np.float32) for gp in gp_names}
             for sp in n_split},
            {sp: np.zeros((n_split[sp],), np.int64) for sp in n_split},
            {sp: np.zeros((n_split[sp],), bool) for sp in n_split},
        )

    # ---- stream the h5ad in contiguous chunks ----------------------------------------
    adata = ad.read_h5ad(args.input, backed="r")
    obs_names = np.asarray(adata.obs_names)
    needed = set(idx_to_slot.keys())
    N = adata.n_obs
    logger.info(f"[jiang] streaming {N} cells in chunks of {args.chunk_size}; "
                f"{len(needed)} cells needed across splits")

    total_done = 0
    for start in range(0, N, args.chunk_size):
        end = min(start + args.chunk_size, N)
        chunk_ids = obs_names[start:end]
        sel = [i for i, cid in enumerate(chunk_ids) if cid in needed]
        if not sel:
            continue
        chunk = adata[start:end].to_memory()
        chunk = chunk[sel].copy()
        emb, counts, lengths = inferer.gp_reduce_chunk(
            chunk, "jiang_chunk", gp_tokens_dict, build_gp_input_matrix,
            batch_size=args.batch_size, expressed_only=args.expressed_only,
        )
        if out_emb is None:
            out_dim = int(emb[gp_names[0]].shape[1])
            out_emb, out_prop, out_len, out_filled = _alloc(out_dim)
            logger.info(f"[jiang] output_dim = {out_dim}")
        for j, cid in enumerate(chunk_ids[sel]):
            sp, pos = idx_to_slot[str(cid)]
            for gp in gp_names:
                out_emb[sp][gp][pos] = emb[gp][j]
                out_prop[sp][gp][pos] = counts[gp][j] / gp_sizes[gp]
            out_len[sp][pos] = lengths[j]
            out_filled[sp][pos] = True
        total_done += len(sel)
        logger.info(f"[jiang] cells {start}-{end}: matched {len(sel)} "
                    f"(cumulative {total_done}/{len(needed)})")
        if total_done >= len(needed):
            break

    if out_emb is None:
        raise RuntimeError("no cells matched between the h5ad and the split idx lists")
    for sp in n_split:
        miss = int((~out_filled[sp]).sum())
        if miss:
            logger.warning(f"[warn] {sp}: {miss}/{n_split[sp]} cells not found in the "
                           f"h5ad (their embedding rows are left as zeros)")

    # ---- assemble + save HF datasets -------------------------------------------------
    emb_out_dir = Path(args.out_dir) / "embeddings"
    emb_out_dir.mkdir(parents=True, exist_ok=True)
    for sp in n_split:
        ds = split_meta[sp]
        new_cols = {}
        for gp in gp_names:
            new_cols[gp] = out_emb[sp][gp].tolist()
            new_cols[f"{gp}_prop_genes"] = out_prop[sp][gp].tolist()
        new_cols["length"] = out_len[sp].tolist()
        for name, values in new_cols.items():
            if name in ds.column_names:
                ds = ds.remove_columns([name])
            ds = ds.add_column(name, values)
        for gp in gp_names:
            ds = ds.cast_column(gp, Sequence(Value("float32")))
            ds = ds.cast_column(f"{gp}_prop_genes", Value("float32"))
        ds = ds.cast_column("length", Value("int64"))
        target = emb_out_dir / f"{sp}_set"
        ds.save_to_disk(str(target))
        logger.info(f"[done] {sp}_set: {len(ds)} cells -> {target} | cols={ds.column_names}")


# ======================================================================================
# Main
# ======================================================================================
def main():
    args = parse_args()

    # make `state` importable (the package lives under state-main/src)
    src_dir = os.path.join(args.state_root, "src")
    sys.path.insert(0, src_dir if os.path.isdir(src_dir) else args.state_root)

    import torch
    import anndata
    from omegaconf import OmegaConf

    from state.emb.inference import Inference
    from state.emb.data import create_dataloader
    from state.emb.utils import get_precision_config
    from state.emb.nn.model import StateEmbeddingModel

    build_gp_input_matrix = load_build_gp_input_matrix(args.tripso_root)

    # ---- resolve checkpoint (same logic as run_emb_transform) ------------------------
    checkpoint_path = args.checkpoint
    if args.model_folder:
        ckpts = glob.glob(os.path.join(args.model_folder, "*.ckpt"))
        if not checkpoint_path and ckpts:
            checkpoint_path = ckpts[-1]
    if not checkpoint_path:
        raise ValueError("Provide --checkpoint or --model-folder")
    logger.info(f"Using model checkpoint: {checkpoint_path}")

    # ---- resolve protein embeddings --------------------------------------------------
    protein_embeds = None
    if args.protein_embeddings:
        protein_embeds = torch.load(args.protein_embeddings, weights_only=False, map_location="cpu")
    elif args.model_folder:
        exact = os.path.join(args.model_folder, "protein_embeddings.pt")
        cands = [exact] if os.path.exists(exact) else sorted(
            glob.glob(os.path.join(args.model_folder, "protein_embeddings*.pt")))
        if cands:
            logger.info(f"Found protein embeddings in model folder: {cands[-1]}")
            protein_embeds = torch.load(cands[-1], weights_only=False, map_location="cpu")

    conf = OmegaConf.load(args.config) if args.config else None

    # ==================================================================================
    # GP-aware Inference: identical setup to `state emb transform`, but keeps gene_output
    # ==================================================================================
    class GPInference(Inference):
        @torch.no_grad()
        def _gene_output_for_batch(self, batch):
            """Mirror of StateEmbeddingModel._compute_embedding_for_batch, but returns
            the full per-gene `gene_output` (which the stock path discards) along with
            the per-position global token ids and an 'expressed' mask.

            Returns
            -------
            gene_output : (B, seq_len, output_dim)  per-gene embeddings (CLS at pos 0)
            token_ids   : (B, seq_len)              global protein-embedding index / position
            expressed   : (B, seq_len) bool         True where the gene is expressed
            embedding   : (B, output_dim)           the standard normalized CLS cell embedding
            """
            m = self.model
            device = m.device

            # global token index per position, BEFORE it is turned into an embedding.
            token_ids = batch[0].clone().long()                      # (B, seq_len)
            seq_len = token_ids.shape[1]

            batch_sentences = batch[0].to(device)
            mask = batch[5].to(device).to(torch.bool)
            counts = batch[7].to(device) if batch[7] is not None else None
            dataset_nums = batch[8].to(device) if batch[8] is not None else None

            # expressed positions: cell_sentence_counts (== 100 * expression weight) > 0
            if counts is not None:
                expressed = (batch[7] > 0).cpu()
            else:
                expressed = torch.ones_like(token_ids, dtype=torch.bool)

            # --- exactly as _compute_embedding_for_batch ---
            batch_sentences = m.pe_embedding(batch_sentences)
            batch_sentences = torch.nn.functional.normalize(batch_sentences, dim=2)
            batch_sentences[:, 0, :] = m.cls_token.expand(batch_sentences.size(0), -1)
            if m.dataset_token is not None:
                dtok = m.dataset_token.expand(batch_sentences.size(0), -1).unsqueeze(1)
                batch_sentences = torch.cat((batch_sentences, dtok), dim=1)
                mask = torch.cat(
                    (mask, torch.zeros(mask.size(0), 1, device=mask.device).bool()), dim=1)

            gene_output, embedding, _ = m.forward(
                batch_sentences, mask=mask, counts=counts, dataset_nums=dataset_nums)

            # align gene_output to token_ids length (drop trailing dataset token if any)
            gene_output = gene_output[:, :seq_len, :]
            return gene_output, token_ids, expressed, embedding

        @torch.no_grad()
        def encode_adata_gp(self, input_adata_path, output_adata_path,
                            gp_dict, embed_key_prefix="X_gp_", batch_size=None,
                            expressed_only=True, also_cls=False):
            # ---- build the dataloader exactly like Inference.encode_adata -------------
            import h5py as h5

            def _load_meta(path):
                with h5.File(path) as h5f:
                    attrs = dict(h5f["X"].attrs)
                    if attrs.get("encoding-type") in ["csr_matrix", "csc_matrix"]:
                        n_cells, n_genes = attrs["shape"][0], attrs["shape"][1]
                    else:
                        n_cells, n_genes = h5f["X"].shape[0], h5f["X"].shape[1]
                return {Path(path).stem: (n_cells, n_genes)}

            shape_dict = _load_meta(input_adata_path)
            adata = anndata.read_h5ad(input_adata_path)
            dataset_name = Path(input_adata_path).stem
            adata = self._convert_to_csr(adata)
            gene_column = self._auto_detect_gene_column(adata)

            device_type = "cuda" if torch.cuda.is_available() else "cpu"
            precision = get_precision_config(device_type=device_type)

            dl_cfg = self._vci_conf
            if batch_size is not None:
                dl_cfg = OmegaConf.create(OmegaConf.to_container(self._vci_conf, resolve=True))
                dl_cfg.model.batch_size = int(batch_size)

            dataloader = create_dataloader(
                dl_cfg, adata=adata, adata_name=dataset_name, shape_dict=shape_dict,
                data_dir=os.path.dirname(input_adata_path), shuffle=False,
                protein_embeds=self.protein_embeds, precision=precision,
                gene_column=gene_column,
            )

            # ---- map GP gene names -> GLOBAL protein-embedding indices ----------------
            # A gene's global index == its position in list(protein_embeds.keys()),
            # the same ordering used to build cell_sentences and pe_embedding.
            pe = self.protein_embeds
            if not isinstance(pe, dict):
                raise ValueError("protein_embeds must be a dict of {gene_name: embedding}.")
            global_pos = {g: i for i, g in enumerate(pe.keys())}

            gp_tokens_dict = {}
            for gp_name, genes in gp_dict.items():
                idxs = [global_pos[g] for g in genes if g in global_pos]
                gp_tokens_dict[gp_name] = torch.tensor(sorted(set(idxs)), dtype=torch.long)
                logger.info(f"[gp] {gp_name}: {len(gp_tokens_dict[gp_name])}/{len(genes)} "
                            f"genes found in the model's protein embeddings")

            gp_names = list(gp_tokens_dict.keys())
            gp_chunks = {gp: [] for gp in gp_names}
            gp_count_chunks = {gp: [] for gp in gp_names}
            cls_chunks = []

            # ---- iterate over batches: get gene_output, average per GP ----------------
            from tqdm import tqdm
            with torch.autocast(device_type=device_type, dtype=precision):
                for batch in tqdm(dataloader, total=len(dataloader), desc="GP-embedding"):
                    gene_output, token_ids, expressed, embedding = \
                        self._gene_output_for_batch(batch)

                    # reduce on CPU in float32 (cheap; keeps VRAM low)
                    gf = gene_output.float().cpu()                 # (B, seq_len, out_dim)
                    input_ids = token_ids.clone()                  # (B, seq_len) global idx
                    input_ids[:, 0] = -1                           # never match the CLS slot
                    if expressed_only:
                        input_ids[~expressed] = -1                 # only expressed GP genes

                    for gp in gp_names:
                        gp_tokens = gp_tokens_dict[gp]
                        if gp_tokens.numel() == 0:
                            gp_chunks[gp].append(np.zeros((gf.shape[0], gf.shape[-1]), np.float32))
                            gp_count_chunks[gp].append(np.zeros((gf.shape[0],), np.int64))
                            continue
                        result_matrix, _, n_per_cell, _ = build_gp_input_matrix(
                            gf, input_ids, gp_tokens, crop_to_gp_len=True)
                        denom = n_per_cell.clamp(min=1).unsqueeze(1).float()
                        if result_matrix.shape[1] == 0:
                            gp_emb = torch.zeros((gf.shape[0], gf.shape[-1]))
                        else:
                            gp_emb = result_matrix.sum(dim=1) / denom      # the AVERAGE
                        gp_chunks[gp].append(gp_emb.numpy().astype(np.float32))
                        gp_count_chunks[gp].append(n_per_cell.numpy().astype(np.int64))

                    if also_cls:
                        cls_chunks.append(embedding.float().cpu().numpy().astype(np.float32))

            # ---- assemble + write -----------------------------------------------------
            gp_embeddings = {gp: np.concatenate(gp_chunks[gp], axis=0) for gp in gp_names}
            gp_counts = {gp: np.concatenate(gp_count_chunks[gp], axis=0) for gp in gp_names}
            for gp in gp_names:
                adata.obsm[f"{embed_key_prefix}{gp}"] = gp_embeddings[gp]
                adata.obs[f"n_genes_{gp}"] = gp_counts[gp]
            if also_cls and cls_chunks:
                adata.obsm[f"{embed_key_prefix}CLS"] = np.concatenate(cls_chunks, axis=0)

            if output_adata_path is not None:
                os.makedirs(os.path.dirname(output_adata_path) or ".", exist_ok=True)
                adata.write_h5ad(output_adata_path)
                logger.info(f"[save] wrote {output_adata_path}")

            return gp_embeddings, gp_counts, adata

        @torch.no_grad()
        def gp_reduce_chunk(self, adata, dataset_name, gp_tokens_dict,
                            build_gp_input_matrix, batch_size=None, expressed_only=True):
            """Run one in-memory (chunk) AnnData through the model and reduce to per-GP
            mean embeddings. Returns, in adata cell order:
              gp_emb  : {gp: (n, output_dim) float32}
              gp_count: {gp: (n,) int64}   # GP genes present in the cell's sentence
              lengths : (n,) int64          # expressed genes in the sentence (excl. CLS)
            This mirrors encode_adata_gp's inner loop but returns arrays instead of
            writing, and always reduces over EXPRESSED GP genes (expressed_only default).
            """
            adata = self._convert_to_csr(adata)
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
            precision = get_precision_config(device_type=device_type)

            dl_cfg = self._vci_conf
            if batch_size is not None:
                dl_cfg = OmegaConf.create(OmegaConf.to_container(self._vci_conf, resolve=True))
                dl_cfg.model.batch_size = int(batch_size)

            dataloader = create_dataloader(
                dl_cfg, adata=adata, adata_name=dataset_name,
                shape_dict={dataset_name: adata.shape}, data_dir=".", shuffle=False,
                protein_embeds=self.protein_embeds, precision=precision,
                gene_column=self._auto_detect_gene_column(adata),
            )

            gp_names = list(gp_tokens_dict.keys())
            gp_chunks = {gp: [] for gp in gp_names}
            cnt_chunks = {gp: [] for gp in gp_names}
            len_chunks = []

            with torch.autocast(device_type=device_type, dtype=precision):
                for batch in dataloader:
                    gene_output, token_ids, expressed, _ = self._gene_output_for_batch(batch)
                    gf = gene_output.float().cpu()               # (B, seq_len, out_dim)
                    input_ids = token_ids.clone()                # (B, seq_len) global idx
                    input_ids[:, 0] = -1                         # never match the CLS slot
                    if expressed_only:
                        input_ids[~expressed] = -1               # expressed GP genes only
                    len_chunks.append(expressed.sum(dim=1).cpu().numpy().astype(np.int64))
                    for gp in gp_names:
                        gp_tokens = gp_tokens_dict[gp]
                        if gp_tokens.numel() == 0:
                            gp_chunks[gp].append(np.zeros((gf.shape[0], gf.shape[-1]), np.float32))
                            cnt_chunks[gp].append(np.zeros((gf.shape[0],), np.int64))
                            continue
                        result_matrix, _, n_per_cell, _ = build_gp_input_matrix(
                            gf, input_ids, gp_tokens, crop_to_gp_len=True)
                        denom = n_per_cell.clamp(min=1).unsqueeze(1).float()
                        if result_matrix.shape[1] == 0:
                            gp_emb = torch.zeros((gf.shape[0], gf.shape[-1]))
                        else:
                            gp_emb = result_matrix.sum(dim=1) / denom       # the AVERAGE
                        gp_chunks[gp].append(gp_emb.numpy().astype(np.float32))
                        cnt_chunks[gp].append(n_per_cell.numpy().astype(np.int64))

            gp_emb = {gp: np.concatenate(gp_chunks[gp], axis=0) for gp in gp_names}
            gp_count = {gp: np.concatenate(cnt_chunks[gp], axis=0) for gp in gp_names}
            lengths = (np.concatenate(len_chunks, axis=0) if len_chunks
                       else np.zeros((0,), np.int64))
            del dataloader
            return gp_emb, gp_count, lengths

    # ---- run --------------------------------------------------------------------------
    inferer = GPInference(cfg=conf, protein_embeds=protein_embeds)
    logger.info("Loading model ...")
    inferer.load_model(checkpoint_path)

    gp_dict = load_gene_programs(args.gp_database)

    # jiang / HF-output mode: stream --input, split on `idx`, write HF datasets ---------
    if args.split_embeddings_dir:
        run_jiang_hf(args, inferer, gp_dict, build_gp_input_matrix)
        return

    if not args.output:
        raise ValueError("single-file mode requires --output (or use --split-embeddings-dir)")

    gp_embeddings, gp_counts, adata = inferer.encode_adata_gp(
        input_adata_path=args.input,
        output_adata_path=args.output,
        gp_dict=gp_dict,
        embed_key_prefix=args.embed_key_prefix,
        batch_size=args.batch_size,
        expressed_only=args.expressed_only,
        also_cls=args.also_cls,
    )

    # compact .npz next to the .h5ad
    npz_path = os.path.splitext(args.output)[0] + "_gp.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(adata.obs_names, dtype=object),
        **{f"emb__{k}": v for k, v in gp_embeddings.items()},
        **{f"ngenes__{k}": v for k, v in gp_counts.items()},
    )
    Path(os.path.splitext(args.output)[0] + "_gp_names.json").write_text(
        json.dumps(list(gp_embeddings), indent=2))

    logger.info(f"[done] GP cell embeddings for {adata.n_obs} cells, "
                f"{len(gp_embeddings)} GPs")
    for gp, emb in gp_embeddings.items():
        logger.info(f"   {gp}: shape {emb.shape}")


if __name__ == "__main__":
    main()
