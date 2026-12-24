#!/usr/bin/env python
# coding: utf-8
"""
tahoe_gp_cell_embeddings.py

The Tahoe-x1 analogue of `scgpt_gp_cell_embeddings.py` / `state_gp_cell_embeddings.py`.

It takes an AnnData through the Tahoe-x1 model (the 70M checkpoint from the training /
clustering tutorials) and returns **cell-level Gene Program (GP) embeddings**, defined --
exactly as in tripso's `AverageNonZero` baseline -- as the **average of a
cell's per-gene embeddings over the genes that belong to the GP**:

        gp_emb(cell) = mean_{g in GP and g expressed in cell}  gene_emb(cell, g)

--------------------------------------------------------------------------------------
Where the gene-level embeddings come from
--------------------------------------------------------------------------------------
`TXModel.forward` (tahoe_x1/model/model.py) ALREADY exposes per-gene embeddings when the
model is built with `return_gene_embeddings=True`:

        output["cell_emb"]  = cell_emb           # (B, d_model)  the CLS token (pos 0)
        output["gene_emb"]  = transformer_output # (B, seq_len, d_model)  per-gene embeddings
        output["gene_ids"]  = genes              # (B, seq_len)  vocab token id per position

`ComposerTX.from_hf(..., return_gene_embeddings=True)` flips that flag on. So no model
edit is needed -- we just have to NOT collapse the gene embeddings.

Why the stock path is not enough:
Both `get_batch_embeddings` (tahoe_x1/tasks/emb_extractor.py) and
`predict_embeddings` (scripts/inference/predict_embeddings.py) DO expose `gene_emb`, but
they immediately `index_add_` every gene embedding into a single (vocab_size, d_model)
table and divide by counts -- i.e. they produce ONE GLOBAL mean embedding per gene,
averaged across every cell. That throws away the per-cell resolution we need. This script
instead keeps each batch's `gene_emb`/`gene_ids` and, per gene program, averages only the
GP genes within each cell.

The GP gene selection + packing uses tripso's `build_gp_input_matrix` (imported, with a
bundled identical fallback), reduced with a mean:

        result_matrix, _, num_genes_per_cell, _ = build_gp_input_matrix(
                                        gene_emb, gene_ids, gp_tokens)
        gp_cell_emb = result_matrix.sum(dim=1) / num_genes_per_cell     # the AVERAGE

The Tahoe sequence contains only expressed genes (CountDataset uses each cell's nonzero
genes) plus a <cls> token at position 0 and <pad> padding; neither <cls> nor <pad> match
a GP gene token, so the average is over the cell's expressed GP genes -- matching the
scGPT / STATE scripts' behaviour.

--------------------------------------------------------------------------------------
Two output modes (mirroring scgpt_gp_cell_embeddings.py / state_gp_cell_embeddings.py)
--------------------------------------------------------------------------------------
1. single-file mode (--input + --output): GP embeddings are stashed in
   `adata.obsm["X_gp_<GP>"]` and written to an .h5ad + .npz.

2. jiang / HF-output mode (--split-embeddings-dir + --out-dir): --input is streamed in
   contiguous cell chunks and the output is written as HuggingFace datasets under
   <out-dir>/embeddings/{train_set,test_set}, matching the tripso FM-baseline layout.
   The train/test split and every non-embedding column are copied verbatim from the
   tripso FM run at --split-embeddings-dir (joined on `idx` == obs_names), and only the
   embedding columns are recomputed:
        <GP>            : mean over the GP's expressed genes of Tahoe's per-gene
                          embeddings (AverageNonZero), (n_cells, d_model).
        <GP>_prop_genes : (# GP genes present in cell) / (# GP genes in vocab).
        length          : # non-<pad> genes in the Tahoe sequence (excl. <cls>).

--------------------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------------------
    # jiang / HF-output mode (as in job_scripts/submit_tahoe.sh)
    python tahoe_gp_cell_embeddings.py \
        --tahoe-root   /path/to/tahoe-x1 \
        --tripso-root  /path/to/tripso \
        --hf-repo-id   tahoebio/Tahoe-x1 \
        --hf-model-size 70m \
        --input        norman.h5ad \
        --gp-database  gpdb_norman.csv \
        --split-embeddings-dir /path/to/runs/geneformer/embeddings \
        --out-dir      /path/to/runs/tahoe_from_tuto

    # single-file mode
    python tahoe_gp_cell_embeddings.py \
        --tahoe-root /path/to/tahoe-x1 --tripso-root /path/to/tripso \
        --input kim_test.h5ad --output kim_test_gp_emb.h5ad --gp-database gpdb.csv

`--gp-database` is a CSV with one COLUMN per gene program and gene IDENTIFIERS as the
rows (blank/NaN padding) -- the same `gpdb` format tripso uses. By default the GP genes
are treated as gene SYMBOLS (`--gp-gene-format symbol`) and converted to the vocab
namespace (Ensembl gene IDs) via the AnnData's `--gene-id-key` / `--gene-symbol-key`
columns, matching tripso's `do_ensembl_conversion=True, gene_format='symbol'`. Use
`--gp-gene-format vocab` if the GP genes are already in the model-vocab namespace.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tahoe_gp")


# ======================================================================================
# CLI
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tahoe-root", required=True,
                   help="Path to the tahoe-x1 repo (so `import tahoe_x1` works).")
    p.add_argument("--tripso-root", default=None,
                   help="Path to tripso (for build_gp_input_matrix); bundled copy used if omitted.")
    # model source: HF repo (default, as in the tutorials) or a local model dir
    p.add_argument("--hf-repo-id", default="tahoebio/Tahoe-x1")
    p.add_argument("--hf-model-size", default="70m",
                   help="Model size folder on HF, e.g. 70m / 100m / 1_3b / 3b.")
    p.add_argument("--model-dir", default=None,
                   help="Local model dir (alternative to HF); passed to tahoe_x1 load_model.")
    p.add_argument("--attn-impl", default="torch", choices=["torch", "flash", "config"],
                   help="Attention implementation. 'torch' (default) uses PyTorch SDPA so "
                        "flash-attn need NOT be installed; runs with use_attn_mask=False, so "
                        "padding tokens are attended (same as the tripso TahoeLite tahoe_70m "
                        "baseline). 'flash' keeps the checkpoint's flash attention, which "
                        "excludes padding via varlen (padding-exact, but requires flash-attn). "
                        "'config' leaves model_config untouched.")
    p.add_argument("--input", required=True, help="Input AnnData (.h5ad).")
    p.add_argument("--output", default=None,
                   help="Output AnnData (.h5ad) with GP embeddings (single-file mode). "
                        "Not used in --split-embeddings-dir (jiang HF) mode.")
    p.add_argument("--gene-id-key", default="ensembl_id",
                   help="adata.var column whose values match the model vocabulary "
                        "(same namespace as the model vocab; for Tahoe-x1: Ensembl IDs).")
    p.add_argument("--gene-symbol-key", default="gene_symbols",
                   help="adata.var column with gene symbols; used to convert the GP "
                        "database (symbols) into the vocab namespace when "
                        "--gp-gene-format symbol.")
    p.add_argument("--cell-type-key", default=None,
                   help="Optional obs column; if set, cells with NaN here are dropped "
                        "(single-file mode only; mirrors the tutorial).")
    p.add_argument("--gp-database", default=None,
                   help="CSV of gene programs (one column per GP, gene identifiers as rows).")
    p.add_argument("--gp-gene-format", choices=["symbol", "vocab"], default="symbol",
                   help="How to interpret the GP-database identifiers: 'symbol' (default; "
                        "convert to the vocab namespace via adata.var) or 'vocab' (already "
                        "in the model-vocab namespace, e.g. Ensembl IDs).")
    p.add_argument("--embed-key-prefix", default="X_gp_")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=2048,
                   help="Max context length (seq_len_dataset in the tutorial).")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=48)
    p.add_argument("--also-cls", action="store_true",
                   help="Also store the standard CLS cell embedding under <prefix>CLS "
                        "(single-file mode only).")

    # --- jiang / HF-output mode (mirrors scgpt/state) --------------------------------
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
# Gene program loading + mapping to vocab tokens
# ======================================================================================
def load_gene_programs(gp_database: Optional[str]) -> Dict[str, List[str]]:
    if gp_database is None:
        logger.info("[gp] no --gp-database; using a small built-in demo GP dict "
                    "(gene symbols; replace with your own gpdb.csv)")
        return {
            "GP_demo_immune": ["CD3D", "CD3E", "CD8A", "PTPRC", "IL7R", "CCL5"],
            "GP_demo_myeloid": ["LYZ", "CD14", "FCGR3A", "CST3", "AIF1", "FCN1"],
        }
    import pandas as pd
    df = pd.read_csv(gp_database)
    gp_dict = {c: list(df[c].dropna().astype(str)) for c in df.columns}
    logger.info(f"[gp] loaded {len(gp_dict)} gene programs from {gp_database}")
    return gp_dict


def _var_series(var, key):
    """Return adata.var[key] as a str Series, transparently falling back to the var
    index when `key` names the index rather than a column (e.g. Norman's h5ad stores
    gene symbols as the var index, `_index: gene_symbols`)."""
    if key in var.columns:
        return var[key].astype(str)
    if var.index.name == key or key in ("index", "_index"):
        return var.index.to_series().astype(str)
    logger.warning(f"[gp] var has no column '{key}'; using the var index as '{key}'")
    return var.index.to_series().astype(str)


def build_gp_tokens_dict(gp_dict, var, vocab, args):
    """Map each GP's gene identifiers -> model-vocab token ids.

    When --gp-gene-format symbol (default), GP gene SYMBOLS are converted into the vocab
    namespace (typically Ensembl IDs) via adata.var[gene_symbol_key] -> [gene_id_key],
    mirroring tripso's `gene_format='symbol', do_ensembl_conversion=True`. When 'vocab',
    the identifiers are assumed to already be in the vocab namespace. `gene_symbol_key`
    and `gene_id_key` may name either a var column or the var index.
    """
    import torch
    if args.gp_gene_format == "symbol":
        sym2id = {}
        for sym, gid in zip(_var_series(var, args.gene_symbol_key),
                            _var_series(var, args.gene_id_key)):
            sym2id.setdefault(sym, gid)

        def resolve(g):
            return sym2id.get(g)
    else:
        def resolve(g):
            return g

    gp_tokens_dict = {}
    for gp_name, gp_genes in gp_dict.items():
        toks = []
        for g in gp_genes:
            gid = resolve(g)
            if gid is not None and gid in vocab:
                toks.append(int(vocab[gid]))
        gp_tokens_dict[gp_name] = torch.tensor(sorted(set(toks)), dtype=torch.long)
        logger.info(f"[gp] {gp_name}: {gp_tokens_dict[gp_name].numel()}/{len(gp_genes)} "
                    f"genes found in vocab")
    return gp_tokens_dict


# ======================================================================================
# Core: run a (chunk) AnnData through Tahoe and reduce to per-GP mean embeddings
# ======================================================================================
def gp_reduce_adata(adata, model, vocab, coll_cfg, gp_tokens_dict, build_gp_input_matrix,
                    args, device, autocast_dtype, loader_from_adata, also_cls=False):
    """Run `adata` (in cell order) through Tahoe and average per GP.

    Returns, in adata cell order:
      gp_emb  : {gp: (n, d_model) float32}
      gp_count: {gp: (n,) int64}   # GP genes present in the cell's expressed sequence
      lengths : (n,) int64          # non-<pad> genes in the sequence (excl. <cls>)
      cls_emb : (n, d_model) float32 or None  # standard CLS cell embedding if also_cls
    """
    import torch

    # ---- restrict to genes present in the vocab, build gene_ids ----------------------
    adata = adata.copy()
    adata.var["id_in_vocab"] = [
        vocab[g] if g in vocab else -1 for g in adata.var[args.gene_id_key]
    ]
    adata = adata[:, np.array(adata.var["id_in_vocab"]) >= 0]
    genes = adata.var[args.gene_id_key].tolist()
    gene_ids = np.array([vocab[g] for g in genes], dtype=int)
    assert np.all(gene_ids >= 0)

    coll_cfg["do_mlm"] = False
    loader = loader_from_adata(
        adata=adata, collator_cfg=coll_cfg, vocab=vocab,
        batch_size=args.batch_size, max_length=args.seq_len, gene_ids=gene_ids,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
    )

    pad_token_id = coll_cfg["pad_token_id"]
    gp_names = list(gp_tokens_dict.keys())
    gp_chunks = {gp: [] for gp in gp_names}
    gp_count_chunks = {gp: [] for gp in gp_names}
    len_chunks = []
    cls_chunks = []

    from tqdm.auto import tqdm
    with torch.no_grad(), torch.amp.autocast(
        enabled=(device.type == "cuda"), dtype=autocast_dtype, device_type=device.type
    ):
        for data_dict in tqdm(loader, total=len(loader), desc="GP-embedding"):
            input_gene_ids = data_dict["gene"].to(device)                 # (B, seq_len)
            key_padding_mask = ~input_gene_ids.eq(pad_token_id)

            output = model(
                genes=input_gene_ids,
                values=data_dict["expr"].to(device),
                gen_masks=data_dict["gen_mask"].to(device),
                key_padding_mask=key_padding_mask,
                drug_ids=(data_dict["drug_ids"].to(device) if "drug_ids" in data_dict else None),
                skip_decoders=True,
            )

            # per-gene embeddings + the vocab token id at each position
            gf = output["gene_emb"].float().cpu()          # (B, seq_len, d_model)
            input_ids = output["gene_ids"].cpu().long()    # (B, seq_len) == input_gene_ids

            # sequence length = # non-pad tokens minus the <cls> at position 0
            lengths = (input_ids != pad_token_id).sum(dim=1) - 1
            len_chunks.append(lengths.clamp(min=0).numpy().astype(np.int64))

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
                    gp_emb = result_matrix.sum(dim=1) / denom          # the AVERAGE
                gp_chunks[gp].append(gp_emb.numpy().astype(np.float32))
                gp_count_chunks[gp].append(n_per_cell.numpy().astype(np.int64))

            if also_cls:
                cls_chunks.append(output["cell_emb"].float().cpu().numpy().astype(np.float32))

    gp_embeddings = {gp: np.concatenate(gp_chunks[gp], axis=0) for gp in gp_names}
    gp_counts = {gp: np.concatenate(gp_count_chunks[gp], axis=0) for gp in gp_names}
    lengths = (np.concatenate(len_chunks, axis=0) if len_chunks
               else np.zeros((0,), np.int64))
    cls_emb = (np.concatenate(cls_chunks, axis=0) if (also_cls and cls_chunks) else None)
    del loader
    return gp_embeddings, gp_counts, lengths, cls_emb


# ======================================================================================
# jiang / HF-output driver (mirrors scgpt/state run_jiang_hf)
# ======================================================================================
def run_jiang_hf(args, model, vocab, coll_cfg, gp_dict, build_gp_input_matrix,
                 device, autocast_dtype, loader_from_adata):
    """Stream --input in contiguous cell chunks through Tahoe, average per GP, and write
    HF datasets under --out-dir/embeddings/{train_set,test_set} that mirror the tripso
    FM-baseline layout (see the module docstring).
    """
    import anndata as ad
    from datasets import load_from_disk, Sequence, Value

    if not args.out_dir:
        raise ValueError("--out-dir is required together with --split-embeddings-dir")

    # ---- open the h5ad backed; build GP tokens from its var --------------------------
    adata = ad.read_h5ad(args.input, backed="r")
    if args.gene_id_key not in adata.var:
        raise ValueError(
            f"--gene-id-key '{args.gene_id_key}' not in adata.var (have: {list(adata.var.columns)})")
    gp_tokens_dict = build_gp_tokens_dict(gp_dict, adata.var, vocab, args)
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

    # ---- output arrays (d_model known after model load) ------------------------------
    d_model = int(model.d_model) if hasattr(model, "d_model") else None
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

    if d_model is not None:
        out_emb, out_prop, out_len, out_filled = _alloc(d_model)

    # ---- stream the h5ad in contiguous chunks ----------------------------------------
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
        emb, counts, lengths, _ = gp_reduce_adata(
            chunk, model, vocab, coll_cfg, gp_tokens_dict, build_gp_input_matrix,
            args, device, autocast_dtype, loader_from_adata, also_cls=False,
        )
        if out_emb is None:
            out_dim = int(emb[gp_names[0]].shape[1])
            out_emb, out_prop, out_len, out_filled = _alloc(out_dim)
            logger.info(f"[jiang] d_model = {out_dim}")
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
# Model loading from the HF cache, with an attention-impl override
# ======================================================================================
def load_tahoe_composer_from_hf(repo_id, size, return_gene_embeddings, attn_impl):
    """Replicate `ComposerTX.from_hf`, but let us override the attention implementation.

    The stock `from_hf` bakes in the checkpoint's `attn_impl` (flash for the 70m), and
    the transformer's forward calls llm-foundry's `gen_flash_attn_padding_info`
    unconditionally, which hard-requires `flash_attn.bert_padding`. With attn_impl='torch'
    we (a) neutralise that call (its result is unused by the torch attention) and (b) set
    use_attn_mask=True so padding is still excluded via attn_bias -- equivalent to the
    flash path at inference, where gen_mask is all-False (collator do_mlm=False).
    """
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf as om
    from safetensors.torch import load_file

    from tahoe_x1.model import ComposerTX
    from tahoe_x1.tokenizer import GeneVocab

    def _dl(f):
        return hf_hub_download(repo_id=repo_id, filename=f)

    vocab_path = _dl(f"{size}-model/vocab.json")
    model_cfg_path = _dl(f"{size}-model/model_config.yml")
    collator_cfg_path = _dl(f"{size}-model/collator_config.yml")
    model_path = _dl(f"{size}-model/model.safetensors")

    vocab = GeneVocab.from_file(vocab_path)
    collator_config = om.load(collator_cfg_path)
    model_config = om.load(model_cfg_path)

    if attn_impl == "config":
        if model_config["attn_config"]["attn_impl"] == "triton":
            model_config["attn_config"]["attn_impl"] = "flash"
            model_config["attn_config"]["use_attn_mask"] = False
    else:
        model_config["attn_config"]["attn_impl"] = attn_impl
        # Keep use_attn_mask=False (as the stock 70m config has it). The
        # use_attn_mask=True path is broken for B>1: _make_mask returns (B,S,S), then
        # the encoder does .unsqueeze(0).unsqueeze(1) -> (1,1,B,S,S) and broadcasts the
        # key-padding mask into a 5-D (1,B,B,S,S) tensor -> tens of GiB / wrong shape.
        # With attn_impl=torch this means padding tokens are attended (same as the
        # tripso TahoeLite `tahoe_70m` baseline); use --attn-impl flash for the
        # padding-exact varlen path (requires flash-attn).
        model_config["attn_config"]["use_attn_mask"] = False
        if attn_impl != "flash":
            # gen_flash_attn_padding_info() is called unconditionally in the encoder
            # forward and needs flash_attn.bert_padding; stub it out (result unused by
            # the torch attention).
            import tahoe_x1.model.blocks as _blocks
            _blocks.gen_flash_attn_padding_info = lambda *a, **k: {}
            logger.info("[attn] attn_impl=torch: patched gen_flash_attn_padding_info "
                        "(flash-attn not required); use_attn_mask=False (padding attended, "
                        "matching the tahoe_70m baseline)")

    model_config["do_mlm"] = False
    model_config["return_gene_embeddings"] = return_gene_embeddings

    # match from_hf's chemical-token handling (we never use chem inference)
    strict = True
    if collator_config.get("use_chem_token", False):
        collator_config["use_chem_token"] = False
        if "chemical_encoder" in model_config:
            del model_config["chemical_encoder"]
        if "drug_to_id_path" in collator_config:
            del collator_config["drug_to_id_path"]
        strict = False

    model_state_dict = load_file(model_path)
    model = ComposerTX(model_config=model_config, collator_config=collator_config)
    model.load_state_dict(model_state_dict, strict=strict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, vocab, model_config, collator_config


# ======================================================================================
# Main
# ======================================================================================
def main():
    args = parse_args()

    sys.path.insert(0, str(args.tahoe_root))          # so `import tahoe_x1` works
    # the tutorials also add the repo's scripts dir for load_model helpers
    sys.path.insert(0, os.path.join(args.tahoe_root, "scripts"))

    import torch
    import scanpy as sc

    from tahoe_x1.utils.util import loader_from_adata

    build_gp_input_matrix = load_build_gp_input_matrix(args.tripso_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- load the model with gene embeddings turned ON -------------------------------
    if args.model_dir is not None:
        from tahoe_x1.utils.util import load_model
        logger.info(f"Loading model from local dir {args.model_dir}")
        composer_model, vocab, model_cfg, coll_cfg = load_model(
            args.model_dir, device=device, return_gene_embeddings=True)
    else:
        logger.info(f"Loading model from HF {args.hf_repo_id} (size {args.hf_model_size}, "
                    f"attn_impl={args.attn_impl}); "
                    f"HF cache = {os.environ.get('HF_HUB_CACHE', os.environ.get('HF_HOME', '<default>'))}")
        composer_model, vocab, model_cfg, coll_cfg = load_tahoe_composer_from_hf(
            args.hf_repo_id, args.hf_model_size,
            return_gene_embeddings=True, attn_impl=args.attn_impl)

    model = composer_model.model            # the inner TXModel (forward returns gene_emb)
    model.return_gene_embeddings = True
    model.eval()
    logger.info(f"Model loaded: {model.n_layers} layers, d_model={model_cfg['d_model']}")

    dtype_from_string = {
        "fp32": torch.float32, "amp_bf16": torch.bfloat16, "amp_fp16": torch.float16,
        "fp16": torch.float16, "bf16": torch.bfloat16,
    }
    autocast_dtype = dtype_from_string.get(model_cfg.get("precision", "fp32"), torch.float32)

    gp_dict = load_gene_programs(args.gp_database)

    # ---- jiang / HF-output mode ------------------------------------------------------
    if args.split_embeddings_dir:
        run_jiang_hf(args, model, vocab, coll_cfg, gp_dict, build_gp_input_matrix,
                     device, autocast_dtype, loader_from_adata)
        return

    # ---- single-file mode ------------------------------------------------------------
    if not args.output:
        raise ValueError("single-file mode requires --output (or use --split-embeddings-dir)")

    logger.info(f"Reading {args.input}")
    adata = sc.read_h5ad(args.input)
    if args.cell_type_key and args.cell_type_key in adata.obs:
        adata = adata[~adata.obs[args.cell_type_key].isna(), :]
    if args.gene_id_key not in adata.var:
        raise ValueError(
            f"--gene-id-key '{args.gene_id_key}' not in adata.var (have: {list(adata.var.columns)})")

    gp_tokens_dict = build_gp_tokens_dict(gp_dict, adata.var, vocab, args)
    gp_names = list(gp_tokens_dict.keys())

    gp_embeddings, gp_counts, _lengths, cls_emb = gp_reduce_adata(
        adata, model, vocab, coll_cfg, gp_tokens_dict, build_gp_input_matrix,
        args, device, autocast_dtype, loader_from_adata, also_cls=args.also_cls,
    )

    for gp in gp_names:
        adata.obsm[f"{args.embed_key_prefix}{gp}"] = gp_embeddings[gp]
        adata.obs[f"n_genes_{gp}"] = gp_counts[gp]
    if cls_emb is not None:
        adata.obsm[f"{args.embed_key_prefix}CLS"] = cls_emb

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    adata.write_h5ad(args.output)
    logger.info(f"[save] wrote {args.output}")

    npz_path = os.path.splitext(args.output)[0] + "_gp.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(adata.obs_names, dtype=object),
        **{f"emb__{k}": v for k, v in gp_embeddings.items()},
        **{f"ngenes__{k}": v for k, v in gp_counts.items()},
    )
    Path(os.path.splitext(args.output)[0] + "_gp_names.json").write_text(
        json.dumps(list(gp_embeddings), indent=2))

    logger.info(f"[done] GP cell embeddings for {adata.n_obs} cells, {len(gp_embeddings)} GPs")
    for gp, emb in gp_embeddings.items():
        logger.info(f"   {gp}: shape {emb.shape}")


if __name__ == "__main__":
    main()
