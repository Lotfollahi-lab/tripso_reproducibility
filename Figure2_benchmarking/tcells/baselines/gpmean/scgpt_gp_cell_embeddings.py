#!/usr/bin/env python
"""
scgpt_gp_cell_embeddings.py

A modified version of scGPT's `Tutorial_Annotation.ipynb` that, instead of (or in
addition to) predicting a cell-type label, produces **cell-level Gene Program (GP)
embeddings**.

The GP embedding for a cell is defined -- exactly as in tripso's `AverageNonZero`
baseline -- as the **average of that cell's per-gene embeddings over the genes that
belong to the GP**:

        gp_emb(cell) = mean_{g in GP and g expressed in cell}  gene_emb(cell, g)

The per-gene ("cell-level gene") embeddings are the contextual token embeddings that
scGPT produces for every gene in a cell (the output of the transformer encoder, i.e.
`TransformerModel.encode_batch` / `_encode`, shape (n_cells, seq_len, embsize)).

The GP membership -> token selection -> masking + packing is done with tripso's
`build_gp_input_matrix`, which is the same routine tripso uses to feed its GP encoder.
We reuse it verbatim so the gene selection is byte-for-byte identical to tripso, then
reduce with a mean instead of running tripso's transformer GP encoder.

--------------------------------------------------------------------------------------
Pipeline
--------------------------------------------------------------------------------------
1.  Load + preprocess data and load the pretrained scGPT model     (from the tutorial)
2.  (optional) fine-tune for cell-type annotation                  (from the tutorial)
3.  Tokenize each cell -> (input_ids, values)                      (from the tutorial)
4.  For each cell batch:
        a. gf = model.encode_batch(...)          # (b, seq_len, embsize) gene embeddings
        b. for each GP:
               result_matrix, _, num_genes_per_cell, _ = build_gp_input_matrix(
                                                    gf, input_ids, gp_tokens)
               gp_cell_emb = result_matrix.sum(dim=1) / num_genes_per_cell   # the AVERAGE
5.  Save GP-level cell embeddings (per-GP matrices of shape (n_cells, embsize)) and
    stash them in adata.obsm as "X_gp_<GPNAME>".

--------------------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------------------
    python scgpt_gp_cell_embeddings.py \
        --scgpt-root      /path/to/scGPT-main \
        --tripso-root     /path/to/tripso-main \
        --load-model      /path/to/scGPT-main/save/scGPT_human \
        --gp-database     /path/to/gpdb.csv \
        --dataset-name    ms \
        --data-dir        /path/to/scGPT-main/data/ms \
        --out-dir         ./gp_embeddings \
        --no-train                     # skip fine-tuning; just use the loaded weights

`--gp-database` is a CSV where each COLUMN is a gene program and each cell in that
column is a gene *name* (padding cells are blank / NaN) -- exactly the `gpdb` format
tripso uses. If omitted, a tiny demo GP dict is used so the script runs end-to-end.
"""

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
os.environ["KMP_WARNINGS"] = "off"


# ======================================================================================
# Section 0 -- CLI / paths
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scgpt-root", required=True,
                   help="Path to the scGPT-main repo (so `import scgpt` works).")
    p.add_argument("--tripso-root", default=None,
                   help="Path to the tripso-main repo (for build_gp_input_matrix). "
                        "If omitted, a bundled copy of the function is used.")
    p.add_argument("--load-model", required=True,
                   help="scGPT model dir with best_model.pt / args.json / vocab.json.")
    p.add_argument("--gp-database", default=None,
                   help="CSV of gene programs (one column per GP, gene NAMES as rows).")
    p.add_argument("--dataset-name", default="ms",
                   help="'ms' (tutorial demo) or 'jiang' (perturb-seq -> HF dataset output).")
    p.add_argument("--data-dir", default=None,
                   help="Directory holding the dataset .h5ad files (e.g. .../data/ms).")
    p.add_argument("--out-dir", default="./gp_embeddings")

    # --- jiang / HF-output mode ------------------------------------------------------
    p.add_argument("--h5ad", default=None,
                   help="[jiang] Path to the AnnData .h5ad (e.g. Jiang.h5ad). Read in "
                        "backed mode and streamed in contiguous cell chunks.")
    p.add_argument("--split-embeddings-dir", default=None,
                   help="[jiang] Directory of a tripso FM run holding train_set/ and "
                        "test_set/ HF datasets. Their 'idx' column (== adata obs_names) "
                        "defines the train/test split, and every non-embedding column is "
                        "copied verbatim so the output matches the original schema.")
    p.add_argument("--chunk-size", type=int, default=8192,
                   help="[jiang] Number of cells read into memory per streaming chunk.")
    p.add_argument("--data-is-raw", dest="data_is_raw", action="store_true",
                   help="[jiang] Treat X as raw counts (apply log1p in preprocessing). "
                        "Default: True (Jiang.h5ad X is integer counts).")
    p.add_argument("--no-data-is-raw", dest="data_is_raw", action="store_false")
    p.set_defaults(data_is_raw=True)
    p.add_argument("--max-cells-per-split", type=int, default=0,
                   help="[jiang] If >0, only process the first N cells of each split "
                        "(smoke test). 0 = all cells.")
    p.add_argument("--n-bins", type=int, default=51)
    p.add_argument("--max-seq-len", type=int, default=3001)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--emb-batch-size", type=int, default=16,
                   help="Cell batch size used while extracting gene embeddings.")
    p.add_argument("--include-zero-gene", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    # fine-tuning (kept from the tutorial, but off by default so the script runs
    # without wandb / a GPU-heavy training loop)
    p.add_argument("--train", dest="do_train", action="store_true",
                   help="Fine-tune for cell-type annotation before extracting embeddings.")
    p.add_argument("--no-train", dest="do_train", action="store_false")
    p.set_defaults(do_train=False)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--use-wandb", action="store_true")
    return p.parse_args()


# ======================================================================================
# Section 0b -- tripso's build_gp_input_matrix (imported, with a bundled fallback)
# ======================================================================================
def load_build_gp_input_matrix(tripso_root: Optional[str]):
    """Return tripso.Utils.utils.build_gp_input_matrix, or a bundled identical copy."""
    if tripso_root is not None:
        sys.path.insert(0, str(tripso_root))
        try:
            from tripso.Utils.utils import build_gp_input_matrix  # noqa: E402
            print("[gp] using build_gp_input_matrix from the installed tripso package")
            return build_gp_input_matrix
        except Exception as e:  # pragma: no cover
            print(f"[gp] could not import from tripso ({e}); using bundled copy")

    # ---- bundled copy (verbatim from tripso/Utils/utils.py) --------------------------
    def build_gp_input_matrix(gf, input_ids, gp_tokens, crop_to_gp_len: bool = True):
        gp_tokens = gp_tokens.long()
        b1, s1 = input_ids.shape
        b2, s2, e2 = gf.shape
        if s1 != s2:
            input_ids = input_ids[:, :s2]

        mask = input_ids.unsqueeze(2) == gp_tokens.unsqueeze(0)
        mask = mask.to(torch.int)
        mask_expanded = mask.sum(dim=-1).unsqueeze(2)          # (cells, seq_len, 1)
        result_matrix = gf * mask_expanded                     # zero non-GP genes

        masked_labels_output = torch.where(
            mask.sum(axis=-1) == 0, torch.zeros_like(input_ids), input_ids
        )

        if crop_to_gp_len:
            masked_labels_non_zero = masked_labels_output != 0
            labels_non_zero = masked_labels_output[masked_labels_non_zero]
            result_matrix_non_zero = result_matrix[masked_labels_non_zero]
            num_genes = masked_labels_non_zero.int().sum(-1)
            max_num_genes = num_genes.max() if num_genes.numel() else torch.tensor(0)
            row_indices = torch.repeat_interleave(
                torch.arange(len(num_genes), device=labels_non_zero.device), num_genes
            )
            col_indices = torch.cat(
                [torch.arange(n, device=labels_non_zero.device) for n in num_genes]
            ) if len(num_genes) else torch.tensor([], dtype=torch.long)
            idxs = torch.stack([row_indices, col_indices], dim=0)
            masked_labels_output = torch.sparse_coo_tensor(
                idxs, labels_non_zero, (len(num_genes), int(max_num_genes))
            ).to_dense()
            result_matrix = torch.sparse_coo_tensor(
                idxs, result_matrix_non_zero, (len(num_genes), int(max_num_genes), e2)
            ).to_dense()

        num_genes_per_cell = mask.sum(axis=-1).sum(axis=-1)

        attn_mask = torch.zeros_like(masked_labels_output)
        attn_mask[masked_labels_output != 0] = 1
        attn_mask = torch.cat(
            [torch.ones_like(attn_mask)[:, 0].unsqueeze(-1), attn_mask], dim=-1
        )
        return result_matrix, masked_labels_output, num_genes_per_cell, attn_mask

    print("[gp] using the bundled copy of build_gp_input_matrix")
    return build_gp_input_matrix


# ======================================================================================
# Section 0c -- gene program loading (scGPT-native: map gene NAMES -> scGPT vocab IDs)
# ======================================================================================
def load_gene_programs(gp_database: Optional[str]) -> Dict[str, List[str]]:
    """Return {gp_name: [gene_name, ...]}.

    tripso's gpdb is a CSV with one column per GP and gene names as the entries.
    tripso's own `get_gp_tokens` maps names -> ensembl -> Geneformer tokens; because
    we plug into scGPT we instead map gene names directly to scGPT vocab IDs later
    (scGPT's GeneVocab is keyed on gene names), so here we only need the name lists.
    """
    if gp_database is None:
        print("[gp] no --gp-database given; using a small built-in demo GP dict")
        return {
            "GP_demo_immune": ["CD3D", "CD3E", "CD8A", "PTPRC", "IL7R", "CCL5"],
            "GP_demo_myeloid": ["LYZ", "CD14", "FCGR3A", "CST3", "AIF1", "FCN1"],
        }

    df = pd.read_csv(gp_database)
    gp_dict = {col: list(df[col].dropna().astype(str)) for col in df.columns}
    print(f"[gp] loaded {len(gp_dict)} gene programs from {gp_database}")
    return gp_dict


def gp_names_to_scgpt_tokens(gp_genes: List[str], vocab) -> torch.Tensor:
    """Map GP gene NAMES to scGPT vocab IDs, keeping only genes present in the vocab."""
    present = [g for g in gp_genes if g in vocab]
    if len(present) == 0:
        return torch.tensor([], dtype=torch.long)
    return torch.tensor(vocab(present), dtype=torch.long)


# ======================================================================================
# Main
# ======================================================================================
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- make scGPT importable, then import (kept close to the tutorial) --------------
    sys.path.insert(0, str(args.scgpt_root))
    import scanpy as sc
    from scipy.sparse import issparse

    import scgpt as scg
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.preprocess import Preprocessor
    from scgpt.utils import set_seed

    build_gp_input_matrix = load_build_gp_input_matrix(args.tripso_root)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = scg.logger

    # --- dispatch: the jiang branch produces HF datasets that mirror the tripso -------
    #     FM-baseline output layout (embeddings/train_set, embeddings/test_set) --------
    if args.dataset_name == "jiang":
        run_jiang_hf(
            args, out_dir, sc, issparse, GeneVocab, TransformerModel,
            tokenize_and_pad_batch, random_mask_value, Preprocessor,
            build_gp_input_matrix, device, logger,
        )
        return

    # ==================================================================================
    # Section 1 -- settings (trimmed from the tutorial; annotation-relevant only)
    # ==================================================================================
    pad_token = "<pad>"
    special_tokens = [pad_token, "<cls>", "<eoc>"]
    mask_ratio = 0.0
    mask_value = -1
    pad_value = -2
    n_bins = args.n_bins
    n_input_bins = n_bins
    input_emb_style = "continuous"
    cell_emb_style = "cls"
    input_style = input_layer_key = "binned"
    include_zero_gene = args.include_zero_gene
    max_seq_len = args.max_seq_len

    # ==================================================================================
    # Section 2 -- load data (mirrors the tutorial's "ms" branch)
    # ==================================================================================
    dataset_name = args.dataset_name
    data_dir = Path(args.data_dir) if args.data_dir else Path(args.scgpt_root) / "data" / dataset_name

    if dataset_name == "ms":
        adata = sc.read(data_dir / "c_data.h5ad")
        adata_test = sc.read(data_dir / "filtered_ms_adata.h5ad")
        adata.obs["celltype"] = adata.obs[
            "Factor Value[inferred cell type - authors labels]"].astype("category")
        adata_test.obs["celltype"] = adata_test.obs[
            "Factor Value[inferred cell type - authors labels]"].astype("category")
        adata.obs["batch_id"] = adata.obs["str_batch"] = "0"
        adata_test.obs["batch_id"] = adata_test.obs["str_batch"] = "1"
        adata.var.set_index(adata.var["gene_name"], inplace=True)
        adata_test.var.set_index(adata.var["gene_name"], inplace=True)
        data_is_raw = False
        filter_gene_by_counts = False
        adata_test_raw = adata_test.copy()
        adata = adata.concatenate(adata_test, batch_key="str_batch")
    else:
        raise NotImplementedError(
            f"dataset_name={dataset_name!r} not wired up; add a branch like the tutorial's 'ms'."
        )

    batch_id_labels = adata.obs["str_batch"].astype("category").cat.codes.values
    adata.obs["batch_id"] = batch_id_labels
    celltype_id_labels = adata.obs["celltype"].astype("category").cat.codes.values
    celltypes = adata.obs["celltype"].unique()
    num_types = len(np.unique(celltype_id_labels))
    id2type = dict(enumerate(adata.obs["celltype"].astype("category").cat.categories))
    adata.obs["celltype_id"] = celltype_id_labels
    adata.var["gene_name"] = adata.var.index.tolist()

    # ==================================================================================
    # Section 3 -- load the pretrained scGPT model + vocab (mirrors the tutorial)
    # ==================================================================================
    model_dir = Path(args.load_model)
    vocab = GeneVocab.from_file(model_dir / "vocab.json")
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)

    adata.var["id_in_vocab"] = [1 if g in vocab else -1 for g in adata.var["gene_name"]]
    gene_ids_in_vocab = np.array(adata.var["id_in_vocab"])
    logger.info(f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes "
                f"in vocabulary of size {len(vocab)}.")
    adata = adata[:, adata.var["id_in_vocab"] >= 0]

    with open(model_dir / "args.json", "r") as f:
        model_configs = json.load(f)
    embsize = model_configs["embsize"]
    nhead = model_configs["nheads"]
    d_hid = model_configs["d_hid"]
    nlayers = model_configs["nlayers"]

    # ==================================================================================
    # Section 4 -- preprocess (mirrors the tutorial)
    # ==================================================================================
    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=filter_gene_by_counts,
        filter_cell_by_counts=False,
        normalize_total=1e4,
        result_normed_key="X_normed",
        log1p=data_is_raw,
        result_log1p_key="X_log1p",
        subset_hvg=False,
        hvg_flavor="seurat_v3" if data_is_raw else "cell_ranger",
        binning=n_bins,
        result_binned_key="X_binned",
    )
    adata_test = adata[adata.obs["str_batch"] == "1"]
    adata_train = adata[adata.obs["str_batch"] == "0"]
    preprocessor(adata_train, batch_key=None)
    preprocessor(adata_test, batch_key=None)

    vocab.set_default_index(vocab["<pad>"])
    genes = adata_train.var["gene_name"].tolist()
    gene_ids = np.array(vocab(genes), dtype=int)

    # ==================================================================================
    # Section 5 -- build the model and load weights (mirrors the tutorial)
    # ==================================================================================
    ntokens = len(vocab)
    model = TransformerModel(
        ntokens, embsize, nhead, d_hid, nlayers,
        nlayers_cls=3, n_cls=num_types, vocab=vocab, dropout=0.2,
        pad_token=pad_token, pad_value=pad_value,
        do_mvc=False, do_dab=False, use_batch_labels=False, num_batch_labels=1,
        domain_spec_batchnorm=False, input_emb_style=input_emb_style,
        n_input_bins=n_input_bins, cell_emb_style=cell_emb_style,
        mvc_decoder_style="inner product", ecs_threshold=0.0,
        explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
    )
    model_file = model_dir / "best_model.pt"
    try:
        model.load_state_dict(torch.load(model_file, map_location=device))
        logger.info(f"Loaded all model params from {model_file}")
    except Exception:
        model_dict = model.state_dict()
        pretrained = torch.load(model_file, map_location=device)
        pretrained = {k: v for k, v in pretrained.items()
                      if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained)
        model.load_state_dict(model_dict)
        logger.info(f"Loaded matching params from {model_file}")
    model.to(device)

    # ==================================================================================
    # Section 6 -- (optional) fine-tune for annotation
    # ----------------------------------------------------------------------------------
    # Fine-tuning is unchanged in spirit from the tutorial but is OFF by default so the
    # script runs without wandb / a long training loop. GP embeddings can be produced
    # from either the loaded pretrained model or the fine-tuned one -- they use the same
    # `encode_batch` gene embeddings either way.
    # ==================================================================================
    if args.do_train:
        _finetune_for_annotation(
            model, adata_train, args, device, vocab, gene_ids, genes,
            tokenize_and_pad_batch, random_mask_value,
            pad_token, pad_value, mask_ratio, mask_value, max_seq_len,
            include_zero_gene, input_layer_key, issparse, num_types, logger,
        )

    # ==================================================================================
    # Section 7 *** NEW *** -- GP-level cell embeddings = mean of per-gene embeddings
    # ==================================================================================
    gp_dict = load_gene_programs(args.gp_database)

    # map each GP's gene names -> scGPT vocab IDs (drop genes not in the vocab)
    gp_tokens_dict = {}
    for gp_name, gp_genes in gp_dict.items():
        toks = gp_names_to_scgpt_tokens(gp_genes, vocab)
        gp_tokens_dict[gp_name] = toks
        logger.info(f"[gp] {gp_name}: {len(toks)}/{len(gp_genes)} genes found in scGPT vocab")

    # We compute embeddings for the TEST cells (as the tutorial does inference on test).
    # Swap `adata_test` for `adata_train` (or the full adata) as needed.
    target_adata = adata_test
    gp_cell_embeddings, gp_gene_counts, _gp_lengths = compute_gp_cell_embeddings(
        model=model,
        adata=target_adata,
        vocab=vocab,
        gene_ids=gene_ids,
        gp_tokens_dict=gp_tokens_dict,
        build_gp_input_matrix=build_gp_input_matrix,
        tokenize_and_pad_batch=tokenize_and_pad_batch,
        random_mask_value=random_mask_value,
        embsize=embsize,
        pad_token=pad_token,
        pad_value=pad_value,
        mask_ratio=mask_ratio,
        mask_value=mask_value,
        max_seq_len=max_seq_len,
        include_zero_gene=include_zero_gene,
        input_layer_key=input_layer_key,
        issparse=issparse,
        emb_batch_size=args.emb_batch_size,
        device=device,
        logger=logger,
    )

    # ==================================================================================
    # Section 8 -- save
    # ==================================================================================
    # 8a. stash each GP embedding matrix in adata.obsm and write the AnnData
    for gp_name, emb in gp_cell_embeddings.items():
        target_adata.obsm[f"X_gp_{gp_name}"] = emb
        target_adata.obs[f"n_genes_{gp_name}"] = gp_gene_counts[gp_name]

    # 8b. write a compact .npz: one (n_cells, embsize) matrix per GP + gene counts
    npz_path = out_dir / "gp_cell_embeddings.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(target_adata.obs_names, dtype=object),
        **{f"emb__{k}": v for k, v in gp_cell_embeddings.items()},
        **{f"ngenes__{k}": v for k, v in gp_gene_counts.items()},
    )
    (out_dir / "gp_names.json").write_text(json.dumps(list(gp_cell_embeddings), indent=2))
    try:
        target_adata.write(out_dir / "adata_with_gp_embeddings.h5ad")
    except Exception as e:
        logger.info(f"[save] skipped h5ad write ({e})")

    logger.info(f"[done] wrote GP cell embeddings for {target_adata.n_obs} cells "
                f"and {len(gp_cell_embeddings)} GPs to {out_dir}")
    for gp_name, emb in gp_cell_embeddings.items():
        logger.info(f"   {gp_name}: embedding shape {emb.shape}")


# ======================================================================================
# The core new routine
# ======================================================================================
def compute_gp_cell_embeddings(
    model, adata, vocab, gene_ids, gp_tokens_dict, build_gp_input_matrix,
    tokenize_and_pad_batch, random_mask_value, embsize,
    pad_token, pad_value, mask_ratio, mask_value, max_seq_len,
    include_zero_gene, input_layer_key, issparse, emb_batch_size, device, logger,
):
    """Return {gp_name: (n_cells, embsize) array}, {gp_name: (n_cells,) gene counts}
    and a (n_cells,) array of per-cell scGPT token lengths (non-pad tokens incl. <cls>).

    For each cell batch we:
      1. tokenize -> input_ids (b, seq_len), values (b, seq_len)
      2. gf = model.encode_batch(...) -> (b, seq_len, embsize) per-gene embeddings
      3. for each GP: build_gp_input_matrix(gf, input_ids, gp_tokens) then
         gp_emb = result_matrix.sum(dim=1) / num_genes_per_cell  (the AVERAGE)

    Batching over cells keeps the full (N, seq_len, embsize) tensor from ever being
    materialised, which matters because that tensor can be tens of GB.
    """
    model.eval()

    # ---- tokenize the whole (target) dataset once ------------------------------------
    all_counts = (
        adata.layers[input_layer_key].toarray()
        if issparse(adata.layers[input_layer_key])
        else adata.layers[input_layer_key]
    )
    tokenized = tokenize_and_pad_batch(
        all_counts, gene_ids, max_len=max_seq_len, vocab=vocab,
        pad_token=pad_token, pad_value=pad_value, append_cls=True,   # <cls> at pos 0
        include_zero_gene=include_zero_gene,
    )
    all_gene_ids = tokenized["genes"]                    # (N, seq_len)  token IDs
    all_values = random_mask_value(                      # (N, seq_len)  masked values
        tokenized["values"], mask_ratio=mask_ratio,
        mask_value=mask_value, pad_value=pad_value,
    )
    N, seq_len = all_gene_ids.shape

    # ---- allocate outputs ------------------------------------------------------------
    gp_names = list(gp_tokens_dict.keys())
    gp_embeddings = {gp: np.zeros((N, embsize), dtype=np.float32) for gp in gp_names}
    gp_counts = {gp: np.zeros((N,), dtype=np.int64) for gp in gp_names}

    pad_id = vocab[pad_token]
    # per-cell scGPT sequence length = number of non-pad tokens (includes <cls>)
    lengths = (all_gene_ids != pad_id).sum(axis=1).cpu().numpy().astype(np.int64)

    # ---- iterate over cell batches ---------------------------------------------------
    with torch.no_grad():
        for start in range(0, N, emb_batch_size):
            end = min(start + emb_batch_size, N)
            g = all_gene_ids[start:end].to(device)
            v = all_values[start:end].to(device)
            src_key_padding_mask = g.eq(pad_id)

            # per-gene contextual embeddings for this batch: (b, seq_len, embsize)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                gf = model._encode(
                    g, v, src_key_padding_mask=src_key_padding_mask, batch_labels=None
                )
            gf = gf.float().cpu()                         # reduce on CPU to save VRAM
            input_ids_cpu = all_gene_ids[start:end].cpu()

            # for each GP: select the GP genes' embeddings and AVERAGE them per cell
            for gp in gp_names:
                gp_tokens = gp_tokens_dict[gp]
                if gp_tokens.numel() == 0:
                    continue  # no GP gene is in the vocab -> leave zeros
                result_matrix, _, num_genes_per_cell, _ = build_gp_input_matrix(
                    gf, input_ids_cpu, gp_tokens, crop_to_gp_len=True
                )
                # result_matrix: (b, gp_len, embsize), zero-padded; the packed rows are
                # exactly this cell's per-gene embeddings for genes in the GP.
                denom = num_genes_per_cell.clamp(min=1).unsqueeze(1).float()  # (b, 1)
                if result_matrix.shape[1] == 0:
                    gp_emb = torch.zeros((end - start, gf.shape[-1]))
                else:
                    gp_emb = result_matrix.sum(dim=1) / denom                # (b, embsize)

                gp_embeddings[gp][start:end] = gp_emb.numpy()
                gp_counts[gp][start:end] = num_genes_per_cell.numpy()

            if logger is not None and (start // emb_batch_size) % 20 == 0:
                logger.info(f"[gp] embedded cells {end}/{N}")

    return gp_embeddings, gp_counts, lengths


# ======================================================================================
# scGPT model builder (shared) + the jiang -> HF-dataset pipeline
# ======================================================================================
def build_scgpt_model(model_dir, vocab, TransformerModel, device, logger,
                      pad_token, pad_value, input_emb_style, n_input_bins,
                      cell_emb_style, n_cls=1):
    """Build a scGPT TransformerModel and load the pretrained weights (partial-load
    tolerant, exactly like the ms path). Returns (model, embsize)."""
    with open(Path(model_dir) / "args.json", "r") as f:
        cfg = json.load(f)
    embsize = cfg["embsize"]
    nhead = cfg["nheads"]
    d_hid = cfg["d_hid"]
    nlayers = cfg["nlayers"]

    model = TransformerModel(
        len(vocab), embsize, nhead, d_hid, nlayers,
        nlayers_cls=3, n_cls=n_cls, vocab=vocab, dropout=0.2,
        pad_token=pad_token, pad_value=pad_value,
        do_mvc=False, do_dab=False, use_batch_labels=False, num_batch_labels=1,
        domain_spec_batchnorm=False, input_emb_style=input_emb_style,
        n_input_bins=n_input_bins, cell_emb_style=cell_emb_style,
        mvc_decoder_style="inner product", ecs_threshold=0.0,
        explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
    )
    model_file = Path(model_dir) / "best_model.pt"
    try:
        model.load_state_dict(torch.load(model_file, map_location=device))
        logger.info(f"Loaded all model params from {model_file}")
    except Exception:
        model_dict = model.state_dict()
        pretrained = torch.load(model_file, map_location=device)
        pretrained = {k: v for k, v in pretrained.items()
                      if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained)
        model.load_state_dict(model_dict)
        logger.info(f"Loaded matching params from {model_file} (partial)")
    model.to(device)
    return model, embsize


def run_jiang_hf(args, out_dir, sc, issparse, GeneVocab, TransformerModel,
                 tokenize_and_pad_batch, random_mask_value, Preprocessor,
                 build_gp_input_matrix, device, logger):
    """Produce scGPT GP-embedding HF datasets for a perturb-seq .h5ad, mirroring the
    tripso FM-baseline output layout (embeddings/train_set, embeddings/test_set).

    Design
    ------
    * The train/test split + ALL non-embedding columns come verbatim from the tripso
      FM run at --split-embeddings-dir, joined on `idx` (== adata obs_names). This
      guarantees the output schema/metadata matches the original byte-for-byte.
    * Only the embedding columns are recomputed with scGPT:
        - <GP>            : mean over the GP's genes present in the cell of scGPT's
                            per-gene contextual embeddings (AverageNonZero baseline),
                            shape (n_cells, embsize).
        - <GP>_prop_genes : (# GP genes present in cell) / (# GP genes in scGPT vocab).
        - length          : scGPT sequence length (non-pad tokens, incl. <cls>).
      (gene_encoder_cls / cell_token are intentionally omitted -- they are not part of
       the scGPT AverageNonZero baseline.)
    * The .h5ad is streamed in contiguous cell chunks; scGPT preprocessing
      (normalize_total / log1p / per-cell binning) is all per-cell, so chunking is
      exactly equivalent to processing the whole matrix at once.
    """
    import anndata as ad
    from datasets import load_from_disk, Sequence, Value

    if args.h5ad is None or args.split_embeddings_dir is None:
        raise SystemExit(
            "dataset-name=jiang requires --h5ad and --split-embeddings-dir"
        )

    # ---- settings (mirror the tutorial / ms path) ------------------------------------
    pad_token = "<pad>"
    special_tokens = [pad_token, "<cls>", "<eoc>"]
    mask_ratio = 0.0
    mask_value = -1
    pad_value = -2
    n_bins = args.n_bins
    n_input_bins = n_bins
    input_emb_style = "continuous"
    cell_emb_style = "cls"
    input_layer_key = "X_binned"           # matches Preprocessor result_binned_key below
    include_zero_gene = args.include_zero_gene
    max_seq_len = args.max_seq_len

    # ---- vocab + model ---------------------------------------------------------------
    model_dir = Path(args.load_model)
    vocab = GeneVocab.from_file(model_dir / "vocab.json")
    for s in special_tokens:
        if s not in vocab:
            vocab.append_token(s)
    vocab.set_default_index(vocab["<pad>"])
    model, embsize = build_scgpt_model(
        model_dir, vocab, TransformerModel, device, logger,
        pad_token, pad_value, input_emb_style, n_input_bins, cell_emb_style, n_cls=1,
    )

    # ---- gene programs -> scGPT vocab tokens -----------------------------------------
    gp_dict = load_gene_programs(args.gp_database)
    gp_tokens_dict = {}
    for gp_name, gp_genes in gp_dict.items():
        toks = gp_names_to_scgpt_tokens(gp_genes, vocab)
        gp_tokens_dict[gp_name] = toks
        logger.info(f"[gp] {gp_name}: {len(toks)}/{len(gp_genes)} genes in scGPT vocab")
    gp_names = list(gp_tokens_dict.keys())
    # denominator for <GP>_prop_genes = # GP genes mapped into the scGPT vocab
    gp_sizes = {gp: max(int(gp_tokens_dict[gp].numel()), 1) for gp in gp_names}

    # ---- read the split (idx lists) + metadata columns from the tripso FM run --------
    split_dir = Path(args.split_embeddings_dir)
    emb_drop = (set(gp_names)
                | {f"{gp}_prop_genes" for gp in gp_names}
                | {"gene_encoder_cls", "cell_token", "length"})
    split_meta = {}        # split -> HF Dataset holding only the passthrough columns
    idx_to_slot = {}       # obs_name (idx) -> (split, row position)
    n_split = {}
    for split in ["train", "test"]:
        split_path = split_dir / f"{split}_set"
        if not split_path.exists():
            logger.info(f"[split] {split}_set not present in {split_dir}; skipping")
            continue
        ds = load_from_disk(str(split_path))
        if args.max_cells_per_split and args.max_cells_per_split < len(ds):
            ds = ds.select(range(args.max_cells_per_split))
        idx_list = [str(x) for x in ds["idx"]]
        for pos, cell_id in enumerate(idx_list):
            idx_to_slot[cell_id] = (split, pos)
        drop_here = [c for c in ds.column_names if c in emb_drop]
        split_meta[split] = ds.remove_columns(drop_here)
        n_split[split] = len(ds)
        logger.info(f"[split] {split}: {len(ds)} cells | metadata cols kept: "
                    f"{split_meta[split].column_names}")

    # ---- allocate per-split output arrays --------------------------------------------
    out_emb = {sp: {gp: np.zeros((n_split[sp], embsize), np.float32) for gp in gp_names}
               for sp in n_split}
    out_prop = {sp: {gp: np.zeros((n_split[sp],), np.float32) for gp in gp_names}
                for sp in n_split}
    out_len = {sp: np.zeros((n_split[sp],), np.int64) for sp in n_split}
    out_filled = {sp: np.zeros((n_split[sp],), bool) for sp in n_split}

    # ---- open the h5ad backed; fix the vocab-gene set + gene_ids once ----------------
    adata = ad.read_h5ad(args.h5ad, backed="r")
    var_names = list(adata.var_names)
    in_vocab_mask = np.array([g in vocab for g in var_names])
    kept_genes = [g for g, m in zip(var_names, in_vocab_mask) if m]
    gene_ids = np.array(vocab(kept_genes), dtype=int)
    obs_names = np.asarray(adata.obs_names)
    needed = set(idx_to_slot.keys())
    N = adata.n_obs
    logger.info(f"[jiang] {int(in_vocab_mask.sum())}/{len(var_names)} genes in scGPT vocab; "
                f"streaming {N} cells in chunks of {args.chunk_size}; "
                f"{len(needed)} cells needed across splits")

    # ---- stream contiguous cell chunks -----------------------------------------------
    total_done = 0
    for start in range(0, N, args.chunk_size):
        end = min(start + args.chunk_size, N)
        chunk_ids = obs_names[start:end]
        sel = [i for i, cid in enumerate(chunk_ids) if cid in needed]
        if not sel:
            continue
        chunk = adata[start:end].to_memory()
        chunk = chunk[sel].copy()                # keep only needed cells
        chunk = chunk[:, in_vocab_mask].copy()   # keep only vocab genes
        chunk.var["gene_name"] = chunk.var_names.tolist()

        # per-cell preprocessing -> X_binned (chunking is exact: all ops are per-cell)
        preprocessor = Preprocessor(
            use_key="X",
            filter_gene_by_counts=False, filter_cell_by_counts=False,
            normalize_total=1e4, result_normed_key="X_normed",
            log1p=args.data_is_raw, result_log1p_key="X_log1p",
            subset_hvg=False,
            hvg_flavor="seurat_v3" if args.data_is_raw else "cell_ranger",
            binning=n_bins, result_binned_key="X_binned",
        )
        preprocessor(chunk, batch_key=None)

        emb, counts, lengths = compute_gp_cell_embeddings(
            model=model, adata=chunk, vocab=vocab, gene_ids=gene_ids,
            gp_tokens_dict=gp_tokens_dict, build_gp_input_matrix=build_gp_input_matrix,
            tokenize_and_pad_batch=tokenize_and_pad_batch,
            random_mask_value=random_mask_value, embsize=embsize,
            pad_token=pad_token, pad_value=pad_value, mask_ratio=mask_ratio,
            mask_value=mask_value, max_seq_len=max_seq_len,
            include_zero_gene=include_zero_gene, input_layer_key=input_layer_key,
            issparse=issparse, emb_batch_size=args.emb_batch_size,
            device=device, logger=None,
        )

        # scatter results into the right split/position (join on idx)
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
            break   # every needed cell found; skip the rest of the h5ad

    # ---- sanity check + save ---------------------------------------------------------
    for sp in n_split:
        missing = int((~out_filled[sp]).sum())
        if missing:
            logger.info(f"[warn] {sp}: {missing}/{n_split[sp]} cells not found in the "
                        f".h5ad (their embedding rows are left as zeros)")

    emb_out_dir = out_dir / "embeddings"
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
        # match the original tripso schema dtypes (float32 embeddings/props, int64 length)
        for gp in gp_names:
            ds = ds.cast_column(gp, Sequence(Value("float32")))
            ds = ds.cast_column(f"{gp}_prop_genes", Value("float32"))
        ds = ds.cast_column("length", Value("int64"))
        target = emb_out_dir / f"{sp}_set"
        ds.save_to_disk(str(target))
        logger.info(f"[done] {sp}_set: {len(ds)} cells -> {target} | cols={ds.column_names}")


# ======================================================================================
# Optional fine-tuning (compact version of the tutorial's train/evaluate loop)
# ======================================================================================
def _finetune_for_annotation(
    model, adata_train, args, device, vocab, gene_ids, genes,
    tokenize_and_pad_batch, random_mask_value,
    pad_token, pad_value, mask_ratio, mask_value, max_seq_len,
    include_zero_gene, input_layer_key, issparse, num_types, logger,
):
    from scipy.sparse import issparse as _issparse  # noqa
    from sklearn.model_selection import train_test_split

    all_counts = (
        adata_train.layers[input_layer_key].toarray()
        if issparse(adata_train.layers[input_layer_key])
        else adata_train.layers[input_layer_key]
    )
    celltypes_labels = np.array(adata_train.obs["celltype_id"].tolist())
    batch_ids = np.array(adata_train.obs["batch_id"].tolist())

    (tr_x, va_x, tr_y, va_y, tr_b, va_b) = train_test_split(
        all_counts, celltypes_labels, batch_ids, test_size=0.1, shuffle=True
    )

    def _tok(x):
        return tokenize_and_pad_batch(
            x, gene_ids, max_len=max_seq_len, vocab=vocab, pad_token=pad_token,
            pad_value=pad_value, append_cls=True, include_zero_gene=include_zero_gene,
        )

    tok_tr, tok_va = _tok(tr_x), _tok(va_x)

    class SeqDataset(Dataset):
        def __init__(self, d): self.d = d
        def __len__(self): return self.d["gene_ids"].shape[0]
        def __getitem__(self, i): return {k: v[i] for k, v in self.d.items()}

    def make_pt(tok, y, b):
        return {
            "gene_ids": tok["genes"],
            "values": random_mask_value(tok["values"], mask_ratio, mask_value, pad_value),
            "target_values": tok["values"],
            "batch_labels": torch.from_numpy(b).long(),
            "celltype_labels": torch.from_numpy(y).long(),
        }

    tr_loader = DataLoader(SeqDataset(make_pt(tok_tr, tr_y, tr_b)),
                           batch_size=args.batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(SeqDataset(make_pt(tok_va, va_y, va_b)),
                           batch_size=args.batch_size, shuffle=False, drop_last=False)

    criterion_cls = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    pad_id = vocab[pad_token]

    logger.info("[train] fine-tuning for cell-type annotation")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for batch in tr_loader:
            g = batch["gene_ids"].to(device)
            v = batch["values"].to(device)
            y = batch["celltype_labels"].to(device)
            mask = g.eq(pad_id)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(g, v, src_key_padding_mask=mask, batch_labels=None,
                            CLS=True, CCE=False, MVC=False, ECS=False)
                loss = criterion_cls(out["cls_output"], y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            optimizer.step()

        # quick validation accuracy
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in va_loader:
                g = batch["gene_ids"].to(device)
                v = batch["values"].to(device)
                y = batch["celltype_labels"].to(device)
                mask = g.eq(pad_id)
                out = model(g, v, src_key_padding_mask=mask, batch_labels=None, CLS=True)
                correct += (out["cls_output"].argmax(1) == y).sum().item()
                total += len(y)
        logger.info(f"[train] epoch {epoch:3d} | val acc {correct/max(total,1):.4f} "
                    f"| {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
