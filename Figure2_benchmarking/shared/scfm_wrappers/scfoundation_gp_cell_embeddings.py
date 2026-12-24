#!/usr/bin/env python
# coding: utf-8
"""
scfoundation_gp_cell_embeddings.py

The scFoundation analogue of `tahoe_gp_cell_embeddings.py` /
`scgpt_gp_cell_embeddings.py` / `state_gp_cell_embeddings.py`.

It takes an AnnData through the scFoundation pretrained model and returns
**cell-level Gene Program (GP) embeddings**, defined -- exactly as in the Tahoe /
tripso `AverageNonZero` baseline -- as the **average of a cell's per-gene
embeddings over the genes that belong to the GP AND are expressed in that cell**:

        gp_emb(cell) = mean_{g in GP and g expressed in cell}  gene_emb(cell, g)

======================================================================================
Where the per-gene embeddings come from  (the ENCODER path)
======================================================================================
scFoundation is an MAE over a FIXED 19,264-gene panel (`OS_scRNA_gene_index.19264.tsv`,
column `gene_name` -> `index` 0..19263). Two per-gene representations exist:

  * ENCODER embeddings  -- produced ONLY for the cell's expressed (nonzero) genes,
    which are gathered/packed by `gatherData`, plus the two resolution tokens (T, S).
    This is the representation the scFoundation paper pools into the CELL embedding,
    and the structural analogue of Tahoe/scGPT (which embed only expressed genes).
  * DECODER embeddings  -- the MAE reconstructs an embedding for ALL 19,264 genes
    (`get_embedding.py --output_type gene`), including unexpressed ones.

**This script uses the ENCODER embeddings** (as chosen), so the GP average is
intrinsically over expressed GP genes only -- there is no imputed / unexpressed gene
in the encoder output to average over. This matches AverageNonZero exactly.

The forward pass replicates `get_embedding.py`'s cell-embedding branch verbatim:

    pretrain_gene_x = [ normalized_expr(19264) , T_token , S_token ]      # len 19266
    value_labels    = pretrain_gene_x > 0
    x, x_padding             = gatherData(pretrain_gene_x, value_labels, pad_id)
    position_gene_ids, _     = gatherData(data_gene_ids , value_labels, pad_id)
    x  = token_emb(x.unsqueeze(2).float(), output_weight=0)
    x += pos_emb(position_gene_ids)
    geneemb = encoder(x, x_padding)                      # (B, S, embed_dim)

CRITICAL -- gene indexing:
`gatherData` REORDERS genes: it packs the nonzero genes to the front in ascending
panel-index order and puts the two resolution tokens at panel positions 19264 (T) and
19265 (S); the rest is right-padding. So row j of `geneemb` is NOT in panel order, and
the per-cell `[-1]/[-2]` trick in get_embedding.py only works because it forwards ONE
cell at a time. The batch-safe mapping from encoder position -> gene is the gathered
`position_gene_ids`: a position is a real gene iff `position_gene_ids < 19264` and it is
not padding. GP membership is resolved through `position_gene_ids`, never through the
raw row order.

======================================================================================
Output
======================================================================================
Two output modes, exactly like the scGPT / STATE / Tahoe gpMean baselines:

* **jiang / HF mode** (`--split-embeddings-dir` + `--out-dir`) -- the mode the benchmark
  actually uses. `--input` is streamed in chunks and the result is written as HuggingFace
  datasets under `<out-dir>/embeddings/{train_set,test_set}`, mirroring the tripso
  FM-baseline layout: the train/test split and every non-embedding column are copied
  verbatim from the reference run at `--split-embeddings-dir` (joined on `idx` ==
  obs_names), and only `<GP>` (the mean embedding), `<GP>_prop_genes` and `length` are
  recomputed. Writing is streamed chunk-by-chunk through `_jiang_stream.stream_jiang_hf`,
  so peak RAM is one chunk regardless of dataset size.
* **single-file mode** (`--output`) -- GP embeddings are stashed in
  `adata.obsm["<prefix><GP>"]` (n_cells, embed_dim) with `adata.obs["n_genes_<GP>"]`
  holding the per-cell count of expressed GP genes, written to an .h5ad + a companion
  .npz + a _gp_names.json. Optionally (`--also-cell`) the paper's pooled CELL embedding
  (concat of S-token, T-token, max, mean over gene tokens -> 4*embed_dim) is stored under
  `<prefix>CELL`.

======================================================================================
Usage
======================================================================================
    # jiang / HF mode (what the submit_scfoundation_gp.sh job scripts run)
    python scfoundation_gp_cell_embeddings.py \
        --gp-database          gpdb.csv \
        --input                Jiang.h5ad \
        --split-embeddings-dir <tripso FM run>/embeddings \
        --out-dir              runs/scfoundation_gp \
        [--splits test] [--chunk-size 8192] [--batch-size 8] [--max-cells-per-split 256]

    # single-file mode
    python scfoundation_gp_cell_embeddings.py \
        --input kim_test.h5ad --output kim_test_gp_emb.h5ad --gp-database gpdb.csv

    # both accept the model-location overrides (all have working defaults):
        [--model-dir /path/to/scFoundation/model] [--ckpt-path /path/to/models.ckpt]
        [--gene-index /path/to/OS_scRNA_gene_index.19264.tsv] [--key cell]
        [--gene-symbol-key gene_symbols] [--gp-gene-format symbol|ensembl]
        [--hgnc-table /path/to/SCAD/data/processing/HGNC_symbol_all_genes.tsv]
        [--pre-normalized F] [--tgthighres t4] [--input-type singlecell]

`--gp-database` is a CSV with one COLUMN per gene program and gene IDENTIFIERS as the
rows (blank/NaN padding) -- the same `gpdb` format tripso/Tahoe use. scFoundation's
native namespace is HGNC gene SYMBOLS (the panel's `gene_name`); pass
`--gp-gene-format ensembl` (with `--hgnc-table`) if your GP database lists Ensembl IDs.

Requires: the scFoundation `model/` dir on --model-dir (for load.py + pretrainmodels),
the checkpoint, the 19,264 gene-index TSV, and torch / numpy / pandas / scanpy / anndata
(+ `local_attention`, which is why this runs in the scfoundation_2026 venv).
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
logger = logging.getLogger("scf_gp")

# memory-bounded, single-pass jiang/HF writer (shared by the scgpt/state/tahoe baselines)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- default model locations (overridable on the CLI) --------------------------------
DEFAULT_MODEL_DIR = "/software/cellgen/team292/mm58/scFoundation/model"
DEFAULT_GENE_INDEX = "/software/cellgen/team292/mm58/scFoundation/OS_scRNA_gene_index.19264.tsv"
DEFAULT_CKPT = ("tripso_reproducibility/"
                "02.2_benchmark_scFM/model_custom_scripts/scfoundation/model_ckpt/models.ckpt")

N_PANEL = 19264          # scFoundation protein-coding gene panel size
T_TOKEN_POS = 19264      # panel position of the target-resolution token
S_TOKEN_POS = 19265      # panel position of the source-resolution token
N_WITH_TOKENS = 19266    # 19264 genes + T + S


# ======================================================================================
# CLI
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- model / repo ---------------------------------------------------------------
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                   help="Path to scFoundation-main/model (so `from load import *` and "
                        "`import pretrainmodels` resolve). Added to sys.path. "
                        f"Default: {DEFAULT_MODEL_DIR}")
    p.add_argument("--ckpt-path", default=DEFAULT_CKPT,
                   help=f"Pretrained checkpoint (models.ckpt). Default: {DEFAULT_CKPT}")
    p.add_argument("--key", default="cell", choices=["cell", "gene"],
                   help="Checkpoint sub-model key (load_model_frommmf). 'cell' == the "
                        "version='ce' cell-embedding model whose encoder the paper pools "
                        "(default).")
    p.add_argument("--gene-index", default=DEFAULT_GENE_INDEX,
                   help="OS_scRNA_gene_index.19264.tsv (cols: gene_name, index). "
                        f"Default: {DEFAULT_GENE_INDEX}")

    # --- data -----------------------------------------------------------------------
    p.add_argument("--input", required=True, help="Input AnnData (.h5ad).")
    p.add_argument("--output", default=None,
                   help="Output AnnData (.h5ad) with GP embeddings in obsm "
                        "(single-file mode). Unused in --split-embeddings-dir mode.")
    p.add_argument("--gene-symbol-key", default=None,
                   help="adata.var column holding HGNC gene symbols that match the "
                        "panel's `gene_name`, used to arrange the input onto the "
                        "19,264-gene panel. Default: the var index (which is what the "
                        "Jiang / heca / tahoe_gp_genes h5ads carry).")
    p.add_argument("--cell-type-key", default=None,
                   help="Optional obs column; cells with NaN here are dropped.")
    p.add_argument("--total-count-key", default=None,
                   help="Optional obs column holding each cell's FULL-transcriptome total "
                        "count. When the input .h5ad carries only a gene subset (e.g. "
                        "tahoe_gp_genes.h5ad, 5,394 GP genes), the row sum understates the "
                        "library size, so the CPM normalisation and scFoundation's "
                        "log10(count) S-token are both off. Passing this column restores "
                        "both. Default: the row sum, which is what the scGPT / STATE / "
                        "Tahoe gpMean baselines effectively use on the same input.")

    # --- forward-pass fidelity knobs (mirror get_embedding.py) ----------------------
    p.add_argument("--input-type", default="singlecell", choices=["singlecell", "bulk"],
                   help="Matches get_embedding.py. 'singlecell' (default) log1p-CPM-1e4 "
                        "normalizes per cell then appends [T, log10(count)]; 'bulk' "
                        "appends [log10(sum), log10(sum)].")
    p.add_argument("--pre-normalized", default="F", choices=["F", "T", "A"],
                   help="Is the input already normalized? F (default): raw counts, this "
                        "script normalizes. T: already log1p-normalized. A: normalized "
                        "with the total count appended as the last column.")
    p.add_argument("--tgthighres", default="t4",
                   help="Target high-resolution token (singlecell only). 't<v>' sets it "
                        "to v; 'f<v>' -> log10(count*v); 'a<v>' -> log10(count)+v. "
                        "Default t4 (== get_embedding.py default).")

    # --- gene programs --------------------------------------------------------------
    p.add_argument("--gp-database", default=None,
                   help="CSV of gene programs (one column per GP, gene identifiers as rows).")
    p.add_argument("--gp-gene-format", choices=["symbol", "ensembl"], default="symbol",
                   help="How to interpret GP-database identifiers: 'symbol' (default; "
                        "matched directly against the panel gene_name) or 'ensembl' "
                        "(converted to symbol via --hgnc-table first).")
    p.add_argument("--hgnc-table", default=None,
                   help="HGNC_symbol_all_genes.tsv (cols 'Approved symbol','Ensembl gene "
                        "ID'); required for --gp-gene-format ensembl.")
    p.add_argument("--embed-key-prefix", default="X_gp_")

    # --- jiang / HF-output mode (mirrors scgpt/state/tahoe gpMean baselines) ---------
    # When --split-embeddings-dir is given, --input is streamed in cell chunks and the
    # output is written as HuggingFace datasets under --out-dir/embeddings/{train,test}_set,
    # matching the tripso FM-baseline layout. The split and all non-embedding columns are
    # copied verbatim (joined on `idx` == obs_names).
    p.add_argument("--split-embeddings-dir", default=None,
                   help="[jiang] Dir of a tripso FM run holding train_set/ and test_set/ "
                        "HF datasets; their 'idx' column defines the split + metadata.")
    p.add_argument("--out-dir", default=None,
                   help="[jiang] Output dir; datasets go to <out-dir>/embeddings/*_set.")
    p.add_argument("--chunk-size", type=int, default=8192,
                   help="[jiang] Cells read into memory per streaming chunk.")
    p.add_argument("--max-cells-per-split", type=int, default=0,
                   help="[jiang] If >0, only the first N cells of each split (smoke test).")
    p.add_argument("--splits", nargs="+", choices=["train", "test"],
                   default=["train", "test"],
                   help="[jiang] Which reference splits to embed. Use --splits test to "
                        "read/forward ONLY the test cells (cost scales with the test set).")

    # --- runtime --------------------------------------------------------------------
    p.add_argument("--batch-size", type=int, default=32,
                   help="UPPER BOUND on the forward batch size. The actual batch is "
                        "chosen per batch by --attn-budget, since attention memory grows "
                        "with seq_len^2 and only linearly with the batch size; this cap "
                        "just stops short-sequence batches from growing without limit.")
    p.add_argument("--attn-budget", type=float, default=1.0e8,
                   help="Max allowed batch_size * seq_len^2, the quantity that drives "
                        "encoder attention memory: one matrix is b*S^2*48 bytes (12 fp32 "
                        "heads) and the fused encoder path holds ~3-4 live at once -- "
                        "measured from the OOM that killed the first Jiang run, where a "
                        "b=4/S=7906 batch had 34.3 GiB allocated against an 11.2 GiB "
                        "request. Default 1.0e8 -> ~4.5 GiB per matrix, ~18 GiB peak, "
                        "which fits a 40 GB card with headroom. Halve it if you still "
                        "OOM; raise it on a bigger card for more throughput.")
    p.add_argument("--also-cell", action="store_true",
                   help="Also store the paper's pooled CELL embedding "
                        "(concat[S,T,max,mean] -> 4*embed_dim) under <prefix>CELL. "
                        "Single-file mode only.")
    args = p.parse_args()
    if args.split_embeddings_dir and not args.out_dir:
        p.error("--split-embeddings-dir requires --out-dir")
    if not args.split_embeddings_dir and not args.output:
        p.error("single-file mode requires --output (or use --split-embeddings-dir)")
    return args


# ======================================================================================
# Panel + gene-program -> panel-index mapping
# ======================================================================================
def main_gene_selection(X_df, gene_list):
    """rebuild the input df onto the target panel; zero-pad missing genes.
    Identical to get_embedding.py / load.py."""
    import pandas as pd
    to_fill_columns = list(set(gene_list) - set(X_df.columns))
    padding_df = pd.DataFrame(np.zeros((X_df.shape[0], len(to_fill_columns))),
                              columns=to_fill_columns, index=X_df.index)
    X_df = pd.DataFrame(
        np.concatenate([df.values for df in [X_df, padding_df]], axis=1),
        index=X_df.index, columns=list(X_df.columns) + list(padding_df.columns))
    X_df = X_df[gene_list]
    return X_df


def load_panel(gene_index_path: str):
    """Return (gene_list ordered by index, symbol->index dict)."""
    import pandas as pd
    df = pd.read_csv(gene_index_path, header=0, delimiter="\t")
    df = df.sort_values("index").reset_index(drop=True)
    gene_list = list(df["gene_name"].astype(str))
    assert len(gene_list) == N_PANEL, \
        f"expected {N_PANEL} genes in the panel, got {len(gene_list)}"
    sym2idx = {g: i for i, g in enumerate(gene_list)}
    return gene_list, sym2idx


def build_panel_mapping(symbols: List[str], gene_list: List[str]):
    """Precompute the (src_cols, dst_cols) index pair that arranges an expression matrix
    whose columns are `symbols` onto the fixed 19,264-gene panel.

    Semantically identical to `main_gene_selection` after dropping duplicate symbols
    (keep first): panel genes absent from the input stay 0. Resolving it once with
    integer indices -- instead of rebuilding a pandas frame per chunk -- is what keeps
    the streaming path cheap.
    """
    sym2panel = {g: i for i, g in enumerate(gene_list)}
    seen, src, dst = set(), [], []
    for j, s in enumerate(symbols):
        if s in seen:
            continue
        seen.add(s)
        p = sym2panel.get(s)
        if p is not None:
            src.append(j)
            dst.append(p)
    return np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)


def arrange_on_panel(X, src, dst) -> np.ndarray:
    """Dense (n_cells, 19264) float32 panel matrix built from an input matrix X."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)
    out = np.zeros((X.shape[0], N_PANEL), dtype=np.float32)
    if len(src):
        out[:, dst] = X[:, src]
    return out


def get_symbols(adata, gene_symbol_key: Optional[str]) -> List[str]:
    """HGNC symbols for the input's columns: the named var column, else the var index."""
    if gene_symbol_key is None:
        return adata.var_names.astype(str).tolist()
    if gene_symbol_key in adata.var.columns:
        return adata.var[gene_symbol_key].astype(str).tolist()
    logger.warning(f"[data] var has no column '{gene_symbol_key}'; using the var index")
    return adata.var_names.astype(str).tolist()


def load_gene_programs(gp_database: Optional[str]) -> Dict[str, List[str]]:
    if gp_database is None:
        logger.info("[gp] no --gp-database; using a small built-in demo GP dict "
                    "(gene symbols; replace with your own gpdb.csv)")
        return {
            "GP_demo_immune":  ["CD3D", "CD3E", "CD8A", "PTPRC", "IL7R", "CCL5"],
            "GP_demo_myeloid": ["LYZ", "CD14", "FCGR3A", "CST3", "AIF1", "FCN1"],
        }
    import pandas as pd
    df = pd.read_csv(gp_database)
    gp_dict = {c: list(df[c].dropna().astype(str)) for c in df.columns}
    logger.info(f"[gp] loaded {len(gp_dict)} gene programs from {gp_database}")
    return gp_dict


def build_ensembl2symbol(hgnc_table_path: str) -> Dict[str, str]:
    import pandas as pd
    hgnc = pd.read_csv(hgnc_table_path, sep="\t",
                       usecols=["Approved symbol", "Ensembl gene ID"])
    hgnc = hgnc.dropna(subset=["Ensembl gene ID"]).drop_duplicates(
        subset="Ensembl gene ID", keep="first")
    return dict(zip(hgnc["Ensembl gene ID"].astype(str),
                    hgnc["Approved symbol"].astype(str)))


def build_gp_index_dict(gp_dict, sym2idx, args):
    """Map each GP's gene identifiers -> a sorted LongTensor of panel indices (0..19263)
    for genes that exist in the panel. Ensembl IDs are converted to symbols first."""
    import torch
    if args.gp_gene_format == "ensembl":
        if not args.hgnc_table:
            raise ValueError("--gp-gene-format ensembl requires --hgnc-table")
        ens2sym = build_ensembl2symbol(args.hgnc_table)

        def resolve(g):
            return ens2sym.get(g)
    else:
        def resolve(g):
            return g

    gp_index_dict = {}
    for gp_name, gp_genes in gp_dict.items():
        idxs = []
        for g in gp_genes:
            sym = resolve(g)
            if sym is not None and sym in sym2idx:
                idxs.append(sym2idx[sym])
        gp_index_dict[gp_name] = torch.tensor(sorted(set(idxs)), dtype=torch.long)
        logger.info(f"[gp] {gp_name}: {gp_index_dict[gp_name].numel()}/{len(gp_genes)} "
                    f"genes found in the 19,264 panel")
    return gp_index_dict


# ======================================================================================
# Faithful scFoundation encoder forward + per-GP AverageNonZero
# ======================================================================================
def plan_batches(values, args) -> List[np.ndarray]:
    """Group cells into forward batches by ATTENTION COST rather than by a fixed count.

    Why this is not just `range(0, n, batch_size)`
    ----------------------------------------------
    scFoundation's encoder is FULL attention (config `encoder.module_type == 'transformer'`,
    12 layers / 12 heads / 768-dim) over one token per EXPRESSED gene (+ the T and S
    resolution tokens). `gatherData` pads every cell in a batch out to the batch's LONGEST
    cell, so one attention matrix is (b, heads, S_max, S_max) fp32 == b * S_max^2 * 48 bytes
    and the fused `torch._transformer_encoder_layer_fwd` path holds ~2-3 of them at once.

    That is quadratic in S_max and only linear in b, so a fixed batch size is the wrong
    knob: a batch of 4 average cells (S~2k) costs ~0.8 GiB while a batch of 4 that happens
    to contain one deeply-sequenced cell (S~8k) costs ~12 GiB -- enough to run out of
    memory on Jiang at a fixed --batch-size 4.

    So we sort the chunk's cells by expressed-gene count and fill batches greedily under
    `b * S_max^2 <= args.attn_budget` (and `b <= args.batch_size`). Short cells end up in
    big batches, the few very long ones run alone, and peak attention memory is bounded by
    the budget no matter how the lengths are distributed. Sorting also means each batch is
    length-homogeneous, so padding waste drops sharply -- this is usually FASTER than a
    fixed small batch, not slower.

    Returns a list of index arrays into `values`; the caller scatters results back by
    index, so cell order is preserved regardless of the order batches run in.
    """
    n_cells = values.shape[0]
    # seq_len = expressed genes + the 2 resolution tokens (both always > 0)
    seq_len = np.count_nonzero(values, axis=1).astype(np.int64) + 2
    order = np.argsort(seq_len, kind="stable")     # ascending -> last element is the max

    bs_cap = max(int(args.batch_size), 1)
    budget = float(args.attn_budget)

    batches, cur = [], []
    for i in order:
        s = int(seq_len[i])                        # >= every seq_len already in `cur`
        if cur and (len(cur) + 1 > bs_cap or (len(cur) + 1) * s * s > budget):
            batches.append(np.asarray(cur, dtype=np.int64))
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))

    if n_cells:
        worst = max(len(b) * int(seq_len[b].max()) ** 2 for b in batches)
        logger.info(f"[batch] {n_cells} cells -> {len(batches)} batches "
                    f"(seq_len min/median/max = {seq_len.min()}/{int(np.median(seq_len))}/"
                    f"{seq_len.max()}); peak b*S^2 = {worst:.3g} "
                    f"(~{worst * 48 / 2**30:.1f} GiB per attention matrix)")
    return batches


def encode_and_reduce(values, model, config, gatherData, gp_index_dict,
                      args, device, also_cell=False, totals=None):
    """Run `values` (cells x 19264 panel array, cell order preserved) through
    scFoundation's encoder and average per GP over the cell's expressed GP genes.

    Returns, in cell order:
      gp_emb  : {gp: (n, embed_dim) float32}
      gp_cnt  : {gp: (n,) int64}                 # expressed GP genes per cell
      lengths : (n,) int64                        # expressed genes per cell (excl. T,S)
      cell_emb: (n, 4*embed_dim) float32 or None  # pooled cell embedding if also_cell
    """
    import torch

    pad_id = config["pad_token_id"]
    embed_dim = model.pos_emb.embedding_dim
    gp_names = list(gp_index_dict.keys())
    values = np.asarray(values)
    n_cells = values.shape[0]

    # per-GP boolean membership over panel positions (size N_WITH_TOKENS so tokens map to
    # False); indexed by position_gene_ids after guarding out padding (>= N_WITH_TOKENS).
    gp_membership = {}
    for gp in gp_names:
        m = torch.zeros(N_WITH_TOKENS, dtype=torch.bool, device=device)
        if gp_index_dict[gp].numel():
            m[gp_index_dict[gp].to(device)] = True     # only true for real gene positions
        gp_membership[gp] = m

    gp_out = {gp: np.zeros((n_cells, embed_dim), np.float32) for gp in gp_names}
    gp_cnt = {gp: np.zeros((n_cells,), np.int64) for gp in gp_names}
    lengths = np.zeros((n_cells,), np.int64)
    cell_out = np.zeros((n_cells, 4 * embed_dim), np.float32) if also_cell else None

    # values: (n_cells, 19264), or (.., 19265) if pre_normalized == 'A'
    from tqdm.auto import tqdm

    batches = plan_batches(values, args)

    model.eval()
    with torch.no_grad():
        for rows in tqdm(batches, desc="scF-encoder GP-embedding"):
            batch_tokens = []
            for i in rows:
                pretrain_gene_x = _build_pretrain_gene_x(
                    values[i], args, None if totals is None else totals[i])
                batch_tokens.append(pretrain_gene_x)
            x_full = torch.tensor(np.stack(batch_tokens, axis=0), dtype=torch.float32,
                                  device=device)                       # (b, 19266)
            b = x_full.shape[0]

            data_gene_ids = torch.arange(N_WITH_TOKENS, device=device).repeat(b, 1)
            value_labels = x_full > 0
            x, x_padding = gatherData(x_full, value_labels, pad_id)              # (b, S)
            position_gene_ids, _ = gatherData(data_gene_ids, value_labels, pad_id)  # (b, S)

            x = model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
            x = x + model.pos_emb(position_gene_ids)
            geneemb = model.encoder(x, x_padding)               # (b, S, embed_dim)
            geneemb = geneemb.float()

            # real-gene positions: panel index < 19264 AND not padding
            is_gene = (position_gene_ids < N_PANEL) & (~x_padding)   # (b, S)
            safe_pos = torch.where(is_gene, position_gene_ids,
                                   torch.zeros_like(position_gene_ids))

            # sequence length = expressed genes per cell (excludes T, S, padding)
            lengths[rows] = is_gene.sum(dim=1).cpu().numpy().astype(np.int64)

            for gp in gp_names:
                if gp_index_dict[gp].numel() == 0:
                    continue
                mask = gp_membership[gp][safe_pos] & is_gene         # (b, S) bool
                cnt = mask.sum(dim=1)                                 # (b,)
                m = mask.unsqueeze(-1).to(geneemb.dtype)              # (b, S, 1)
                summ = (geneemb * m).sum(dim=1)                       # (b, embed_dim)
                denom = cnt.clamp(min=1).unsqueeze(1).to(geneemb.dtype)
                gp_emb = summ / denom
                gp_emb[cnt == 0] = 0.0
                gp_out[gp][rows] = gp_emb.cpu().numpy().astype(np.float32)
                gp_cnt[gp][rows] = cnt.cpu().numpy().astype(np.int64)

            if also_cell:
                cell_out[rows] = _pool_cell_embedding(
                    geneemb, position_gene_ids, is_gene, embed_dim
                ).cpu().numpy().astype(np.float32)

    return gp_out, gp_cnt, lengths, cell_out


def _build_pretrain_gene_x(row_values, args, total_count=None):
    """Replicate get_embedding.py's per-cell token construction -> np.ndarray len 19266.

    `total_count`, when given (--total-count-key), overrides the row sum as the cell's
    library size -- for inputs that hold only a gene subset, the row sum is not the real
    library size that scFoundation's CPM normalisation and log10(count) token expect.
    """
    if args.input_type == "bulk":
        if args.pre_normalized == "T":
            totalcount = row_values.sum() if total_count is None else float(total_count)
        elif args.pre_normalized == "F":
            totalcount = np.log10(row_values.sum() if total_count is None
                                  else float(total_count))
        else:
            raise ValueError("bulk input requires --pre-normalized T or F")
        tmpdata = row_values.tolist()
        return np.array(tmpdata + [totalcount, totalcount], dtype=np.float32)

    # single cell
    if args.pre_normalized == "F":
        s = row_values.sum() if total_count is None else float(total_count)
        tmpdata = (np.log1p(row_values / s * 1e4)).tolist()
        totalcount = s
    elif args.pre_normalized == "T":
        tmpdata = row_values.tolist()
        totalcount = row_values.sum() if total_count is None else float(total_count)
    elif args.pre_normalized == "A":
        tmpdata = row_values[:-1].tolist()
        totalcount = row_values[-1]
    else:
        raise ValueError("--pre-normalized must be F, T or A")

    hr = args.tgthighres
    if hr[0] == "f":
        t_token = np.log10(totalcount * float(hr[1:]))
    elif hr[0] == "a":
        t_token = np.log10(totalcount) + float(hr[1:])
    elif hr[0] == "t":
        t_token = float(hr[1:])
    else:
        raise ValueError("--tgthighres must start with f, a or t")
    s_token = np.log10(totalcount)
    return np.array(tmpdata + [t_token, s_token], dtype=np.float32)


def _pool_cell_embedding(geneemb, position_gene_ids, is_gene, embed_dim):
    """Paper's pool_type='all' cell embedding, batch-safe:
    concat[ S-token emb , T-token emb , max over gene tokens , mean over gene tokens ]."""
    import torch
    b = geneemb.shape[0]
    device = geneemb.device
    s_sel = (position_gene_ids == S_TOKEN_POS)
    t_sel = (position_gene_ids == T_TOKEN_POS)
    # exactly one S and one T per row; gather them
    s_emb = geneemb[s_sel.nonzero(as_tuple=True)]             # (b, embed_dim)
    t_emb = geneemb[t_sel.nonzero(as_tuple=True)]             # (b, embed_dim)
    m = is_gene.unsqueeze(-1)
    neg = torch.full_like(geneemb, float("-inf"))
    max_emb = torch.where(m, geneemb, neg).max(dim=1).values  # (b, embed_dim)
    max_emb = torch.nan_to_num(max_emb, neginf=0.0)
    cnt = is_gene.sum(dim=1).clamp(min=1).unsqueeze(1).to(geneemb.dtype)
    mean_emb = (geneemb * m.to(geneemb.dtype)).sum(dim=1) / cnt
    return torch.cat([s_emb, t_emb, max_emb, mean_emb], dim=1)  # (b, 4*embed_dim)


# ======================================================================================
# Model loading (CPU-tolerant) and the jiang / HF-output mode
# ======================================================================================
def load_scfoundation_model(ckpt_path, key, device, load_model_frommmf):
    """`load_model_frommmf` hard-codes `model.cuda()`, which raises on a CPU-only node.
    Neutralise `.cuda()` for the duration of the load when there is no GPU."""
    import torch
    if device.type == "cuda":
        model, config = load_model_frommmf(ckpt_path, key)
    else:
        orig_cuda = torch.nn.Module.cuda
        torch.nn.Module.cuda = lambda self, *a, **k: self
        try:
            model, config = load_model_frommmf(ckpt_path, key)
        finally:
            torch.nn.Module.cuda = orig_cuda
    return model.to(device), config


def run_jiang_hf(args, model, config, gatherData, gp_index_dict, gene_list, device):
    """Stream --input through the encoder and write HF datasets that mirror the tripso
    FM-baseline layout (embeddings/train_set, embeddings/test_set).

    Only the embedding columns are (re)computed:
        <GP>            : mean of scFoundation's per-gene ENCODER embeddings over the GP
                          genes expressed in the cell (AverageNonZero), (n, embed_dim).
        <GP>_prop_genes : (# expressed GP genes in cell) / (# GP genes in the 19,264 panel).
        length          : # expressed genes in the cell (excludes the T/S tokens).
    Everything else (split membership, idx, all metadata) is copied verbatim from
    --split-embeddings-dir, joined on `idx`. See _jiang_stream.py for the writer.
    """
    import anndata as ad
    from _jiang_stream import stream_jiang_hf

    if args.pre_normalized == "A":
        raise ValueError("--pre-normalized A (total count appended as the last column) is "
                         "not supported in jiang/HF mode; use F (raw counts) or T.")

    gp_names = list(gp_index_dict.keys())
    # denominator for <GP>_prop_genes = # GP genes that exist in scFoundation's panel
    gp_sizes = {gp: max(int(gp_index_dict[gp].numel()), 1) for gp in gp_names}

    # the var axis is identical for every chunk, so resolve the panel mapping once
    ref = ad.read_h5ad(args.input, backed="r")
    symbols = get_symbols(ref, args.gene_symbol_key)
    n_vars = ref.n_vars
    if args.total_count_key and args.total_count_key not in ref.obs.columns:
        raise ValueError(f"--total-count-key {args.total_count_key!r} is not an obs column "
                         f"of {args.input}")
    del ref
    src, dst = build_panel_mapping(symbols, gene_list)
    logger.info(f"[data] {len(src)}/{n_vars} input genes map onto the 19,264-gene panel "
                f"(pre_normalized={args.pre_normalized}, input_type={args.input_type}, "
                f"total_count={args.total_count_key or 'row sum'})")

    def reduce_chunk_fn(chunk):
        panel = arrange_on_panel(chunk.X, src, dst)
        totals = (np.asarray(chunk.obs[args.total_count_key], dtype=np.float64)
                  if args.total_count_key else None)
        gp_out, gp_cnt, lengths, _ = encode_and_reduce(
            panel, model, config, gatherData, gp_index_dict, args, device,
            also_cell=False, totals=totals,
        )
        return gp_out, gp_cnt, lengths

    stream_jiang_hf(
        reduce_chunk_fn=reduce_chunk_fn,
        input_h5ad=args.input,
        split_embeddings_dir=args.split_embeddings_dir,
        out_dir=args.out_dir,
        gp_names=gp_names,
        gp_sizes=gp_sizes,
        chunk_size=args.chunk_size,
        max_cells_per_split=args.max_cells_per_split,
        splits=args.splits,
        log=logger,
    )


# ======================================================================================
# Main
# ======================================================================================
def main():
    args = parse_args()

    sys.path.insert(0, os.path.abspath(args.model_dir))    # so load.py / pretrainmodels import
    import torch
    import scanpy as sc
    import pandas as pd

    # scFoundation's own loaders (load.py)
    from load import load_model_frommmf, gatherData

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[model] loading checkpoint {args.ckpt_path} (key='{args.key}') on {device}")
    model, config = load_scfoundation_model(args.ckpt_path, args.key, device,
                                            load_model_frommmf)
    model.eval()
    embed_dim = model.pos_emb.embedding_dim
    logger.info(f"[model] encoder embed_dim={embed_dim}, pad_token_id={config['pad_token_id']}")

    # ---- panel + gene programs -------------------------------------------------------
    gene_list, sym2idx = load_panel(args.gene_index)
    gp_dict = load_gene_programs(args.gp_database)
    gp_index_dict = build_gp_index_dict(gp_dict, sym2idx, args)
    gp_names = list(gp_index_dict.keys())

    # ---- jiang / HF-output mode: stream --input and write HF datasets -----------------
    if args.split_embeddings_dir:
        run_jiang_hf(args, model, config, gatherData, gp_index_dict, gene_list, device)
        return

    # ---- single-file mode: read input, arrange onto the 19,264 panel ------------------
    logger.info(f"[data] reading {args.input}")
    adata = sc.read_h5ad(args.input)
    if args.cell_type_key and args.cell_type_key in adata.obs:
        adata = adata[~adata.obs[args.cell_type_key].isna(), :].copy()

    symbols = get_symbols(adata, args.gene_symbol_key)

    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    gexpr = pd.DataFrame(np.asarray(X), index=adata.obs_names.astype(str), columns=symbols)
    # collapse duplicate symbols (keep first) to avoid ambiguous panel columns
    gexpr = gexpr.loc[:, ~pd.Index(symbols).duplicated(keep="first")]

    if gexpr.shape[1] < N_PANEL or args.pre_normalized != "A":
        logger.info("[data] arranging input onto the 19,264-gene panel (zero-pad missing)")
        gexpr = main_gene_selection(gexpr, gene_list)
        assert gexpr.shape[1] == N_PANEL
    logger.info(f"[data] {gexpr.shape[0]} cells x {gexpr.shape[1]} panel genes "
                f"(pre_normalized={args.pre_normalized}, input_type={args.input_type})")

    # ---- forward + reduce ------------------------------------------------------------
    totals = (np.asarray(adata.obs[args.total_count_key], dtype=np.float64)
              if args.total_count_key else None)
    gp_out, gp_cnt, lengths, cell_out = encode_and_reduce(
        gexpr.values, model, config, gatherData, gp_index_dict, args, device,
        also_cell=args.also_cell, totals=totals,
    )

    # ---- write single-file outputs (mirror the Tahoe single-file mode) ---------------
    for gp in gp_names:
        adata.obsm[f"{args.embed_key_prefix}{gp}"] = gp_out[gp]
        adata.obs[f"n_genes_{gp}"] = gp_cnt[gp]
    adata.obs["scf_seq_length"] = lengths
    if cell_out is not None:
        adata.obsm[f"{args.embed_key_prefix}CELL"] = cell_out

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    adata.write_h5ad(args.output)
    logger.info(f"[save] wrote {args.output}")

    npz_path = os.path.splitext(args.output)[0] + "_gp.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(adata.obs_names, dtype=object),
        seq_length=lengths,
        **{f"emb__{k}": v for k, v in gp_out.items()},
        **{f"ngenes__{k}": v for k, v in gp_cnt.items()},
        **({"emb__CELL": cell_out} if cell_out is not None else {}),
    )
    Path(os.path.splitext(args.output)[0] + "_gp_names.json").write_text(
        json.dumps(gp_names, indent=2))

    logger.info(f"[done] GP cell embeddings for {adata.n_obs} cells, {len(gp_names)} GPs "
                f"(embed_dim={embed_dim})")
    for gp in gp_names:
        present = int((gp_cnt[gp] > 0).sum())
        logger.info(f"   {gp}: obsm shape {gp_out[gp].shape}; "
                    f"{present}/{adata.n_obs} cells with >=1 expressed GP gene")


if __name__ == "__main__":
    main()
