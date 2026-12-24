#!/usr/bin/env python
# coding: utf-8
"""
geneformer_gp_cell_embeddings.py

The Geneformer analogue of `tahoe_gp_cell_embeddings.py` / `scgpt_gp_cell_embeddings.py` /
`state_gp_cell_embeddings.py` / `scfoundation_gp_cell_embeddings.py`.

It takes an AnnData through the pretrained Geneformer encoder and returns **cell-level Gene
Program (GP) embeddings**, defined -- exactly as in the tripso `AverageNonZero` baseline -- as
the average of a cell's per-gene contextual embeddings over the GP genes present in that cell:

        gp_emb(cell) = mean_{g in GP and g in the cell's rank encoding}  gene_emb(cell, g)

======================================================================================
Tokenization: native, full transcriptome
======================================================================================
`tripso.Preprocessing.tokenizer.GPTokenizer` (used by `run_baseline.py --model_name
geneformer`) computes the native rank-value encoding and then keeps only the tokens that are
gpdb-or-HVG genes:

    for i, genes in enumerate(tokenized_cells):
        x = [g for g in genes if g in self.gp_tokens]      # gp_tokens = gpdb U HVG genes
        tokenized_by_gp += [x]

so Geneformer sees a short subsequence with shifted ranks, shifted absolute positions, and the
rest of the transcriptome removed from attention. Because Geneformer's per-gene embeddings are
*contextual*, that changes every embedding, not just the sequence length -- it is not a
zero-shot Geneformer baseline.

This script does the NATIVE tokenization: the full-transcriptome rank-value encoding, no GP
filter. It replicates `TranscriptomeTokenizer.tokenize_anndata` + `create_dataset` step for step
(see `build_var_encoding` / `tokenize_matrix` below) so the encoding is byte-equal to the
official tokenizer's.

======================================================================================
What "per-gene embedding" means in Geneformer (and why this is intrinsically NonZero)
======================================================================================
Geneformer is a BERT encoder over a rank-value encoding: each cell becomes a sequence of gene
TOKENS ordered by median-scaled expression, keeping only genes with a NONZERO count, truncated
to the model input size and (V2) wrapped with <cls> ... <eos>. The per-gene embedding is the
transformer hidden state at that gene's sequence position:

    outputs = model(input_ids, attention_mask, output_hidden_states=True)
    embs    = outputs.hidden_states[layer_to_quant]         # (B, seq_len, emb_dim)
    layer_to_quant = quant_layers(model) + emb_layer         # emb_layer=-1 -> 2nd-to-last

Position j of cell i corresponds to token `input_ids[i][j]`. Per cell we average the hidden
states over the positions whose token belongs to each GP. Because the rank encoding contains
ONLY expressed genes, "average over present GP genes" IS AverageNonZero -- there is no
unexpressed gene in the sequence to average over. Two genuine Geneformer subtleties are
surfaced rather than hidden:

  * <cls>/<eos>/<pad> positions are excluded (their token ids are never GP gene tokens).
  * A GP gene that is expressed but ranked beyond the truncation window (4096 V2 / 2048 V1) is
    genuinely absent from the model's view. `<GP>_prop_genes` (HF mode) / `n_genes_<GP>`
    (single-file mode) report how many GP genes were actually present, so coverage is auditable.

======================================================================================
Environment: why this does NOT `import geneformer`
======================================================================================
The Geneformer package is not importable from `tripso_env_2026` (emb_extractor imports
tdigest; tokenizer imports loompy).

Instead we use tripso's verbatim copy of the official Jan-2026 Geneformer tokenizer,
`tripso.Preprocessing.geneformer_tokenizer` (its own docstring says "Directly copied from
https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/tokenizer.py, This version
accessed January 2026"), together with tripso's bundled dictionaries
`geneformer_{token_dictionary,gene_median_file,ensembl_mapping_file,ensembl_dictionary}_may2025
.pkl`. The token dictionary is byte-identical to Geneformer's own `token_dictionary_gc104M.pkl`
(20,275 entries, <pad>/<mask>/<cls>/<eos> = 0/1/2/3), i.e. the V2 vocabulary that
`gf-12L-95M-i4096` was pretrained with.

The run path re-implements the tokenizer's arithmetic inline (`build_var_encoding` +
`tokenize_matrix`) because `TranscriptomeTokenizer.tokenize_data` reads the entire h5ad into
memory, and the inputs here are 8-141 GB (Jiang 623k x 23k, heca 314k x 16k, zhu 2.9M x 18k,
TAHOE 3.8M x 63k). The re-implementation is per-cell independent (per-cell `n_counts`, global
gene medians), so chunking is exact.

The three `perturber_utils` helpers the official extractor uses (`quant_layers`,
`get_model_input_size`, `get_model_emb_dims`) are inlined below; `gen_attention_mask` is
hard-coded to `"cuda"` upstream, so we build the mask with `arange < lens` instead.

RUN THIS IN AN anndata >= 0.11 ENV, e.g. `scfoundation_2026` (tripso_env_2026 + anndata
0.11.4). tripso_env_2026 itself pairs anndata 0.10.9 with scipy 1.15.3, which breaks every
backed h5ad read with `TypeError: '>=' not supported between instances of 'int' and
'NoneType'` -- and `_jiang_stream.py` streams the input in backed mode. Nothing here imports
tripso code (only its dictionary pickles, by path), so the overlay env is enough.

======================================================================================
Gene indexing (OPPOSITE of scFoundation)
======================================================================================
Geneformer's native namespace is **Ensembl gene IDs** -- the token dictionary is
Ensembl ID -> token, and the tokenizer requires `adata.var["ensembl_id"]`. So:

  * the INPUT is indexed through `--ensembl-id-key` (default `ensembl_id`; pass `index` to use
    var_names). This matters: zhu_tcells.h5ad's var index holds *alias* symbols (`TSPAN-6`,
    `CHM1L`, `PACE1`) which lose GP genes on a symbol join, and tahoe's var index holds numeric
    token ids -- both carry a clean `ensembl_id` column.
  * the GP DATABASE is symbols by default (`--gp-gene-format symbol`), converted through
    Geneformer's own gene-name -> Ensembl dictionary, then to tokens. Pass
    `--gp-gene-format ensembl` if your gpdb already lists Ensembl IDs.

======================================================================================
Output
======================================================================================
Two output modes, exactly like the scGPT / STATE / Tahoe / scFoundation gpMean baselines:

* **jiang / HF mode** (`--split-embeddings-dir` + `--out-dir`) -- the mode the benchmarks use.
  `--input` is streamed in chunks and written as HuggingFace datasets under
  `<out-dir>/embeddings/{train_set,test_set}`, mirroring the tripso FM-baseline layout: the
  train/test split and every non-embedding column are copied verbatim from the reference run at
  `--split-embeddings-dir` (joined on `idx` == obs_names), and only `<GP>` (the mean embedding),
  `<GP>_prop_genes` and `length` are recomputed. Writing is streamed chunk-by-chunk through
  `_jiang_stream.stream_jiang_hf`, so peak RAM is one chunk regardless of dataset size.
* **single-file mode** (`--output`) -- GP embeddings in `adata.obsm["<prefix><GP>"]`
  (n_cells, emb_dim) with `adata.obs["n_genes_<GP>"]` holding the per-cell count of present GP
  genes, written to an .h5ad + a companion .npz + a _gp_names.json. Optionally (`--cell-emb`)
  a whole-cell embedding under `<prefix>CELL`.

======================================================================================
Usage
======================================================================================
    # jiang / HF mode (what the submit_geneformer_gp.sh job scripts run)
    python geneformer_gp_cell_embeddings.py \
        --gp-database          gpdb.csv \
        --input                Jiang.h5ad \
        --split-embeddings-dir <tripso FM run>/embeddings \
        --out-dir              runs/geneformer_gp \
        [--splits test] [--chunk-size 8192] [--token-budget 4e8] [--max-cells-per-split 256]

    # single-file mode
    python geneformer_gp_cell_embeddings.py \
        --input kim_test.h5ad --output kim_test_gf_gp_emb.h5ad --gp-database gpdb.csv

    # model / dictionary overrides (all have working defaults):
        [--model-dir /nfs/team361/mm58/Geneformer/gf-12L-95M-i4096] [--emb-layer -1]
        [--model-input-size 4096] [--no-special-token] [--dtype bf16]
        [--token-dictionary-file ...] [--gene-median-file ...] [--ensembl-mapping-file ...]
        [--gene-name-file ...] [--ensembl-id-key ensembl_id] [--n-counts-key n_counts]
        [--gp-gene-format symbol|ensembl] [--gp-exclude Trail]

`--gp-database` is a CSV with one COLUMN per gene program and gene identifiers as the rows
(blank/NaN padding) -- the same gpdb format used across the baselines.

Requires: torch / transformers / numpy / scipy / pandas / anndata / datasets, the pretrained
Geneformer weights on --model-dir, and `tripso` on the path for the bundled dictionaries.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gf_gp")

# memory-bounded, single-pass jiang/HF writer (shared by the other gpMean baselines)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- default model / dictionary locations (overridable on the CLI) -------------------
# gf-12L-95M-i4096: 12 layers, 512-dim, input 4096, vocab 20,275. This is the checkpoint the
# GP-filtered geneformer arms (run_baseline.py) use, so this script differs from them ONLY in
# tokenization.
DEFAULT_MODEL_DIR = "/nfs/team361/mm58/Geneformer/gf-12L-95M-i4096"
_TRIPSO_UTILS = "/nfs/team361/mm58/RENAMING/tripso/tripso/Utils"
DEFAULT_TOKEN_DICT = f"{_TRIPSO_UTILS}/geneformer_token_dictionary_may2025.pkl"
DEFAULT_GENE_MEDIAN = f"{_TRIPSO_UTILS}/geneformer_gene_median_file_may2025.pkl"
DEFAULT_ENSEMBL_MAPPING = f"{_TRIPSO_UTILS}/geneformer_ensembl_mapping_file_may2025.pkl"
DEFAULT_GENE_NAME_DICT = f"{_TRIPSO_UTILS}/geneformer_ensembl_dictionary_may2025.pkl"

TARGET_SUM = 10_000      # Geneformer's normalization target (tokenize_anndata default)


# ======================================================================================
# CLI
# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- model ------------------------------------------------------------------------
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                   help="Directory with the pretrained Geneformer model (config.json + "
                        f"weights). Default: {DEFAULT_MODEL_DIR}")
    p.add_argument("--emb-layer", type=int, default=-1, choices=[-1, 0],
                   help="Hidden layer to read: -1 = 2nd-to-last (Geneformer-recommended, and "
                        "what tripso's fm_layer_to_quant defaults to), 0 = last. "
                        "layer_to_quant = quant_layers(model) + emb_layer.")
    p.add_argument("--model-input-size", type=int, default=0,
                   help="Max sequence length. 0 (default) = config.max_position_embeddings "
                        "(4096 for V2 / i4096 models, 2048 for V1).")
    p.add_argument("--special-token", dest="special_token", action="store_true",
                   default=None,
                   help="Wrap each rank encoding with <cls> ... <eos> (V2). Default: inferred "
                        "from whether the token dictionary contains <cls>.")
    p.add_argument("--no-special-token", dest="special_token", action="store_false",
                   help="Do not add <cls>/<eos> (V1 model series).")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                   help="Forward dtype. bf16 halves activation memory; hidden states are cast "
                        "back to fp32 before averaging (default: fp32).")

    # --- dictionaries -----------------------------------------------------------------
    p.add_argument("--token-dictionary-file", default=DEFAULT_TOKEN_DICT,
                   help="Pickle: Ensembl ID -> token. MUST match the model version.")
    p.add_argument("--gene-median-file", default=DEFAULT_GENE_MEDIAN,
                   help="Pickle: Ensembl ID -> Genecorpus non-zero median. Must match the "
                        "token dictionary.")
    p.add_argument("--ensembl-mapping-file", default=DEFAULT_ENSEMBL_MAPPING,
                   help="Pickle: Ensembl ID -> canonical Ensembl ID (gene-ID collapsing).")
    p.add_argument("--gene-name-file", default=DEFAULT_GENE_NAME_DICT,
                   help="Pickle: gene symbol -> Ensembl ID, for --gp-gene-format symbol.")

    # --- data -------------------------------------------------------------------------
    p.add_argument("--input", required=True, help="Input AnnData (.h5ad) with RAW counts.")
    p.add_argument("--output", default=None,
                   help="Single-file mode: output .h5ad. Ignored when --split-embeddings-dir "
                        "is given.")
    p.add_argument("--ensembl-id-key", default="ensembl_id",
                   help="adata.var column holding Ensembl IDs, or 'index' to use var_names "
                        "(default: ensembl_id).")
    p.add_argument("--n-counts-key", default="n_counts",
                   help="adata.obs column with the cell's total counts. If absent, the "
                        "row sum over ALL input genes is used instead (correct only for a "
                        "full-transcriptome input).")

    # --- gene programs ----------------------------------------------------------------
    p.add_argument("--gp-database", default=None,
                   help="CSV of gene programs: one COLUMN per GP, gene identifiers as rows.")
    p.add_argument("--gp-gene-format", choices=["symbol", "ensembl"], default="symbol",
                   help="Namespace of the gpdb identifiers (default: symbol, converted through "
                        "Geneformer's gene-name -> Ensembl dictionary).")
    p.add_argument("--gp-exclude", nargs="*", default=[],
                   help="GP columns to drop from the gpdb (e.g. `--gp-exclude Trail` for the "
                        "endometrium runs, whose reference splits carry 13 of the 14 GPs).")
    p.add_argument("--embed-key-prefix", default="X_gp_",
                   help="Single-file mode: obsm key prefix (default: X_gp_).")

    # --- jiang / HF-output mode -------------------------------------------------------
    p.add_argument("--split-embeddings-dir", default=None,
                   help="Dir with train_set/ and test_set/ from the reference tripso FM run; "
                        "its `idx` column defines the split and all passthrough metadata. "
                        "Switches the script into jiang/HF mode.")
    p.add_argument("--out-dir", default=None,
                   help="jiang/HF mode output dir; datasets go to <out-dir>/embeddings/*_set.")
    p.add_argument("--chunk-size", type=int, default=8192,
                   help="Cells read from the h5ad per streaming chunk (default: 8192).")
    p.add_argument("--max-cells-per-split", type=int, default=0,
                   help="If >0, only the first N cells of each split (smoke test).")
    p.add_argument("--splits", nargs="+", choices=["train", "test"],
                   default=["train", "test"],
                   help="Which reference splits to process (default: train test).")

    # --- single-file extras -----------------------------------------------------------
    p.add_argument("--cell-emb", default="none", choices=["none", "auto", "cls", "mean"],
                   help="Single-file mode: also store a whole-cell embedding under "
                        "<prefix>CELL. 'auto' -> cls when <cls> exists, else mean. 'mean' "
                        "mean-pools over gene tokens (excl. cls/eos/pad), matching "
                        "Geneformer's 'cell' emb_mode. Default: none.")

    # --- runtime ----------------------------------------------------------------------
    p.add_argument("--forward-batch-size", type=int, default=16,
                   help="Upper cap on cells per forward batch (default: 16). The real limit is "
                        "--token-budget.")
    p.add_argument("--token-budget", type=float, default=4.0e8,
                   help="Batches are packed under batch_size * seq_len^2 <= this, because "
                        "attention memory is quadratic in sequence length (default: 4e8).")
    p.add_argument("--tok-chunk-size", type=int, default=512,
                   help="Cells per tokenization sub-chunk. Matches TranscriptomeTokenizer's "
                        "chunk_size; only affects peak RAM of the dense normalization step.")
    return p.parse_args()


# ======================================================================================
# Gene programs -> token sets  (pure; no torch, no tripso -- unit-testable offline)
# ======================================================================================
def load_gene_programs(gp_database: Optional[str],
                       exclude: Sequence[str] = ()) -> Dict[str, List[str]]:
    """Read the gpdb CSV: one column per GP, gene identifiers as rows (NaN padding)."""
    if gp_database is None:
        raise ValueError("--gp-database is required")
    import pandas as pd
    df = pd.read_csv(gp_database)
    drop = set(exclude)
    gp = {c: list(df[c].dropna().astype(str)) for c in df.columns if c not in drop}
    if drop:
        logger.info(f"[gp] excluded {sorted(drop & set(df.columns))}")
    logger.info(f"[gp] loaded {len(gp)} gene programs from {gp_database}")
    return gp


def build_gp_token_dict(gp_dict: Dict[str, List[str]],
                        gene_token_dict: Dict[str, int],
                        gene_name_dict: Optional[Dict[str, str]],
                        gp_gene_format: str = "symbol") -> Dict[str, set]:
    """Map each GP's gene identifiers to the set of integer token ids in the model vocabulary.

    Same semantics as tripso's `convert_gene_names_to_tokens`: symbols go through the
    gene-name -> Ensembl dictionary first, then Ensembl -> token; identifiers that resolve to
    nothing are dropped (they simply are not part of the model's vocabulary).
    """
    if gp_gene_format == "symbol" and gene_name_dict is None:
        raise ValueError("--gp-gene-format symbol needs --gene-name-file")

    gp_tokens = {}
    for gp_name, genes in gp_dict.items():
        toks = set()
        for g in genes:
            ens = gene_name_dict.get(g) if gp_gene_format == "symbol" else g
            if ens is not None and ens in gene_token_dict:
                toks.add(int(gene_token_dict[ens]))
        gp_tokens[gp_name] = toks
        logger.info(f"[gp] {gp_name}: {len(toks)} of {len(genes)} genes map to model tokens")
    return gp_tokens


# ======================================================================================
# NATIVE Geneformer tokenization  (pure numpy/scipy/pandas -- unit-testable offline)
#
# This is a streaming re-implementation of TranscriptomeTokenizer.tokenize_anndata +
# create_dataset. Every step below mirrors a specific line of the official tokenizer; the
# comments say which. `test_native_tokenization.py` asserts byte-equality against it.
# ======================================================================================
def rank_genes(gene_vector, gene_tokens):
    """Geneformer's `rank_genes`: tokens ordered by DESCENDING median-scaled expression."""
    sorted_indices = np.argsort(-gene_vector)
    return gene_tokens[sorted_indices]


class VarEncoding:
    """The var-axis half of the tokenizer, resolved ONCE from `adata.var` (no X read).

    Attributes
    ----------
    G : scipy.sparse.csr_matrix, (n_var, n_cols)
        0/1 matrix such that `X_chunk @ G` reproduces the tokenizer's `X_view` exactly: it
        selects the in-vocabulary columns in the tokenizer's own column order and, when gene-ID
        collapsing is triggered, sums the columns that map to the same canonical Ensembl ID.
    tokens : (n_cols,) int64      token id of each column
    norm_factor : (n_cols,) float64   Genecorpus non-zero median of each column
    collapsed : bool              whether `sum_ensembl_ids` took its collapsing branch
    ids : list[str]               canonical Ensembl id of each column
    """

    def __init__(self, G, tokens, norm_factor, ids, collapsed):
        self.G = G
        self.tokens = tokens
        self.norm_factor = norm_factor
        self.ids = ids
        self.collapsed = collapsed
        self._G_cache = {G.dtype: G}

    @property
    def n_cols(self):
        return len(self.tokens)

    def matrix_for(self, x_dtype):
        """`G` in the dtype upstream would be working in, given an input matrix of `x_dtype`.

        This matters for byte-equality and is not cosmetic. The official tokenizer SELECTS
        columns (`X_view = X[:, coding_miRNA_loc]`), so the working dtype is whatever
        `sum_ensembl_ids` left X as, and `X_view / n_counts * target_sum` is evaluated in that
        dtype before the float64 median divide.

        The two branches differ, and both were measured rather than assumed:

        * NON-COLLAPSING branch -- `sum_ensembl_ids` returns the AnnData untouched, so X keeps
          its stored dtype. heca and zhu_tcells store float32 counts with float32 `n_counts`,
          so upstream rounds that first division to float32. Promoting to float64 (which a
          float64 `G` does silently) rounds differently and reorders genes whose float32
          values collide: it made 40/2000 heca and 76/2000 zhu cells emit a different --
          though equally validly sorted -- token order.
        * COLLAPSING branch -- upstream sums duplicate Ensembl ids by round-tripping them
          through a pandas DataFrame and `sc.concat`, which promotes X to float64 (measured on
          TAHOE: float32 in, float64 out). So there the working dtype is float64 regardless of
          what the input stored.

        Jiang stores float64 throughout, which is why it agreed under either rule.
        """
        import numpy as _np
        dt = _np.dtype(_np.float64) if self.collapsed else _np.dtype(x_dtype)
        if dt not in self._G_cache:
            self._G_cache[dt] = self.G.astype(dt)
        return self._G_cache[dt]


def build_var_encoding(var, ensembl_id_key, gene_token_dict, gene_median_dict,
                       ensembl_mapping_dict):
    """Resolve the var axis exactly as `sum_ensembl_ids` + the head of `tokenize_anndata` do.

    Faithfulness notes (each maps to a line in the official tokenizer):

    * The mapping dict is first filtered to entries whose VALUE is in the token dictionary
      (`self.gene_mapping_dict = {k: v for k, v in ... if v in gene_keys_set}`), so genes
      outside the model vocabulary map to NaN and drop out here rather than later.
    * `sum_ensembl_ids` only collapses when the mapping is NON-injective on the observed IDs:
      `if len(set(genes_in_map_dict)) == len(set(vals_from_map_dict)): return data` -- i.e. it
      maps and returns, leaving duplicate columns in place. We replicate that test verbatim,
      because the two branches produce different column sets AND different column ORDER, and
      column order is what breaks ties in `np.argsort(-x)`.
    * In the collapsing branch the official code drops unmapped columns, then concatenates
      [non-duplicate genes in original order] + [duplicate genes summed, in first-appearance
      order] -- `Counter` preserves insertion order, and that is the order reproduced here.
    * `genelist_dict` is keyed on the TOKEN dictionary (not the median dictionary), so the
      in-vocabulary test is `id in gene_token_dict`.
    """
    import pandas as pd
    import scipy.sparse as sp

    raw = (pd.Series(np.asarray(var.index).astype(str), index=range(len(var.index)))
           if ensembl_id_key == "index"
           else pd.Series(np.asarray(var[ensembl_id_key]).astype(str),
                          index=range(var.shape[0])))
    n_var = len(raw)

    token_keys = set(gene_token_dict.keys())
    mapping = {k: v for k, v in ensembl_mapping_dict.items() if v in token_keys}

    # sum_ensembl_ids: the collapse test, on the RAW (non-uppercased) ids, as upstream
    genes_in_map = [g for g in raw if g in mapping]
    vals_from_map = [mapping.get(g) for g in genes_in_map]
    collapse = len(set(genes_in_map)) != len(set(vals_from_map))

    collapsed_ids = raw.str.upper().map(mapping)          # NaN where unmapped

    if not collapse:
        # early return: duplicate columns are KEPT, so a token can legitimately appear more
        # than once in one cell's rank encoding -- exactly what the official tokenizer emits.
        loc = np.where([(i in token_keys) if isinstance(i, str) else False
                        for i in collapsed_ids])[0]
        ids = [collapsed_ids.iloc[j] for j in loc]
        rows, cols = loc, np.arange(len(loc))
    else:
        keep = np.where([isinstance(i, str) for i in collapsed_ids])[0]
        kept_ids = [collapsed_ids.iloc[j] for j in keep]
        counts = {}
        for i in kept_ids:
            counts[i] = counts.get(i, 0) + 1
        dup = [i for i, c in counts.items() if c > 1]     # first-appearance order
        dup_set = set(dup)
        # data_dedup (original order, non-duplicates) ++ processed_genes (summed duplicates)
        ids = [i for i in kept_ids if i not in dup_set] + dup
        col_of = {g: k for k, g in enumerate(ids)}
        rows = keep
        cols = np.array([col_of[i] for i in kept_ids], dtype=np.int64)
        # every kept id is in the token dict by construction (mapping was filtered), so the
        # later `coding_miRNA_loc` step is a no-op here.

    G = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(n_var, len(ids)))
    tokens = np.array([gene_token_dict[i] for i in ids], dtype=np.int64)
    norm_factor = np.array([gene_median_dict[i] for i in ids], dtype=np.float64)

    logger.info(f"[var] {n_var} input genes -> {len(ids)} tokenizer columns "
                f"({len(set(ids))} unique Ensembl ids, collapse_branch={collapse})")
    return VarEncoding(G, tokens, norm_factor, ids, collapse)


def tokenize_matrix(X, n_counts, enc: "VarEncoding", model_input_size: int,
                    special_token: bool, cls_id: Optional[int], eos_id: Optional[int],
                    target_sum: float = TARGET_SUM, sub_chunk: int = 512):
    """Rank-value-encode a (cells x genes) count matrix. Returns (list[np.ndarray], lengths).

    Mirrors `tokenize_anndata`'s inner loop:

        X_view            = X[:, coding_miRNA_loc]
        X_norm_unscaled   = X_view / n_counts * target_sum
        X_norm            = sp.csr_matrix(X_norm_unscaled / norm_factor_vector)
        cells            += [rank_genes(X_norm[i].data, coding_miRNA_tokens[X_norm[i].indices]) ...]

    DTYPES ARE PART OF THE CONTRACT. `X @ G` stands in for the column selection, so `G` is
    cast to X's dtype (`enc.matrix_for`) and `n_counts` is used at the dtype the caller
    supplies -- upstream reads it straight off `adata.obs`. Forcing float64 anywhere here
    changes the rounding of the first division and reorders genes whose float32 values
    collide; see `VarEncoding.matrix_for`.

    followed by `create_dataset`'s `format_cell_features`: truncate to
    `model_input_size - 2`, insert <cls> at the front and <eos> at the back (V2), and set
    `length = len(input_ids)`.

    Divergence from upstream, on purpose: the official tokenizer DELETES cells whose encoding
    is empty. We keep them (as `[<cls>, <eos>]`, length 2) so the caller's row alignment with
    the reference split survives; such cells get all-zero GP embeddings and `n_genes == 0`.
    """
    import scipy.sparse as sp

    n = X.shape[0]
    n_counts = np.asarray(n_counts).reshape(n, 1)           # keep the caller's dtype
    G = enc.matrix_for(X.dtype)                             # upstream's working dtype
    out, lengths = [], np.zeros(n, dtype=np.int64)

    for lo in range(0, n, sub_chunk):
        hi = min(lo + sub_chunk, n)
        sel = X[lo:hi] @ G                                  # == X_view, tokenizer col order
        X_norm_unscaled = sel / n_counts[lo:hi] * target_sum
        X_norm = sp.csr_matrix(X_norm_unscaled / enc.norm_factor)
        for i in range(hi - lo):
            row = X_norm[i]
            ids = rank_genes(row.data, enc.tokens[row.indices])
            if special_token:
                ids = ids[: model_input_size - 2]
                ids = np.concatenate(([cls_id], ids, [eos_id])).astype(np.int64)
            else:
                ids = ids[:model_input_size].astype(np.int64)
            out.append(ids)
            lengths[lo + i] = len(ids)
    return out, lengths


def plan_batches(lengths, batch_cap: int, token_budget: float) -> List[np.ndarray]:
    """Group cells into forward batches by ATTENTION COST rather than by a fixed count.

    Geneformer is full attention over up to `model_input_size` tokens and every cell in a batch
    is padded out to the batch's longest, so one attention matrix is
    (b, heads, S_max, S_max) -- quadratic in S_max, only linear in b. A fixed batch size is
    therefore the wrong knob: a batch of 16 typical Jiang cells (S~2.5k) is cheap, while a
    batch of 16 that happens to contain a 4,096-token cell is ~2.6x more expensive. (The same
    effect runs scFoundation out of memory on Jiang at a fixed --batch-size 4.)

    Cells are sorted by length and packed greedily under `b * S_max^2 <= token_budget` and
    `b <= batch_cap`. Sorting also makes each batch length-homogeneous, so padding waste drops
    sharply. Returns index arrays into the input order; the caller scatters results back by
    index, so cell order is preserved.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    order = np.argsort(lengths, kind="stable")              # ascending -> last is the max
    cap = max(int(batch_cap), 1)
    budget = float(token_budget)

    batches, cur = [], []
    for i in order:
        s = int(lengths[i])                                 # >= every length already in `cur`
        if cur and (len(cur) + 1 > cap or (len(cur) + 1) * s * s > budget):
            batches.append(np.asarray(cur, dtype=np.int64))
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))
    return batches


# ======================================================================================
# Model loading + inlined perturber_utils helpers
# ======================================================================================
def quant_layers(model) -> int:
    """perturber_utils.quant_layers: number of transformer blocks."""
    layer_nums = []
    for name, _ in model.named_parameters():
        if "layer" in name:
            layer_nums += [int(name.split("layer.")[1].split(".")[0])]
    return int(max(layer_nums)) + 1


def load_geneformer(model_dir: str, device):
    """perturber_utils.load_model("Pretrained", 0, model_dir, "eval"), without importing the
    geneformer package (which needs tdigest/loompy, absent from tripso_env_2026)."""
    from transformers import BertForMaskedLM
    model = BertForMaskedLM.from_pretrained(model_dir, output_hidden_states=True,
                                            output_attentions=False)
    model.eval()
    model.to(device)
    return model


# ======================================================================================
# Faithful Geneformer forward + per-GP AverageNonZero
# ======================================================================================
def encode_and_reduce(input_ids_list, lengths, model, gp_tokens, args, device,
                      pad_id, special_ids, emb_dim, cell_mode=None):
    """Forward a chunk's rank encodings and reduce to per-GP means.

    Replicates `emb_extractor.get_embs`: right-pad the minibatch to its own longest sequence
    with <pad>, build the attention mask from the true lengths, and read
    `outputs.hidden_states[quant_layers(model) + emb_layer]`.

    The reduction is a masked mean over sequence positions whose TOKEN is in the GP:
    `<cls>`/`<eos>`/`<pad>` fall out for free because their ids are never GP gene tokens, and
    padding is additionally masked by the attention mask. Cells with no present GP gene get an
    exact zero vector (and count 0), never a division by zero.

    Returns (gp_emb {gp: (n, d)}, gp_cnt {gp: (n,)}, n_gene_tokens (n,), cell_emb (n, d) | None).
    """
    import torch

    n = len(input_ids_list)
    gp_names = list(gp_tokens.keys())
    vocab = int(model.config.vocab_size)

    # per-GP boolean membership over the vocabulary; special tokens stay False -> auto-excluded
    gp_member = {}
    for gp in gp_names:
        m = torch.zeros(vocab, dtype=torch.bool, device=device)
        toks = [t for t in sorted(gp_tokens[gp]) if t < vocab]
        if toks:
            m[torch.tensor(toks, dtype=torch.long, device=device)] = True
        gp_member[gp] = m
    gene_member = torch.ones(vocab, dtype=torch.bool, device=device)
    for t in special_ids:
        if t is not None and t < vocab:
            gene_member[t] = False

    layer_to_quant = quant_layers(model) + args.emb_layer

    gp_out = {gp: np.zeros((n, emb_dim), np.float32) for gp in gp_names}
    gp_cnt = {gp: np.zeros((n,), np.int64) for gp in gp_names}
    n_gene_tok = np.zeros((n,), np.int64)
    cell_out = np.zeros((n, emb_dim), np.float32) if cell_mode else None

    batches = plan_batches(lengths, args.forward_batch_size, args.token_budget)
    with torch.no_grad():
        for bidx in batches:
            rows = [input_ids_list[i] for i in bidx]
            lens = torch.tensor([len(r) for r in rows], dtype=torch.long, device=device)
            width = int(lens.max().item())
            padded = np.full((len(rows), width), pad_id, dtype=np.int64)
            for j, r in enumerate(rows):
                padded[j, : len(r)] = r
            input_ids = torch.from_numpy(padded).to(device)
            attn = (torch.arange(width, device=device)[None, :] < lens[:, None])

            out = model(input_ids=input_ids, attention_mask=attn.long(),
                        output_hidden_states=True)
            hid = out.hidden_states[layer_to_quant].float()          # (b, L, d)

            is_gene = gene_member[input_ids] & attn
            n_gene_tok[bidx] = is_gene.sum(1).cpu().numpy()

            for gp in gp_names:
                if not gp_tokens[gp]:
                    continue
                mask = gp_member[gp][input_ids] & attn
                cnt = mask.sum(1)
                summ = (hid * mask.unsqueeze(-1).to(hid.dtype)).sum(1)
                emb = summ / cnt.clamp(min=1).unsqueeze(1).to(hid.dtype)
                emb[cnt == 0] = 0.0
                gp_out[gp][bidx] = emb.cpu().numpy().astype(np.float32)
                gp_cnt[gp][bidx] = cnt.cpu().numpy()

            if cell_mode:
                if cell_mode == "cls":
                    cell = hid[:, 0, :]
                else:                                     # mean over gene tokens only
                    gm = is_gene.unsqueeze(-1).to(hid.dtype)
                    denom = is_gene.sum(1).clamp(min=1).unsqueeze(1).to(hid.dtype)
                    cell = (hid * gm).sum(1) / denom
                cell_out[bidx] = cell.cpu().numpy().astype(np.float32)
            del hid, out
    return gp_out, gp_cnt, n_gene_tok, cell_out


# ======================================================================================
# Chunk reduction shared by both output modes
# ======================================================================================
def make_reduce_chunk_fn(args, model, enc, gp_tokens, device, pad_id, special_ids,
                         cls_id, eos_id, emb_dim, special_token, model_input_size,
                         torch_dtype, cell_mode=None, stats=None):
    """Build the `reduce_chunk_fn(adata_chunk) -> (emb, counts, lengths)` the writer wants:
    tokenize the chunk natively, forward it, reduce to per-GP means."""
    import torch

    def reduce_chunk_fn(chunk):
        X = chunk.X
        # dtype is deliberately NOT forced: upstream reads n_counts straight off adata.obs,
        # and on a float32 matrix that makes the first division a float32 one. See
        # VarEncoding.matrix_for.
        if args.n_counts_key in chunk.obs.columns:
            n_counts = np.asarray(chunk.obs[args.n_counts_key])
        else:
            n_counts = np.asarray(X.sum(axis=1)).ravel()
        bad = n_counts <= 0
        if bad.any():                       # keeps the division finite; such cells encode empty
            n_counts = np.where(bad, n_counts.dtype.type(1), n_counts)

        ids, lengths = tokenize_matrix(X, n_counts, enc, model_input_size, special_token,
                                       cls_id, eos_id, sub_chunk=args.tok_chunk_size)
        if stats is not None:
            stats["cells"] += len(ids)
            stats["empty"] += int((lengths <= (2 if special_token else 0)).sum())
            stats["len_sum"] += int(lengths.sum())
            stats["len_max"] = max(stats["len_max"], int(lengths.max()) if len(lengths) else 0)

        def _run():
            return encode_and_reduce(ids, lengths, model, gp_tokens, args, device,
                                     pad_id, special_ids, emb_dim, cell_mode=cell_mode)

        # bf16 only via autocast: the hidden states are cast back to fp32 inside
        # encode_and_reduce before any accumulation, so the GP means stay fp32-accurate.
        if torch_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch_dtype):
                return _run()
        return _run()

    return reduce_chunk_fn


# ======================================================================================
# jiang / HF-output mode
# ======================================================================================
def run_jiang_hf(args, reduce_chunk_fn, gp_names, gp_sizes):
    """Stream --input through the model and write HF datasets mirroring the tripso FM-baseline
    layout (embeddings/train_set, embeddings/test_set).

    Only the embedding columns are (re)computed:
        <GP>            : mean of Geneformer's per-gene contextual embeddings over the GP genes
                          present in the cell's NATIVE rank encoding (AverageNonZero).
        <GP>_prop_genes : (# present GP genes in the cell) / (# GP genes in the model vocab
                          that also exist on the input var axis).
        length          : # gene tokens in the cell (excludes <cls>/<eos>/<pad>).
    Everything else (split membership, idx, metadata) is copied verbatim from
    --split-embeddings-dir, joined on `idx`. See _jiang_stream.py for the writer.
    """
    from _jiang_stream import stream_jiang_hf

    stream_jiang_hf(
        reduce_chunk_fn=lambda chunk: reduce_chunk_fn(chunk)[:3],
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

    import pickle
    import anndata as ad
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if args.dtype == "bf16" else None

    # ---- dictionaries ----------------------------------------------------------------
    with open(args.token_dictionary_file, "rb") as f:
        gene_token_dict = pickle.load(f)
    with open(args.gene_median_file, "rb") as f:
        gene_median_dict = pickle.load(f)
    with open(args.ensembl_mapping_file, "rb") as f:
        ensembl_mapping_dict = pickle.load(f)
    gene_name_dict = None
    if args.gp_gene_format == "symbol":
        with open(args.gene_name_file, "rb") as f:
            gene_name_dict = pickle.load(f)
    logger.info(f"[vocab] {args.token_dictionary_file} ({len(gene_token_dict)} tokens)")

    pad_id = gene_token_dict.get("<pad>")
    cls_id = gene_token_dict.get("<cls>")
    eos_id = gene_token_dict.get("<eos>")
    mask_id = gene_token_dict.get("<mask>")
    special_ids = [t for t in (pad_id, cls_id, eos_id, mask_id) if t is not None]
    if pad_id is None:
        raise ValueError("token dictionary has no <pad> token")

    special_token = args.special_token
    if special_token is None:
        special_token = cls_id is not None and eos_id is not None
    if special_token and (cls_id is None or eos_id is None):
        raise ValueError("--special-token requires <cls> and <eos> in the token dictionary")

    # ---- model -----------------------------------------------------------------------
    logger.info(f"[model] loading {args.model_dir} on {device}")
    model = load_geneformer(args.model_dir, device)
    emb_dim = int(model.config.hidden_size)
    model_input_size = args.model_input_size or int(model.config.max_position_embeddings)
    if model.config.vocab_size != len(gene_token_dict):
        raise ValueError(f"model vocab_size {model.config.vocab_size} != token dictionary size "
                         f"{len(gene_token_dict)} -- the dictionaries must match the model "
                         f"version (V1: gc30M/2048, V2: gc104M/4096)")
    logger.info(f"[model] {quant_layers(model)} layers, emb_dim={emb_dim}, "
                f"input_size={model_input_size}, layer_to_quant="
                f"{quant_layers(model) + args.emb_layer}, special_token={special_token}, "
                f"dtype={args.dtype}")

    # ---- gene programs ---------------------------------------------------------------
    gp_dict = load_gene_programs(args.gp_database, args.gp_exclude)
    gp_tokens = build_gp_token_dict(gp_dict, gene_token_dict, gene_name_dict,
                                    args.gp_gene_format)
    gp_names = list(gp_tokens.keys())

    # ---- var axis (resolved once, from var only) --------------------------------------
    ref = ad.read_h5ad(args.input, backed="r")
    if args.ensembl_id_key != "index" and args.ensembl_id_key not in ref.var.columns:
        raise ValueError(f"--ensembl-id-key {args.ensembl_id_key!r} is not a var column of "
                         f"{args.input}; pass 'index' to use var_names")
    if args.n_counts_key not in ref.obs.columns:
        logger.warning(f"[data] obs has no {args.n_counts_key!r}; using the row sum over all "
                       f"{ref.n_vars} input genes as the library size (correct only for a "
                       f"full-transcriptome input)")
    enc = build_var_encoding(ref.var, args.ensembl_id_key, gene_token_dict, gene_median_dict,
                             ensembl_mapping_dict)
    n_obs = ref.n_obs
    del ref

    # <GP>_prop_genes denominator: GP tokens in the model vocab AND on the input var axis
    var_tokens = set(int(t) for t in enc.tokens)
    gp_sizes = {gp: max(len(gp_tokens[gp] & var_tokens), 1) for gp in gp_names}
    for gp in gp_names:
        logger.info(f"[gp] {gp}: {len(gp_tokens[gp] & var_tokens)}/{len(gp_tokens[gp])} vocab "
                    f"tokens are present on the input var axis")

    cell_mode = None
    if args.cell_emb != "none":
        cell_mode = ("cls" if cls_id is not None else "mean") \
            if args.cell_emb == "auto" else args.cell_emb
        if cell_mode == "cls" and not special_token:
            raise ValueError("--cell-emb cls needs <cls> tokens (special_token=True)")

    stats = {"cells": 0, "empty": 0, "len_sum": 0, "len_max": 0}
    reduce_chunk_fn = make_reduce_chunk_fn(
        args, model, enc, gp_tokens, device, pad_id, special_ids, cls_id, eos_id,
        emb_dim, special_token, model_input_size, torch_dtype,
        cell_mode=cell_mode, stats=stats)

    # ---- jiang / HF mode --------------------------------------------------------------
    if args.split_embeddings_dir:
        run_jiang_hf(args, reduce_chunk_fn, gp_names, gp_sizes)
        _log_token_stats(stats, special_token)
        return

    # ---- single-file mode -------------------------------------------------------------
    if not args.output:
        raise ValueError("give either --split-embeddings-dir + --out-dir, or --output")
    logger.info(f"[data] reading {args.input} ({n_obs} cells)")
    adata = ad.read_h5ad(args.input)
    gp_out, gp_cnt, n_gene_tok, cell_out = reduce_chunk_fn(adata)
    _log_token_stats(stats, special_token)

    for gp in gp_names:
        adata.obsm[f"{args.embed_key_prefix}{gp}"] = gp_out[gp]
        adata.obs[f"n_genes_{gp}"] = gp_cnt[gp]
    adata.obs["gf_seq_length"] = n_gene_tok
    if cell_out is not None:
        adata.obsm[f"{args.embed_key_prefix}CELL"] = cell_out

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    adata.write_h5ad(args.output)
    logger.info(f"[save] wrote {args.output}")

    npz_path = os.path.splitext(args.output)[0] + "_gp.npz"
    np.savez_compressed(
        npz_path,
        cell_ids=np.asarray(adata.obs_names, dtype=object),
        seq_length=n_gene_tok,
        **{f"emb__{gp}": gp_out[gp] for gp in gp_names},
        **{f"ngenes__{gp}": gp_cnt[gp] for gp in gp_names},
        **({"emb__CELL": cell_out} if cell_out is not None else {}),
    )
    Path(os.path.splitext(args.output)[0] + "_gp_names.json").write_text(
        json.dumps(gp_names, indent=2))

    logger.info(f"[done] {adata.n_obs} cells, {len(gp_names)} GPs, emb_dim={emb_dim}")
    for gp in gp_names:
        present = int((gp_cnt[gp] > 0).sum())
        logger.info(f"   {gp}: obsm {gp_out[gp].shape}; {present}/{adata.n_obs} cells with "
                    f">=1 present GP gene")


def _log_token_stats(stats, special_token):
    if not stats["cells"]:
        return
    overhead = 2 if special_token else 0
    logger.info(f"[tok] {stats['cells']} cells encoded natively | mean length "
                f"{stats['len_sum'] / stats['cells']:.0f}, max {stats['len_max']} "
                f"(incl. {overhead} special tokens) | {stats['empty']} cells had no "
                f"in-vocabulary expressed gene")


if __name__ == "__main__":
    main()
