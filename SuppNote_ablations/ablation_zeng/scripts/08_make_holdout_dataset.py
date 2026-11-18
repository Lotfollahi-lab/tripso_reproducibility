"""Build a cell-holdout variant by filtering the 'main' tokenized dataset + adata.

A holdout variant keeps every gene/column of 'main' but drops the cells where
`column == value` (see config.HOLDOUT_CONFIGS). Both the tokenized HuggingFace
dataset AND the reconstruction adata (zeng_gp_genes.h5ad) are filtered with the
SAME positional indices so they stay row-aligned — tripso's Global training
indexes them positionally and asserts their `idx` columns match.

Training then uses this filtered dataset (config.TRAINING_RUNS[variant]), while
evaluation uses the full 'main' dataset (eval_tokenization='main').

Usage:
    python scripts/08_make_holdout_dataset.py --variant no_hca_bm
    python scripts/08_make_holdout_dataset.py --variant no_granja2019
    python scripts/08_make_holdout_dataset.py --variant no_mep

Outputs (under ROOT_DIR):
    data/processed/input_dataset/{variant}/  — filtered HF tokenized dataset
    data/processed/input_h5ad/{variant}/zeng_gp_genes.h5ad  — filtered adata
"""

import argparse
import os
import sys

import numpy as np
import scanpy as sc
from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    HOLDOUT_CONFIGS,
    get_tokenized_dir, get_input_h5ad_dir,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--variant', required=True, choices=list(HOLDOUT_CONFIGS.keys()),
        help='Holdout variant name (see config.HOLDOUT_CONFIGS)',
    )
    args = parser.parse_args()

    variant = args.variant
    cfg = HOLDOUT_CONFIGS[variant]
    source = cfg['source']
    column = cfg['column']
    value = cfg['value']

    print(f'\n=== Building holdout variant: {variant} ===')
    print(f"  source={source}  drop where {column} == '{value}'")

    # ── Load source tokenized dataset + adata ────────────────────────────────
    src_ds_dir = get_tokenized_dir(source)
    src_h5ad = os.path.join(get_input_h5ad_dir(source), 'zeng_gp_genes.h5ad')

    ds = load_from_disk(src_ds_dir)
    adata = sc.read_h5ad(src_h5ad, backed='r')

    if len(ds) != adata.n_obs:
        raise ValueError(
            f'Source tokenized dataset ({len(ds)}) and adata ({adata.n_obs}) '
            'differ in length — cannot align.'
        )
    if column not in ds.column_names:
        raise KeyError(
            f"Column '{column}' not in tokenized dataset. "
            f"Available: {ds.column_names}"
        )

    # ── Compute keep indices (positional) from the tokenized dataset ─────────
    labels = ds[column]
    keep_idx = [i for i, v in enumerate(labels) if v != value]
    n_drop = len(ds) - len(keep_idx)
    if n_drop == 0:
        raise ValueError(
            f"Filter removed 0 cells — value '{value}' not found in column "
            f"'{column}'. Check config.HOLDOUT_CONFIGS."
        )
    print(f'  kept {len(keep_idx):,} / {len(ds):,} cells  (dropped {n_drop:,})')

    # ── Apply identical positional selection to both ─────────────────────────
    ds_filt = ds.select(keep_idx)
    # Backed sparse subsetting with an integer index is broken in this
    # scipy/anndata combo; a boolean mask routes through a working path and
    # preserves row order.
    keep_mask = np.zeros(adata.n_obs, dtype=bool)
    keep_mask[keep_idx] = True
    adata_filt = adata[keep_mask, :].to_memory()  # backed -> in-memory subset

    # ── Verify alignment survived the filter (idx must match positionally) ───
    tok_idx = list(ds_filt['idx'])
    ada_idx = list(adata_filt.obs['idx'])
    if tok_idx != ada_idx:
        raise AssertionError(
            'Post-filter idx mismatch between tokenized dataset and adata — '
            'row alignment broken.'
        )
    print('  alignment check passed (idx columns match positionally)')

    # ── Save to canonical variant locations ──────────────────────────────────
    dst_ds_dir = get_tokenized_dir(variant)
    if os.path.exists(dst_ds_dir):
        import shutil
        shutil.rmtree(dst_ds_dir)
    os.makedirs(os.path.dirname(dst_ds_dir), exist_ok=True)
    ds_filt.save_to_disk(dst_ds_dir)

    dst_h5ad_dir = get_input_h5ad_dir(variant)
    os.makedirs(dst_h5ad_dir, exist_ok=True)
    dst_h5ad = os.path.join(dst_h5ad_dir, 'zeng_gp_genes.h5ad')
    adata_filt.write_h5ad(dst_h5ad)

    print(f'\nTokenized dataset -> {dst_ds_dir}')
    print(f'GP genes h5ad     -> {dst_h5ad}')
    print('Done.')


if __name__ == '__main__':
    main()
