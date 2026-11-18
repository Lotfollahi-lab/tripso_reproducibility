"""Tokenize the Zeng dataset for a given ablation variant.

Usage:
    python scripts/01_tokenize.py --variant main
    python scripts/01_tokenize.py --variant no_hvg
    python scripts/01_tokenize.py --variant 1gp_TAL1
    # see config.TOKENIZATION_VARIANTS for all valid names

Outputs (under ROOT_DIR):
    data/processed/input_dataset/{variant}/  — HuggingFace tokenized dataset
    data/processed/input_h5ad/{variant}/     — zeng_gp_genes.h5ad for reconstruction loss

Each variant runs in an isolated temp sub-directory so SLURM array tasks can
run in parallel without clobbering each other's intermediate files.
"""

import argparse
import os
import shutil
import sys

import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    ROOT_DIR, GPDB_PATH, DATA_PATH,
    TOKENIZATION_VARIANTS,
    get_tokenized_dir, get_input_h5ad_dir,
)

import tripso


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--variant', required=True,
        choices=list(TOKENIZATION_VARIANTS.keys()),
        help='Tokenization variant name (see config.TOKENIZATION_VARIANTS)',
    )
    args = parser.parse_args()

    variant = args.variant
    cfg = TOKENIZATION_VARIANTS[variant]
    gps_to_include = cfg['gps']
    include_hvg = cfg['include_hvg']

    print(f'\n=== Tokenizing variant: {variant} ===')
    print(f'  GPs: {len(gps_to_include)}  |  HVG: {include_hvg}')

    # ── Build gp_genes_union ────────────────────────────────────────────────
    zeng = sc.read_h5ad(DATA_PATH)
    gpdb = pd.read_csv(GPDB_PATH)

    gp_genes = set()
    for gp in gps_to_include:
        if gp in gpdb.columns:
            gp_genes.update(gpdb[gp].dropna().values)
        else:
            print(f'  WARNING: {gp} not found in gpdb — skipping')

    if include_hvg:
        if 'HVG_intersect3000' not in zeng.var.columns:
            raise ValueError(
                "'HVG_intersect3000' not in zeng.var.columns. "
                "Run 00_prepare_data.py first and ensure HVG is pre-computed."
            )
        hvg = zeng[:, zeng.var['HVG_intersect3000']].var_names
        gp_genes.update(hvg)

    all_genes = list(gp_genes)
    print(f'  Total genes in union: {len(all_genes)}')

    # ── Isolated temp root per variant (safe for parallel SLURM array tasks) ─
    temp_root = os.path.join(ROOT_DIR, 'data', 'processed', f'_tmp_{variant}')
    os.makedirs(temp_root, exist_ok=True)

    # pp_and_tokenize requires gpdb_{name_tag}.csv to exist in root_dir
    gpdb_link = os.path.join(temp_root, 'gpdb_multi_tf.csv')
    if not os.path.exists(gpdb_link):
        os.symlink(GPDB_PATH, gpdb_link)

    zeng_cols = list(zeng.obs.columns)

    try:
        tripso.pp_and_tokenize(
            root_dir=temp_root,
            adata_path=DATA_PATH,
            vars_to_keep=zeng_cols,
            cov_to_encode=['cell_type', 'age_group'],
            batch_keys='Study',
            subsample_by=None,
            name_tag='multi_tf',
            save_gp_genes_object=True,
            calculate_hvg=False,
            input_size=4096,
            use_gp_tokenizer=True,
            gp_genes_union=all_genes,
            do_ensembl_conversion=True,
            tissue='zeng',
        )

        # ── Move tokenized dataset to canonical location ──────────────────────
        src_dataset = os.path.join(temp_root, 'data', 'processed', 'input_dataset')
        dst_dataset = get_tokenized_dir(variant)
        if os.path.exists(dst_dataset):
            shutil.rmtree(dst_dataset)
        os.makedirs(os.path.dirname(dst_dataset), exist_ok=True)
        shutil.copytree(src_dataset, dst_dataset)

        # ── Move gp_genes h5ad to canonical location ─────────────────────────
        src_h5ad = os.path.join(temp_root, 'data', 'processed', 'input_h5ad', 'zeng_gp_genes.h5ad')
        dst_h5ad_dir = get_input_h5ad_dir(variant)
        os.makedirs(dst_h5ad_dir, exist_ok=True)
        dst_h5ad = os.path.join(dst_h5ad_dir, 'zeng_gp_genes.h5ad')
        shutil.copy2(src_h5ad, dst_h5ad)

    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    print(f'\nTokenized dataset -> {dst_dataset}')
    print(f'GP genes h5ad     -> {dst_h5ad}')
    print('Done.')


if __name__ == '__main__':
    main()
