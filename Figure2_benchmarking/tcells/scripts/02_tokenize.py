"""Tokenize the T-cell dataset for tripso.

Builds the gene "vocabulary" as the union of genes across all gpdb GP columns
(+ HVG if config.INCLUDE_HVG) and tokenizes into a HuggingFace dataset.

Usage:
    python scripts/02_tokenize.py

Outputs (under ROOT_DIR):
    data/processed/input_dataset/input_dataset
    data/processed/input_h5ad/zhu_tcells_gp_genes.h5ad  — for reconstruction loss
"""

import argparse
import os
import sys

import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    ROOT_DIR, GPDB_PATH, DATA_PATH,
    ALL_GPS, VARS_TO_KEEP, INCLUDE_HVG, BATCH_KEY,
    get_tokenized_dir, get_input_h5ad_dir,
)

import tripso


def main():
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    print('\n=== Tokenizing ===')
    print(f'  GPs: {len(ALL_GPS)}  |  HVG: {INCLUDE_HVG}')

    # ── Build gp_genes_union ────────────────────────────────────────────────
    adata = sc.read_h5ad(DATA_PATH)
    gpdb = pd.read_csv(GPDB_PATH)

    gp_genes = set()
    for gp in ALL_GPS:
        gp_genes.update(gpdb[gp].dropna().values)

    if INCLUDE_HVG:
        if 'highly_variable' not in adata.var.columns:
            raise ValueError(
                "'highly_variable' not in var.columns; set config.INCLUDE_HVG=False "
                "or add the HVG flag in 01_prepare_data.py."
            )
        gp_genes.update(adata.var_names[adata.var['highly_variable']])

    # Restrict to genes actually present in the data.
    all_genes = [g for g in gp_genes if g in set(adata.var_names)]
    print(f'  Total genes in union (present in data): {len(all_genes)}')

    tripso.pp_and_tokenize(
            root_dir=ROOT_DIR,
            adata_path=DATA_PATH,
            vars_to_keep=VARS_TO_KEEP,
            cov_to_encode=[],
            batch_keys=BATCH_KEY,
            subsample_by=None,
            name_tag='zhu_tcells',
            save_gp_genes_object=True,
            calculate_hvg=False,
            input_size=4096,
            use_gp_tokenizer=True,
            gp_genes_union=all_genes,
            do_ensembl_conversion=True,
            tissue='zhu_tcells',
        )


if __name__ == '__main__':
    main()
