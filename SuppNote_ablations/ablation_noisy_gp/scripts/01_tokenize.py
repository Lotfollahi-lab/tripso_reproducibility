"""Tokenize the Zeng dataset for the noisy-GP ablation.

A single tokenization covers all three model seeds because the gene universe
(GP_IKZF1 ∪ REACTOME_CARDIAC_CONDUCTION ∪ HVG) is identical across seeds.

Prerequisites:
    - Run scripts/00_make_gpdb.py first to generate gpdb_noisy_seed0.csv
    - data/processed/zeng.h5ad must exist (symlink or copy from 10_ablation_zeng):
        ln -s ../../10_ablation_zeng/data/processed/zeng.h5ad \\
              data/processed/zeng.h5ad

Outputs (under ROOT_DIR):
    data/processed/input_dataset/noisy_gp/   — HuggingFace tokenized dataset
    data/processed/input_h5ad/noisy_gp/      — zeng_gp_genes.h5ad for reconstruction loss

Usage:
    python scripts/01_tokenize.py
"""

import os
import shutil

import pandas as pd
import scanpy as sc

import tripso

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPDB_PATH  = os.path.join(ROOT_DIR, 'gpdb_noisy_seed0.csv')   # gene union same for all seeds
DATA_PATH  = os.path.join(ROOT_DIR, 'data', 'processed', 'zeng.h5ad')
VARIANT    = 'noisy_gp'
NAME_TAG   = 'noisy_seed0'


def get_tokenized_dir():
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_dataset', VARIANT)

def get_input_h5ad_dir():
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_h5ad', VARIANT)


def main():
    if not os.path.exists(GPDB_PATH):
        raise FileNotFoundError(
            f'{GPDB_PATH} not found. Run scripts/00_make_gpdb.py first.'
        )
    zeng = sc.read_h5ad(DATA_PATH)
    gpdb = pd.read_csv(GPDB_PATH)

    # Union of all GP columns (GP_IKZF1, REACTOME_CARDIAC_CONDUCTION, GP_IKZF1_10…90)
    gp_genes = set()
    for col in gpdb.columns:
        gp_genes.update(gpdb[col].dropna().values)

    if 'HVG_intersect3000' not in zeng.var.columns:
        raise ValueError(
            "'HVG_intersect3000' not in zeng.var.columns. "
            'Ensure zeng.h5ad was produced by 10_ablation_zeng/scripts/00_prepare_data.py.'
        )
    hvg = zeng[:, zeng.var['HVG_intersect3000']].var_names
    gp_genes.update(hvg)

    all_genes = list(gp_genes)
    print(f'Total genes in union: {len(all_genes)}')

    # Isolated temp dir (safe for cluster runs)
    temp_root = os.path.join(ROOT_DIR, 'data', 'processed', f'_tmp_{VARIANT}')
    os.makedirs(temp_root, exist_ok=True)

    # tripso expects gpdb_{name_tag}.csv inside root_dir
    gpdb_link = os.path.join(temp_root, f'gpdb_{NAME_TAG}.csv')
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
            name_tag=NAME_TAG,
            save_gp_genes_object=True,
            calculate_hvg=False,
            input_size=4096,
            use_gp_tokenizer=True,
            gp_genes_union=all_genes,
            do_ensembl_conversion=True,
            tissue='zeng',
        )

        dst_dataset = get_tokenized_dir()
        if os.path.exists(dst_dataset):
            shutil.rmtree(dst_dataset)
        os.makedirs(os.path.dirname(dst_dataset), exist_ok=True)
        shutil.copytree(
            os.path.join(temp_root, 'data', 'processed', 'input_dataset'),
            dst_dataset,
        )

        src_h5ad = os.path.join(temp_root, 'data', 'processed', 'input_h5ad', 'zeng_gp_genes.h5ad')
        dst_h5ad_dir = get_input_h5ad_dir()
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
