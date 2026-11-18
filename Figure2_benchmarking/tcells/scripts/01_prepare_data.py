"""Data preparation for the T-cell tripso pipeline.

Takes the filtered AnnData produced by 00_preprocessing.py and prepares it for
tokenization: uses raw counts, adds an `ensembl_id` var column, re-indexes var by gene
symbol (so it matches the symbol-based gpdb), adds `n_counts`, and computes highly
variable genes.

HVG (the T-cell-specific requirement): computed with scanpy on a 20% downsample
stratified by donor x condition, for speed on this very large dataset. The resulting
`highly_variable` flag is written onto the FULL var (required because
config.INCLUDE_HVG=True and 02/03 read var['highly_variable']).

Inputs:
    - data/zhu_tcells_filtered_de.h5ad   (config.FILTERED_H5AD, from 00_preprocessing.py --filter-de)

Outputs:
    - data/processed/zhu_tcells.h5ad
"""

import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

from tripso import ENSEMBL_MAPPING_FILE

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    ROOT_DIR, FILTERED_H5AD, DATA_PATH,
    VARS_TO_KEEP, GROUP_COL, PERT_COL, BATCH_KEY,
    HVG_N_TOP, HVG_SUBSAMPLE_FRAC, HVG_STRATA,
)

os.chdir(ROOT_DIR)

print('------- Prepare Zhu T-cells -------')

adata = sc.read_h5ad(FILTERED_H5AD)

# Fail fast with a clear message if the input has no expression matrix. This is the
# symptom of an interrupted concat in 00_preprocessing.py (obs/var written, X not):
# without it, the cryptic failure is `np.sum(None, axis=1)` -> "axis 1 is out of
# bounds for array of dimension 0" the first time any step touches X.
if adata.X is None:
    raise ValueError(
        f'{FILTERED_H5AD} has no X (expression matrix). The concat in '
        f'00_preprocessing.py was likely interrupted before writing X. Re-run the '
        f'concat (and confirm it reports a valid X) before running this script.'
    )

# ── var: ensembl_id column + reindex to gene symbols ────────────────────────
# Raw var carries `gene_ids` (Ensembl) and `gene_name` (symbol).
adata.var['ensembl_id'] = adata.var.index

# add gene symbol
ensembl_to_gene = pd.read_pickle(ENSEMBL_MAPPING_FILE)
ensembl_dict = pd.DataFrame.from_dict(ensembl_to_gene, orient = 'index')
ensembl_dict = ensembl_dict.reset_index()
ensembl_dict.columns = ['gene_name', 'ensembl_id']


# issue is, this has multiple gene names per ensembl id's
# for safety, keep the ones that match our gp file
# else keep the first one 
gpdb = pd.read_csv('tripso_reproducibility/11.2_zhu_tcells/gpdb_zhu_tcells.csv')
all_genes = set()
for c in gpdb.columns:
    all_genes.update(gpdb[c].dropna().unique())


def _pick_gene_name(names):
    # prefer a symbol that's in the gp file; otherwise fall back to the first
    for n in names:
        if n in all_genes:
            return n
    return names.iloc[0]


ensembl_to_symbol = ensembl_dict.groupby('ensembl_id')['gene_name'].apply(_pick_gene_name)

# re-index var by gene symbol so it matches the symbol-based gpdb
adata.var['gene_name'] = adata.var['ensembl_id'].map(ensembl_to_symbol)
# keep only genes we could map to a symbol
n_unmapped = int(adata.var['gene_name'].isna().sum())
if n_unmapped:
    print(f'  dropping {n_unmapped} genes with no symbol mapping')
    adata = adata[:, adata.var['gene_name'].notna()].copy()
adata.var.index = adata.var['gene_name'].astype(str)

# ── HVG on a stratified 20% downsample (seurat_v3 works on raw counts) ───────
print(f'  computing HVG on a {HVG_SUBSAMPLE_FRAC:.0%} downsample stratified by {HVG_STRATA}')
sampled_idx = []
for _, df in adata.obs.groupby(HVG_STRATA, observed=True):
    n = max(1, round(len(df) * HVG_SUBSAMPLE_FRAC))
    sampled_idx.extend(df.sample(n=n, random_state=0).index)
sub = adata[sampled_idx].copy()

sc.pp.normalize_total(sub, target_sum=1e4)
sc.pp.log1p(sub)

print(f'  HVG downsample: {sub.n_obs:,} cells')
sc.pp.highly_variable_genes(sub, flavor='seurat', n_top_genes=HVG_N_TOP)
hvg = set(sub.var_names[sub.var['highly_variable']])
adata.var['highly_variable'] = adata.var_names.isin(hvg)
print(f'  HVG: {int(adata.var["highly_variable"].sum())} genes')

# ── obs: counts per cell + curated column subset ────────────────────────────
# `total_counts` (from the QC step in 00_preprocessing.py) is exactly the per-cell X
# row-sum, so reuse it instead of a full pass over the (large, sparse) matrix.
if 'total_counts' in adata.obs.columns:
    adata.obs['n_counts'] = adata.obs['total_counts'].to_numpy()
else:
    adata.obs['n_counts'] = np.asarray(adata.X.sum(axis=1)).ravel()

missing = [c for c in VARS_TO_KEEP if c not in adata.obs.columns]
if missing:
    raise KeyError(f'Expected obs columns missing: {missing}. '
                   f'Available: {list(adata.obs.columns)}')
adata.obs = adata.obs[VARS_TO_KEEP].copy()

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
adata.write_h5ad(DATA_PATH)

print(f'Saved to {DATA_PATH}  ({adata.n_obs} cells × {adata.n_vars} genes)')
print(f'  {GROUP_COL}: {adata.obs[GROUP_COL].nunique()} conditions')
print(f'  {PERT_COL}: {adata.obs[PERT_COL].nunique()} perturbations')
print(f'  {BATCH_KEY}: {adata.obs[BATCH_KEY].nunique()} donors')
print(f'  HVG: {int(adata.var["highly_variable"].sum())} genes')
