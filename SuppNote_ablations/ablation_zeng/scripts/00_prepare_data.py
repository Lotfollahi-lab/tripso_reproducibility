"""Data Preparation for Tripso Ablation Study

Prepares the Zeng bone marrow dataset for tokenization.
Data download:
    curl -o data/raw/zeng.h5ad https://datasets.cellxgene.cziscience.com/96c26450-ad18-4e43-8ec6-c84331bba832.h5ad

Inputs:
    - data/raw/zeng.h5ad

Outputs:
    - data/processed/zeng.h5ad
"""

import scanpy as sc
import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import ROOT_DIR
os.chdir(ROOT_DIR)

print('------- Wrangle Zeng -------')

zeng_raw = sc.read_h5ad('tripso_reproducibility/07_tutorial_zeng/data/raw/zeng.h5ad')

zeng = sc.AnnData(
    X=zeng_raw.raw.X,
    obs=zeng_raw.obs.copy(),
    var=zeng_raw.raw.var.copy(),
)

# drop duplicate ensembl ids
duplicated_vars = zeng.var_names[zeng.var_names.duplicated()]
zeng = zeng[:, ~zeng.var.index.isin(duplicated_vars)]

# drop 200 stromal cells
zeng = zeng[zeng.obs['AuthorCellType_Broad'] != 'Stromal']

zeng_cols = [
    'AuthorCellType', 'AuthorCellType_Broad', 'cell_type',
    'Sorting', 'Study',
    'donor_id', 'sex', 'development_stage',
]
zeng.obs = zeng.obs[zeng_cols]
zeng.obs = zeng.obs.rename(columns={'donor_id': 'donor'})


def assign_age_group(stage):
    if stage == 'young adult stage':
        return '18-20'
    if stage == 'prime adult stage':
        return '24-60'
    if stage == 'late adult stage':
        return '65+'
    try:
        age = int(stage.split('-')[0])
    except (ValueError, AttributeError):
        return np.nan
    if 18 <= age <= 20:
        return '18-20'
    elif 24 <= age <= 60:
        return '24-60'
    elif age >= 65:
        return '65+'
    return np.nan


zeng.obs['age_group'] = zeng.obs['development_stage'].apply(assign_age_group)

zeng.var['ensembl_id'] = zeng.var.index.tolist()
zeng.var = zeng.var.set_index('gene_symbols')
zeng.obs['n_counts'] = np.asarray(zeng.X.sum(axis=1)).ravel()

os.makedirs('data/processed', exist_ok=True)
zeng.write_h5ad('data/processed/zeng.h5ad')
print(f'Saved to data/processed/zeng.h5ad  ({zeng.n_obs} cells × {zeng.n_vars} genes)')
