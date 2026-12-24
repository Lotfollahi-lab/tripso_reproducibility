"""Build a gpdb with GATA1 and TAL1 merged into one large gene program.

Large-GP ablation: instead of the two separate programs GP_GATA1 (148 genes) and
GP_TAL1 (96 genes), we define a single merged program GP_GATA1_TAL1 = union of
their genes (230 unique; 14 shared). All OTHER GPs are kept unchanged, so the
model still trains the default all-GP setup, just with one large GP replacing the
two originals.

Output (same directory as gpdb_multi_tf.csv):
    gpdb_combined_gata1_tal1.csv   (37 GP columns, NaN-padded, no index)

Usage:
    python scripts/00_make_combined_gpdb.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import GPDB_PATH, COMBINED_GP, COMBINED_GP_PARENTS, COMBINED_GPDB_PATH


def main():
    gpdb = pd.read_csv(GPDB_PATH)
    parent_a, parent_b = COMBINED_GP_PARENTS  # ['GP_GATA1', 'GP_TAL1']

    genes_a = gpdb[parent_a].dropna().tolist()
    genes_b = gpdb[parent_b].dropna().tolist()
    # Ordered union: parent_a genes first, then parent_b genes not already present.
    seen = set(genes_a)
    merged = genes_a + [g for g in genes_b if g not in seen]

    shared = sorted(set(genes_a) & set(genes_b))
    print(f'{parent_a}: {len(genes_a)} genes')
    print(f'{parent_b}: {len(genes_b)} genes')
    print(f'shared: {len(shared)} genes -> {shared}')
    print(f'{COMBINED_GP}: {len(merged)} genes (union)')

    # Keep all other GPs unchanged; drop the two parents; append the merged GP.
    other_cols = [c for c in gpdb.columns if c not in COMBINED_GP_PARENTS]
    out = {c: gpdb[c].dropna().tolist() for c in other_cols}
    out[COMBINED_GP] = merged

    # NaN-pad every column to the longest.
    n_rows = max(len(v) for v in out.values())
    out = {c: v + [np.nan] * (n_rows - len(v)) for c, v in out.items()}
    df = pd.DataFrame(out)

    df.to_csv(COMBINED_GPDB_PATH, index=False)
    print(f'\n{len(df.columns)} GP columns (was {len(gpdb.columns)}). '
          f'{parent_a}/{parent_b} present: '
          f'{[p for p in COMBINED_GP_PARENTS if p in df.columns]}')
    print(f'-> {COMBINED_GPDB_PATH}')


if __name__ == '__main__':
    main()
