"""Build the gpdb for the '5gp_hybrid' run: gpdb_multi_tf.csv + one hybrid GP.

Every column of gpdb_multi_tf.csv is kept unchanged (the run trains on GPS_5 via
gp_inputs, and the parents must still resolve) and ONE column is appended:
  - GP_GATA1_RUNX1_IKZF1 : ordered union of GP_GATA1 (148), GP_RUNX1 (197) and
                           GP_IKZF1 (53) -> 343 genes

The gene universe is unchanged (the hybrid only reuses existing genes). The run
uses the '5gp_hybrid' tokenization (GPS_5 + GP_RUNX1 genes + HVG), which covers
every hybrid gene.

Output:
    10_ablation_zeng/gpdb_5gp_hybrid.csv

Usage:
    python scripts/00c_make_gpdb_5gp_hybrid.py
"""

import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import GPDB_PATH, HYBRID_GP, HYBRID_GP_PARENTS, HYBRID_GPDB_PATH


def gene_union(df):
    genes = set()
    for col in df.columns:
        genes.update(df[col].dropna().values)
    return genes


def main():
    src = pd.read_csv(GPDB_PATH)
    parents = {p: src[p].dropna().tolist() for p in HYBRID_GP_PARENTS}

    # Ordered union: GATA1 genes first, then RUNX1, then IKZF1 (new genes only).
    merged, seen = [], set()
    for p in HYBRID_GP_PARENTS:
        for g in parents[p]:
            if g not in seen:
                merged.append(g)
                seen.add(g)

    for p, genes in parents.items():
        print(f'{p}: {len(genes)} genes')
    for a, b in combinations(HYBRID_GP_PARENTS, 2):
        print(f'{a} & {b}: {len(set(parents[a]) & set(parents[b]))} shared')
    print(f'all three: {len(set.intersection(*map(set, parents.values())))} shared')
    print(f'{HYBRID_GP}: {len(merged)} genes (union)')

    out = {c: src[c].dropna().tolist() for c in src.columns}
    out[HYBRID_GP] = merged
    n_rows = max(len(v) for v in out.values())
    out = {c: v + [np.nan] * (n_rows - len(v)) for c, v in out.items()}
    df = pd.DataFrame(out)

    for c in src.columns:
        assert df[c].dropna().tolist() == src[c].dropna().tolist(), c
    assert gene_union(df) == gene_union(src)

    df.to_csv(HYBRID_GPDB_PATH, index=False)
    print(f'\n{df.shape[1]} GP columns (was {src.shape[1]}) -> {HYBRID_GPDB_PATH}')


if __name__ == '__main__':
    main()
