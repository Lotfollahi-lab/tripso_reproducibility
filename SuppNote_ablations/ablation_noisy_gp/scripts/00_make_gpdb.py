"""Generate seed-specific noisy GPDB CSV files for the noisy-GP ablation.

For each seed in [0, 1, 2] this script builds a DataFrame with:
  - GP_IKZF1                     : original 53 IKZF1 genes (NaN-padded to 130 rows)
  - REACTOME_CARDIAC_CONDUCTION  : 130 cardiac noise genes
  - GP_IKZF1_10 … GP_IKZF1_90   : 9 noise-contaminated versions of GP_IKZF1
    (pct = fraction of original IKZF1 genes retained; the rest are replaced with
     randomly sampled cardiac genes)

Each per-seed DataFrame is saved as:
    10.2_ablation_noisy_gp/gpdb_noisy_seed{seed}.csv

The gene universe (IKZF1 ∪ cardiac) is identical across all three seeds, so a
single tokenization covers all model training runs.

Usage:
    python scripts/00_make_gpdb.py
"""

import os
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GPDB_PATH   = os.path.join(ROOT_DIR, 'gpdb_multi_tf.csv')
GMT_PATH    = os.path.join(ROOT_DIR, 'REACTOME_CARDIAC_CONDUCTION.v2026.1.Hs.gmt')

SEEDS       = [0, 1, 2]
PERCENTAGES = list(range(10, 100, 10))   # [10, 20, …, 90]


def load_gmt(path):
    with open(path) as f:
        lines = f.readlines()
    records = []
    for line in lines:
        fields = line.strip().split('\t')
        records.append(fields)
    gobp = pd.DataFrame(records)
    gobp.columns = range(gobp.shape[1])
    gobp = gobp.drop(columns=1)           # drop URL column
    gobp.columns = range(gobp.shape[1])
    gobp = gobp.set_index(0).T.reset_index(drop=True)
    return gobp


def main():
    gpdb    = pd.read_csv(GPDB_PATH)
    cardiac = load_gmt(GMT_PATH)

    ikzf1_genes  = gpdb['GP_IKZF1'].dropna().tolist()
    cardiac_genes = cardiac['REACTOME_CARDIAC_CONDUCTION'].dropna().tolist()
    n_ikzf1      = len(ikzf1_genes)
    n_cardiac    = len(cardiac_genes)

    print(f'GP_IKZF1 genes              : {n_ikzf1}')
    print(f'REACTOME_CARDIAC genes      : {n_cardiac}')
    print(f'Gene union size             : {len(set(ikzf1_genes) | set(cardiac_genes))}')
    print()

    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        df = pd.DataFrame({
            'GP_IKZF1': ikzf1_genes + [np.nan] * (n_cardiac - n_ikzf1),
            'REACTOME_CARDIAC_CONDUCTION': cardiac_genes,
        })

        for pct in PERCENTAGES:
            n_keep    = round(n_ikzf1 * pct / 100)
            n_replace = n_ikzf1 - n_keep

            sampled_ikzf1   = rng.choice(ikzf1_genes,   size=n_keep,    replace=False).tolist()
            sampled_cardiac = rng.choice(cardiac_genes,  size=n_replace, replace=False).tolist()

            mixed = sampled_ikzf1 + sampled_cardiac
            rng.shuffle(mixed)

            df[f'GP_IKZF1_{pct}'] = mixed + [np.nan] * (n_cardiac - len(mixed))

        out_path = os.path.join(ROOT_DIR, f'gpdb_noisy_seed{seed}.csv')
        df.to_csv(out_path, index=False)
        print(f'seed={seed}  columns={list(df.columns)}')
        print(f'  -> {out_path}')

    print('\nDone.')


if __name__ == '__main__':
    main()
