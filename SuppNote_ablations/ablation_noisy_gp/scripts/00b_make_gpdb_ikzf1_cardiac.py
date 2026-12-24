"""Build the gpdb files for the 'ikzf1_cardiac' arm of the noisy-GP ablation.

For each seed, gpdb_noisy_seed{seed}.csv is kept unchanged and ONE extra column
is appended:
  - GP_IKZF1_CARDIAC : ordered union of GP_IKZF1 (53) and
                       REACTOME_CARDIAC_CONDUCTION (130) -> 182 genes (NPR1 shared)

The gene universe is identical to the noisy_gp gpdb (the new GP only reuses
existing genes), so the 'noisy_gp' tokenization is reused as-is.

Outputs:
    10.2_ablation_noisy_gp/gpdb_ikzf1_cardiac_seed{seed}.csv

Usage:
    python scripts/00b_make_gpdb_ikzf1_cardiac.py
"""

import os

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEEDS       = [0, 1, 2]
PARENTS     = ['GP_IKZF1', 'REACTOME_CARDIAC_CONDUCTION']
COMBINED_GP = 'GP_IKZF1_CARDIAC'


def gene_union(df):
    genes = set()
    for col in df.columns:
        genes.update(df[col].dropna().values)
    return genes


def main():
    for seed in SEEDS:
        src = pd.read_csv(os.path.join(ROOT_DIR, f'gpdb_noisy_seed{seed}.csv'))

        genes_a = src[PARENTS[0]].dropna().tolist()
        genes_b = src[PARENTS[1]].dropna().tolist()
        # Ordered union: IKZF1 genes first, then cardiac genes not already present.
        seen   = set(genes_a)
        merged = genes_a + [g for g in genes_b if g not in seen]
        shared = sorted(set(genes_a) & set(genes_b))

        out = {c: src[c].dropna().tolist() for c in src.columns}
        out[COMBINED_GP] = merged
        n_rows = max(len(v) for v in out.values())
        out = {c: v + [np.nan] * (n_rows - len(v)) for c, v in out.items()}
        df = pd.DataFrame(out)

        # Original columns must be untouched, and the gene universe unchanged
        # (this is what makes reusing the noisy_gp tokenization valid).
        for c in src.columns:
            assert df[c].dropna().tolist() == src[c].dropna().tolist(), c
        assert gene_union(df) == gene_union(src)

        out_path = os.path.join(ROOT_DIR, f'gpdb_ikzf1_cardiac_seed{seed}.csv')
        df.to_csv(out_path, index=False)
        print(f'seed={seed}: {PARENTS[0]}={len(genes_a)}  {PARENTS[1]}={len(genes_b)}  '
              f'shared={shared}  {COMBINED_GP}={len(merged)}  n_GPs={df.shape[1]}')
        print(f'  -> {out_path}')

    print('\nDone.')


if __name__ == '__main__':
    main()
