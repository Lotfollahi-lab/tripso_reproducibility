"""Compute GP-GP cosine similarity matrix from Lite base-model test embeddings.

Same logic as ``scripts/06_gp_corr_matrix.py`` but reads embeddings from the Lite
base model (``output_base/embeddings/test_set``) and writes under
``evaluations/gp_corr_matrix/{run}/``.

For each cell, cosine_similarity(GP_i, GP_j) is computed; x[i,j] = mean over all
test cells. The mean off-diagonal value summarises cross-GP entanglement.
(Only meaningful for runs with >1 GP — the single-GP ``lite_1gp_*`` runs have no
off-diagonal.)

Usage:
    python scripts_lite/06_gp_corr_matrix_lite.py --run lite      --seed 0
    python scripts_lite/06_gp_corr_matrix_lite.py --run lite_20gp --seed 0

Outputs:
    evaluations/gp_corr_matrix/{run}/seed_{s}/gp_names.txt
    evaluations/gp_corr_matrix/{run}/seed_{s}/corr_matrix.npy  (N_GP x N_GP float32)
    evaluations/gp_corr_matrix/{run}/seed_{s}/mean_offdiag.txt
"""

import argparse
import os
import sys

import numpy as np
from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    LITE_RUNS,
    get_lite_model_dir, get_eval_dir,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='lite', choices=list(LITE_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed
    if seed not in LITE_RUNS[run_name]['seeds']:
        raise ValueError(f"Seed {seed} not valid for run '{run_name}'. "
                         f"Valid: {LITE_RUNS[run_name]['seeds']}")

    lite_dir = get_lite_model_dir(run_name, seed)
    test_ds = load_from_disk(os.path.join(lite_dir, 'embeddings', 'test_set'))

    # Identify GP columns in the dataset
    gp_cols = sorted([c for c in test_ds.column_names if c.startswith('GP_') and ('prop_genes' not in c)])
    n_gp = len(gp_cols)
    print(f'\n=== GP correlation matrix | Lite | run={run_name} | seed={seed} ===')
    print(f'  GPs: {n_gp}  |  cells: {len(test_ds)}')

    # Stack all GP embeddings: shape (N_cells, N_GP, emb_dim)
    emb = np.stack([np.array(test_ds[gp]) for gp in gp_cols], axis=1)  # (N, N_GP, D)
    N, n_gp, D = emb.shape

    # Normalise all GP embeddings at once, then all pairwise cosine sims in one einsum
    norms = np.linalg.norm(emb, axis=2, keepdims=True) + 1e-8  # (N, n_gp, 1)
    emb_norm = (emb / norms).astype(np.float32)                 # (N, n_gp, D)
    corr_matrix = np.einsum('nid,njd->ij', emb_norm, emb_norm) / N  # (n_gp, n_gp)

    # Mean off-diagonal: exclude diagonal (self-similarity = 1.0)
    mask = ~np.eye(n_gp, dtype=bool)
    mean_offdiag = float(corr_matrix[mask].mean())

    print(f'  Mean off-diagonal cosine similarity: {mean_offdiag:.4f}')

    out_dir = get_eval_dir('gp_corr_matrix', run_name, seed)
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, 'corr_matrix.npy'), corr_matrix)

    with open(os.path.join(out_dir, 'gp_names.txt'), 'w') as f:
        f.write('\n'.join(gp_cols))

    with open(os.path.join(out_dir, 'mean_offdiag.txt'), 'w') as f:
        f.write(f'{mean_offdiag:.6f}\n')

    print(f'  Saved -> {out_dir}')


if __name__ == '__main__':
    main()
