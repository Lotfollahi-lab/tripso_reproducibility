"""Correlate RANDOM-embedding vs VANILLA GP-importance for the main run.

For the main training run, GP-importance .X is averaged across seeds 0/1/2
(exactly as the seed-averaged columns in plot_gp_importance.py), separately for
the random-embedding ablation (with_gp_ablation_rand) and the vanilla learned-
embedding ablation (with_gp_ablation).

For each cell type (and an "All cells" panel) we take the mean GP-importance
per GP, then compare random vs vanilla:
    - scatter (one point per GP), vanilla on x, random on y, y=x reference line
    - Pearson r  on the mean-importance values
    - Spearman ρ on the mean-importance ranks

Data source:
    evaluations/gp_importance/main/seed_{0,1,2}/with_gp_ablation/{split}_set.h5ad
    evaluations/gp_importance/main/seed_{0,1,2}/with_gp_ablation_rand/{split}_set.h5ad

Outputs -> evaluations/plots/random/gp_importance_random_vs_vanilla_corr.pdf
           evaluations/plots/random/gp_importance_random_vs_vanilla_corr.csv

Usage:
    python scripts/plots/plot_gp_importance_random_vs_vanilla_corr.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import ROOT_DIR

sys.path.insert(0, os.path.dirname(__file__))
import plot_gp_importance as gpi
from plot_gp_importance import CELL_TYPE_COL, average_importance_across_seeds, mean_importance_vector

RUN = 'main'
# Cell types shown as scatter panels, plus a global ("All cells") panel.
CELL_TYPES = ['Early Erythroid', 'Late Erythroid', 'pDC', 'cDC']


def _global_mean_vector(adata):
    """Mean GP-importance per GP across ALL cells. Series(GP_name -> mean)."""
    x = adata.X
    if hasattr(x, 'toarray'):
        x = x.toarray()
    return pd.Series(np.asarray(x).mean(axis=0), index=adata.var_names)


def _load_avg_vectors(subdir):
    """Seed-averaged main-run vectors under the given ablation subdir.

    Returns dict label -> Series(GP -> mean importance), including 'All cells'
    and each available cell type.
    """
    gpi.ABLATION_SUBDIR = subdir
    adata = average_importance_across_seeds(RUN)
    if adata is None:
        return None
    vecs = {'All cells': _global_mean_vector(adata)}
    for ct in CELL_TYPES:
        v = mean_importance_vector(adata, ct)
        if v is not None:
            vecs[ct] = v
        else:
            print(f'  [warn] cell type "{ct}" not found — skipping.')
    return vecs


def main():
    os.chdir(ROOT_DIR)
    out_dir = os.path.join(ROOT_DIR, 'evaluations', 'plots', 'random')
    os.makedirs(out_dir, exist_ok=True)

    vanilla = _load_avg_vectors('with_gp_ablation')
    random_ = _load_avg_vectors('with_gp_ablation_rand')
    if vanilla is None or random_ is None:
        print('[error] Missing averaged data for one of the versions.')
        return

    # Panels present in both versions, in a stable order (All cells first).
    labels = [l for l in ['All cells'] + CELL_TYPES if l in vanilla and l in random_]

    n = len(labels)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows),
                             squeeze=False)

    corr_rows = []
    for idx, label in enumerate(labels):
        ax = axes[idx // ncols, idx % ncols]
        va = vanilla[label]   # vanilla
        vr = random_[label]   # random
        shared = va.index.intersection(vr.index)
        x = va[shared].values
        y = vr[shared].values

        if len(shared) >= 3:
            r, rp = pearsonr(x, y)
            rho, sp = spearmanr(x, y)
        else:
            r = rho = rp = sp = np.nan

        ax.scatter(x, y, s=18, alpha=0.7, edgecolor='none')
        # y = x reference line spanning the data range.
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        pad = 0.02 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                linestyle='--', color='gray', linewidth=1, label='y = x')

        # Label the top-5 GPs by RANDOM importance.
        top5 = vr[shared].sort_values(ascending=False).head(5).index
        for gp in top5:
            ax.annotate(gp, (va[gp], vr[gp]), fontsize=7,
                        xytext=(3, 3), textcoords='offset points')
        ax.scatter(va[top5].values, vr[top5].values, s=28, facecolor='none',
                   edgecolor='crimson', linewidth=1.0, zorder=3)
        ax.set_xlabel('Vanilla mean GP importance')
        ax.set_ylabel('Random mean GP importance')

        def _p(p):
            return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
        subtitle = (f'r = {r:.2f} ({_p(rp)})\nρ = {rho:.2f} ({_p(sp)})'
                    if len(shared) >= 3 else 'n/a')
        ax.set_title(f'{label}  (n={len(shared)} GPs)\n{subtitle}', fontsize=10)
        ax.legend(fontsize=8, loc='upper left')

        corr_rows.append({
            'cell_type': label, 'n_gps': len(shared),
            'pearson_r': r, 'pearson_p': rp,
            'spearman_rho': rho, 'spearman_p': sp,
        })

    # Hide any unused axes.
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis('off')

    fig.suptitle('GP importance — Random vs Vanilla embeddings '
                 '(main run, avg. seeds 0/1/2)', fontsize=12, y=1.0)
    plt.tight_layout()
    out_pdf = os.path.join(out_dir, 'gp_importance_random_vs_vanilla_corr.pdf')
    fig.savefig(out_pdf, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_pdf}')

    out_csv = os.path.join(out_dir, 'gp_importance_random_vs_vanilla_corr.csv')
    pd.DataFrame(corr_rows).to_csv(out_csv, index=False)
    print(f'Saved -> {out_csv}')


if __name__ == '__main__':
    main()
