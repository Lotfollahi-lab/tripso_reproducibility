"""(n) GP importance vs GP size — zero and random embedding ablations.

One point per GP. x = GP size (number of member genes in the gpdb), y = the
seed-averaged (0/1/2) mean GP-importance across ALL cells, for the main run.
Two vertically stacked panels (shared axes), named as in panel (g):
    - 'Set emb to 0'      : GP embedding zeroed    (with_gp_ablation)
    - 'Set emb to random' : GP embedding replaced by noise (with_gp_ablation_rand)
Each panel gets a Spearman ρ (importance vs size), testing whether bigger GPs
are systematically scored as more/less important.

Reuses the corr loaders (which already seed-average and reduce to per-GP mean
importance); GP size comes from _plot_common.n_genes (the gpdb).

Runs in an env with scanpy/anndata (no tripso needed).

Output: output_plots/n_gp_importance_vs_size.pdf
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from _plot_common import ROOT_DIR, n_genes, savefig

# Reuse the seed-averaging per-GP mean-importance loaders from panel (g).
sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts', 'plots'))
import plot_gp_importance_random_vs_vanilla_corr as corr  # noqa: E402

RUN = 'main'
LABEL = 'All cells'          # global mean importance per GP

VANILLA_C = '#2C3E50'        # dark slate — GP embedding set to 0
RANDOM_C = '#E08214'         # orange — GP embedding set to random noise

# Compact panels: the figure is meant to be shrunk in the final layout, so the
# per-panel box is small while text/markers are scaled up to survive it.
PANEL_W = 3.4
PANEL_H = 3.4
FS_TITLE = 13      # suptitle
FS_SUBTITLE = 11   # per-panel title
FS_LABEL = 12      # axis labels
FS_TICK = 11
PT_SIZE = 34


def _series_vs_size(vecs):
    """(sizes, importances, gp_names) for GPs present in `vecs[LABEL]` with a size."""
    ser = vecs[LABEL]
    sizes, imps, names = [], [], []
    for gp in ser.index:
        try:
            sz = n_genes(gp)
        except Exception:
            continue
        if sz <= 0:
            continue
        sizes.append(sz)
        imps.append(float(ser[gp]))
        names.append(gp)
    return np.array(sizes), np.array(imps), names


def main():
    os.chdir(ROOT_DIR)
    vanilla = corr._load_avg_vectors('with_gp_ablation')
    random_ = corr._load_avg_vectors('with_gp_ablation_rand')
    if vanilla is None or random_ is None or LABEL not in vanilla or LABEL not in random_:
        print('[skip] missing averaged importance data for the size scatter.')
        return

    def _rho(x, y):
        return spearmanr(x, y)[0] if len(x) >= 3 else np.nan

    # Panel names match the wording used in panel (g) for the same two ablations.
    panels = [
        ('Set emb to 0',      VANILLA_C, _series_vs_size(vanilla)),
        ('Set emb to random', RANDOM_C,  _series_vs_size(random_)),
    ]

    # Shared axes + figure-level labels: drawing each axis name once keeps the
    # individual panels small without the long labels clipping into each other.
    fig, axes = plt.subplots(2, 1, figsize=(PANEL_W, PANEL_H * 2),
                             sharex=True, sharey=True)
    for ax, (name, color, (x, y, _)) in zip(axes, panels):
        ax.scatter(x, y, s=PT_SIZE, alpha=0.8, edgecolor='white', linewidths=0.6,
                   color=color, zorder=3)
        ax.set_title(f'{name}  (ρ = {_rho(x, y):.2f}, n = {len(x)})',
                     fontsize=FS_SUBTITLE)
        ax.tick_params(labelsize=FS_TICK)
        ax.spines[['top', 'right']].set_visible(False)

    fig.supxlabel('GP size (number of member genes)', fontsize=FS_LABEL)
    fig.supylabel('Mean GP importance (all cells)', fontsize=FS_LABEL)
    fig.suptitle('GP importance vs GP size\nmain run (avg. seeds 0/1/2)',
                 fontsize=FS_TITLE)
    fig.tight_layout()
    savefig(fig, 'n_gp_importance_vs_size.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
