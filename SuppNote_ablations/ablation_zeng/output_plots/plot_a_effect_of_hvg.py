"""(a) EFFECT OF HVG.

Grouped bar plot of linear-probing F1 for five (GP, cell-type) combos:
    GATA1 -> Early Erythroid, GATA1 -> Late Erythroid,
    TAL1 / HOXA9 / MEIS1 -> HSC MPP.
Three bars per combo, in the GP's hue shaded darkest -> lightest:
    main      (GP genes + HVG, avg. 3 seeds)   — darkest
    no_hvg    (GP genes only, single run)       — mid
    hvg_only  (HVG-only vocab, single run)      — lightest
Per-seed F1 shown as scatter dots.

Note: main/no_hvg are probed on Global-model embeddings; hvg_only is a Base-only
run, so its bar is probed on Base embeddings.

Output: output_plots/a_effect_of_hvg.pdf
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from _plot_common import (
    COMBOS, GP_BASE_COLORS, shade_gradient, gp_short, n_genes, n_genes_in_hvg,
    load_f1, scatter_seeds, savefig,
)

# (run, seeds, legend label, dot colour) ordered darkest -> lightest.
CONDS = [
    ('main',     [0, 1, 2], 'Main (GP + HVG)',    'k'),
    ('no_hvg',   [0],       'No HVG (GP only)',   '0.35'),
    ('hvg_only', [0],       'HVG only',           '0.5'),
]


def main():
    n = len(CONDS)
    x = np.arange(len(COMBOS))
    group_w = 0.82
    bar_w = group_w / n
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(10, 4.7))

    for i, (gp, ct, _short) in enumerate(COMBOS):
        # 3 shades of the GP hue, lightest -> darkest; assign darkest to 'main'.
        shades = shade_gradient(GP_BASE_COLORS[gp], n)  # [light, mid, dark]
        for j, (run, seeds, _lbl, dot_c) in enumerate(CONDS):
            color = shades[n - 1 - j]  # j=0 (main) -> darkest
            vals = [load_f1(run, s, gp, ct) for s in seeds]
            present = [v for v in vals if v is not None]
            mean = np.nanmean(present) if present else np.nan
            xpos = x[i] - group_w / 2 + bar_w * (j + 0.5)
            ax.bar(xpos, mean, bar_w, color=color, edgecolor='white', linewidth=0.6)
            scatter_seeds(ax, xpos, vals, dot_c, rng, jitter=bar_w * 0.22, s=22)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{short}\n{gp_short(gp)}\n({n_genes(gp)}) / ({n_genes_in_hvg(gp)})'
         for gp, _ct, short in COMBOS],
        fontsize=9,
    )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('Effect of HVG on cell-state classification')

    # Neutral grey legend matching the darkest->lightest ordering.
    grey = shade_gradient('#000000', n, max_light=0.78)  # [light, mid, dark]
    legend = [Patch(facecolor=grey[n - 1 - j], edgecolor='white', label=lbl)
              for j, (_r, _s, lbl, _c) in enumerate(CONDS)]
    ax.legend(handles=legend, fontsize=8, loc='lower right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'a_effect_of_hvg.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
