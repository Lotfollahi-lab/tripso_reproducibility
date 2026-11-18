"""(b) EFFECT OF NUMBER OF GPs.

Grouped bar plot of linear-probing F1 for the five (GP, cell-type) combos.
Within each combo, one bar per GP-count configuration, coloured lightest ->
darkest with MORE GPs (same per-GP hue as elsewhere):
    1 GP  <  5 GPs  <  20 GPs  <  30 GPs  <  38 GPs (main, all GPs)
For a GATA1 combo the 1-GP run is 1gp_GATA1, for TAL1 it is 1gp_TAL1, etc.
Per-seed F1 shown as scatter dots (main has 3 seeds; the rest are single-run).
Each x-tick shows the GP name, the class, and the #genes in that GP.

Output: output_plots/b_effect_of_num_gps.pdf
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from _plot_common import (
    COMBOS, GP_BASE_COLORS, shade_gradient, gp_short, n_genes, load_f1,
    scatter_seeds, savefig,
)

# (run-name template, seeds, legend label) ordered fewest -> most GPs.
LEVELS = [
    ('1gp',  [0],       '1 GP'),
    ('5gp',  [0],       '5 GPs'),
    ('20gp', [0],       '20 GPs'),
    ('30gp', [0],       '30 GPs'),
    ('main', [0, 1, 2], '38 GPs'),
]


def run_name(level_key: str, gp: str) -> str:
    """1gp -> the matching single-GP run; everything else is a shared run."""
    return f'1gp_{gp_short(gp)}' if level_key == '1gp' else level_key


def main():
    n_lev = len(LEVELS)
    x = np.arange(len(COMBOS))
    group_w = 0.86
    bar_w = group_w / n_lev
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(12, 4.8))

    for i, (gp, ct, _short) in enumerate(COMBOS):
        shades = shade_gradient(GP_BASE_COLORS[gp], n_lev)
        for j, (lvl, seeds, _lbl) in enumerate(LEVELS):
            run = run_name(lvl, gp)
            vals = [load_f1(run, s, gp, ct) for s in seeds]
            present = [v for v in vals if v is not None]
            mean = np.nanmean(present) if present else np.nan
            xpos = x[i] - group_w / 2 + bar_w * (j + 0.5)
            ax.bar(xpos, mean, bar_w, color=shades[j], edgecolor='white', linewidth=0.5)
            scatter_seeds(ax, xpos, vals, 'k', rng, jitter=bar_w * 0.25, s=18)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{gp_short(gp)}\n{short}\n({n_genes(gp)} genes)' for gp, _ct, short in COMBOS],
        fontsize=9,
    )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('Effect of the number of gene programs on cell-state classification')

    # Neutral grey gradient legend for the #GP levels (hue encodes the GP).
    grey = shade_gradient('#000000', n_lev, max_light=0.78)
    legend = [Patch(facecolor=grey[j], edgecolor='white', label=lbl)
              for j, (_k, _s, lbl) in enumerate(LEVELS)]
    ax.legend(handles=legend, fontsize=8, loc='lower right', frameon=False,
              title='# gene programs', title_fontsize=8, ncol=1)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'b_effect_of_num_gps.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
