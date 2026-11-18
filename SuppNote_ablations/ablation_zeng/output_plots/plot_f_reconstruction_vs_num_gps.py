"""(f) Reconstruction accuracy vs. number of GPs.

Global-model validation Pearson correlation (last epoch) as a function of the
number of gene programs (1 / 5 / 20 / 38). Only the default (global) model is
plotted — lite has no global stage. Values from
evaluations/ablation_efficiency_summary.csv (produced by
scripts/plots/plot_ablation_efficiency.py).

Output: output_plots/f_reconstruction_vs_num_gps.pdf
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from _plot_common import ROOT_DIR, savefig

XTICKS = [1, 5, 20, 38]
LINE_C = '#404040'   # dark gray


def main():
    csv = os.path.join(ROOT_DIR, 'evaluations', 'ablation_efficiency_summary.csv')
    if not os.path.exists(csv):
        print(f'[skip] {csv} not found — run scripts/plots/plot_ablation_efficiency.py first.')
        return
    agg = pd.read_csv(csv)
    d = agg[agg['variant'] == 'default'].sort_values('n_gps')

    x = d['n_gps'].values
    y = d['val_pearson_mean'].values

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(x, y, marker='o', color=LINE_C, lw=2, ms=7)
    ax.set_xscale('log')
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XTICKS)
    ax.set_xlabel('Number of gene programs')
    ax.set_ylabel('Validation Pearson correlation\n(reconstruction, last epoch)')
    ax.set_title('Reconstruction accuracy vs. number of GPs')
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'f_reconstruction_vs_num_gps.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
