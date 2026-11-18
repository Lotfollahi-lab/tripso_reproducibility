"""(e) (gene, GP) importance vs. injecting noise into a GP.

Pro-B linear-probing F1 across IKZF1 noise levels, from the noisy-GP ablation
(../10.2_ablation_noisy_gp). Left -> right = clean -> noisy:
    GP_IKZF1 (100%) -> GP_IKZF1_90 -> ... -> GP_IKZF1_10
The fully-scrambled 0% control (REACTOME_CARDIAC_CONDUCTION) is intentionally
excluded. Bars are rosybrown; per-seed F1 shown as dots.

Output: output_plots/e_noise_ablation_proB.pdf
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from _plot_common import savefig

NOISY_ROOT = 'tripso_reproducibility/10.2_ablation_noisy_gp'
RUN_NAME = 'noisy_gp'
SEEDS = [0, 1, 2]
CELL_TYPE = 'Pro-B'
BAR_COLOR = 'rosybrown'

# Cleanest -> noisiest; the 0% (cardiac) control is intentionally excluded.
CONDITIONS = ['GP_IKZF1'] + [f'GP_IKZF1_{p}' for p in range(90, 0, -10)]
XLABELS = ['100%'] + [f'{p}%' for p in range(90, 0, -10)]


def load_f1(seed, gp):
    path = os.path.join(NOISY_ROOT, 'evaluations', 'linear_probing', RUN_NAME,
                        f'seed_{seed}', gp, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)['per_class_f1'].get(CELL_TYPE)


def main():
    x = np.arange(len(CONDITIONS))
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(9, 4.2))

    for i, gp in enumerate(CONDITIONS):
        vals = [load_f1(s, gp) for s in SEEDS]
        present = [v for v in vals if v is not None]
        ax.bar(x[i], np.nanmean(present) if present else np.nan, 0.7,
               color=BAR_COLOR, edgecolor='white', linewidth=0.6)
        if present:
            dx = rng.uniform(-0.09, 0.09, size=len(present))
            ax.scatter(x[i] + dx, present, color='#5b3a37', s=24, zorder=6,
                       edgecolors='white', linewidths=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(XLABELS, fontsize=9)
    ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel('IKZF1 gene fraction retained in GP_IKZF1')
    ax.set_ylabel(f'Linear-probing F1 score ({CELL_TYPE})')
    ax.set_title(f'{CELL_TYPE} classification vs. GP noise injection')
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'e_noise_ablation_proB.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
