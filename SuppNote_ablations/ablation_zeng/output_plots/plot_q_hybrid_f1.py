"""(q) Clean vs hybrid GP: does GATA1 ∪ RUNX1 ∪ IKZF1 keep cell-state F1?

Two class ticks, two bars each:
    Early Erythroid : GP_GATA1 (clean, filled)  vs  GP_GATA1_RUNX1_IKZF1 (mixed, hollow)
    Pro-B           : GP_IKZF1 (clean, filled)  vs  GP_GATA1_RUNX1_IKZF1 (mixed, hollow)
Each pair is coloured by the lineage of its class (GATA1 dark red, IKZF1 navy).
The total number of member genes of each GP (from gpdb_5gp_hybrid.csv) is written
inside each bar and in the legend.
All four bars come from the SAME model (run '5gp_hybrid': the 5 eval GPs plus the
hybrid GP, Base, seeds 0-2). Bar = mean F1; dots = per-seed values.

Reads: evaluations/linear_probing/5gp_hybrid/seed_{0,1,2}/{gp}/metrics.json

Outputs: output_plots/q_hybrid_f1.pdf, output_plots/q_hybrid_f1.csv
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from _plot_common import GP_BASE_COLORS, OUT_DIR, load_f1, savefig
from config import HYBRID_GPDB_PATH

RUN = '5gp_hybrid'
SEEDS = [0, 1, 2]
HYBRID_GP = 'GP_GATA1_RUNX1_IKZF1'
BAR_W = 0.36

# (class label, cell_type, clean GP)
GROUPS = [
    ('Early Erythroid', 'Early Erythroid', 'GP_GATA1'),
    ('Pro-B',           'Pro-B',           'GP_IKZF1'),
]


def n_genes(gp: str) -> int:
    """Total member genes of a GP in the 5gp_hybrid gpdb (parents + hybrid)."""
    return int(pd.read_csv(HYBRID_GPDB_PATH)[gp].dropna().shape[0])


def main():
    n = {gp: n_genes(gp) for gp in ['GP_GATA1', 'GP_IKZF1', HYBRID_GP]}
    print('genes per GP: ' + ', '.join(f'{gp}={k}' for gp, k in n.items()))
    rows = [dict(cell_type=ct, gp=gp, kind=kind, seed=s, f1=load_f1(RUN, s, gp, ct))
            for _lab, ct, clean in GROUPS
            for gp, kind in [(clean, 'clean'), (HYBRID_GP, 'mixed')]
            for s in SEEDS]
    df = pd.DataFrame(rows)
    if df['f1'].isna().any():
        raise FileNotFoundError('missing F1 values:\n' + df[df['f1'].isna()].to_string())
    df.to_csv(os.path.join(OUT_DIR, 'q_hybrid_f1.csv'), index=False)
    print(df.groupby(['cell_type', 'kind'])['f1'].agg(['mean', 'std']).round(3).to_string())

    rng = np.random.default_rng(0)
    x = np.arange(len(GROUPS))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for i, (_lab, ct, clean) in enumerate(GROUPS):
        c = GP_BASE_COLORS[clean]
        for dx, gp, kind in [(-BAR_W / 2, clean, 'clean'), (BAR_W / 2, HYBRID_GP, 'mixed')]:
            v = df[(df['cell_type'] == ct) & (df['kind'] == kind)]['f1'].to_numpy()
            if kind == 'clean':
                ax.bar(x[i] + dx, v.mean(), BAR_W, color=c, edgecolor=c, linewidth=1.2)
            else:
                ax.bar(x[i] + dx, v.mean(), BAR_W, facecolor='white', edgecolor=c, linewidth=1.8)
            # Total GP size, written inside the bar near its base.
            ax.text(x[i] + dx, 0.03, f'{n[gp]}\ngenes', ha='center', va='bottom', fontsize=8,
                    fontweight='bold', color='white' if kind == 'clean' else c)
            # White dots vanish on the filled bar; use black-edged dots there.
            ax.scatter(x[i] + dx + rng.uniform(-0.05, 0.05, size=len(v)), v, s=22, zorder=6,
                       color='white' if kind == 'clean' else c,
                       edgecolors='black' if kind == 'clean' else 'white', linewidths=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in GROUPS], fontsize=10)
    for tick, (_lab, _ct, clean) in zip(ax.get_xticklabels(), GROUPS):
        tick.set_color(GP_BASE_COLORS[clean])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('Clean vs hybrid GP: cell-state classification\n'
                 '(same model, mean of 3 seeds)', fontsize=10)
    legend = [
        Patch(facecolor=GP_BASE_COLORS['GP_GATA1'], edgecolor=GP_BASE_COLORS['GP_GATA1'], label=f'GATA1 GP ({n["GP_GATA1"]} genes)'),
        Patch(facecolor=GP_BASE_COLORS['GP_IKZF1'], edgecolor=GP_BASE_COLORS['GP_IKZF1'], label=f'IKZF1 GP ({n["GP_IKZF1"]} genes)'),
        Patch(facecolor='white', edgecolor='0.3', linewidth=1.5, label=f'GATA1+RUNX1+IKZF1 GP ({n[HYBRID_GP]} genes)'),
    ]
    ax.legend(handles=legend, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1),
              ncol=2, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'q_hybrid_f1.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
