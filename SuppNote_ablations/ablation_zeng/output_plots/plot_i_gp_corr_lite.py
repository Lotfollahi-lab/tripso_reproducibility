"""(i) GP-GP cosine similarity: two separate comparisons against main (frozen).

Emits TWO small figures, one per ablation, so each stands alone in a panel row:

  i_gp_corr_lite.pdf     main (frozen) vs Tripso-lite      -- ARCHITECTURE
  i_gp_corr_freeze.pdf   main (frozen) vs no_freeze        -- TRAINING

Each figure is [heatmap: main] [heatmap: variant] [mean off-diagonal bars], with
a shared -1..1 colour scale and one colorbar on the variant heatmap. All runs are
averaged over 3 seeds; the bar chart's error bars are the SD across those 3
seeds (n=3 for both bars in both figures).

Both figures are drawn small with large type (FIGSIZE, FS_*). The 38 GP tick
labels are not legible at this size, so they are off by default; set
SHOW_GP_LABELS = True to show them. GP order is in each run's gp_names.txt.

Data: evaluations/gp_corr_matrix/{main,no_freeze,lite}/seed_{0,1,2}/
      (corr_matrix.npy, gp_names.txt, mean_offdiag.txt)

Output: output_plots/i_gp_corr_lite.pdf, output_plots/i_gp_corr_freeze.pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from _plot_common import savefig  # sets pdf.fonttype = 42
from config import get_eval_dir   # scripts/config (paths identical to scripts_lite)

REFERENCE = ('main', 'Main (frozen)')

# (variant run, variant label, output basename, what the ablation changes)
COMPARISONS = [
    ('lite',      'Tripso Lite',        'i_gp_corr_lite.pdf',   'architecture'),
    ('no_freeze', 'No freeze (finetune)', 'i_gp_corr_freeze.pdf', 'training'),
]
SEEDS = [0, 1, 2]

# Grey shades for the bar chart -- reference darkest, variant lighter.
BAR_COLORS = {'main': '#4d4d4d', 'lite': '#808080', 'no_freeze': '#bfbfbf'}

# Short forms for the bar-chart x axis: the full legend labels overlap at two
# bars in a narrow panel.
BAR_LABELS = {'main': 'Main', 'lite': 'Lite', 'no_freeze': 'No\nfreeze'}

# Small figure, large type. Keep FS_* in step if FIGSIZE changes.
# Column 3 is a dedicated colorbar axes: letting seaborn steal space from the
# second heatmap made the two matrices render at different sizes, which defeats
# the point of putting them side by side.
FIGSIZE = (8.6, 3.1)
WIDTH_RATIOS = [1, 1, 0.055, 0.62]
FS_SUPTITLE, FS_TITLE, FS_LABEL, FS_TICK = 12.5, 11.5, 10.5, 10
SHOW_GP_LABELS = False    # 38 GPs cannot be legible at this figure size


def load_matrix(run, seed):
    d = get_eval_dir('gp_corr_matrix', run, seed)
    mat = np.load(os.path.join(d, 'corr_matrix.npy'))
    names_path = os.path.join(d, 'gp_names.txt')
    names = open(names_path).read().strip().split('\n') if os.path.exists(names_path) else None
    return mat, names


def avg_matrices(run, seeds):
    mats, gp_names = [], None
    for s in seeds:
        try:
            m, names = load_matrix(run, s)
            mats.append(m)
            gp_names = gp_names or names
        except FileNotFoundError:
            print(f'  [MISSING] {run}/seed_{s} — skipping')
    if not mats:
        return None, None, 0
    return np.mean(mats, axis=0), gp_names, len(mats)


def load_offdiag(runs):
    records = []
    for run in runs:
        for seed in SEEDS:
            txt = os.path.join(get_eval_dir('gp_corr_matrix', run, seed), 'mean_offdiag.txt')
            if os.path.exists(txt):
                records.append({'run': run, 'seed': seed,
                                'mean_offdiag': float(open(txt).read().strip())})
            else:
                print(f'  [MISSING] {txt}')
    return pd.DataFrame(records)


def draw_heatmap(ax, run, label, cbar_ax=None):
    mat, names, n_seeds = avg_matrices(run, SEEDS)
    if mat is None:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=FS_LABEL)
        ax.axis('off')
        if cbar_ax is not None:
            cbar_ax.axis('off')
        return
    short = [nm.replace('GP_', '') for nm in (names or [])] if SHOW_GP_LABELS else False
    sns.heatmap(
        mat, xticklabels=short, yticklabels=short,
        vmin=-1, vmax=1, center=0, cmap='RdBu_r', ax=ax, square=True,
        cbar=cbar_ax is not None, cbar_ax=cbar_ax,
    )
    if cbar_ax is not None:
        cbar_ax.tick_params(labelsize=FS_TICK)
        cbar_ax.set_ylabel('Cosine similarity', fontsize=FS_LABEL)
    ax.set_title(f'{label.replace(chr(10), " ")}\n(avg. {n_seeds} seeds)',
                 fontsize=FS_TITLE)
    if SHOW_GP_LABELS:
        ax.tick_params(axis='both', labelsize=3.5)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_offdiag_bars(ax, runs, labels):
    df = load_offdiag(runs)
    if df.empty:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=FS_LABEL)
        ax.axis('off')
        return
    order = [r for r in runs if r in df['run'].unique()]
    summary = (df.groupby('run')['mean_offdiag'].agg(['mean', 'std', 'count'])
               .reindex(order).reset_index())
    x = range(len(summary))
    ax.bar(x, summary['mean'], yerr=summary['std'], capsize=4,
           color=[BAR_COLORS[r] for r in summary['run']],
           edgecolor='white', linewidth=0.6,
           error_kw={'elinewidth': 1.0, 'ecolor': '0.25'})
    ax.set_xticks(list(x))
    ax.set_xticklabels([labels[r] for r in summary['run']], fontsize=FS_TICK)
    ax.set_xlim(-0.65, len(summary) - 0.35)
    ax.set_ylabel('Mean off-diagonal\ncosine similarity', fontsize=FS_LABEL)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.set_title('GP entanglement', fontsize=FS_TITLE)
    ax.spines[['top', 'right']].set_visible(False)
    # Value labels just above each error bar; extend ylim so they are not clipped.
    tops = summary['mean'] + summary['std'].fillna(0)
    pad = 0.04 * tops.max()
    for xi, (m, top) in enumerate(zip(summary['mean'], tops)):
        ax.text(xi, top + pad, f'{m:.3f}', ha='center', va='bottom',
                fontsize=FS_TICK - 1.5)
    ax.set_ylim(0, tops.max() * 1.25)
    for _, r in summary.iterrows():
        print(f'  {r["run"]:10s} mean_offdiag = {r["mean"]:.4f} '
              f'+/- {r["std"]:.4f} (n={int(r["count"])} seeds)')


def plot_comparison(variant_run, variant_label, outfile, changes):
    ref_run, ref_label = REFERENCE
    print(f'\n=== {outfile}: {ref_label} vs {variant_label} ({changes}) ===')

    fig, axes = plt.subplots(1, 4, figsize=FIGSIZE,
                             gridspec_kw={'width_ratios': WIDTH_RATIOS})

    draw_heatmap(axes[0], ref_run, ref_label)
    draw_heatmap(axes[1], variant_run, variant_label, cbar_ax=axes[2])
    draw_offdiag_bars(axes[3], [ref_run, variant_run], BAR_LABELS)

    fig.suptitle(f'GP-GP cosine similarity: {ref_label} vs {variant_label}',
                 fontsize=FS_SUPTITLE, y=1.06)
    fig.tight_layout()

    # square=True shrinks each heatmap inside its gridspec box, so the dedicated
    # colorbar axes ends up taller than the matrices it describes. Match it to
    # the variant heatmap's vertical extent after layout is final.
    hm = axes[1].get_position()
    cb = axes[2].get_position()
    axes[2].set_position([cb.x0, hm.y0, cb.width, hm.height])

    savefig(fig, outfile)
    plt.close(fig)


def main():
    for variant_run, variant_label, outfile, changes in COMPARISONS:
        plot_comparison(variant_run, variant_label, outfile, changes)


if __name__ == '__main__':
    main()
