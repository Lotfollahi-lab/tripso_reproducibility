"""Sinkhorn divergence panel grids.

Each panel is a bar chart (lightsteelblue / sandybrown source colours, fixed media
ordering, ST-HSC excluded, pdf.fonttype 42); the grids' rows and columns are
whichever two parameters are being compared.

Three figure sets:

  1. three_modes_eps_1e-3.pdf
        rows = gene program, cols = scale_cost arm (none / mean / shared_mean)
        All three arms at epsilon = 1e-3.

  2. eps_sweep_<gp>.pdf
        rows = epsilon (1e-3, 5e-3, 1e-2), cols = scale_cost arm
        The effect of epsilon at fixed cost scaling. Reading DOWN a column shows
        what epsilon does; reading ACROSS a row shows what rescaling does.

  3. relative_eps.pdf
        rows = gene program, cols = epsilon (0.05, 0.02, 0.01)
        Epsilon as a fraction of the mean cost, cost matrix untouched, so the
        values stay in the unscaled units. Reading across shows the approach to
        the plateau.

`--single_arm <arm> --single_epsilon <eps>` instead draws a single panel
(single_<arm>_eps_<eps>.pdf) for the `--sweep_gps` gene programs.

Bars are hatched where the cross term did not converge in all 50 bootstraps, and
each panel is captioned with how many media converged fully. Values are read
from the per-comparison CSVs under `individual_<gp>/`, not the compiled
`<gp>_sinkhorn.csv`, so figures can be drawn before the compile job has run.

Each panel keeps its own y-axis: the arms differ by ~60x in absolute value, so a
shared scale would flatten two of the three columns.
"""

import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

matplotlib.rcParams['pdf.fonttype'] = 42

PLOT_DIR = 'plots'

ROOT_PUBLISHED = 'output_bidir_reported'
ROOT_EPS_SWEEP = 'output_bidir_eps_sweep'
ROOT_RELATIVE = 'output_bidir_relative_eps'

ARMS = ['none', 'mean', 'shared_mean']
ARM_LABEL = {
    'none': 'none\n(unscaled)',
    'mean': "'mean'\n(per-geometry divisor)",
    'shared_mean': "'shared_mean'\n(one divisor)",
}

# Same source colours as the notebook.
SOURCE_COLOR = {'in vivo': 'lightsteelblue', 'in vitro': 'sandybrown'}

CONDITION_ORDER = ['FL', 'CB', 'PBM', 'ABM_+60y', 'Soluplus', 'SR1', 'UM171']


def load_root(gp, root):
    """Every per-comparison row for one gene program, notebook filters applied."""
    paths = sorted(glob.glob(os.path.join(root, f'individual_{gp}', '*.csv')))
    if not paths:
        return pd.DataFrame()

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    # drop ST-HSC, as the notebook does
    df = df[~df['query cells'].str.contains('ST-HSC')]
    df = df[df['n query cells'] > 50]

    df['source'] = np.where(
        df['query cells'].str.contains('LT-HSC'), 'in vivo', 'in vitro')

    df['condition'] = np.where(
        df['query cells'].str.contains('LT-HSC'),
        df['query cells'].str.replace('1_LT-HSC_', '', regex=False),
        df['query cells'].str.replace('HSPC_', '', regex=False))

    df['condition'] = pd.Categorical(
        df['condition'], categories=CONDITION_ORDER, ordered=True)
    df = df[df['condition'].notna()]
    df['gp'] = gp

    return df


def panel(ax, sub, show_xticks, show_ylabel):
    """One bar chart: divergence per medium, hatched where not converged."""
    sub = sub.sort_values('condition')
    conds = sub['condition'].astype(str).tolist()
    vals = sub['sinkhorn_divergence'].to_numpy()
    errs = sub['sinkhorn_divergence_std'].to_numpy()
    conv = sub['frac_converged_xy'].to_numpy()
    colors = [SOURCE_COLOR[s] for s in sub['source']]

    bars = ax.bar(np.arange(len(conds)), vals, yerr=errs, capsize=3,
                  color=colors, edgecolor='black', linewidth=0.6)

    for bar, frac in zip(bars, conv):
        if frac < 1.0:
            bar.set_hatch('///')

    top = float(np.nanmax(vals + np.nan_to_num(errs))) if len(vals) else 1.0
    ax.set_ylim(0, top * 1.18)

    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels(conds if show_xticks else [], rotation=90, fontsize=7)

    if show_ylabel:
        ax.set_ylabel('Sinkhorn divergence', fontsize=8)

    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    n_full = int((conv >= 1.0).sum())
    ax.set_title(f'{n_full}/{len(conv)} media converged',
                 fontsize=7, color='#444444')


def grid_figure(cell, row_vals, col_vals, row_labels, col_labels,
                suptitle, out_pdf, panel_w=3.5, panel_h=2.8):
    """Generic grid. `cell(row, col)` returns the DataFrame for one panel."""
    nrow, ncol = len(row_vals), len(col_vals)
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(panel_w * ncol, panel_h * nrow))

    for r, rv in enumerate(row_vals):
        for c, cv in enumerate(col_vals):
            ax = axes[r][c]
            sub = cell(rv, cv)
            if sub is None or sub.empty:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color='grey')
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ('top', 'right'):
                    ax.spines[spine].set_visible(False)
                continue

            panel(ax, sub, show_xticks=(r == nrow - 1), show_ylabel=(c == 0))

            if r == 0:
                ax.annotate(col_labels[cv], xy=(0.5, 1.28),
                            xycoords='axes fraction', ha='center', va='bottom',
                            fontsize=9, fontweight='bold')

        axes[r][0].annotate(
            row_labels[rv], xy=(-0.32, 0.5), xycoords='axes fraction',
            rotation=90, ha='right', va='center', fontsize=10,
            fontweight='bold')

    legend = [
        Patch(facecolor=SOURCE_COLOR['in vivo'], edgecolor='black',
              linewidth=0.6, label='in vivo'),
        Patch(facecolor=SOURCE_COLOR['in vitro'], edgecolor='black',
              linewidth=0.6, label='in vitro'),
        Patch(facecolor='white', edgecolor='black', linewidth=0.6, hatch='///',
              label='cross term not converged in every bootstrap'),
    ]
    fig.legend(handles=legend, loc='lower center', ncol=3, frameon=True,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(suptitle, fontsize=11, y=1.0)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.94))
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_pdf.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out_pdf}')


def eps_label(e):
    return f'epsilon = {e:g}'


def figure_published(gps):
    """Rows = gene program, cols = arm, at epsilon = 1e-3."""
    data = {gp: load_root(gp, ROOT_PUBLISHED) for gp in gps}
    present = [gp for gp in gps if not data[gp].empty]
    if not present:
        print(f'no data under {ROOT_PUBLISHED}')
        return

    def cell(gp, arm):
        d = data[gp]
        return d[(d['scale_cost'] == arm) & (np.isclose(d['epsilon'], 1e-3))]

    grid_figure(
        cell, present, ARMS,
        {gp: gp for gp in present}, ARM_LABEL,
        'Sinkhorn divergence from ABM 29-50y LT-HSC, by cost scaling\n'
        'epsilon = 1e-3; y-axis differs ~60x between columns',
        os.path.join(PLOT_DIR, 'three_modes_eps_1e-3.pdf'))


def figure_eps_sweep(gps, epsilons):
    """Rows = epsilon, cols = arm. One figure per gene program."""
    for gp in gps:
        frames = [load_root(gp, ROOT_PUBLISHED), load_root(gp, ROOT_EPS_SWEEP)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            print(f'no epsilon-sweep data for {gp}')
            continue
        d = pd.concat(frames, ignore_index=True)

        have = [e for e in epsilons
                if np.isclose(d['epsilon'].to_numpy()[:, None], e).any()]
        if not have:
            print(f'no requested epsilons present for {gp}')
            continue

        def cell(eps, arm, d=d):
            return d[(d['scale_cost'] == arm) & (np.isclose(d['epsilon'], eps))]

        grid_figure(
            cell, have, ARMS,
            {e: eps_label(e) for e in have}, ARM_LABEL,
            f'{gp}: effect of epsilon and cost scaling\n'
            'epsilon here is ABSOLUTE; mean cost is 62-83, so even 1e-2 is '
            '~1e-4 of the cost scale',
            os.path.join(PLOT_DIR, f'eps_sweep_{gp}.pdf'))


def figure_relative(gps, epsilons):
    """Rows = gene program, cols = epsilon, for the relative-epsilon run."""
    data = {gp: load_root(gp, ROOT_RELATIVE) for gp in gps}
    present = [gp for gp in gps if not data[gp].empty]
    if not present:
        print(f'no data under {ROOT_RELATIVE}')
        return

    have = [e for e in epsilons
            if any(np.isclose(data[gp]['epsilon'], e).any() for gp in present)]

    def cell(gp, eps):
        d = data[gp]
        return d[np.isclose(d['epsilon'], eps)]

    grid_figure(
        cell, present, have,
        {gp: gp for gp in present},
        {e: f'epsilon = {e:g} x mean cost' for e in have},
        'relative_epsilon="mean": epsilon as a fraction of the mean cost, '
        'cost matrix untouched\n'
        'values stay in the unscaled-cost units; all solves converged',
        os.path.join(PLOT_DIR, 'relative_eps.pdf'))


def figure_single(gps, arm, eps):
    """One panel per gene program, side by side, for a single (arm, epsilon)."""
    frames = {gp: pd.concat([load_root(gp, ROOT_PUBLISHED),
                             load_root(gp, ROOT_EPS_SWEEP)], ignore_index=True)
              for gp in gps}
    subs = {gp: frames[gp][(frames[gp]['scale_cost'] == arm)
                           & np.isclose(frames[gp]['epsilon'], eps)]
            for gp in gps if not frames[gp].empty}
    present = [gp for gp in gps if gp in subs and not subs[gp].empty]
    if not present:
        print(f'no data for {arm} at epsilon {eps:g}')
        return

    fig, axes = plt.subplots(1, len(present), squeeze=False,
                             figsize=(3.5 * len(present), 3.4))
    for c, gp in enumerate(present):
        ax = axes[0][c]
        panel(ax, subs[gp], show_xticks=True, show_ylabel=(c == 0))
        ax.set_title(f'{gp}\n{ax.get_title()}', fontsize=8)

    legend = [
        Patch(facecolor=SOURCE_COLOR['in vivo'], edgecolor='black',
              linewidth=0.6, label='in vivo'),
        Patch(facecolor=SOURCE_COLOR['in vitro'], edgecolor='black',
              linewidth=0.6, label='in vitro'),
    ]
    if any((subs[gp]['frac_converged_xy'] < 1.0).any() for gp in present):
        legend.append(Patch(facecolor='white', edgecolor='black',
                            linewidth=0.6, hatch='///',
                            label='cross term not converged in every bootstrap'))
    fig.legend(handles=legend, loc='upper center', ncol=len(legend),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle('Sinkhorn divergence from ABM 29-50y LT-HSC\n'
                 f'scale_cost = {arm}, epsilon = {eps:g}', fontsize=10)
    fig.tight_layout()
    out_pdf = os.path.join(PLOT_DIR, f'single_{arm}_eps_{eps:g}.pdf')
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_pdf.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out_pdf}')


def main():
    parser = argparse.ArgumentParser(
        description='Sinkhorn divergence panel grids.')
    parser.add_argument('--gps', type=str, nargs='+',
                        default=['PI3K', 'Hypoxia', 'cell_token'],
                        help='Gene programs for the epsilon = 1e-3 figure.')
    parser.add_argument('--sweep_gps', type=str, nargs='+',
                        default=['PI3K', 'Hypoxia'],
                        help='Gene programs for the two sweep figures.')
    parser.add_argument('--sweep_epsilons', type=float, nargs='+',
                        default=[1e-3, 5e-3, 1e-2])
    parser.add_argument('--relative_epsilons', type=float, nargs='+',
                        default=[0.05, 0.02, 0.01])
    parser.add_argument('--single_arm', type=str, default=None,
                        choices=ARMS,
                        help='Draw only one (arm, epsilon) figure and exit.')
    parser.add_argument('--single_epsilon', type=float, default=5e-3)
    args = parser.parse_args()

    os.makedirs(PLOT_DIR, exist_ok=True)

    if args.single_arm is not None:
        figure_single(args.sweep_gps, args.single_arm, args.single_epsilon)
        return

    figure_published(args.gps)
    figure_eps_sweep(args.sweep_gps, args.sweep_epsilons)
    figure_relative(args.sweep_gps, args.relative_epsilons)


if __name__ == '__main__':
    main()
