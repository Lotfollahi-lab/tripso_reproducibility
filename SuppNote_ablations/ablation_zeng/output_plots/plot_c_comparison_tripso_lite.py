"""(c) COMPARISON with tripso lite.

Three figures:

  c_f1_vs_lite.pdf
      Grouped bars of linear-probing F1 for the five (GP, cell-type) combos:
      main (avg. 3 seeds, DARK) vs tripso-lite (avg. 3 seeds, LIGHT shade of the
      same per-GP hue) vs tripso-mean (MID shade, HATCHED). Per-seed dots overlaid.

      tripso-mean is the nonlinearity ablation: the same trained 'main' gene
      encoder, but each per-GP transformer replaced by a masked mean over that
      GP's genes (gpMeanEval / TripsoMeanWrapper, no retraining). Produced by
      job_scripts/submit_gpmean_main.sh -> evaluations/linear_probing/main_gpmean/.

      CAVEAT: 'main' is a Global run, so its bar is cls(GLOBAL) while tripso-mean
      is mean(BASE) -- the gap mixes "no per-GP transformer" with "no Global
      stage". A clean cls-vs-mean pair would need cls(Base) embeddings for main,
      which are not generated here.

  c_f1_vs_nofreeze.pdf
      Same combos and style: tripso vs tripso no-freeze (global_training='finetune',
      Base unfrozen during the Global stage; dark shade, dotted hatch) vs tripso-lite.

  c_f1_main_vs_nofreeze.pdf
      The same without the tripso-lite bar: tripso (full colour) vs tripso no-freeze
      (full colour, dotted hatch).

  c_efficiency_vs_lite.pdf
      Three panels vs the number of GPs (1 / 5 / 20 / 38), main vs lite:
      model size (total params, M), training time (seconds / epoch), and peak
      GPU memory (GB). Runtime + memory are shown at matched 2-GPU hardware so
      the two variants are directly comparable. Read from
      evaluations/ablation_efficiency_summary.csv (produced by
      scripts/plots/plot_ablation_efficiency.py; peak memory is pulled offline
      from each run's wandb system stats).

      MEANS ONLY -- no error bars (see the comment in plot_efficiency). Group
      sizes vary by point and are not all seed replicates: at 38 GP a group is
      3 seeds, at 1 GP it is 5 different single-GP models, and every 2-GPU
      tripso point is a single run. n per point (n_runs) is in
      ablation_efficiency_summary.csv.

      Drawn small with large type/markers (EFF_FIGSIZE, FS_*, EFF_MS/EFF_LW).

Output: output_plots/c_f1_vs_lite.pdf, c_f1_vs_nofreeze.pdf, c_f1_main_vs_nofreeze.pdf,
        c_efficiency_vs_lite.pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from _plot_common import (
    COMBOS, GP_BASE_COLORS, ROOT_DIR, lighten, gp_short, load_f1,
    scatter_seeds, savefig,
)

SEEDS = [0, 1, 2]
LIGHT_FRAC = 0.55
MEAN_FRAC = 0.30      # tripso-mean sits between the dark and light shades
BAR_W = 0.38
BAR3_W = 0.27         # three bars per combo once tripso-mean is included
HATCH = '///'         # marks the mean-pooled (no per-GP transformer) arm
NOFREEZE_HATCH = '....'  # marks the no-freeze (Base unfrozen in Global) arm

# main vs lite line colours for the efficiency panel (dark vs light).
MAIN_C = '#1f4e79'
LITE_C = '#9ecae1'
XTICKS = [1, 5, 20, 38]

# Efficiency figure is reproduced small, so it is drawn with large type and
# large markers. Keep these in step if EFF_FIGSIZE changes.
EFF_FIGSIZE = (10.5, 3.4)
FS_SUPTITLE, FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND = 12.5, 11.5, 11, 10.5, 10
EFF_MS, EFF_LW = 7.5, 2.2


def plot_f1():
    x = np.arange(len(COMBOS))
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))

    # Three bars per combo: tripso (Global), tripso-lite, tripso-mean.
    offs = (-BAR3_W, 0.0, BAR3_W)

    have_mean = False
    for i, (gp, ct, _short) in enumerate(COMBOS):
        dark = GP_BASE_COLORS[gp]
        light = lighten(dark, LIGHT_FRAC)
        mid = lighten(dark, MEAN_FRAC)
        main_vals = [load_f1('main', s, gp, ct) for s in SEEDS]
        lite_vals = [load_f1('lite', s, gp, ct) for s in SEEDS]
        mean_vals = [load_f1('main_gpmean', s, gp, ct) for s in SEEDS]
        if any(v is not None for v in mean_vals):
            have_mean = True

        def _mean(v):
            p = [z for z in v if z is not None]
            return np.nanmean(p) if p else np.nan

        for off, vals, color, dotc, hatch in (
            (offs[0], main_vals, dark,  'k',    None),
            (offs[1], lite_vals, light, '0.35', None),
            (offs[2], mean_vals, mid,   '0.35', HATCH),
        ):
            ax.bar(x[i] + off, _mean(vals), BAR3_W, color=color, hatch=hatch,
                   edgecolor='white', linewidth=0.6)
            scatter_seeds(ax, x[i] + off, vals, dotc, rng)

    ax.set_xticks(x)
    ax.set_xticklabels([f'{gp_short(gp)}\n{short}' for gp, _ct, short in COMBOS], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('tripso vs tripso-lite vs tripso-mean: cell-state classification')
    legend = [
        Patch(facecolor='0.25', edgecolor='white', label='tripso (avg. 3 seeds)'),
        Patch(facecolor='0.72', edgecolor='white', label='tripso-lite (avg. 3 seeds)'),
        Patch(facecolor='0.50', hatch=HATCH, edgecolor='white',
              label='tripso-mean, Base (avg. 3 seeds)'),
    ]
    ax.legend(handles=legend, fontsize=8, loc='lower right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    if not have_mean:
        print('[note] no main_gpmean F1 yet — run job_scripts/submit_gpmean_main.sh')
    fig.tight_layout()
    savefig(fig, 'c_f1_vs_lite.pdf')
    plt.close(fig)


def plot_f1_nofreeze():
    """c_f1_vs_nofreeze.pdf: tripso vs tripso no-freeze vs tripso-lite, same combos/style.

    no_freeze = global_training='finetune': the Base (GP encoders) is unfrozen and updated
    during the Global stage. Both tripso and no-freeze bars are cls(GLOBAL), so this pair
    differs only in whether the Base was frozen.
    """
    x = np.arange(len(COMBOS))
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    offs = (-BAR3_W, 0.0, BAR3_W)

    for i, (gp, ct, _short) in enumerate(COMBOS):
        dark = GP_BASE_COLORS[gp]
        light = lighten(dark, LIGHT_FRAC)
        for off, run, color, dotc, hatch in (
            (offs[0], 'main',      dark,  'k',    None),
            (offs[1], 'no_freeze', dark,  'k',    NOFREEZE_HATCH),
            (offs[2], 'lite',      light, '0.35', None),
        ):
            vals = [load_f1(run, s, gp, ct) for s in SEEDS]
            present = [v for v in vals if v is not None]
            if len(present) < len(SEEDS):
                print(f'[warn] {run} {gp} {ct}: {len(present)}/{len(SEEDS)} seeds')
            ax.bar(x[i] + off, np.nanmean(present) if present else np.nan, BAR3_W,
                   color=color, hatch=hatch, edgecolor='white', linewidth=0.6)
            scatter_seeds(ax, x[i] + off, vals, dotc, rng)

    ax.set_xticks(x)
    ax.set_xticklabels([f'{gp_short(gp)}\n{short}' for gp, _ct, short in COMBOS], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('tripso vs tripso no-freeze vs tripso-lite: cell-state classification')
    legend = [
        Patch(facecolor='0.25', edgecolor='white', label='tripso (avg. 3 seeds)'),
        Patch(facecolor='0.25', hatch=NOFREEZE_HATCH, edgecolor='white',
              label='tripso no-freeze, Base unfrozen (avg. 3 seeds)'),
        Patch(facecolor='0.72', edgecolor='white', label='tripso-lite (avg. 3 seeds)'),
    ]
    # Below the axis: the no-freeze label is long and would sit on the MEIS1 bars.
    ax.legend(handles=legend, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.14),
              ncol=3, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    savefig(fig, 'c_f1_vs_nofreeze.pdf')
    plt.close(fig)


def plot_f1_main_vs_nofreeze():
    """c_f1_main_vs_nofreeze.pdf: tripso vs tripso no-freeze only (no lite bar).

    Same combos/colours as c_f1_vs_nofreeze.pdf: both bars in the full per-GP colour, the
    no-freeze bar with the dotted hatch. Per-seed dots overlaid.
    """
    x = np.arange(len(COMBOS))
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    offs = (-BAR_W / 2, BAR_W / 2)

    for i, (gp, ct, _short) in enumerate(COMBOS):
        dark = GP_BASE_COLORS[gp]
        for off, run, hatch in ((offs[0], 'main', None), (offs[1], 'no_freeze', NOFREEZE_HATCH)):
            vals = [load_f1(run, s, gp, ct) for s in SEEDS]
            present = [v for v in vals if v is not None]
            if len(present) < len(SEEDS):
                print(f'[warn] {run} {gp} {ct}: {len(present)}/{len(SEEDS)} seeds')
            ax.bar(x[i] + off, np.nanmean(present) if present else np.nan, BAR_W,
                   color=dark, hatch=hatch, edgecolor='white', linewidth=0.6)
            scatter_seeds(ax, x[i] + off, vals, 'k', rng)

    ax.set_xticks(x)
    ax.set_xticklabels([f'{gp_short(gp)}\n{short}' for gp, _ct, short in COMBOS], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score', fontsize=11)
    ax.tick_params(axis='y', labelsize=10)
    ax.set_title('tripso vs tripso no-freeze: cell-state classification', fontsize=12)
    legend = [
        Patch(facecolor='0.25', edgecolor='white', label='tripso (avg. 3 seeds)'),
        Patch(facecolor='0.25', hatch=NOFREEZE_HATCH, edgecolor='white',
              label='tripso no-freeze, Base unfrozen (avg. 3 seeds)'),
    ]
    ax.legend(handles=legend, fontsize=9.5, loc='upper center', bbox_to_anchor=(0.5, -0.14),
              ncol=2, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    savefig(fig, 'c_f1_main_vs_nofreeze.pdf')
    plt.close(fig)


def plot_efficiency():
    csv = os.path.join(ROOT_DIR, 'evaluations', 'ablation_efficiency_summary.csv')
    if not os.path.exists(csv):
        print(f'[skip] {csv} not found — run scripts/plots/plot_ablation_efficiency.py first.')
        return
    agg = pd.read_csv(csv)

    # Means only, no error bars. Most points are single runs (std = NaN), and of
    # the groups that do have replicates the spread is <1% of the mean except
    # peak memory. The replicates also differ by x position -- at 38 GP a group
    # is 3 SEEDS of one model, at 1 GP it is 5 DIFFERENT single-GP models -- so
    # an error bar would mix between-program spread with seed noise.
    # Group sizes are recorded in evaluations/ablation_efficiency_summary.csv
    # (n_runs).
    def series(variant, ycol):
        d = agg[agg['variant'] == variant].sort_values('n_gps')
        return d['n_gps'].values, d[ycol].values

    def style(ax, ylabel, title):
        ax.set_xscale('log'); ax.set_xticks(XTICKS); ax.set_xticklabels(XTICKS)
        ax.set_xlabel('Number of gene programs', fontsize=FS_LABEL)
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        ax.set_title(title, fontsize=FS_TITLE)
        ax.tick_params(labelsize=FS_TICK)
        ax.legend(fontsize=FS_LEGEND, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=EFF_FIGSIZE)

    # Panel 1: total parameters
    ax = axes[0]
    for variant, c in (('default', MAIN_C), ('lite', LITE_C)):
        xs, ys = series(variant, 'total_params_M_mean')
        lbl = 'tripso' if variant == 'default' else 'tripso-lite'
        ax.plot(xs, ys, marker='o', ms=EFF_MS, lw=EFF_LW, color=c, label=lbl)
    style(ax, 'Total parameters (M)', 'Model size')

    # Panel 2: raw seconds per epoch vs #GPs at matched 2-GPU hardware.
    # Both tripso and tripso-lite Base-only on 2 GPU, so times are directly
    # comparable across the whole 1/5/20/38 sweep. (The 4-GPU main sweep is not
    # shown here — mixing GPU counts on raw times is misleading.)
    ax = axes[1]
    for variant, c, lbl in (('default_2gpu', MAIN_C, 'tripso (2 GPU)'),
                            ('lite',         LITE_C, 'tripso-lite (2 GPU)')):
        xs, ys = series(variant, 'sec_per_epoch_mean')
        if len(xs):
            ax.plot(xs, ys, marker='o', ms=EFF_MS, lw=EFF_LW, color=c, label=lbl)
    style(ax, 'Seconds per epoch (raw)', 'Base training time per epoch (2 GPU)')

    # Panel 3: peak GPU memory vs #GPs at matched 2-GPU hardware. Read offline
    # from each run's wandb system stats (peak memoryAllocatedBytes, busiest GPU).
    ax = axes[2]
    for variant, c, lbl in (('default_2gpu', MAIN_C, 'tripso (2 GPU)'),
                            ('lite',         LITE_C, 'tripso-lite (2 GPU)')):
        xs, ys = series(variant, 'peak_gpu_mem_GB_mean')
        if len(xs):
            ax.plot(xs, ys, marker='o', ms=EFF_MS, lw=EFF_LW, color=c, label=lbl)
    style(ax, 'Peak GPU memory (GB)', 'Peak GPU memory (2 GPU)')

    fig.suptitle('tripso vs tripso-lite: efficiency across GP-count',
                 y=1.04, fontsize=FS_SUPTITLE)
    fig.tight_layout()
    savefig(fig, 'c_efficiency_vs_lite.pdf')
    plt.close(fig)


def main():
    plot_f1()
    plot_f1_nofreeze()
    plot_f1_main_vs_nofreeze()
    plot_efficiency()


if __name__ == '__main__':
    main()
