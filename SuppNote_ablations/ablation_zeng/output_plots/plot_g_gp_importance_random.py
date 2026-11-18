"""(g) GP importance score — random-noise embedding ablation.

Two figures:

  g_importance_random_vs_vanilla_corr.pdf
      Three panels ("All cells", Early Erythroid, cDC): the seed-averaged
      (0/1/2) mean GP-importance obtained by setting the GP embedding to RANDOM
      noise vs setting it to ZERO. One point per GP, y=x reference, Pearson r +
      Spearman ρ. Drawn small with enlarged text/markers so it survives being
      shrunk in the final figure layout.
      (Same analysis as scripts/plots/plot_gp_importance_random_vs_vanilla_corr.py.)

  g_gp_importance_overlap_random_erythroid.pdf
      Top-K GP-overlap curve (main vs no_gata2) under the random ablation, for
      Early / Late Erythroid — the LINE PANEL ONLY (the top-5 text table is
      dropped). The overlap line is coloured with the erythroid/GATA1 hue from
      panel (a) (darkred); the chance baseline stays grey-dashed.

  g2_gp_importance_overlap_random_erythroid_differential.pdf
      Same curve, but GPs are ranked by DIFFERENTIAL importance (mean in the
      cell type − mean in all other cells) instead of the within-cell-type mean.

  g3_gp_importance_overlap_random_dc_differential.pdf
      The (g2) analysis for the IRF ablations: columns are pDC / cDC, rows are
      main vs no_irf1 (top) and main vs no_irf2 (bottom). IRF1 is the
      DC-relevant TF, so the DC cell types are the matched readout for dropping
      GP_IRF1, exactly as erythroid is for dropping GP_GATA2; the no_irf2 row is
      the sibling-TF comparison.

  g2_gp_importance_overlap_mask_erythroid_differential.pdf
  g3_gp_importance_overlap_mask_dc_differential.pdf
      (g2) and (g3) with the ZERO-embedding ablation (with_gp_ablation, the
      default importance) instead of the random one.

Runs in an env with scanpy/anndata (no tripso needed).

Output: output_plots/g_importance_random_vs_vanilla_corr.pdf
        output_plots/g_gp_importance_overlap_random_erythroid.pdf
        output_plots/g2_gp_importance_overlap_random_erythroid_differential.pdf
        output_plots/g3_gp_importance_overlap_random_dc_differential.pdf
        output_plots/g2_gp_importance_overlap_mask_erythroid_differential.pdf
        output_plots/g3_gp_importance_overlap_mask_dc_differential.pdf
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from _plot_common import ROOT_DIR, GP_BASE_COLORS, savefig

# Reuse the canonical importance helpers + the corr-script loaders.
sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts', 'plots'))
import plot_gp_importance as gpi                       # noqa: E402
import plot_gp_importance_random_vs_vanilla_corr as corr  # noqa: E402

RUN = 'main'
ERY_COLOR = GP_BASE_COLORS['GP_GATA1']   # darkred, matches panel (a)
# No canonical DC hue exists in GP_BASE_COLORS (it only covers the 5 eval GPs),
# so (g3) gets its own pair: purple for the no_IRF1 row, Okabe-Ito vermillion
# for the no_IRF2 row. Both are distinct from the four GP hues and from each
# other under the common CVD types.
DC_COLOR = '#6A3D9A'
DC_COLOR_2 = '#D55E00'

# Cell-type panels kept in the corr figure ('All cells' + these), in order.
CORR_LABELS = ['All cells', 'Early Erythroid', 'cDC']

# Compact panels: the figure is meant to be shrunk in the final layout, so the
# per-panel box is small while text/markers are scaled up to survive it.
CORR_PANEL_W = 3.0
CORR_PANEL_H = 3.1
FS_TITLE = 13      # suptitle
FS_SUBTITLE = 11   # per-panel title
FS_LABEL = 12      # axis labels
FS_TICK = 11
FS_LEGEND = 10
PT_SIZE = 34


# ── Figure 1: zero vs random embedding-ablation correlation ─────────────────
def plot_corr():
    os.chdir(ROOT_DIR)
    vanilla = corr._load_avg_vectors('with_gp_ablation')
    random_ = corr._load_avg_vectors('with_gp_ablation_rand')
    if vanilla is None or random_ is None:
        print('[skip] missing averaged importance data for corr figure.')
        return

    labels = [l for l in CORR_LABELS if l in vanilla and l in random_]
    n = len(labels)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    # Shared axes + figure-level labels: the axis names are long, so drawing
    # them once keeps the individual panels small without clipping the text.
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(CORR_PANEL_W * ncols, CORR_PANEL_H * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for idx, label in enumerate(labels):
        ax = axes[idx // ncols, idx % ncols]
        va, vr = vanilla[label], random_[label]
        shared = va.index.intersection(vr.index)
        x, y = va[shared].values, vr[shared].values
        if len(shared) >= 3:
            r, rp = pearsonr(x, y)
            rho, sp = spearmanr(x, y)
        else:
            r = rho = rp = sp = np.nan

        ax.scatter(x, y, s=PT_SIZE, alpha=0.7, edgecolor='none', color='#555555')
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        pad = 0.02 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], '--',
                color='gray', lw=1.2, label='y = x')

        ax.tick_params(labelsize=FS_TICK)
        ax.spines[['top', 'right']].set_visible(False)

        def _p(p):
            return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
        sub = (f'r = {r:.2f} ({_p(rp)})\nρ = {rho:.2f} ({_p(sp)})'
               if len(shared) >= 3 else 'n/a')
        ax.set_title(f'{label}  (n={len(shared)} GPs)\n{sub}', fontsize=FS_SUBTITLE)
        ax.legend(fontsize=FS_LEGEND, loc='upper left', frameon=False)

    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis('off')

    fig.supxlabel('Mean GP importance (set emb to 0)', fontsize=FS_LABEL)
    fig.supylabel('Mean GP importance (set emb to random)', fontsize=FS_LABEL)
    fig.suptitle('GP importance derived by setting GP embedding to 0 or random noise',
                 fontsize=FS_TITLE)
    fig.tight_layout()
    savefig(fig, 'g_importance_random_vs_vanilla_corr.pdf')
    plt.close(fig)


# ── Figure 2: top-K overlap line plot (random ablation), erythroid ──────────
def plot_overlap_random_erythroid():
    gpi.ABLATION_SUBDIR = 'with_gp_ablation_rand'
    cell_types = ['Early Erythroid', 'Late Erythroid']

    mean_vecs = {}
    for run in ('main', 'no_gata2'):
        adata = gpi.average_importance_across_seeds(run)
        for ct in cell_types:
            mean_vecs[(run, ct)] = (gpi.mean_importance_vector(adata, ct)
                                    if adata is not None else None)

    fig, axes = plt.subplots(1, len(cell_types), figsize=(5 * len(cell_types), 4),
                             squeeze=False)
    for col, ct in enumerate(cell_types):
        ax = axes[0, col]
        va = mean_vecs.get(('main', ct))
        vb = mean_vecs.get(('no_gata2', ct))
        if va is None or vb is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.axis('off')
            continue
        shared = va.index.intersection(vb.index)
        ax.plot(gpi.K_RANGE, gpi.top_k_overlap_fractions(va, vb), marker='o',
                color=ERY_COLOR, lw=2, label='Main vs No GATA2')
        ax.plot(gpi.K_RANGE, gpi.expected_overlap_fractions(len(shared)), '--',
                color='gray', label='Expected by chance')
        ax.set_xlabel('K (top-K GPs)')
        ax.set_ylabel('Fraction overlap')
        ax.set_title(ct)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('Top-K GP overlap — Erythroid (random embedding ablation)', fontsize=12)
    fig.tight_layout()
    savefig(fig, 'g_gp_importance_overlap_random_erythroid.pdf')
    plt.close(fig)


# ── Figures 3–4 (g2, g3): same overlap, but ranked by DIFFERENTIAL importance ─
# Instead of the within-cell-type mean, rank GPs by how much MORE important they
# are in the cell type than in all other cells (mean_in - mean_out), via
# gpi.differential_importance_vector. Answers: does the cell-state-SPECIFIC GP
# ranking agree between main and the GP-dropout run under the random ablation?
#
# (g2) drops GP_GATA2 and reads out on erythroid; (g3) drops GP_IRF1 and reads
# out on the DC types — the same question for the matched TF/lineage pair.

_AVG_CACHE = {}


def _avg_importance(run):
    """gpi.average_importance_across_seeds, cached per (run, ablation subdir).

    Each call reads 3 seeds x 3 splits off disk and 'main' is needed by every
    differential panel, so without this the same h5ads are re-read per figure.
    """
    key = (run, gpi.ABLATION_SUBDIR)
    if key not in _AVG_CACHE:
        _AVG_CACHE[key] = gpi.average_importance_across_seeds(run)
    return _AVG_CACHE[key]


ABLATION_LABEL = {'with_gp_ablation_rand': 'random emb',
                  'with_gp_ablation': 'zero emb'}

# g2/g3 are placed at ~4 cm per panel in the final figure, so panels are drawn
# small with large text, thick lines and big markers, and a single shared legend.
DIFF_PANEL_W = 2.6
DIFF_PANEL_H = 2.3
DIFF_FS_TITLE = 13     # suptitle
DIFF_FS_SUBTITLE = 12  # column (cell-type) titles
DIFF_FS_LABEL = 12
DIFF_FS_TICK = 11
DIFF_FS_LEGEND = 11
DIFF_LW = 2.5
DIFF_MS = 6


def _plot_overlap_differential(cell_types, rows, lineage, out_name,
                               subdir='with_gp_ablation_rand'):
    """Top-K differential-importance overlap vs 'main', one panel per cell type.

    `cell_types` are the COLUMNS; `rows` is a list of (run, label, colour), one
    GP-dropout run per ROW. Axes are shared, so the x label is drawn on the
    bottom row and the y label on the left column only. The y label names the
    row's comparison ("Overlap vs No IRF1"), so a row is never identified by
    colour alone; one legend below the figure covers all panels.
    """
    gpi.ABLATION_SUBDIR = subdir

    runs = ['main'] + [r for r, _, _ in rows]
    diff_vecs = {}
    for run in runs:
        adata = _avg_importance(run)
        for ct in cell_types:
            diff_vecs[(run, ct)] = (gpi.differential_importance_vector(adata, ct)
                                    if adata is not None else None)

    nrows, ncols = len(rows), len(cell_types)
    # Fixed extra height for suptitle / column titles / x label, so a 1-row
    # figure (g2) keeps the same plot-area height as each row of g3.
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(DIFF_PANEL_W * ncols, DIFF_PANEL_H * nrows + 0.9),
                             sharex=True, sharey=True, squeeze=False)

    handles = {}
    for row, (run_b, label_b, color) in enumerate(rows):
        for col, ct in enumerate(cell_types):
            ax = axes[row, col]
            va = diff_vecs.get(('main', ct))
            vb = diff_vecs.get((run_b, ct))
            if va is None or vb is None:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=DIFF_FS_LABEL)
                ax.axis('off')
                continue
            shared = va.index.intersection(vb.index)
            ln, = ax.plot(gpi.K_RANGE, gpi.top_k_overlap_fractions(va, vb), marker='o',
                          ms=DIFF_MS, color=color, lw=DIFF_LW, label=f'Main vs {label_b}')
            ch, = ax.plot(gpi.K_RANGE, gpi.expected_overlap_fractions(len(shared)), '--',
                          color='gray', lw=DIFF_LW * 0.8, label='Chance')
            handles.setdefault(ln.get_label(), ln)
            handles.setdefault(ch.get_label(), ch)
            if row == nrows - 1:
                ax.set_xlabel('Top-K GPs', fontsize=DIFF_FS_LABEL)
            if col == 0:
                ax.set_ylabel(f'Overlap vs\n{label_b}' if nrows > 1 else 'Fraction overlap',
                              fontsize=DIFF_FS_LABEL)
            if row == 0:
                ax.set_title(ct, fontsize=DIFF_FS_SUBTITLE)
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_xticks([1, 5, 10, 15])
            ax.tick_params(labelsize=DIFF_FS_TICK, width=1.0, length=4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_linewidth(1.0)

    # Chance last in the legend, after the per-row comparisons.
    order = [k for k in handles if k != 'Chance'] + ['Chance']
    fig.legend([handles[k] for k in order], order, fontsize=DIFF_FS_LEGEND,
               loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(order),
               frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.suptitle(f'{lineage}, differential importance ({ABLATION_LABEL[subdir]})',
                 fontsize=DIFF_FS_TITLE)
    fig.tight_layout()
    savefig(fig, out_name)
    plt.close(fig)


def plot_overlap_erythroid_differential(subdir='with_gp_ablation_rand', tag='random'):
    _plot_overlap_differential(
        cell_types=['Early Erythroid', 'Late Erythroid'],
        rows=[('no_gata2', 'No GATA2', ERY_COLOR)],
        lineage='Erythroid',
        out_name=f'g2_gp_importance_overlap_{tag}_erythroid_differential.pdf',
        subdir=subdir)


def plot_overlap_dc_differential(subdir='with_gp_ablation_rand', tag='random'):
    _plot_overlap_differential(
        cell_types=['pDC', 'cDC'],
        rows=[('no_irf1', 'No IRF1', DC_COLOR),
              ('no_irf2', 'No IRF2', DC_COLOR_2)],
        lineage='DC',
        out_name=f'g3_gp_importance_overlap_{tag}_dc_differential.pdf',
        subdir=subdir)


def plot_overlap_mask_differential():
    plot_overlap_erythroid_differential('with_gp_ablation', 'mask')
    plot_overlap_dc_differential('with_gp_ablation', 'mask')


def main():
    plot_corr()
    plot_overlap_random_erythroid()
    plot_overlap_erythroid_differential()
    plot_overlap_dc_differential()
    plot_overlap_mask_differential()


if __name__ == '__main__':
    main()
