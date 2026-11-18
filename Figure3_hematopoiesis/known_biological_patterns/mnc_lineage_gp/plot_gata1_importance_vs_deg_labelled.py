"""GP_GATA1 importance-vs-DEG panel (BFU-E/CFU-E vs MK).

A single labelled panel derived from plot_importance_vs_deg.py: only
GP_GATA1 on the BFU-E/CFU-E vs MK contrast, with two threshold regions marked by dotted
lines and a faint tint, and only the genes inside those regions labelled.

    x = Delta gene importance (BFU-E/CFU-E - MK), seed-averaged over run_1/2/3
    y = pseudobulk DESeq2 log2FoldChange (BFU-E/CFU-E vs MK)

Sign convention is query - ref throughout, so positive = erythroid, negative = MK.

The two regions, both defined on absolute values:

    region 1  |LFC| > 1.0  and  |Delta importance| > 0.05   the unambiguous drivers
    region 2  |LFC| < 1.0  and  |Delta importance| > 0.05   the SSR1-like genes

Both definitions are sign-agnostic, so the tint follows them literally: region 1 covers
all four corners and region 2 the band between the LFC lines, leaving only the central
low-importance strip untinted. That the *populated* region-1 corners are the concordant
ones is a property of this dataset rather than of the definition -- the only three genes
whose importance and LFC disagree in sign (GSTP1, GNAS, PRDX5) all sit at |LFC| < 1 and
so land in region 2.

Every gene in either region is labelled; the genes in BOLD_GENES are set in bold italic
and the rest in plain, smaller type, so the highlighted genes are visibly a subset of the
region rather than a hand-picked list. Region genes are filled when their pseudobulk DE is
significant and hollow when it is not, which separates "small but real effect" (e.g.
SSR1) from "simply not differentially expressed".

Reads the table plot_importance_vs_deg.py already wrote, so this script is pure
matplotlib -- no tripso, no geneformer, no h5ad reads. Re-run the parent script first
if the importances or the DEG table change.

Usage:
    python plot_gata1_importance_vs_deg_labelled.py

Outputs:
    plots/gata1_bfue_vs_mk_importance_vs_deg_labelled.pdf
    plots/gata1_bfue_vs_mk_importance_vs_deg_labelled.png
    tables/gata1_bfue_vs_mk_regions.csv    per-gene region assignment
"""

import os
import sys

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr

import config

matplotlib.rcParams['pdf.fonttype'] = 42  # editable text in vector output
matplotlib.rcParams['ps.fonttype'] = 42

try:
    from adjustText import adjust_text
    HAVE_ADJUSTTEXT = True
except ImportError:  # labels are cosmetic; still emit the plot without them
    HAVE_ADJUSTTEXT = False

GP = 'GP_GATA1'
CONTRAST = 'bfue_vs_mk'

# ------------------------------------------------------------------------ thresholds

LFC_THRESHOLD = 1.0
IMP_THRESHOLD = 0.05

# Region genes are drawn hollow when their pseudobulk DE is not significant, so that a
# "modest LFC" driven by plain non-significance is not read as a small real effect.
# Applies to the coloured region genes only; the grey background stays filled.
LFC_PADJ_THRESHOLD = 0.05

REGION_1 = 'high_lfc_high_importance'
REGION_2 = 'low_lfc_high_importance'
REGION_OTHER = 'other'

# ---------------------------------------------------------------------------- labels

# Bold italic: the highlighted genes, each with a literature claim attached.
# Everything else inside a region gets a plain, smaller label.
BOLD_GENES = ['KLF1', 'GP1BB', 'ITGA2B', 'PF4', 'GP9', 'SLC25A37', 'YBX1']

BOLD_FONTSIZE = 8
PLAIN_FONTSIZE = 6
ADJUST_TIME_LIM = 90        # seconds spent placing the ~35 labels

# ----------------------------------------------------------------------------- style

FIGSIZE = (7.5, 7.0)
COLOR_REGION_1 = config.GP_COLORS[GP]   # #8B0000, the GATA1 dark red
COLOR_REGION_2 = '#2A9D8F'              # teal, distinct from the GP ramp
COLOR_OTHER = '#C4C4C4'
COLOR_THRESHOLD = '#6E6E6E'
TINT_ALPHA = 0.06
AXIS_MARGIN = 0.08                      # fraction of the data range, per side


def assign_regions(df):
    """Label every gene with the region it falls in, on absolute thresholds."""
    strong_imp = df['importance_diff'].abs() > IMP_THRESHOLD
    big_lfc = df['lfc'].abs() > LFC_THRESHOLD

    region = pd.Series(REGION_OTHER, index=df.index)
    region[strong_imp & big_lfc] = REGION_1
    region[strong_imp & ~big_lfc] = REGION_2

    out = df.copy()
    out['region'] = region
    out['labelled'] = out['region'] != REGION_OTHER
    out['emphasised'] = out['gene'].isin(BOLD_GENES)
    # NaN padj (DESeq2 independent filtering) compares False, i.e. counts as not
    # significant and is drawn hollow -- the conservative reading.
    out['lfc_significant'] = out['lfc_padj'] < LFC_PADJ_THRESHOLD
    return out


def load_table():
    """The per-gene table written by plot_importance_vs_deg.py."""
    path = config.table_csv(GP, CONTRAST)
    if not os.path.exists(path):
        sys.exit(f'missing {path}\n'
                 f'run: python plot_importance_vs_deg.py {GP} {CONTRAST}')
    df = pd.read_csv(path, index_col='ensembl_id')
    return assign_regions(df)


def axis_limits(df):
    """Padded data limits, fixed up front so the tint rectangles can use them."""
    def pad(values):
        lo, hi = values.min(), values.max()
        margin = (hi - lo) * AXIS_MARGIN
        return lo - margin, hi + margin

    return pad(df['importance_diff']), pad(df['lfc'])


def draw_regions(ax, xlim, ylim):
    """Tint both regions and mark the four thresholds with dotted lines.

    Drawn from the padded axis limits rather than from the data, so the tint reaches the
    spines. Region 1 is all four |LFC| > threshold corners and region 2 the two flanks of
    the band between them; the central |Delta importance| < threshold strip stays white.
    """
    (xmin, xmax), (ymin, ymax) = xlim, ylim
    x_bands = [(xmin, -IMP_THRESHOLD), (IMP_THRESHOLD, xmax)]

    rects = [(x0, y0, x1, y1, COLOR_REGION_1)
             for x0, x1 in x_bands
             for y0, y1 in [(LFC_THRESHOLD, ymax), (ymin, -LFC_THRESHOLD)]]
    rects += [(x0, -LFC_THRESHOLD, x1, LFC_THRESHOLD, COLOR_REGION_2)
              for x0, x1 in x_bands]

    for x0, y0, x1, y1, color in rects:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color,
                               edgecolor='none', alpha=TINT_ALPHA, zorder=0))

    for x in (-IMP_THRESHOLD, IMP_THRESHOLD):
        ax.axvline(x, color=COLOR_THRESHOLD, lw=0.8, ls=':', zorder=1)
    for y in (-LFC_THRESHOLD, LFC_THRESHOLD):
        ax.axhline(y, color=COLOR_THRESHOLD, lw=0.8, ls=':', zorder=1)


def draw(df):
    c = config.CONTRASTS[CONTRAST]
    fig, ax = plt.subplots(figsize=FIGSIZE)

    r, p = pearsonr(df['importance_diff'], df['lfc'])

    xlim, ylim = axis_limits(df)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    draw_regions(ax, xlim, ylim)

    counts = {}
    # Background genes stay uniformly filled; only the region genes are split by DE
    # significance, so the marker style carries meaning exactly where it is being read.
    other = df[df['region'] == REGION_OTHER]
    counts[REGION_OTHER] = len(other)
    ax.scatter(other['importance_diff'], other['lfc'], s=22, alpha=0.85,
               edgecolor='none', color=COLOR_OTHER, zorder=3)

    for region, color, z in [(REGION_1, COLOR_REGION_1, 4), (REGION_2, COLOR_REGION_2, 5)]:
        sub = df[df['region'] == region]
        counts[region] = len(sub)
        sig = sub[sub['lfc_significant']]
        ax.scatter(sig['importance_diff'], sig['lfc'], s=34, alpha=0.85,
                   edgecolor='none', color=color, zorder=z)
        nonsig = sub[~sub['lfc_significant']]
        ax.scatter(nonsig['importance_diff'], nonsig['lfc'], s=34, alpha=0.95,
                   facecolor='none', edgecolor=color, linewidths=1.1, zorder=z)

    texts = []
    for _, row in df[df['labelled']].iterrows():
        bold = row['emphasised']
        texts.append(ax.text(
            row['importance_diff'], row['lfc'], str(row['gene']),
            fontsize=BOLD_FONTSIZE if bold else PLAIN_FONTSIZE,
            color='black', zorder=6,
            fontstyle='italic' if bold else 'normal',
            fontweight='bold' if bold else 'normal',
        ))
    if texts and HAVE_ADJUSTTEXT:
        adjust_text(
            texts, ax=ax,
            arrowprops=dict(arrowstyle='-', color='grey', lw=0.4, alpha=0.7),
            expand=(1.2, 1.4),
            force_text=(0.4, 0.6),
            force_static=(0.3, 0.4),
            time_lim=ADJUST_TIME_LIM,
        )

    # The region definitions live in the legend rather than in callouts pinned to the
    # corners: region 1 occupies several corners, which a single callout would misread.
    handles = [
        Line2D([], [], marker='o', ls='none', ms=6, color=COLOR_REGION_1,
               label=f'|LFC| > {LFC_THRESHOLD:g} and |$\\Delta$importance| > '
                     f'{IMP_THRESHOLD:g}  (n = {counts[REGION_1]})'),
        Line2D([], [], marker='o', ls='none', ms=6, color=COLOR_REGION_2,
               label=f'|LFC| < {LFC_THRESHOLD:g} and |$\\Delta$importance| > '
                     f'{IMP_THRESHOLD:g}  (n = {counts[REGION_2]})'),
        Line2D([], [], marker='o', ls='none', ms=6, color=COLOR_OTHER,
               label=f'other {GP.replace("GP_", "")} GP genes  '
                     f'(n = {counts[REGION_OTHER]})'),
        Line2D([], [], marker='o', ls='none', ms=6, color='#4A4A4A',
               label=f'DE padj < {LFC_PADJ_THRESHOLD:g}'),
        Line2D([], [], marker='o', ls='none', ms=6, mfc='none', mec='#4A4A4A',
               mew=1.1, color='none',
               label=f'DE padj $\\geq$ {LFC_PADJ_THRESHOLD:g}'),
    ]
    # Lower right: the one corner of this panel with no genes in it, so the frame cannot
    # cover a point or a label.
    ax.legend(handles=handles, loc='lower right', fontsize=7, frameon=True,
              framealpha=0.95, edgecolor='#DDDDDD', handletextpad=0.4,
              borderpad=0.6).set_zorder(7)

    ax.set_xlabel(f'$\\Delta$ gene importance ({c["query_label"]} − {c["ref_label"]})')
    ax.set_ylabel(f'log2 fold-change ({c["query_label"]} vs {c["ref_label"]})')
    ax.set_title(f'{GP.replace("GP_", "")} GP: {config.contrast_title(CONTRAST)}\n'
                 f'Pearson r = {r:.2f}  (p = {p:.1e}, n = {len(df)})', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    return fig, r, p


def main():
    os.makedirs(config.PLOT_DIR, exist_ok=True)
    os.makedirs(config.TABLE_DIR, exist_ok=True)

    df = load_table()

    absent = set(BOLD_GENES) - set(df['gene'])
    if absent:
        # Not fatal: the panel is still correct, but a highlighted gene that is not
        # in the GP is worth shouting about rather than silently dropping.
        print(f'[warn] not in the {GP} table, so unlabelled: {sorted(absent)}')
    outside = sorted(df.loc[df['emphasised'] & ~df['labelled'], 'gene'])
    if outside:
        # Same: an emphasised gene that falls outside both regions would be labelled by
        # neither branch, which would silently drop it from the figure.
        print(f'[warn] emphasised but outside both regions: {outside}')

    out_csv = os.path.join(config.TABLE_DIR, 'gata1_bfue_vs_mk_regions.csv')
    df.to_csv(out_csv)

    fig, r, p = draw(df)
    stem = os.path.join(config.PLOT_DIR, 'gata1_bfue_vs_mk_importance_vs_deg_labelled')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig)

    for region in (REGION_1, REGION_2):
        sub = df[df['region'] == region]
        genes = sorted(sub['gene'])
        hollow = sorted(sub.loc[~sub['lfc_significant'], 'gene'])
        print(f'{region}: n={len(genes)}\n  {", ".join(genes)}')
        print(f'  hollow (DE padj >= {LFC_PADJ_THRESHOLD:g}): '
              f'{", ".join(hollow) if hollow else "none"}')
    print(f'\nn={len(df)}  Pearson r={r:.3f}  p={p:.2e}')
    print(f'  -> {out_csv}\n  -> {stem}.pdf\n  -> {stem}.png')


if __name__ == '__main__':
    main()
