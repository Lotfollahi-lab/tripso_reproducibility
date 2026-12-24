"""Pairwise gene-programme (GP) overlap heatmap for the Zeng multi-TF gpdb.

Reads the wide gpdb CSV (one column per GP, member gene IDs down the rows,
ragged columns padded with empty cells) and draws an *asymmetric* overlap
matrix:

    x[i, j] = number of genes of GP i that are also in GP j   (the annotation)
    colour  = x[i, j] / |GP i|                                 (row-normalised)

Row i therefore reads "of GP i's genes, what fraction is contained in each
other GP", and is 1.0 (dark) on the diagonal by construction. The matrix is
deliberately not symmetric: a small GP can be almost fully contained in a big
one without the converse being true.

Saved as PDF with pdf.fonttype = 42 so the text stays editable in Illustrator /
Inkscape.

Usage
-----
    python plot_gp_overlap_heatmap.py                      # defaults below
    python plot_gp_overlap_heatmap.py --order cluster      # group similar GPs
    python plot_gp_overlap_heatmap.py --no-annot --cell-size 0.18   # compact
    python plot_gp_overlap_heatmap.py --gps GP_GATA1 GP_TAL1 WNT    # subset
"""

import argparse
import os

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType -> editable text in PDF
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['svg.fonttype'] = 'none'

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_GPDB = os.path.join(HERE, 'gpdb_multi_tf.csv')
DEFAULT_OUT = os.path.join(HERE, 'output_plots', 'gp_overlap_heatmap.pdf')


# ── Data ─────────────────────────────────────────────────────────────────────
def load_gp_sets(path):
    """{GP name -> set of member gene IDs}, preserving column order."""
    # utf-8-sig: some gpdb CSVs were written from Excel and carry a BOM.
    gpdb = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    gp_sets = {}
    for col in gpdb.columns:
        genes = gpdb[col].dropna().str.strip()
        genes = {g for g in genes if g}
        if genes:
            gp_sets[col] = genes
        else:
            print(f'  ! skipping empty GP: {col}')
    return gp_sets


def overlap_matrices(gp_sets, labels):
    """counts[i, j] = |GP i ∩ GP j|;  frac[i, j] = counts[i, j] / |GP i|."""
    n = len(labels)
    counts = np.zeros((n, n), dtype=int)
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            counts[i, j] = len(gp_sets[li] & gp_sets[lj])
    sizes = np.array([len(gp_sets[l]) for l in labels], dtype=float)
    frac = counts / sizes[:, None]          # row-normalised
    return counts, frac, sizes.astype(int)


def overlap_stats(counts, frac):
    """Mean/median overlap over the off-diagonal cells (both directions).

    Reported on the same two scales as the heatmap: the row-normalised
    fraction (colour) and the raw shared-gene count (annotation).
    """
    n = counts.shape[0]
    off = ~np.eye(n, dtype=bool)
    if n < 2:
        return None
    f, c = frac[off], counts[off]
    return {
        'mean_frac': float(f.mean()), 'median_frac': float(np.median(f)),
        'mean_count': float(c.mean()), 'median_count': float(np.median(c)),
        'n_pairs': int(off.sum()),
    }


def stats_line(stats):
    """One-line summary used both on stdout and as the figure subtitle."""
    return (f'off-diagonal overlap: mean {stats["mean_frac"]:.3f}, '
            f'median {stats["median_frac"]:.3f} of GP i '
            f'(mean {stats["mean_count"]:.1f} / median '
            f'{stats["median_count"]:.0f} shared genes) '
            f'over {stats["n_pairs"]} ordered GP pairs')


def cluster_order(gp_sets, labels):
    """Reorder labels by hierarchical clustering on Jaccard distance."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    n = len(labels)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = gp_sets[labels[i]], gp_sets[labels[j]]
            jac = len(si & sj) / len(si | sj) if (si | sj) else 0.0
            dist[i, j] = dist[j, i] = 1.0 - jac
    order = leaves_list(linkage(squareform(dist, checks=False), method='average'))
    return [labels[k] for k in order]


# ── Plot ─────────────────────────────────────────────────────────────────────
def plot_overlap(counts, frac, labels, sizes, out_path, *, cell_size=0.26,
                 annot=True, tick_fs=10, annot_fs=8, title=None, subtitle=None,
                 cmap='Blues', vmax=1.0):
    n = len(labels)
    # Tick labels carry the GP size so the row denominator is always visible.
    tick_labels = [f'{l.replace("GP_", "")} ({s})' for l, s in zip(labels, sizes)]

    side = n * cell_size
    fig, ax = plt.subplots(figsize=(side + 3.2, side + 2.2))

    im = ax.imshow(frac, cmap=cmap, vmin=0.0, vmax=vmax,
                   interpolation='nearest', aspect='equal')

    # Thin white separators between cells (recessive; no heavy grid).
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.5)
    ax.tick_params(which='minor', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(tick_labels, fontsize=tick_fs)
    ax.tick_params(axis='both', which='major', length=2, pad=2)
    ax.xaxis.set_ticks_position('bottom')

    if annot:
        for i in range(n):
            for j in range(n):
                c = counts[i, j]
                if c == 0:
                    continue    # leave empty cells blank - less ink, easier to scan
                # Flip the label to white once the fill is dark enough.
                colour = 'white' if frac[i, j] > 0.55 * vmax else '#1a1a1a'
                ax.text(j, i, str(c), ha='center', va='center',
                        fontsize=annot_fs, color=colour)

    ax.set_xlabel('GP $j$  (genes counted against this programme)',
                  fontsize=tick_fs + 2, labelpad=8)
    ax.set_ylabel('GP $i$  (row = this programme\'s gene set)',
                  fontsize=tick_fs + 2, labelpad=8)
    if subtitle:
        # Sits just above the matrix; the title (if any) is padded clear of it.
        ax.annotate(subtitle, xy=(0.5, 1.0), xycoords='axes fraction',
                    xytext=(0, 6), textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=tick_fs, color='#4d4d4d')
    if title:
        ax.set_title(title, fontsize=tick_fs + 3,
                     pad=12 + (tick_fs + 6 if subtitle else 0))

    cbar = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02, shrink=0.7)
    cbar.set_label('Fraction of GP $i$ genes that are in GP $j$\n'
                   '(cell number = gene count)', fontsize=tick_fs + 1)
    cbar.ax.tick_params(labelsize=tick_fs)
    cbar.outline.set_visible(False)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out_path}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gpdb', default=DEFAULT_GPDB, help='wide gpdb CSV')
    p.add_argument('--out', default=DEFAULT_OUT, help='output PDF path')
    p.add_argument('--gps', nargs='+', default=None,
                   help='subset of GP column names to plot (default: all)')
    p.add_argument('--order', choices=['file', 'size', 'cluster'], default='file',
                   help='row/column order (default: as in the CSV)')
    p.add_argument('--cell-size', type=float, default=0.26,
                   help='inches per matrix cell (default: 0.26)')
    p.add_argument('--no-annot', dest='annot', action='store_false',
                   help='drop the per-cell gene counts (for a very small figure)')
    p.add_argument('--tick-fontsize', type=float, default=10)
    p.add_argument('--annot-fontsize', type=float, default=8)
    p.add_argument('--vmax', type=float, default=1.0,
                   help='colour saturates at this fraction (default 1.0; lower '
                        'it, e.g. 0.3, to bring out the faint off-diagonal)')
    p.add_argument('--title', default='Pairwise gene-programme overlap')
    p.add_argument('--no-stats-subtitle', dest='stats_subtitle',
                   action='store_false',
                   help='keep the mean/median overlap off the figure '
                        '(it is still printed to stdout)')
    args = p.parse_args()

    print(f'Reading {args.gpdb}')
    gp_sets = load_gp_sets(args.gpdb)

    labels = list(gp_sets)
    if args.gps:
        missing = [g for g in args.gps if g not in gp_sets]
        if missing:
            raise SystemExit(f'GP(s) not in {args.gpdb}: {missing}')
        labels = list(args.gps)
        gp_sets = {l: gp_sets[l] for l in labels}

    if args.order == 'size':
        labels.sort(key=lambda l: -len(gp_sets[l]))
    elif args.order == 'cluster':
        labels = cluster_order(gp_sets, labels)

    counts, frac, sizes = overlap_matrices(gp_sets, labels)
    print(f'{len(labels)} GPs, {len(set().union(*gp_sets.values()))} unique genes; '
          f'sizes {sizes.min()}-{sizes.max()}')

    stats = overlap_stats(counts, frac)
    subtitle = None
    if stats is not None:
        print(stats_line(stats).capitalize())
        if args.stats_subtitle:
            subtitle = stats_line(stats)

    plot_overlap(counts, frac, labels, sizes, args.out,
                 cell_size=args.cell_size, annot=args.annot,
                 tick_fs=args.tick_fontsize, annot_fs=args.annot_fontsize,
                 title=args.title, subtitle=subtitle, vmax=args.vmax)


if __name__ == '__main__':
    main()
