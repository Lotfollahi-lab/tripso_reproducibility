"""Sankey/alluvial of how the GPfinder gene programs merge and split as K changes.

One column of stacked programs per K, with ribbons whose thickness is the number of genes
shared between a program at K and a program at the next K in the grid. Ribbons are split
and coloured by the gene's REFERENCE program -- the silhouette-selected clustering the run
actually produced -- so a reference program can be followed left to right as it merges
(low K) or splits (high K). Column order is barycentre-sorted to keep the ribbons readable;
every column contains all n filtered genes, so ribbon widths are directly comparable within
and across columns.

Reads the ``REVISIONS_tripso_hparam/gene_emb`` GPfinder arms (``geneformer_trainable`` by
default).

How a column is obtained, per condition:

1. The anchor run's gene-gene similarity matrix is rebuilt by replicating, verbatim, the
   preprocessing in ``02_run_clustering.py`` (load attention, drop ``cls``, filter genes on
   attention sparsity/variance, ``corr -> (corr + 1) / 2``).
2. The reference column (K = the run's own K) is the saved
   ``attention_simple/gpdb_clusters_corr.csv``, so the reference programs appear exactly as
   the run saved them rather than being re-derived.
3. Every other column is spectral-clustered from that same matrix at fixed K, with the run's
   own seed, and written to ``gpfinder_sankey/`` so ``--plot`` can redraw without touching
   the attention h5ads.

Both ``geneformer_trainable`` anchors (seed 0) selected K = 5, and K values above
``max_k = n_genes // 30`` are dropped from the grid, matching the candidate range the
silhouette selection searched.

``--gpfinder_rev`` (or the GPFINDER_REV env var) picks the GPfinder tree under 05_gpfinder:
``REVISIONS_tripso_hparam`` (default) or ``REVISIONS_2blocks`` (GPfinder with n_blocks=2).
The K = 5 above refers to the default tree; any other tree uses whatever K its own runs
selected, and its outputs carry a ``_2blocks``-style tag in {suffix}.

Outputs (figures/, suffixed ``{emb_name}_seed{seed}[_2blocks]`` so arms, seeds and trees
never overwrite each other):
    gpfinder_sankey_k_{tgfb,tnfa}_{suffix}.{pdf,png}   one panel per condition
    gpfinder_sankey_k_both_{suffix}.{pdf,png}          stacked two-panel version
    gpfinder_sankey_flows_{suffix}.csv                 gene counts behind every ribbon
and, under gpfinder_sankey/ (intermediates, not figures):
    cache/{suffix}_{condition}_anchor.npz              similarity + genes + reference labels
    {suffix}_{condition}/gpdb_clusters_k*.csv          the fixed-K partitions

Compute-heavy (dense attention matrix, a genes x genes correlation, and one spectral
clustering per column) -- run on a compute node, not the login node. 16 GB is ample:

    bsub -q normal -G team361 -M 16G -R 'select[mem>16G] rusage[mem=16G]' -n 4 \
      -o sankey.out -e sankey.err \
      /bin/bash -c "source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate; \
      python make_gpfinder_sankey.py"

Redraw from the cached matrices and saved partitions (cheap enough to run anywhere):
    python make_gpfinder_sankey.py --plot
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from tripso.Discovery.clustering import cluster

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(os.path.dirname(HERE))
FIG_DIR = os.path.join(HERE, "figures")

# Which GPfinder tree to read; see the docstring. Set from --gpfinder_rev in main().
DEFAULT_GPFINDER_REV = "REVISIONS_tripso_hparam"
GPFINDER_REV = os.environ.get("GPFINDER_REV", DEFAULT_GPFINDER_REV)


def gpfinder_root(rev):
    return os.path.join(REPRO_ROOT, "05_gpfinder", rev, "gene_emb")


def rev_tag(rev):
    """'' for the default tree, else e.g. '_2blocks', so outputs never collide."""
    return "" if rev == DEFAULT_GPFINDER_REV else "_" + rev.removeprefix("REVISIONS_")


GPFINDER_ROOT = gpfinder_root(GPFINDER_REV)
WORK_DIR = os.path.join(HERE, "gpfinder_sankey")  # cached matrices + fixed-K partitions

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
CASES = [
    {"key": "tgfb", "display": "TGFβ"},
    {"key": "tnfa", "display": "TNFα"},
]

# Columns of the sankey: a readable subset of the candidate range. The reference K is
# always added, and anything above max_k is dropped.
SANKEY_K_GRID = [2, 4, 6, 8, 12, 18, 23]

# --- constants copied verbatim from 02_run_clustering.py so the similarity matrix and ---
# --- the candidate range are reconstructed identically.                               ---
MIN_NONZERO_FRAC = 0.10
MIN_ATTN_VAR = 1e-6
MIN_AVG_CLUSTER_SIZE = 30

# --------------------------------------------------------------------------------------
# Styling (publication PDFs, embedded TrueType)
# --------------------------------------------------------------------------------------
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# categorical slots 1-6, keyed to the reference programs
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GREY_INK = "#52514e"
GREY_MARK = "#b9b8b0"


# --------------------------------------------------------------------------------------
# Partition IO / helpers
# --------------------------------------------------------------------------------------
def gpfinder_dir(emb_name, pathway, seed):
    return os.path.join(GPFINDER_ROOT, emb_name, pathway, f"output_gpfinder_{seed}")


def reference_path(emb_name, pathway, seed):
    return os.path.join(gpfinder_dir(emb_name, pathway, seed),
                        "attention_simple", "gpdb_clusters_corr.csv")


def suffix_for(emb_name, seed):
    return f"{emb_name}_seed{seed}{rev_tag(GPFINDER_REV)}"


def read_gp_csv(path):
    """gpdb_clusters_*.csv (one column of genes per program) -> {gene: label}."""
    df = pd.read_csv(path)
    gene_to_label = {}
    for col in df.columns:
        label = int(str(col).split("_")[-1])
        for gene in df[col].dropna():
            gene = str(gene)
            if gene in gene_to_label:
                raise ValueError(f"{path}: gene {gene} appears in >1 program")
            gene_to_label[gene] = label
    return gene_to_label


def labels_for_genes(gene_to_label, genes, source):
    """Align a {gene: label} mapping onto the anchor gene order."""
    missing = [g for g in genes if g not in gene_to_label]
    extra = set(gene_to_label) - set(genes)
    if missing or extra:
        raise ValueError(
            f"gene-universe mismatch for {source}: "
            f"{len(missing)} anchor genes absent, {len(extra)} extra genes"
        )
    return np.array([gene_to_label[g] for g in genes])


def write_gp_csv(labels, genes, path):
    """Save a partition in the same layout as gpdb_clusters_corr.csv."""
    gp = {
        f"gp_{c}": pd.Series(sorted(genes[labels == c].tolist()))
        for c in np.unique(labels)
    }
    pd.DataFrame(gp).to_csv(path, index=False)


# --------------------------------------------------------------------------------------
# Anchor: similarity matrix + reference partition (cached)
# --------------------------------------------------------------------------------------
def build_similarity(run_dir):
    """Replicate 02_run_clustering.py preprocessing -> (similarity, genes, max_k)."""
    attn = sc.read_h5ad(os.path.join(run_dir, "attention/HVG_attention_test_set.h5ad"))
    attn = attn[:, attn.var.index != "cls"]

    X_dense = attn.X.todense()  # cells x genes
    n_cells = attn.n_obs

    gene_nonzero_frac = np.array((X_dense > 0).sum(axis=0)).ravel() / n_cells
    gene_var = np.array(np.var(X_dense, axis=0)).ravel()

    keep_mask = (gene_nonzero_frac > MIN_NONZERO_FRAC) & (gene_var > MIN_ATTN_VAR)
    genes_to_keep = np.array(attn.var.index)[keep_mask]

    attn = attn[:, genes_to_keep]
    X_dense = X_dense[:, keep_mask]
    genes = np.array(attn.var.index)

    corr_matrix = np.corrcoef(np.asarray(X_dense), rowvar=False)  # genes x genes
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    np.fill_diagonal(corr_matrix, 1.0)
    similarity_corr = (corr_matrix + 1.0) / 2.0

    max_k = max(2, len(genes) // MIN_AVG_CLUSTER_SIZE)
    return similarity_corr, genes, max_k


def load_anchor(case, emb_name, seed, cache_dir, plot_only=False):
    """Reconstruct (or load from cache) the anchor similarity matrix + reference labels."""
    key = case["key"]
    cache_path = os.path.join(cache_dir, f"{suffix_for(emb_name, seed)}_{key}_anchor.npz")

    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        genes = z["genes"].astype(str)
        print(f"[{key}] anchor loaded from cache: {len(genes)} genes, "
              f"reference K={len(np.unique(z['labels_ref']))}, max_k={int(z['max_k'])}")
        return {"similarity": z["similarity"], "genes": genes,
                "labels_ref": z["labels_ref"], "max_k": int(z["max_k"])}

    if plot_only:
        raise FileNotFoundError(
            f"--plot needs the cached anchor {cache_path}; run without --plot first."
        )

    run_dir = gpfinder_dir(emb_name, key, seed)
    print(f"[{key}] reconstructing similarity matrix from {run_dir}")
    similarity, genes, max_k = build_similarity(run_dir)
    ref_path = reference_path(emb_name, key, seed)
    labels_ref = labels_for_genes(read_gp_csv(ref_path), genes, ref_path)
    print(f"[{key}] anchor seed {seed}: {len(genes)} genes, max_k={max_k}, "
          f"reference K={len(np.unique(labels_ref))} "
          f"(sizes {np.bincount(labels_ref).tolist()})")

    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(
        cache_path,
        similarity=similarity,
        genes=np.asarray(genes, dtype="U40"),
        labels_ref=labels_ref,
        max_k=max_k,
    )
    return {"similarity": similarity, "genes": genes,
            "labels_ref": labels_ref, "max_k": max_k}


def partition_at_k(case, anchor, k, emb_name, seed, part_dir, plot_only=False):
    """(labels, provenance) for the anchor gene universe at K = k.

    The reference K column is the run's saved silhouette-selected clustering; every other
    column is spectral-clustered from the anchor matrix with the run's own seed and cached
    as CSV so --plot can redraw it.
    """
    genes = anchor["genes"]
    k_ref = len(np.unique(anchor["labels_ref"]))

    if k == k_ref:
        path = reference_path(emb_name, case["key"], seed)
        return labels_for_genes(read_gp_csv(path), genes, path), "reference (silhouette)"

    saved = os.path.join(part_dir, f"gpdb_clusters_k{k}.csv")
    if os.path.exists(saved):
        return labels_for_genes(read_gp_csv(saved), genes, saved), "saved"
    if plot_only:
        raise FileNotFoundError(f"--plot needs {saved}; run without --plot first.")

    labels = cluster(anchor["similarity"], num_clusters=k, seed=seed)
    os.makedirs(part_dir, exist_ok=True)
    write_gp_csv(labels, genes, saved)
    return labels, "clustered"


def collect_partitions(case, anchor, emb_name, seed, part_dir, plot_only=False):
    """{k: labels} over the sankey grid, always including the reference K."""
    k_ref = len(np.unique(anchor["labels_ref"]))
    labels_by_k = {}
    for k in sorted(set(SANKEY_K_GRID) | {k_ref}):
        if k > anchor["max_k"]:
            print(f"[{case['key']}] skipping K={k} (> max_k={anchor['max_k']})")
            continue
        labels, source = partition_at_k(case, anchor, k, emb_name, seed, part_dir,
                                        plot_only=plot_only)
        labels_by_k[k] = labels
        print(f"[{case['key']}] K={k:>2} ({source:<22}) "
              f"{len(np.unique(labels))} programs, "
              f"sizes {np.bincount(labels).tolist()}")
    return labels_by_k


# --------------------------------------------------------------------------------------
# Sankey / alluvial
# --------------------------------------------------------------------------------------
def sankey_layout(labels_by_k, ks, labels_ref, gap=0.008):
    """Node geometry per column, in depth coordinates (0 = top of the column).

    Returns ({k: {cluster: (depth_top, depth_bottom)}}, {k: usable_span}). Nodes are
    stacked in an order chosen to unclutter the ribbons: the first column follows the mean
    reference-program index of its genes, every later column the mean depth of its genes in
    the column to its left. Each column holds all n genes, so a node's height is its gene
    fraction of the column.
    """
    n = len(labels_ref)
    layout, spans = {}, {}
    order_key = labels_ref.astype(float)
    for k in ks:
        labels = labels_by_k[k]
        clusters = np.unique(labels)
        bary = np.array([order_key[labels == c].mean() for c in clusters])
        ordered = clusters[np.argsort(bary, kind="stable")]
        span = 1.0 - gap * (len(ordered) - 1)
        depth, boxes = 0.0, {}
        for c in ordered:
            h = span * (labels == c).sum() / n
            boxes[int(c)] = (depth, depth + h)
            depth += h + gap
        layout[k], spans[k] = boxes, span
        centre = {c: (a + b) / 2 for c, (a, b) in boxes.items()}
        order_key = np.array([centre[int(c)] for c in labels])
    return layout, spans


def sankey_flows(labels_a, labels_b, labels_ref):
    """{(cluster_a, cluster_b, reference_program): n_genes} -- one coloured ribbon each."""
    df = pd.DataFrame({"a": labels_a, "b": labels_b, "ref": labels_ref})
    counts = df.groupby(["a", "b", "ref"], sort=True).size()
    return {(int(a), int(b), int(r)): int(v) for (a, b, r), v in counts.items()}


def draw_ribbon(ax, x0, x1, y0_top, y0_bot, y1_top, y1_bot, color, alpha):
    """One flow, as a cubic band whose ends are flat against the two node bars."""
    xm = (x0 + x1) / 2
    verts = [
        (x0, y0_top), (xm, y0_top), (xm, y1_top), (x1, y1_top),  # top edge
        (x1, y1_bot),                                            # down the right end
        (xm, y1_bot), (xm, y0_bot), (x0, y0_bot),                # bottom edge, back
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none",
                           alpha=alpha, lw=0, zorder=2))


def draw_sankey_panel(ax, case, anchor, labels_by_k, ks, node_w=0.05, alpha=0.5):
    """Draw the alluvial diagram and return the tidy flow table behind it."""
    labels_ref = anchor["labels_ref"]
    k_ref = len(np.unique(labels_ref))
    n = len(labels_ref)
    layout, spans = sankey_layout(labels_by_k, ks, labels_ref)
    xs = {k: float(i) for i, k in enumerate(ks)}

    rows = []
    for ka, kb in zip(ks, ks[1:]):
        flows = sankey_flows(labels_by_k[ka], labels_by_k[kb], labels_ref)
        # stack outgoing ribbons within a source node by target depth, and incoming
        # ribbons within a target node by source depth -> ribbons do not cross inside a
        # node, and each pair meets in the same reference-program order
        items = sorted(flows.items(),
                       key=lambda kv: (layout[ka][kv[0][0]][0],
                                       layout[kb][kv[0][1]][0], kv[0][2]))
        out_cursor = {c: box[0] for c, box in layout[ka].items()}
        in_cursor = {c: box[0] for c, box in layout[kb].items()}
        for (ca, cb, ref), count in items:
            ha = spans[ka] * count / n
            hb = spans[kb] * count / n
            t0, t1 = out_cursor[ca], out_cursor[ca] + ha
            u0, u1 = in_cursor[cb], in_cursor[cb] + hb
            draw_ribbon(
                ax, xs[ka] + node_w / 2, xs[kb] - node_w / 2,
                1 - t0, 1 - t1, 1 - u0, 1 - u1,
                color=CLUSTER_COLORS[ref % len(CLUSTER_COLORS)], alpha=alpha,
            )
            out_cursor[ca], in_cursor[cb] = t1, u1
            rows.append({
                "condition": case["display"],
                "condition_key": case["key"],
                "reference_k": k_ref,
                "k_from": ka,
                "k_to": kb,
                "cluster_from": ca,
                "cluster_to": cb,
                "reference_program": ref,
                "n_genes": count,
            })

    # node bars: neutral everywhere except the reference column, whose programs are the
    # colours the ribbons are keyed to
    for k in ks:
        for c, (top, bot) in layout[k].items():
            color = (CLUSTER_COLORS[c % len(CLUSTER_COLORS)] if k == k_ref else GREY_INK)
            ax.add_patch(Rectangle(
                (xs[k] - node_w / 2, 1 - bot), node_w, bot - top,
                facecolor=color, edgecolor="none", zorder=4,
            ))

    ax.text(xs[k_ref], 1.035, f"selected K = {k_ref}", color=GREY_INK, fontsize=9,
            ha="center", va="bottom", zorder=5)
    ax.set_xlim(-0.45, len(ks) - 0.55)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([xs[k] for k in ks])
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of gene programs (K)")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_MARK)
    ax.tick_params(axis="x", length=0, colors=GREY_INK)
    # Panel title: the condition and the gene universe, nothing else. What a
    # ribbon's width means and how the columns were obtained belong in the caption, not
    # burned into the panel; on the two-panel figure these double as the panel labels.
    ax.set_title(
        f"{case['display']}  (n = {n} genes)",
        fontsize=12,
        # clear the "selected K" annotation sitting above the reference column
        pad=20,
    )
    sizes = np.bincount(labels_ref, minlength=k_ref)
    ax.legend(
        handles=[Patch(facecolor=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                       label=f"gp_{c} (n={int(sizes[c])})")
                 for c in np.unique(labels_ref)],
        title=f"reference program (K = {k_ref})",
        loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False,
        ncol=min(6, k_ref), fontsize=9, title_fontsize=9,
        handlelength=1.2, columnspacing=1.2,
    )
    return pd.DataFrame(rows)


def save_fig(fig, name, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


def figure_sankey(case, anchor, labels_by_k, fig_dir, suffix):
    ks = sorted(labels_by_k)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(ks) + 2.0), 5.6))
    flows = draw_sankey_panel(ax, case, anchor, labels_by_k, ks)
    save_fig(fig, f"gpfinder_sankey_k_{case['key']}_{suffix}", fig_dir)
    kept = flows.loc[flows["k_from"] == flows["k_from"].min(), "n_genes"]
    print(f"[{case['key']}] sankey over K = {ks}: {len(flows)} ribbons, "
          f"largest {int(flows['n_genes'].max())} genes "
          f"({len(kept)} ribbons out of the first column)")
    return flows


def figure_sankey_both(panels, fig_dir, suffix):
    fig, axes = plt.subplots(
        len(panels), 1,
        figsize=(max(7.5, 1.5 * max(len(p[2]) for p in panels) + 2.0), 6.2 * len(panels)),
    )
    for ax, (case, anchor, ks, labels_by_k) in zip(np.atleast_1d(axes), panels):
        draw_sankey_panel(ax, case, anchor, labels_by_k, ks)
    fig.tight_layout(h_pad=4.0)
    save_fig(fig, f"gpfinder_sankey_k_both_{suffix}", fig_dir)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    global GPFINDER_REV, GPFINDER_ROOT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emb_name", default="geneformer_trainable",
                        choices=["geneformer", "state_learned", "geneformer_trainable"],
                        help="GPfinder gene-embedding arm under --gpfinder_rev.")
    parser.add_argument("--gpfinder_rev", default=GPFINDER_REV,
                        help=("GPfinder tree under 05_gpfinder (default: $GPFINDER_REV, else "
                              f"{DEFAULT_GPFINDER_REV}). Non-default trees tag every output."))
    parser.add_argument("--gps", nargs="+", default=["tgfb", "tnfa"],
                        choices=["tgfb", "tnfa"])
    parser.add_argument("--seed", type=int, default=0,
                        help="GPfinder run (output_gpfinder_{seed}); also the clustering seed.")
    parser.add_argument("--fig-dir", default=FIG_DIR)
    parser.add_argument("--work-dir", default=WORK_DIR,
                        help="Cached similarity matrices and fixed-K partition CSVs.")
    parser.add_argument("--plot", action="store_true",
                        help=("Redraw from the cached matrices and saved partitions only: "
                              "no attention h5ad reads and no clustering."))
    args = parser.parse_args()

    GPFINDER_REV = args.gpfinder_rev
    GPFINDER_ROOT = gpfinder_root(GPFINDER_REV)
    if not os.path.isdir(GPFINDER_ROOT):
        parser.error(f"no GPfinder tree at {GPFINDER_ROOT}")
    print(f"GPfinder runs: {GPFINDER_ROOT}")

    suffix = suffix_for(args.emb_name, args.seed)
    cache_dir = os.path.join(args.work_dir, "cache")
    cases = [c for c in CASES if c["key"] in args.gps]

    panels, flows = [], []
    for case in cases:
        print(f"\n=== {case['display']}  ({args.emb_name}, run {args.seed}) ===")
        anchor = load_anchor(case, args.emb_name, args.seed, cache_dir,
                             plot_only=args.plot)
        part_dir = os.path.join(args.work_dir, f"{suffix}_{case['key']}")
        labels_by_k = collect_partitions(case, anchor, args.emb_name, args.seed, part_dir,
                                         plot_only=args.plot)
        flows.append(figure_sankey(case, anchor, labels_by_k, args.fig_dir, suffix))
        panels.append((case, anchor, sorted(labels_by_k), labels_by_k))

    if len(panels) > 1:
        figure_sankey_both(panels, args.fig_dir, suffix)

    flows_df = pd.concat(flows, ignore_index=True)
    flows_csv = os.path.join(args.fig_dir, f"gpfinder_sankey_flows_{suffix}.csv")
    flows_df.to_csv(flows_csv, index=False)
    print(f"\nWrote {flows_csv} ({len(flows_df)} ribbons)")
    print(f"Figures under {args.fig_dir}, intermediates under {args.work_dir}")


if __name__ == "__main__":
    main()
