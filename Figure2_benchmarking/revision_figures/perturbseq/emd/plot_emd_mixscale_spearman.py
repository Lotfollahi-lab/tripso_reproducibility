"""Bar plot: Spearman(mixscale, EMD) per model, one bar per model per gene programme.

Companion to ``plot_emd_vs_mixscale.py``. That script draws one EMD-vs-mixscale scatter
per model; this one compresses each scatter to its Spearman rho so the whole Tripso freeze
grid (6 arms x 3 seeds, see ``distribution_metrics.py``) plus the scFM baselines fit in a
single ranked figure.

How a bar is built, per (model, gene programme):

  1. For each seed, average the per-gene 1-Wasserstein over the six cell lines -- one point
     per perturbed gene, exactly the pooling ``plot_emd_vs_mixscale.py`` uses.
  2. Merge the mean mixscale score of that (pathway, gene) and DROP genes whose mean
     mixscale is exactly 1 (undetected perturbations).
  3. Spearman rho over those genes -> one value per (model, seed, GP).
  4. Bar height = mean rho over the model's seeds; each dot = one seed.

Tripso arms have 3 seeds, the scFM baselines are single runs (one dot, no spread). Every
panel names its methods as ``name\n(embedding dim)``, read from
``embedding_dims_jiang.csv`` through ``plot_scgraph_bars.label_for`` -- the same cache and
the same helper the scGraph figures use, so an arm carries one label across both benchmarks
and the embedding dimensionality is shown on the axis.
The two GPs get their own panel but SHARE one model order, sorted descending by the mean
rho across both GPs, so the panels are directly comparable. A third panel -- also written
on its own as ``emd_mixscale_spearman_gpmean.{pdf,png}`` as a standalone figure --
averages the two GPs: a dot is one seed's mean of its TNFa and TGFb rho, the bar is the
mean of those per-seed values. This is the same GP-averaged number the scatter subtitles
in ``plot_emd_vs_mixscale.py`` report, and the quantity the model order is sorted by.
``emd_mixscale_spearman_gpmean_featured.{pdf,png}`` is that standalone figure trimmed to
one Tripso arm (``FEATURED_TRIPSO``) next to the scFM baselines; the bars, values and
ranking are identical, only the freeze-grid arms are dropped. It carries no control and no
ablation -- one Tripso arm and the zero-shot models it is compared against.

The tripso-only suppl figure
----------------------------
``emd_mixscale_spearman_gpmean_suppl.{pdf,png}`` is the EMD counterpart of the sibling
scGraph suppl figure (``../scgraph/figures/suppl_meanGP_Corr-Weighted-Fixed.pdf``): the same
GP-averaged rho, but over Tripso arms ONLY and over all NINE of them -- the six freeze-grid
arms plus the two random-init controls and the gpMean ablation (``SUPPL_MODELS`` in
distribution_metrics.py). It carries that figure's palette, so a control never reads as a
pretrained-embedding Tripso bar: navy = pretrained gene embeddings, grey = random init,
hollow navy = gpMean. ``Tripso_Random_train`` has seeds 1/2 only and is marked ``n=2``.

The scGraph figure's two-panel layout (true score | delta over expression-matched random
gene sets) has NO analogue here: this benchmark's quantity is a single Spearman rho against
mixscale, with no null model, so the suppl figure is one panel. Only the arm set and the
colour conventions carry over.

The all-arms sanity check
-------------------------
``emd_mixscale_spearman_gpmean_all.{pdf,png}`` is the union: all NINE Tripso arms AND the
six scFM baselines in one ranked panel, with ``emd_mixscale_spearman_all.csv`` beside it.
Nothing else here plots the controls and the baselines together -- the suppl figure is
Tripso-only and the main figures exclude the controls -- so this is the one place to
check the sanity conditions that span the two sets, e.g. whether the random-init controls
land among the baselines or above them. It is a DIAGNOSTIC sheet, not a figure panel: its
arm set mixes a negative control with the compared methods on one axis.

The main figures and their CSVs are restricted to ``MODEL_ORDER`` (the six freeze-grid
arms + six scFM baselines) by ``select_models``, and the ranking is computed within that
restriction. The suppl arms are read only by the tripso-only suppl figure, the all-arms
sanity sheet, and their own CSVs, so adding an arm to ``SUPPL_RUNS`` does not change any
main-figure bar, value or rank.

Run with the ``tahoe_2026`` venv (same as distribution_metrics.py).
"""

import argparse
import functools
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from distribution_metrics import (MODEL_ORDER, SUPPL_MODEL_ORDER, SUPPL_MODELS,
                                  TRIPSO_MODELS)
from plot_emd_vs_mixscale import EMD_METRIC, PATHWAYS, _tag_suffix, mixscale_per_gene

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams.update({"font.size": 13})

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(HERE), "figures")  # perturbseq/figures
FIG_ROOT = os.path.dirname(os.path.dirname(HERE))         # 02_benchmarking_revision_figures

# Embedding dimensionality on the x axis, from the same cache and through the same helper the
# scGraph figures use, so an arm is labelled identically in both benchmarks. It is on the axis
# because it is a live confounder here too (256 to 2048 across methods), so it belongs next to
# the name rather than in a caption. Same failure mode as there: an arm with no cached
# dimension degrades to a bare name rather than a guessed one.
sys.path.insert(0, FIG_ROOT)
from plot_scgraph_bars import label_for, load_dims        # noqa: E402

# The EMD benchmark runs on jiang only, so that is the cache to read.
DIMS_DATASET = "jiang"
# The cache is keyed on the scGraph REGISTRY names. Every EMD label matches one except the
# two Geneformer arms, which distribution_metrics.py already renames by pretraining corpus.
DIMS_ALIASES = {"Geneformer-95M": "Geneformer_native",
                "Geneformer-104M": "Geneformer_104M"}
TICK_FONTSIZE = 11      # two-line rotated labels; 13 leaves the lines nearly touching
LEGEND_FONTSIZE = 12    # main / featured / gpmean legends
SUPPL_LEGEND_FONTSIZE = 11  # suppl / all-arms legends, four long keys
NOTE_FONTSIZE = 9       # the n= annotation
# Axis-only renames, as plot_scgraph_bars.DISPLAY_LABELS does for scGraph.
EMD_DISPLAY = {"Tahoe_70M": "Tahoe-X1"}
# Extra figure width reserved for the outside legend (see _place_legend). tight_layout counts
# an axes legend in its layout, so WITHOUT this allowance the axes shrinks by the legend's
# width and the two-line panel title -- centred on the axes -- overflows it and lands on the
# y label. Every figsize below is "the width the panel wants" + this.
LEGEND_W = 2.6

# Tripso arms get the accent colour, the scFM baselines a neutral grey; seed dots are a
# darker shade of their bar so they stay visible against it.
#
# ``random`` and ``mean`` are lifted verbatim from ``plot_scgraph_bars.py``, so the same arm
# carries the same treatment in both benchmarks:
#   random  the random-init negative control -- its own grey, so a control can never read as
#           a pretrained-embedding Tripso bar
#   mean    the gpMean nonlinearity ablation -- NO FILL, outlined in the Tripso navy (see
#           _bar_style). It is the same model as the navy bar with the nonlinearity taken
#           out, so it keeps the hue and gives up the fill; that also lets it sit on the
#           featured/main figure without reading as another competing method. Its seed dots
#           take the Tripso dot colour for the same reason -- inside a navy outline, a dot
#           of some third colour would suggest a third kind of model.
# ``BAR_COLOURS["mean"]`` is therefore the OUTLINE colour, not a fill. As everywhere here
# the x axis still names every bar, so identity is never carried by colour alone.
BAR_COLOURS = {"tripso": '#25527c', "baseline": "#6BA3DC",
               "random": "#b0b0b0", "mean": '#25527c'}
# Per-seed dots on top of the bars. Off, matching the scGraph panels
# (plot_scgraph_bars.SHOW_SEED_DOTS): only the multi-seed Tripso arms carry real spread --
# a single-run baseline's dot sits exactly on its own bar top and says nothing -- so they
# read as clutter belonging to one method. The bar is still the mean over seeds, the legend
# still says "(3 seeds)", and the ``n=`` annotation still flags any arm with fewer
# replicates than expected. Set to True to draw them.
#
# The sibling scatter, plot_emd_vs_mixscale.py, is not affected: its points are GENES, not
# seeds -- they are the data the rho is computed from, not a replicate spread.
SHOW_SEED_DOTS = False

# Error bars = ± 1 sample SD (ddof=1) over a Tripso arm's seeds (matching
# plot_scgraph_bars.SHOW_SD_BARS). Every Tripso arm with >= 2 seeds gets one; the scFM
# baselines are single runs and get none. On the GP-mean panels the SD is over the per-seed
# GP-means (gp_mean_table), i.e. seed spread, not GP spread.
SHOW_SD_BARS = True
SD_DDOF = 1
ERR_COLOUR = "0.15"
SD_LABEL = "± SD over seeds"

DOT_COLOURS = {"tripso": "#17325C", "baseline": "#3A68AE",
               "random": "#6f6f6f", "mean": "#17325C"}
MEAN_BAR_LW = 1.5       # outline weight of the hollow gpMean bar
MIN_GENES = 3  # below this a rho is meaningless; the (model, seed, GP) cell is dropped
# The GP-mean figure is also emitted in a slimmed "featured" version that keeps a single
# Tripso arm next to the scFM baselines -- the freeze grid is a supplementary comparison.
FEATURED_TRIPSO = "Tripso_GF_train"
# Arms below this get an explicit n= annotation on the suppl figure, as in
# plot_scgraph_bars.py: Tripso_Random_train has seeds 1/2 only, and a single-run mean
# standing next to 3-seed means has to be visible on the figure rather than implied by a
# missing dot.
N_SEEDS_EXPECTED = 3


def _kind(model):
    """Bar/dot colour class. The suppl arms are Tripso arms, so they are matched first."""
    if model.startswith("Tripso_Random"):
        return "random"
    if model.endswith("_mean"):
        return "mean"
    return "tripso" if model in TRIPSO_MODELS else "baseline"


@functools.lru_cache(maxsize=1)
def _dims():
    """The dims cache, read once. Cached so every panel prints the same warning at most once."""
    return load_dims(DIMS_DATASET)


def _tick_labels(order):
    """``Tripso_S_train\\n(2048)`` per model -- the scGraph axis convention, same helper.

    ``label_for`` keys the lookup on the method name and renames it only for display, so the
    alias goes in as the KEY and the EMD label comes back out as the printed name.
    """
    dims = _dims()
    out = []
    for model in order:
        key = DIMS_ALIASES.get(model, model)
        out.append(label_for(key, dims, {key: EMD_DISPLAY.get(model, model)}))
    return out


def _bar_style(model):
    """``(facecolor, edgecolor, linewidth)`` for one bar; gpMean is the hollow one."""
    kind = _kind(model)
    if kind == "mean":
        return "none", BAR_COLOURS["mean"], MEAN_BAR_LW
    return BAR_COLOURS[kind], "white", 0.8


def select_models(table, allowed):
    """Restrict a rho table to ``allowed``, so a new registry arm cannot leak into a figure.

    Every figure names the model set it plots. Without this the suppl control/ablation arms
    would enter the main figures through the combined CSV (which carries every computed
    arm) and shift their rankings.
    """
    return table[table["model"].isin(set(allowed))].copy()


def emd_per_gene_seed(suffix):
    """Mean per-(model, seed, GP, gene) EMD -- cell lines averaged, seeds kept apart."""
    combined = os.path.join(HERE, f"distribution_metrics_nt_vs_perturbed{suffix}.csv")
    if not os.path.isfile(combined):
        raise FileNotFoundError(
            f"{combined} not found. Run distribution_metrics.py --plot first."
        )
    df = pd.read_csv(combined)
    df = df[df["which"] == "all"]
    return (df.groupby(["emb_name", "model", "seed", "gp", "gene"], as_index=False)
              [EMD_METRIC].mean())


def spearman_table(suffix):
    """One row per (model, seed, GP): rho, p, n genes."""
    mix = mixscale_per_gene()
    n_before = len(mix)
    mix = mix[mix["mixscale_score"] != 1]
    print(f"mixscale: dropped {n_before - len(mix)} of {n_before} genes with score == 1")

    emd = emd_per_gene_seed(suffix)
    merged = emd.merge(mix, left_on=["gp", "gene"],
                       right_on=["target_pathway", "gene"], how="inner")
    n_missing = len(emd) - len(merged)
    if n_missing:
        print(f"  [warn] {n_missing} (model, seed, gp, gene) rows had no mixscale match "
              f"(includes the dropped mixscale == 1 genes)")

    rows = []
    for (model, seed, gp), sub in merged.groupby(["model", "seed", "gp"]):
        valid = sub.dropna(subset=["mixscale_score", EMD_METRIC])
        if len(valid) < MIN_GENES:
            print(f"  [skip] {model} seed {seed} {gp}: only {len(valid)} genes")
            continue
        rho, pval = spearmanr(valid["mixscale_score"], valid[EMD_METRIC])
        rows.append({"model": model, "seed": seed, "gp": gp,
                     "spearman_rho": rho, "p_value": pval, "n_genes": len(valid)})
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No (model, seed, GP) group had enough genes to correlate.")
    return out


def model_order(table, registry=MODEL_ORDER):
    """Models sorted descending by mean rho across both GPs (and seeds); ties by registry.

    ``registry`` only breaks ties and is the model set's own order, so the suppl figure
    ranks its nine Tripso arms among themselves rather than against the baseline registry.
    """
    per_gp = table.groupby(["model", "gp"])["spearman_rho"].mean()
    overall = per_gp.groupby("model").mean()
    registry_rank = {m: i for i, m in enumerate(registry)}
    return sorted(overall.index,
                  key=lambda m: (-overall[m], registry_rank.get(m, len(registry))))


def gp_mean_table(table):
    """One row per (model, seed): rho averaged over that seed's gene programmes.

    Averaging within a seed first keeps the dots comparable to the bars -- a dot is what
    that single run scores overall, not a GP-specific value.
    """
    out = (table.groupby(["model", "seed"], as_index=False)
                .agg(spearman_rho=("spearman_rho", "mean"),
                     n_genes=("n_genes", "sum"),
                     n_gp=("gp", "nunique")))
    incomplete = out[out["n_gp"] < len(PATHWAYS)]
    for _, r in incomplete.iterrows():
        print(f"  [warn] {r['model']} seed {r['seed']}: GP-mean over only "
              f"{r['n_gp']} of {len(PATHWAYS)} GPs")
    return out


def _draw_panel(ax, sub, order, rng, title, width=0.68, annotate_seed_counts=False):
    """One ranked bar panel: bar = mean rho over seeds, dot = one seed.

    ``annotate_seed_counts`` marks any arm with fewer than ``N_SEEDS_EXPECTED`` replicates
    (used by the suppl figure, where ``Tripso_Random_train`` has 2).
    """
    x = np.arange(len(order))
    means = [sub[sub["model"] == m]["spearman_rho"].mean() for m in order]
    # ax.bar broadcasts color/edgecolor/linewidth over the bars, but only under those names
    # -- a list handed to ``facecolor`` would go to every Rectangle whole, so the face has to
    # travel as ``color``.
    styles = [_bar_style(m) for m in order]
    ax.bar(x, means, width=width, zorder=2,
           color=[s[0] for s in styles],
           edgecolor=[s[1] for s in styles],
           linewidth=[s[2] for s in styles])

    seed_vals = []
    for i, m in enumerate(order):
        vals = sub[sub["model"] == m]["spearman_rho"].to_numpy()
        seed_vals.append(vals)
        if not len(vals) or not SHOW_SEED_DOTS:
            continue
        jitter = 0.0 if len(vals) == 1 else rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(i + jitter, vals, s=34, zorder=3,
                   color=DOT_COLOURS[_kind(m)], edgecolor="white", linewidth=0.6)

    errs = np.array([_seed_sd(vals) if SHOW_SD_BARS and _kind(m) != "baseline" else np.nan
                     for m, vals in zip(order, seed_vals)])
    has_err = np.isfinite(errs) & np.isfinite(np.asarray(means, dtype=float))
    if has_err.any():
        ax.errorbar(x[has_err], np.asarray(means, dtype=float)[has_err],
                    yerr=errs[has_err], fmt="none", ecolor=ERR_COLOUR, elinewidth=1.0,
                    capsize=3, capthick=1.0, zorder=2.5)

    ax.axhline(0, color="black", linewidth=0.8, zorder=1)
    ax.set_ylabel(f"Spearman rho\n(mixscale vs {EMD_METRIC})")
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(_tick_labels(order), rotation=90, ha="center", ma="center",
                       fontsize=TICK_FONTSIZE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.01)

    if annotate_seed_counts:
        _annotate_seed_counts(ax, order, means, seed_vals, errs)


def _seed_sd(vals):
    """Sample SD (``SD_DDOF``) of the finite values, or NaN with fewer than two."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=SD_DDOF)) if len(v) >= 2 else np.nan


def _sd_key():
    """Legend key for the error bars."""
    return Line2D([0], [0], color=ERR_COLOUR, linestyle="none", marker="|",
                  markersize=10, markeredgewidth=1.2, label=SD_LABEL)


def _annotate_seed_counts(ax, order, means, seed_vals, errs=None):
    """``n=k`` over any arm short of N_SEEDS_EXPECTED, as in plot_scgraph_bars.py.

    Anchored beyond the arm's own seed dots rather than at the axis floor: rho runs negative
    here, so a label parked at the floor reads as unattached to any particular bar, and one
    pinned to the bar tip lands on top of a dot.
    """
    for i, model in enumerate(order):
        vals = np.asarray(seed_vals[i], dtype=float)
        vals = vals[np.isfinite(vals)]
        k, v = len(vals), means[i]
        if k == 0 or k >= N_SEEDS_EXPECTED or not np.isfinite(v):
            continue
        below = v < 0
        e = errs[i] if errs is not None and np.isfinite(errs[i]) else 0.0  # clear the cap
        anchor = min(v - e, vals.min()) if below else max(v + e, vals.max())
        ax.annotate(f"n={k}", (i, anchor), xytext=(0, -11 if below else 4),
                    textcoords="offset points", ha="center",
                    va="top" if below else "bottom", fontsize=NOTE_FONTSIZE, color="0.25")


def _mean_key(label="Tripso (gpMean)"):
    """The hollow legend swatch for the gpMean ablation."""
    return plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=BAR_COLOURS["mean"],
                         linewidth=MEAN_BAR_LW, label=label)


def _place_legend(ax, handles, fontsize):
    """Legend OUTSIDE the axes, top right. ``_save`` uses bbox_inches="tight" to keep it.

    It cannot go inside. These panels are ranked, so the bars fill the axes from the left and
    ``loc="best"`` lands the legend on top of them: against a navy bar the navy swatch is
    invisible, and the hollow gpMean swatch is worse -- the bar shows through it, so it reads
    as solid navy, i.e. as the very key it is meant to be told apart from. Giving the legend
    an opaque white ground fixes the swatches but then punches a white hole through the bars
    it covers, which reads as truncated bars. Outside the axes is the only placement that
    costs neither, and it matches the sibling scGraph figures, whose legend sits clear of the
    panels for the same reason.
    """
    ax.legend(handles=handles, fontsize=fontsize, frameon=False,
              loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)


def _legend(ax, tripso_label=None, show_mean=False):
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BAR_COLOURS["tripso"],
                      label=tripso_label or "Tripso (3 seeds)"),
    ]
    if show_mean:
        handles.append(_mean_key())
    handles.append(plt.Rectangle((0, 0), 1, 1, color=BAR_COLOURS["baseline"],
                                 label="scFM baseline"))
    if SHOW_SD_BARS:
        handles.append(_sd_key())
    _place_legend(ax, handles, fontsize=LEGEND_FONTSIZE)


def _suppl_legend(ax, show_baseline=False):
    """Three keys, because the suppl figure's bars are three different kinds of Tripso arm.

    ``show_baseline`` adds the fourth for the all-arms sheet, which is the only figure here
    carrying every Tripso arm and every scFM baseline at once.
    """
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BAR_COLOURS["tripso"],
                      label="Tripso (pretrained gene emb.)"),
        plt.Rectangle((0, 0), 1, 1, color=BAR_COLOURS["random"],
                      label="Tripso (random gene emb.)"),
        _mean_key(),
    ]
    if show_baseline:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=BAR_COLOURS["baseline"],
                                     label="scFM baseline"))
    if SHOW_SD_BARS:
        handles.append(_sd_key())
    _place_legend(ax, handles, fontsize=SUPPL_LEGEND_FONTSIZE)


def _save(fig, out_stem):
    """``bbox_inches="tight"`` because the legend hangs outside the axes (_place_legend).

    Without it the legend is cropped off the canvas. Same convention as plot_scgraph_bars.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = f"{out_stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


def _gp_mean_title(gp_mean):
    """Two lines. On ONE line this is ~5.5 in of text over the featured figure's 4 in axes,
    so it overhangs the panel on both sides and the left overhang lands on the y label."""
    n_genes = gp_mean["n_genes"].max()  # genes summed over the GPs
    return f"mean of {' & '.join(PATHWAYS)}\n(n = {n_genes} genes, mixscale != 1)"


def make_figure(table, gp_mean, order, out_stem):
    """Per-GP panels plus the GP-averaged panel, sharing one model order."""
    rng = np.random.default_rng(0)  # jitter only, so the figure stays reproducible
    nrows = len(PATHWAYS) + 1
    fig, axes = plt.subplots(nrows, 1,
                             figsize=(max(7.5, 1.0 * len(order)) + LEGEND_W, 4.2 * nrows),
                             sharex=True, squeeze=False)

    for row, gp in enumerate(PATHWAYS):
        sub = table[table["gp"] == gp]
        _draw_panel(axes[row][0], sub, order, rng,
                    f"{gp}  (n = {sub['n_genes'].max()} genes, mixscale != 1)")

    _draw_panel(axes[-1][0], gp_mean, order, rng, _gp_mean_title(gp_mean))
    _legend(axes[0][0])

    fig.suptitle("EMD vs mixscale agreement (ranked by mean rho over both GPs)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, out_stem)


def make_gp_mean_figure(gp_mean, order, out_stem, width=0.68, tripso_label=None):
    """The GP-averaged panel on its own, for use as a standalone figure.

    The legend gains the hollow gpMean key only when a gpMean bar is actually drawn, so the
    plain ``_gpmean`` figure (MODEL_ORDER only) keeps its two-key legend.
    """
    rng = np.random.default_rng(0)
    # Axes width grows with the bar count: at TICK_FONTSIZE a two-line label needs
    # ~0.65 in, so 7+ bars in 4 in would overlap their neighbours.
    fig, ax = plt.subplots(figsize=(max(4.0, 0.65 * len(order) + 0.8) + LEGEND_W, 4))
    _draw_panel(ax, gp_mean, order, rng,
                f"EMD vs mixscale agreement\n{_gp_mean_title(gp_mean)}", width=width)
    _legend(ax, tripso_label=tripso_label,
            show_mean=any(_kind(m) == "mean" for m in order))
    fig.tight_layout()
    _save(fig, out_stem)


def make_all_figure(gp_mean, order, out_stem):
    """The all-arms sanity check: every Tripso arm AND every scFM baseline, one panel.

    Same panel machinery and same per-bar width as the suppl figure, so a bar is the same
    size in both and the two can be read against each other; only the arm set and the fourth
    legend key differ. ``n=`` is annotated for the same reason it is there -- a 2-seed arm
    standing among 3-seed means has to say so on the figure.
    """
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.62 * len(order) + 1.4) + LEGEND_W, 4.4))
    _draw_panel(ax, gp_mean, order, rng,
                f"EMD vs mixscale agreement — all arms\n{_gp_mean_title(gp_mean)}",
                width=0.68, annotate_seed_counts=True)
    _suppl_legend(ax, show_baseline=True)
    fig.tight_layout()
    _save(fig, out_stem)


def make_suppl_figure(gp_mean, order, out_stem):
    """The tripso-only suppl figure: one GP-averaged panel over all nine Tripso arms.

    Wider than the featured figure because it carries nine bars with long names; the
    per-bar width is the same, so the bars themselves read at the same size.
    """
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.62 * len(order) + 1.4) + LEGEND_W, 4.4))
    _draw_panel(ax, gp_mean, order, rng,
                f"EMD vs mixscale agreement\n{_gp_mean_title(gp_mean)}",
                width=0.68, annotate_seed_counts=True)
    _suppl_legend(ax)
    fig.tight_layout()
    _save(fig, out_stem)


def featured_order(order):
    """Model order with the freeze grid collapsed to the single featured Tripso arm."""
    keep = [m for m in order if _kind(m) == "baseline" or m == FEATURED_TRIPSO]
    if FEATURED_TRIPSO not in keep:
        print(f"  [warn] {FEATURED_TRIPSO} has no records; featured figure is "
              f"baselines only")
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["exact", "sinkhorn"], default="exact")
    parser.add_argument("--reg", type=float, default=1e-4)
    args = parser.parse_args()

    suffix = _tag_suffix(args.method, args.reg)
    full_table = spearman_table(suffix)

    # Everything below the suppl block is pinned to MODEL_ORDER, so the control/ablation
    # arms in the combined CSV cannot enter a main figure or shift its ranking.
    table = select_models(full_table, MODEL_ORDER)

    csv_out = os.path.join(HERE, f"emd_mixscale_spearman{suffix}.csv")
    table.sort_values(["gp", "model", "seed"]).to_csv(csv_out, index=False)
    print(f"Wrote {csv_out}")

    gp_mean = gp_mean_table(table)
    gpmean_csv = os.path.join(HERE, f"emd_mixscale_spearman_gpmean{suffix}.csv")
    gp_mean.sort_values(["model", "seed"]).to_csv(gpmean_csv, index=False)
    print(f"Wrote {gpmean_csv}")

    order = model_order(table)
    missing = [m for m in MODEL_ORDER if m not in order]
    if missing:
        print(f"  [warn] no records for: {missing}")
    print("Model order (descending mean rho):", order)
    summary = table.groupby(["model", "gp"])["spearman_rho"].mean().unstack()
    summary["GP mean"] = gp_mean.groupby("model")["spearman_rho"].mean()
    print(summary.round(3).reindex(order).to_string())

    make_figure(table, gp_mean, order,
                os.path.join(FIG_DIR, f"emd_mixscale_spearman{suffix}"))
    make_gp_mean_figure(gp_mean, order,
                        os.path.join(FIG_DIR, f"emd_mixscale_spearman_gpmean{suffix}"))
    make_gp_mean_figure(
        gp_mean, featured_order(order),
        os.path.join(FIG_DIR, f"emd_mixscale_spearman_gpmean_featured{suffix}"),
        width=0.55, tripso_label=f"{FEATURED_TRIPSO} (3 seeds)",
    )

    # ── The all-arms sanity sheet: every Tripso arm + every scFM baseline ────────────
    # Placed before the suppl block, which returns early when no Tripso arm has records.
    all_registry = MODEL_ORDER + SUPPL_MODELS
    all_table = select_models(full_table, all_registry)
    if all_table.empty:
        print("  [skip] all-arms figure: no records at all")
    else:
        all_gp_mean = gp_mean_table(all_table)
        all_csv = os.path.join(HERE, f"emd_mixscale_spearman_all{suffix}.csv")
        all_table.sort_values(["gp", "model", "seed"]).to_csv(all_csv, index=False)
        print(f"Wrote {all_csv}")

        all_order = model_order(all_table, registry=all_registry)
        print("\nAll-arms order:", all_order)
        all_summary = all_table.groupby(["model", "gp"])["spearman_rho"].mean().unstack()
        all_summary["GP mean"] = all_gp_mean.groupby("model")["spearman_rho"].mean()
        all_summary["n_seeds"] = all_gp_mean.groupby("model").size()
        print(all_summary.round(3).reindex(all_order).to_string())
        make_all_figure(
            all_gp_mean, all_order,
            os.path.join(FIG_DIR, f"emd_mixscale_spearman_gpmean_all{suffix}"),
        )

    # ── The tripso-only suppl figure: the nine arms of the scGraph suppl figure ──────
    suppl_table = select_models(full_table, SUPPL_MODEL_ORDER)
    absent = [m for m in SUPPL_MODELS if m not in set(suppl_table["model"])]
    if absent:
        print(f"\n  [warn] suppl figure is missing {absent} -- run "
              f"distribution_metrics.py --model_name <arm> for each, then --plot")
    if suppl_table.empty:
        print("  [skip] suppl figure: no Tripso records at all")
        return

    suppl_gp_mean = gp_mean_table(suppl_table)
    suppl_csv = os.path.join(HERE, f"emd_mixscale_spearman_suppl{suffix}.csv")
    suppl_table.sort_values(["gp", "model", "seed"]).to_csv(suppl_csv, index=False)
    print(f"Wrote {suppl_csv}")

    suppl_order = model_order(suppl_table, registry=SUPPL_MODEL_ORDER)
    print("\nSuppl (Tripso-only) order:", suppl_order)
    suppl_summary = (suppl_table.groupby(["model", "gp"])["spearman_rho"].mean().unstack())
    suppl_summary["GP mean"] = suppl_gp_mean.groupby("model")["spearman_rho"].mean()
    suppl_summary["n_seeds"] = suppl_gp_mean.groupby("model").size()
    print(suppl_summary.round(3).reindex(suppl_order).to_string())

    make_suppl_figure(
        suppl_gp_mean, suppl_order,
        os.path.join(FIG_DIR, f"emd_mixscale_spearman_gpmean_suppl{suffix}"),
    )


if __name__ == "__main__":
    main()
