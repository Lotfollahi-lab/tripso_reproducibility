"""Combined scGraph figure: three metrics x (one row per GP + a mean row).

Layout
------
    columns : the three scGraph metrics (Corr-Weighted, Rank-PCA, Corr-PCA)
    rows    : one per GP, then a final row averaging across GPs

Every panel shows the same methods in the same left-to-right order, so a column reads
top-to-bottom as "does this method hold up across GPs?". The order is set once, by the
mean row of the primary metric, descending.

Bar height is the mean over Tripso seeds; the individual seeds are overlaid as dots. In the
mean row the dots are the per-GP values instead, since that is the variation being
averaged over there; the row title says so.

Method labels carry the embedding dimensionality -- ``Tripso_S_train (2048)`` -- read from
the embedding datasets themselves via run_scgraph_<dataset>.MODEL_PATHS rather than
hardcoded. Dimensionality ranges from 256 to 2048 across methods. ``--no-dims`` skips the
lookup if the embeddings are not mounted.

Source
------
``--source null`` (default) reads the ``true`` column of ``scgraph_null_results_*.csv``.
That is the same quantity ``scgraph_results_*.csv`` reports -- the null run scores the
identical model graphs against the identical true reference. ``--source primary`` reads
``scgraph_results_*.csv`` instead.

Usage
-----
    python plot_combined.py
    python plot_combined.py --results-dir null_fixedweight
    python plot_combined.py --source primary --results-dir .
    python plot_combined.py --metrics Corr-Weighted Corr-Weighted-Fixed Rank-PCA
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

matplotlib.rcParams["pdf.fonttype"] = 42      # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42

HERE = os.path.dirname(os.path.abspath(__file__))

# Two categorical slots: Tripso vs baseline. Same dark-blue/light-blue semantics as
# plot_scgraph.py and plot_scgraph_null.py, but stepped to values that pass the palette
# checks -- navy/lightblue fails the lightness band (0.271 / 0.856), the chroma floor
# (lightblue reads gray at 0.049) and sits at 1.49:1 against white, which is genuinely
# faint in print. The pair below is inside the L 0.43-0.77 band, clears the chroma floor,
# and separates by dE 26 for normal vision and 24-26 under protan/tritan simulation.
# Its one WARN (light step at 2.59:1 vs surface) is discharged by the relief the figure
# already has: every bar is named on the x axis, so identity is never colour-alone.
# PALETTES["legacy"] reproduces the sibling figures exactly if they are shown side by side.
# Light-surface only; these are print figures and there is no dark variant.
PALETTES = {
    "default": ("#27509B", "#6BA3DC"),
    "legacy": ("navy", "lightblue"),
}
TRIPSO_COLOR, OTHER_COLOR = PALETTES["default"]
# Tripso_Random_* = Tripso arms initialised from a random gene-embedding table (the negative
# control). Own grey in both palettes so the control never reads as a pretrained-embedding
# Tripso bar; matches "Random" in the gene-embedding ablation figures.
RANDOM_COLOR = "#b0b0b0"
RANDOM_PREFIX = "Tripso_Random"
EXCLUDE = ["X_scVI", "X_umap"]

DEFAULT_METRICS = ["Corr-Weighted", "Rank-PCA", "Corr-PCA"]
PRIMARY_METRIC = "Corr-Weighted"

_SEED_RE = re.compile(r"__seed\d+$")


def strip_seed(name):
    """``Tripso_GF_train__seed0`` -> ``Tripso_GF_train``."""
    return _SEED_RE.sub("", str(name))


def method_color(name, palette=None):
    tripso, other = palette or (TRIPSO_COLOR, OTHER_COLOR)
    name = str(name)
    # Matched on the registered label, not the substring "random", so nothing else is caught.
    if name.startswith(RANDOM_PREFIX):
        return RANDOM_COLOR
    return tripso if "tripso" in name.lower() else other


# ── Embedding dimensionality ─────────────────────────────────────────────────

def load_embedding_dims(dataset):
    """{method: n_dims}, read from the scored embeddings themselves.

    Imports the dataset's primary runner for MODEL_PATHS and reads ONE row per model --
    the HuggingFace features declare a variable-length Sequence (length -1), so the width
    has to come from a row. Returns {} on any failure; labels then omit the dimension
    rather than showing a guessed one.
    """
    try:
        import importlib

        from datasets import load_from_disk

        base = importlib.import_module(f"run_scgraph_{dataset}")
    except Exception as exc:                                    # noqa: BLE001
        print(f"  [warn] cannot import run_scgraph_{dataset} ({exc}); labels without dims")
        return {}

    is_complete = getattr(base, "is_complete_split", os.path.isdir)
    gps = getattr(base, "GPS", [])
    dims = {}
    for name, paths in getattr(base, "MODEL_PATHS", {}).items():
        try:
            path = next((p for p in paths if is_complete(p)), None)
            if path is None:
                continue
            ds = load_from_disk(path)
            col = next((g for g in gps if g in ds.column_names), None)
            if col is None:
                continue
            dims[name] = len(ds[0][col])
        except Exception as exc:                                # noqa: BLE001
            print(f"  [warn] no dimension for {name}: {exc}")
    return dims


def label_for(method, dims):
    d = dims.get(method)
    return f"{method} ({d})" if d else str(method)


# ── Loading ──────────────────────────────────────────────────────────────────

def load_null(results_dir, dataset):
    """{gp: DataFrame[model, metric, value]} from the null CSVs' ``true`` column."""
    out = {}
    pattern = os.path.join(results_dir, f"scgraph_null_results_{dataset}_*.csv")
    for path in sorted(glob.glob(pattern)):
        gp = os.path.basename(path).replace(
            f"scgraph_null_results_{dataset}_", "").replace(".csv", "")
        df = pd.read_csv(path)
        df["model"] = df["obsm"].map(strip_seed)
        out[gp] = df[["model", "metric", "true"]].rename(columns={"true": "value"})
    return out


def load_primary(results_dir, dataset, metrics):
    """Same shape, from scgraph_results_*.csv, expanding the ``_seedvals`` columns."""
    out = {}
    pattern = os.path.join(results_dir, f"scgraph_results_{dataset}_*.csv")
    for path in sorted(glob.glob(pattern)):
        key = os.path.basename(path).replace(
            f"scgraph_results_{dataset}_", "").replace(".csv", "")
        if key.endswith(("_fine_batch", "_scaled")):   # variants, not the main run
            continue
        df = pd.read_csv(path, index_col=0)
        rows = []
        for model, r in df.iterrows():
            for m in metrics:
                col = f"{m}_seedvals"
                if col in df.columns and isinstance(r.get(col), str):
                    vals = [float(v) for v in str(r[col]).split(";") if v]
                elif m in df.columns:
                    vals = [float(r[m])]
                else:
                    continue
                rows.extend({"model": model, "metric": m, "value": v} for v in vals)
        out[key] = pd.DataFrame(rows)
    return out


# ── Plot ─────────────────────────────────────────────────────────────────────

def build_figure(per_gp, metrics, dims, dataset, out_stem, palette):
    gps = list(per_gp)
    n_rows, n_cols = len(gps) + 1, len(metrics)

    # model -> metric -> {gp: [values]}
    tidy = {}
    for gp, df in per_gp.items():
        df = df[~df["model"].isin(EXCLUDE)]
        for (model, metric), grp in df.groupby(["model", "metric"]):
            tidy.setdefault(model, {}).setdefault(metric, {})[gp] = (
                grp["value"].dropna().tolist())

    # One ordering everywhere: the mean row of the primary metric, descending.
    order_metric = PRIMARY_METRIC if any(
        PRIMARY_METRIC in v for v in tidy.values()) else metrics[0]

    def mean_across_gps(model, metric):
        per = tidy.get(model, {}).get(metric, {})
        gp_means = [np.mean(v) for v in per.values() if len(v)]
        return float(np.mean(gp_means)) if gp_means else np.nan

    models = sorted(tidy, key=lambda m: -np.nan_to_num(
        mean_across_gps(m, order_metric), nan=-np.inf))
    labels = [label_for(m, dims) for m in models]
    colors = [method_color(m, palette) for m in models]
    x = np.arange(len(models))

    # ~0.30 in per bar plus axis furniture, per panel; the extra height is for the
    # rotated method labels under the bottom row only.
    panel_w = 0.30 * len(models) + 1.1
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_w * n_cols, 2.35 * n_rows + 2.2),
        sharex="col", sharey="col", squeeze=False,
    )

    for ci, metric in enumerate(metrics):
        for ri in range(n_rows):
            ax = axes[ri][ci]
            is_mean_row = ri == len(gps)

            if is_mean_row:
                heights = [mean_across_gps(m, metric) for m in models]
                # dots = the per-GP values being averaged, not seeds
                dots = [[np.mean(v) for v in tidy.get(m, {}).get(metric, {}).values()
                         if len(v)] for m in models]
            else:
                gp = gps[ri]
                vals = [tidy.get(m, {}).get(metric, {}).get(gp, []) for m in models]
                heights = [np.mean(v) if len(v) else np.nan for v in vals]
                dots = vals

            ax.bar(x, heights, color=colors, width=0.72, linewidth=0)
            for xi, vs in enumerate(dots):
                if len(vs) > 1:
                    ax.scatter([xi] * len(vs), vs, s=11, color="0.15",
                               zorder=3, linewidths=0)

            ax.axhline(0, color="0.6", linewidth=0.8)
            ax.grid(axis="y", color="0.9", linewidth=0.7)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("0.6")
            ax.tick_params(axis="both", labelsize=8, color="0.6")

            if ri == 0:
                ax.set_title(metric, fontsize=11, pad=8)
            if ci == 0:
                row = ("mean across GPs\n(dots = per-GP values)" if is_mean_row
                       else f"{gps[ri]}\n(dots = seeds)")
                ax.set_ylabel(row, fontsize=9.5)
            if ri == n_rows - 1:
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha="right", ma="right",
                                   fontsize=8)

    handles = [
        Patch(facecolor=palette[0], label="Tripso"),
        Patch(facecolor=RANDOM_COLOR, label="Tripso (random init)"),
        Patch(facecolor=palette[1], label="Baseline"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.15",
               markersize=5, label="individual seeds / GPs"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, 0.972))
    fig.suptitle(f"scGraph — {dataset}   ·   correlation with the expression-space GP graph",
                 fontsize=12.5, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {len(models)} methods x {n_cols} metrics x {n_rows} rows "
          f"-> {out_stem}.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="jiang")
    ap.add_argument("--source", choices=["null", "primary"], default="null")
    ap.add_argument("--results-dir", default="null_fixedweight",
                    help="Directory holding the results CSVs (default: null_fixedweight).")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--no-dims", action="store_true",
                    help="Skip the embedding-dimension lookup (labels without dims).")
    ap.add_argument("--palette", choices=sorted(PALETTES), default="default",
                    help="'default' is the validated pair; 'legacy' matches the "
                         "navy/lightblue of the sibling scgraph figures.")
    ap.add_argument("--out", default=None, help="Output stem (default: alongside the CSVs).")
    args = ap.parse_args()

    results_dir = args.results_dir
    if not os.path.isabs(results_dir):
        results_dir = os.path.join(HERE, results_dir)

    per_gp = (load_null(results_dir, args.dataset) if args.source == "null"
              else load_primary(results_dir, args.dataset, args.metrics))
    if not per_gp:
        raise RuntimeError(
            f"No {args.source} results for dataset {args.dataset!r} in {results_dir}")
    print(f"Loaded {len(per_gp)} GP(s) from {results_dir}: {list(per_gp)}")

    dims = {} if args.no_dims else load_embedding_dims(args.dataset)
    if dims:
        print(f"  embedding dims: {dims}")

    out_stem = args.out or os.path.join(results_dir, f"scgraph_combined_{args.dataset}")
    build_figure(per_gp, args.metrics, dims, args.dataset, out_stem,
                 PALETTES[args.palette])


if __name__ == "__main__":
    main()
