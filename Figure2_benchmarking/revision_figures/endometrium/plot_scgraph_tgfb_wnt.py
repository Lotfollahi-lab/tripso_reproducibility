"""scGraph on endometrium, averaged over TGFb and WNT_lineage, for a NAMED tripso arm.

The endometrium twin of ``tahoe_100m/plot_scgraph_mapk_upr.py``. ``plot_scgraph_bars.py
--dataset endom`` already emits ``main_meanGP_Corr-Weighted-Fixed``, which averages the same
two GPs; this script differs in one way that the paired figure needs:

    **the tripso arm is named, not contested.** ``choose_best_tripso`` picks whichever
    freeze-grid arm has the best mean delta on the metric, which need not be the arm the
    F1 panel probes. The F1 panel next to this one probes ``Tripso_GF_train``
    specifically (``eval_tripso_arms.py``), so this figure names the same arm and the two
    panels describe the same model as well as the same cells.

Everything else -- the loader, the palette, the two-panel layout, the seed/GP averaging, the
``n=`` annotation and the dot convention -- is imported from ``plot_scgraph_bars`` rather
than reimplemented.

The panels
----------
    left   bar = mean ``true`` Corr-Weighted-Fixed over TGFb and WNT_lineage
    right  bar = mean ``true - mean_null``, i.e. how far above the expression-matched
           random-gene-set control that sits

Same methods, same order in both (set by the left panel, descending). figsize 8x4 -- two
4x4 panels side by side.

Design decisions
----------------
* **WNT_lineage, not WNT.** The 3-class ``WNT`` key is scored but never plotted: a Spearman
  correlation over a 3-element column takes only a handful of discrete values, so every GP
  method ties there (all of them at Rank-PCA 0.8333). See the docstring of
  ``run_scgraph_endom.py``. ``DATASETS["endom"]["gps"]`` already excludes it.
* **Corr-Weighted-Fixed only.** The one metric whose true and null scores share a footing:
  w_i = 1 / R_GP,i is pinned to the true GP reference and reused for every null draw, so the
  right panel's delta is interpretable. Plain ``Corr-Weighted`` redraws its weights from
  whichever reference is in play.
* **Seeds averaged within a GP first, then GPs averaged**, so the bar is a mean of two
  per-GP means and the dots are those two per-GP values -- a 3-seed arm does not outvote a
  1-run baseline. The dots show how much TGFb and WNT_lineage disagree, NOT seed spread; the
  legend says so. Seed counts still drive the ``n=`` annotation.
* **Methods = the named tripso arm + the scored scFM baselines.** Expimap and Spectra are
  not in the scGraph results -- they are GP-factor models scored by the linear probe, not
  embedding baselines -- so this figure's method set is necessarily different from the F1
  figure's. The other tripso arms, the random-init controls and the gpMean ablation are
  covered by ``plot_scgraph_bars``' ``suppl_*`` figures, where gpMean is the hollow bar.

Reads  ``02.2_benchmark_scFM_endom/evaluation_metrics/scgraph/
        scgraph_null_results_endom_{TGFb,WNT_lineage}.csv``
Writes ``endometrium/scgraph/figures/main_TGFb_WNTlineage_Corr-Weighted-Fixed.{pdf,png}``
       plus a ``_values.csv`` with the plotted numbers.

Environment: any venv with pandas + matplotlib (e.g. lightning2). No GPU, no embeddings.

Usage:
    python plot_scgraph_tgfb_wnt.py
    python plot_scgraph_tgfb_wnt.py --arm Tripso_STATE_frozen
    python plot_scgraph_tgfb_wnt.py --arm Tripso_GF_train Tripso_STATE_train
"""

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_ROOT = os.path.dirname(HERE)              # 02_benchmarking_revision_figures

sys.path.insert(0, FIG_ROOT)
from plot_scgraph_bars import (               # noqa: E402
    BASELINES,
    DATASETS,
    DISPLAY_LABELS,
    average_across_gps,
    build_figure,
    load_dataset,
    load_dims,
)

DATASET = "endom"
METRIC = "Corr-Weighted-Fixed"
GPS = ["TGFb", "WNT_lineage"]

# scGraph registry name -> (figure-file suffix, human label). Same labels as
# eval_tripso_arms.py, so a figure pair can be matched by arm.
ARMS = {
    "Tripso_GF_train": ("", "Geneformer-512"),
    "Tripso_GF_frozen": ("_GFfrozen", "Geneformer-512 (frozen)"),
    "Tripso_STATE_train": ("_STATE", "STATE"),
    "Tripso_STATE_frozen": ("_STATEfrozen", "STATE (frozen)"),
}
DEFAULT_ARMS = ["Tripso_GF_train"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", nargs="+", default=DEFAULT_ARMS, choices=list(ARMS))
    ap.add_argument("--gps", nargs="+", default=GPS,
                    help="GPs to average over (default: TGFb WNT_lineage).")
    ap.add_argument("--metric", default=METRIC)
    ap.add_argument("--results-dir", default=None,
                    help="Override the null-results directory. A relative path is "
                         "resolved inside the endom scgraph dir.")
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "scgraph", "figures"))
    args = ap.parse_args()

    cfg = DATASETS[DATASET]
    results_dir = cfg["results_dir"]
    if args.results_dir:
        results_dir = (args.results_dir if os.path.isabs(args.results_dir)
                       else os.path.join(cfg["results_dir"], args.results_dir))

    print(f"=== {DATASET} | {results_dir} ===")
    per_gp = load_dataset(results_dir, DATASET, args.gps)
    missing = [gp for gp in args.gps if gp not in per_gp]
    if missing:
        raise SystemExit(f"no null results for {missing} -- cannot average")

    avg, seed_counts = average_across_gps(per_gp)
    avg = avg[avg["metric"] == args.metric]
    if avg.empty:
        raise SystemExit(f"metric {args.metric!r} is not in the results")

    dims = load_dims(DATASET)
    display = {m: n for (ds, m), n in DISPLAY_LABELS.items() if ds == DATASET}
    present = set(avg["model"])
    baselines = [b for b in BASELINES if b in present]
    print(f"  scFM baselines present: {', '.join(baselines) or '(none)'}")

    os.makedirs(args.fig_dir, exist_ok=True)
    shown = f"mean of {len(per_gp)} GPs ({', '.join(per_gp)})"

    for arm in args.arm:
        if arm not in present:
            print(f"  [warn] {arm} has no rows in {results_dir}; skipped")
            continue
        suffix, arm_label = ARMS[arm]
        models = [arm] + baselines
        stem = os.path.join(args.fig_dir,
                            f"main_TGFb_WNTlineage_{args.metric}{suffix}")

        print(f"\n--- {arm} ({arm_label}) ---")
        # build_figure writes one file per call, so it is called once per extension.
        for ext in ("pdf", "png"):
            build_figure(avg, models, shown, args.metric, dims, cfg["title"],
                         f"{stem}.{ext}", order_by="true", show_baseline_key=True,
                         dot_label="per-GP means", seed_counts=seed_counts,
                         display=display)

        rows = []
        for model in models:
            sub = avg[avg["model"] == model]
            per_gp_true, per_gp_delta = [], []
            for gp in per_gp:
                g = per_gp[gp]
                g = g[(g["model"] == model) & (g["metric"] == args.metric)]
                per_gp_true.append(f"{gp}={g['true'].mean():.4f}")
                per_gp_delta.append(f"{gp}={g['delta'].mean():.4f}")
            rows.append({
                "model": model, "metric": args.metric,
                "n_gps": len(sub), "n_seeds": seed_counts.get(model, 0),
                "true_mean": sub["true"].mean(),
                "delta_mean": sub["delta"].mean(),
                "mean_null_mean": sub["mean_null"].mean(),
                "true_per_gp": ";".join(per_gp_true),
                "delta_per_gp": ";".join(per_gp_delta),
            })
        table = pd.DataFrame(rows).sort_values("true_mean", ascending=False)
        table.to_csv(f"{stem}_values.csv", index=False)
        print(table[["model", "n_gps", "n_seeds", "true_mean", "delta_mean"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"  [ok] {os.path.basename(stem)}_values.csv")

    print(f"\n  figures -> {args.fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
