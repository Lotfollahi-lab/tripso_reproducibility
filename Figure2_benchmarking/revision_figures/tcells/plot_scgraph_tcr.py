"""scGraph on the Zhu T-cell screen, T_tcr-activation only, for a NAMED tripso arm.

``plot_scgraph_bars.py --dataset zhu_tcr10`` already emits this GP's three metrics, but it
picks its tripso bar by a contest (best mean delta on each metric). This script differs in
one way that the paired figures need: **the tripso arm is named, not contested.** On the
biorxiv run that contest hands Rank-PCA and Corr-Weighted-Fixed to ``Tripso`` but Corr-PCA
to ``Tripso_STATE``, so the three panels of one dataset would show two different models.
Naming the arm also makes the scGraph panel and the linear-probing panel
(``plot_gp_f1_tcr.py``) describe the same model rather than merely the same dataset.

Everything else is ``plot_scgraph_bars``: the loader, the palette, the two-panel layout, the
seed averaging, the ``n=`` annotation and the dot convention are imported rather than
reimplemented, so this figure cannot drift from the other scGraph panels.

This script OWNS ``tcells/scgraph/figures``. It writes the same ``main_<gp>_<metric>`` /
``suppl_<gp>_<metric>`` names ``plot_scgraph_bars`` uses -- matching the sibling
``tcells_biorxiv_genes`` folder -- plus a ``.png`` and a ``_values.csv`` each. Because the
filenames would collide, ``zhu_tcr10`` is listed in ``plot_scgraph_bars.VARIANT_DATASETS``
and so is skipped by a bare run of that script; ``--dataset zhu_tcr10`` still works and will
overwrite these with the contested arm.

Which gene set
--------------
``zhu_tcr10`` -- the published paper's curated TCR-activation regulator list restricted to
the 10 genes with the largest downstream response (``n_total_de_genes`` at Stim8hr). That is
11 label classes (10 genes + NTC) against the biorxiv whitelist's 48, so the raw ``true``
scores are NOT comparable with the ``tcells_biorxiv_genes`` figures: a smaller, cleaner class
set is an easier graph to reproduce. The right panel -- the delta over expression-matched
random gene sets -- is the number that survives the change, because the null is recomputed
against the same class set.

Which arm
---------
``Tripso`` in the zhu registry is ``runs/main`` -- the Geneformer-512 gene-embedding arm, NOT
a Global/256-d reference run as the bare ``Tripso`` label means on tahoe. ``Tripso_STATE`` is
the STATE-2048 arm from ``runs_gene_emb/state_learned``. Geneformer-512 is the default here
because it wins both benchmarks on this gene set: scGraph delta +0.141 versus -0.035, and
balanced multiclass macro F1 0.326 versus 0.264.

The panels
----------
    left   bar = ``true`` score against the true GP reference
    right  bar = ``true - mean_null``, how far above the expression-matched random-gene-set
           control that sits

Both carry the same methods in the same order (set by the left panel, descending), so a bar
can be tracked across. Dots are model seeds 0/1/2; the scFM baselines are seed-free and keep
an n=1 mark, which is a property of those baselines rather than a gap in the run.

Usage:
    python plot_scgraph_tcr.py                        # main + suppl, all three metrics
    python plot_scgraph_tcr.py --arm Tripso_STATE
    python plot_scgraph_tcr.py --metric Corr-Weighted-Fixed --no-suppl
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
    METRICS,
    build_figure,
    is_tripso,
    load_dataset,
    load_dims,
)

DATASET = "zhu_tcr10"
GP = "T_tcr-activation"

# scGraph registry name -> (figure-file suffix, human label). The default arm carries no
# suffix so the main figure has the plain name.
ARMS = {
    "Tripso": ("", "Geneformer-512"),
    "Tripso_STATE": ("_STATE", "STATE-2048"),
}


def emit(stem, df, models, metric, dims, title, display, show_baseline_key):
    """One figure (pdf + png) for a method set, plus the ``_values.csv`` behind it.

    Shared by the main and suppl figures so the two cannot diverge in anything but their
    method set and their baseline key.
    """
    # build_figure writes one file per call, so it is called once per extension. The two
    # renders are identical; the cost is a second draw of a small figure.
    for ext in ("pdf", "png"):
        build_figure(df, models, GP, metric, dims, title,
                     f"{stem}.{ext}", order_by="true",
                     show_baseline_key=show_baseline_key, display=display)

    rows = []
    for model in models:
        sub = df[(df["model"] == model) & (df["metric"] == metric)]
        rows.append({
            "model": model,
            "metric": metric,
            "n_seeds": len(sub),
            "true_mean": sub["true"].mean(),
            "mean_null_mean": sub["mean_null"].mean(),
            "delta_mean": sub["delta"].mean(),
            "true_per_seed": ";".join(f"{v:.4f}" for v in sub["true"]),
            "delta_per_seed": ";".join(f"{v:.4f}" for v in sub["delta"]),
        })
    table = pd.DataFrame(rows).sort_values("true_mean", ascending=False)
    table.to_csv(f"{stem}_values.csv", index=False)
    print(table[["model", "n_seeds", "true_mean", "delta_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"  [ok] {os.path.basename(stem)}_values.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # nargs="*" so a bare --arm means "no main figures" -- how "suppl only" is spelled.
    ap.add_argument("--arm", nargs="*", default=["Tripso"], choices=list(ARMS))
    ap.add_argument("--no-suppl", dest="suppl", action="store_false",
                    help="Skip the Tripso-arms-only figure.")
    ap.add_argument("--metric", nargs="+", default=METRICS)
    ap.add_argument("--gp", default=GP)
    ap.add_argument("--results-dir", default=None,
                    help="Override the null-results directory. A relative path is "
                         "resolved inside the gene-set results dir.")
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "scgraph", "figures"))
    args = ap.parse_args()

    cfg = DATASETS[DATASET]
    stem_ds = cfg.get("stem", DATASET)
    results_dir = cfg["results_dir"]
    if args.results_dir:
        results_dir = (args.results_dir if os.path.isabs(args.results_dir)
                       else os.path.join(cfg["results_dir"], args.results_dir))

    print(f"=== {DATASET} | {results_dir} ===")
    per_gp = load_dataset(results_dir, stem_ds, [args.gp])
    if args.gp not in per_gp:
        raise SystemExit(f"no null results for {args.gp} in {results_dir}")
    df = per_gp[args.gp]

    dims = load_dims(stem_ds)
    display = {m: n for (ds, m), n in DISPLAY_LABELS.items() if ds == stem_ds}
    present = set(df["model"])
    baselines = [b for b in BASELINES if b in present]
    print(f"  scFM baselines present: {', '.join(baselines) or '(none)'}")

    os.makedirs(args.fig_dir, exist_ok=True)

    for metric in args.metric:
        if metric not in set(df["metric"]):
            print(f"  [warn] metric {metric!r} not in the results; skipped")
            continue

        for arm in args.arm:
            if arm not in present:
                print(f"  [warn] {arm} has no rows in {results_dir}; skipped")
                continue
            suffix, arm_label = ARMS[arm]
            print(f"\n--- main | {metric} | {arm} ({arm_label}) ---")
            emit(os.path.join(args.fig_dir, f"main_{args.gp}_{metric}{suffix}"),
                 df, [arm] + baselines, metric, dims, cfg["title"], display,
                 show_baseline_key=True)

        # One suppl figure per metric for ALL the Tripso arms: the arm set IS the figure,
        # so it carries no ARMS suffix. Sorted so a missing arm is obvious in the table.
        if args.suppl:
            suppl_models = sorted(m for m in present if is_tripso(m))
            if not suppl_models:
                print(f"\n  [warn] no Tripso arm in {results_dir}; suppl skipped")
            else:
                print(f"\n--- suppl | {metric} | {len(suppl_models)} Tripso arms ---")
                emit(os.path.join(args.fig_dir,
                                  f"suppl_{args.gp}_{metric}"),
                     df, suppl_models, metric, dims, cfg["title"], display,
                     show_baseline_key=False)

    print(f"\n  figures -> {args.fig_dir}")


if __name__ == "__main__":
    sys.exit(main())
