"""scGraph on tahoe, averaged over MAPK (all) and UPR only, for a NAMED tripso arm.

``plot_scgraph_bars.py --dataset tahoe`` already emits ``main_meanGP_Corr-Weighted-Fixed``,
which averages all 17 tahoe GPs and picks its tripso bar by a contest (best mean delta on
the metric). This script differs in exactly two ways, both of which the figure it feeds
needs:

  1. **Two GPs, not 17.** MAPK and UPR are the programs the linear-probing figure probes
     (``plot_gp_f1_summary.py``), so restricting the average makes the scGraph panel and
     the F1 panel describe the same cells rather than merely the same dataset.
  2. **The tripso arm is named, not contested.** One figure per gene-embedding arm --
     ``Tripso_S_train`` (STATE-2048) and ``Tripso_GF_train`` (Geneformer-512). The
     contest in ``choose_best_tripso`` would silently hand both figures the same winner.

Everything else is ``plot_scgraph_bars``: the loader, the palette, the two-panel layout,
the seed/GP averaging, the ``n=`` annotation and the dot convention are imported rather
than reimplemented, so this figure cannot drift from the other scGraph panels.

The panels
----------
    left   bar = mean ``true`` Corr-Weighted-Fixed over MAPK and UPR
    right  bar = mean ``true - mean_null``, i.e. how far above the expression-matched
           random-gene-set control that sits

Both panels carry the same methods in the same order (set by the left panel, descending),
so a bar can be tracked across. figsize is 8x4 -- two 4x4 panels side by side.

Design decisions
----------------
* **Corr-Weighted-Fixed only.** It is the one metric whose true and null scores share a
  footing: w_i = 1 / R_GP,i is pinned to the true GP reference and reused for every null
  draw, so the right panel's delta is interpretable. Plain ``Corr-Weighted`` redraws its
  weights from whichever reference is in play; Rank-PCA / Corr-PCA are plotted per-GP
  elsewhere but are not worth collapsing to a headline. See ``_score_graphs`` in
  ``scgraph_null_core.py``.
* **Seeds averaged within a GP first, then GPs averaged.** So the bar is a mean of two
  per-GP means and the dots are those two per-GP values -- an arm with 3 seeds on one GP
  does not outvote a 1-seed baseline on the other. The dots therefore show how much MAPK
  and UPR disagree, NOT seed spread; the legend says so. Seed counts still drive the ``n=``
  annotation, via ``average_across_gps``' second return value.
* **MAPK here is the widened MAPK.** ``results_allgp`` is the 17-GP run, whose MAPK keeps
  every drug mapping to MAPK (MEK + RAF + Other MAPK, 20 labels) rather than the 6-label
  MEK-only restriction of ``results_nrand100``. That is the same definition as the
  ``MAPK_all`` probe key. UPR is unchanged between the two runs.
* **Methods = the named tripso arm + the scored scFM baselines.** Expimap and Spectra are
  not in the scGraph results at all -- they are GP-factor models scored by the linear
  probe, not embedding baselines -- so this figure's method set is necessarily different
  from the F1 figure's. ``Tripso_ref_Global`` and the frozen arms are excluded from the
  *main* figures, which show one tripso bar; the suppl figure below carries them.

The suppl companion
-------------------
``suppl_MAPK_UPR_<metric>`` is the same two panels over the same MAPK+UPR average, with
plot_scgraph_bars' **suppl** method set instead: every Tripso arm present and no scFM
baselines. It is the MAPK+UPR analogue of ``suppl_meanGP_Corr-Weighted-Fixed.pdf`` and
answers the question the main figure cannot -- how the gene-embedding init and the
freeze/train choice move the score -- on the same two GPs the linear probe uses.

It is **one figure, not one per arm.** The arm set is the whole point of it, so ``--arm``
does not apply and the file carries no ``_GF`` suffix. On tahoe that is 4 bars after seed
collapsing -- the freeze grid, {STATE, Geneformer} x {frozen, trainable} -- so every bar
differs from every other in the init or the freeze flag and nothing else. The bare
``Tripso`` arm (Tripso_ref_Global) is a different architecture and is excluded; see
``SUPPL_EXCLUDE``, which is where this figure's method set departs from plot_scgraph_bars'.

runs_gene_emb has no random-init arm and no gpMean head on tahoe, so unlike the jiang and
endometrium suppl figures this one has no grey or hollow control bar; the right panel's
random-gene-set delta is the control. ``--no-suppl`` skips it.

The second suppl companion
--------------------------
``suppl_vs_STATE_MAPK_UPR_<metric>`` is three bars: ``Tripso_S_train``, ``Tripso_GF_train``
and the **STATE** scFM baseline. It is the only figure here that mixes Tripso arms with a
single named baseline, and that is the point -- Tripso_S_train is initialised from STATE's
own gene-embedding lookup table, so STATE beside it asks whether training the GP transformer
on those embeddings beats the model they came from, with Tripso_GF_train giving the same
answer from the Geneformer init. The first suppl figure cannot show this (no baselines) and
the main figures cannot either (one Tripso bar, so the two inits never appear together).

Bars keep the shared palette -- navy for the two Tripso arms, light blue for STATE -- and
the scFM key is drawn, so the baseline never reads as a third Tripso arm. ``--no-suppl-state``
skips it; ``SUPPL2_MODELS`` is the method set.

Reads  ``10_revisions_tahoe/evaluation_metrics/scgraph/results_allgp/
        scgraph_null_results_tahoe_{MAPK,UPR}.csv``
Writes ``tahoe_100m/scgraph/figures/main_MAPK_UPR_Corr-Weighted-Fixed{_GF}.{pdf,png}``,
       ``.../suppl_MAPK_UPR_Corr-Weighted-Fixed.{pdf,png}`` and
       ``.../suppl_vs_STATE_MAPK_UPR_Corr-Weighted-Fixed.{pdf,png}``, each plus a
       ``_values.csv`` with the plotted numbers.

Environment: any venv with pandas + matplotlib (e.g. lightning2). No GPU, no embeddings.

Usage:
    python plot_scgraph_mapk_upr.py                      # both arms + both suppl figures
    python plot_scgraph_mapk_upr.py --arm Tripso_S_train
    python plot_scgraph_mapk_upr.py --arm                # bare --arm = suppl figures only
    python plot_scgraph_mapk_upr.py --no-suppl           # main + vs-STATE, no arm sheet
    python plot_scgraph_mapk_upr.py --no-suppl-state     # everything but the vs-STATE one
    python plot_scgraph_mapk_upr.py --gps MAPK UPR G2M_checkpoint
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
    is_tripso,
    load_dataset,
    load_dims,
)

DATASET = "tahoe"
METRIC = "Corr-Weighted-Fixed"
GPS = ["MAPK", "UPR"]

# scGraph registry name -> (figure-file suffix, human label). These are the trainable
# gene-embedding arms, the same two runs the linear probe scores as Tripso_S / Tripso_GF.
ARMS = {
    "Tripso_S_train": ("", "STATE-2048"),
    "Tripso_GF_train": ("_GF", "Geneformer-512"),
}

# Dropped from the suppl figure. ``Tripso`` on tahoe is TAHOE_global_model -- the reference
# training's Global model, which DISPLAY_LABELS shows as ``Tripso_ref_Global``. It is NOT a
# member of the freeze grid: gpTransformerGlobal with a 256-d latent behind a ReduceDim
# layer, 5 epochs at lr 1e-3 plus global_loss/lambda_clf_loss, against the grid's
# gpTransformerBase / latent = hidden_size / 20 epochs at lr 1e-4 (see the DISPLAY_LABELS
# note in plot_scgraph_bars). plot_scgraph_bars' suppl figures keep it, and on a 17-GP sheet
# it reads as one more row; on a 5-bar panel it reads as a grid arm that beat two of them,
# which is a comparison the differing architecture does not support. So the suppl figure
# here is exactly the 2x2 freeze grid: {STATE, Geneformer} x {frozen, trainable}.
SUPPL_EXCLUDE = ["Tripso"]

# The SECOND suppl figure: the two trainable gene-embedding arms next to STATE itself.
# Unlike the first suppl figure this one deliberately KEEPS a baseline bar, because the
# baseline is the comparison: Tripso_S_train is initialised from STATE's own gene-embedding
# lookup table, so STATE beside it asks whether training the GP transformer on those
# embeddings beats the model they came from, and Tripso_GF_train is the Geneformer-init
# counterpart answering the same question from the other init. Three bars, one question.
#
# Order here is only a filter and a fallback print order -- build_figure sorts by value.
SUPPL2_MODELS = ["Tripso_S_train", "Tripso_GF_train", "STATE"]


def emit(stem, avg, per_gp, models, metric, dims, title, shown, seed_counts, display,
         show_baseline_key):
    """One figure (pdf + png) for a method set, plus the ``_values.csv`` behind it.

    Shared by the main and suppl figures so the two cannot diverge in anything but their
    method set and their baseline key: same average, same panels, same table columns.
    """
    # build_figure writes one file per call, so it is called once per extension. The two
    # renders are identical; the cost is a second draw of a small figure.
    for ext in ("pdf", "png"):
        build_figure(avg, models, shown, metric, dims, title,
                     f"{stem}.{ext}", order_by="true",
                     show_baseline_key=show_baseline_key,
                     dot_label="per-GP means", seed_counts=seed_counts,
                     display=display)

    # The plotted numbers, plus the per-GP values behind each dot.
    rows = []
    for model in models:
        sub = avg[avg["model"] == model]
        per_gp_true, per_gp_delta = [], []
        for gp in per_gp:
            g = per_gp[gp]
            g = g[(g["model"] == model) & (g["metric"] == metric)]
            per_gp_true.append(f"{gp}={g['true'].mean():.4f}")
            per_gp_delta.append(f"{gp}={g['delta'].mean():.4f}")
        rows.append({
            "model": model,
            "metric": metric,
            "n_gps": len(sub),
            "n_seeds": seed_counts.get(model, 0),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # nargs="*" rather than "+" so a bare --arm means "no main figures" -- how "suppl
    # figure only" is spelled, the mirror of --no-suppl.
    ap.add_argument("--arm", nargs="*", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--no-suppl", dest="suppl", action="store_false",
                    help="Skip suppl_MAPK_UPR_<metric> (all Tripso arms, no baselines).")
    ap.add_argument("--no-suppl-state", dest="suppl_state", action="store_false",
                    help="Skip suppl_vs_STATE_MAPK_UPR_<metric> (the two trainable "
                         "gene-embedding arms + STATE).")
    ap.add_argument("--gps", nargs="+", default=GPS,
                    help="GPs to average over (default: MAPK UPR).")
    ap.add_argument("--metric", default=METRIC)
    ap.add_argument("--results-dir", default=None,
                    help="Override the null-results directory. A relative path is "
                         "resolved inside the tahoe scgraph dir.")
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
    # The title spells the GPs out; the filename stays terse. "MAPK" in results_allgp is
    # the widened MAPK, hence the "(all)" in the title -- see the module docstring.
    shown = f"mean of {len(per_gp)} GPs ({', '.join(per_gp)})".replace(
        "MAPK", "MAPK (all)")

    for arm in args.arm:
        if arm not in present:
            print(f"  [warn] {arm} has no rows in {results_dir}; skipped")
            continue
        suffix, arm_label = ARMS[arm]
        print(f"\n--- main | {arm} ({arm_label}) ---")
        emit(os.path.join(args.fig_dir, f"main_MAPK_UPR_{args.metric}{suffix}"),
             avg, per_gp, [arm] + baselines, args.metric, dims, cfg["title"],
             shown, seed_counts, display, show_baseline_key=True)

    # One suppl figure for all the arms, not one per arm: the arm set IS the figure, so it
    # carries no ARMS suffix. Sorted so a missing arm is obvious in the printed table --
    # same rule as plot_scgraph_bars' suppl_ figures, whose method set this reproduces.
    if args.suppl:
        suppl_models = sorted(m for m in present
                              if is_tripso(m) and m not in SUPPL_EXCLUDE)
        if not suppl_models:
            print(f"\n  [warn] no Tripso arm in {results_dir}; suppl figure skipped")
        else:
            print(f"\n--- suppl | {len(suppl_models)} Tripso arms ---")
            emit(os.path.join(args.fig_dir, f"suppl_MAPK_UPR_{args.metric}"),
                 avg, per_gp, suppl_models, args.metric, dims, cfg["title"],
                 shown, seed_counts, display, show_baseline_key=False)

    # The second suppl figure. It keeps its baseline (see SUPPL2_MODELS), so unlike the
    # first one it is drawn with the scFM key. An arm that is not in the results is dropped
    # with a warning rather than silently, since here a missing bar is the whole comparison.
    if args.suppl_state:
        models = [m for m in SUPPL2_MODELS if m in present]
        absent = [m for m in SUPPL2_MODELS if m not in present]
        if absent:
            print(f"\n  [warn] suppl_vs_STATE figure is missing {absent} in {results_dir}")
        if not models:
            print("\n  [warn] none of SUPPL2_MODELS is in the results; figure skipped")
        else:
            print(f"\n--- suppl vs STATE | {', '.join(models)} ---")
            emit(os.path.join(args.fig_dir, f"suppl_vs_STATE_MAPK_UPR_{args.metric}"),
                 avg, per_gp, models, args.metric, dims, cfg["title"],
                 shown, seed_counts, display, show_baseline_key=True)

    print(f"\n  figures -> {args.fig_dir}")


if __name__ == "__main__":
    sys.exit(main())
