"""Endometrium GP linear probing, collapsed to one average-F1 number per (method, GP).

The endometrium twin of ``tahoe_100m/plot_gp_f1_summary.py``, sharing its aggregation,
palette and figure via ``../gp_f1_summary_core.py``. Where the tahoe probe classifies drug
MoA within a GP, the endometrium probe classifies the biology each GP is supposed to
encode:

    TGFb  ->  menstrual stage (Proliferative vs Secretory), in Mesenchymal cells
    WNT   ->  epithelial cell type -- ``ct_broad`` (Ciliated vs Secretory) on the figure,
              and the granular 8-class ``celltype`` in the supplementary table

Both come from the logistic-regression head of ``02.2_benchmark_scFM_endom/eval.py``, which
every method here goes through.

``--suffix _fixciliated`` reads the probe outputs in which ``ct_broad`` counts preCiliated
cells as Ciliated (``CILIATED_CLASSES = (Ciliated, preCiliated)`` in eval.py), from
``linear_probing_seeds_fixciliated/``, and writes ``linear_probing_fixciliated/``; the
supplementary tables are built from that directory. The granular ``celltype`` task and the
TGFb stage task do not depend on this label rule.

Every method is on one split (``--baselines aligned``, the default)
------------------------------------------------------------------
All three methods are scored on TRIPSO's partition, drawn with ``train_tripso.DATA_SEED = 0``
-- so the bars describe the same test cells and the comparison is paired:

* **tripso** -- model seeds 0/1/2 of ``runs_tripso/geneformer_update_emb``, i.e. the
  ``Tripso_GF_train`` arm the scGraph panel reports, scored by
  ``02.2_benchmark_scFM_endom/eval_tripso_arms.py``. All three seeds share the one split
  (``data_seed`` is deliberately not the model seed), so they differ only in initialisation.
* **Expimap** -- trained on that split, seeds 0/1/2, by
  ``02.2_benchmark_scFM_endom/run_expimap.py``, with the 02.1 endometrium hyperparameters.
  Training on this split is necessary: the 02.1 Expimap latents were fitted on the 02.1 train
  split, ~90% of which lies inside tripso's test split, so re-scoring them on tripso's test
  idx would leak.
* **Spectra** -- not retrained: SPECTRA is fitted on all 313,527 cells, so its latents
  already cover every cell and re-splitting them is exact. ``eval_baselines_splits.py``
  re-probes the three 02.1 fits (``spectra_{1,2,3}`` -> ``seed_{0,1,2}``, recorded in
  ``sources.json``). Caveat: SPECTRA saw the test cells while fitting, so its bar is not a
  held-out score in the sense the other two are.

Either way the sd is a spread over three independent fits of the same method. The
``replicates`` column of the CSVs records which is which.

``--baselines legacy``
----------------------
Reads the 02.1 ``run_{1,2,3}`` outputs, which sit on the 02.1 split (split seed 2 --
``gpEval(seed=2)``). Against tripso's seed-0 split that is a different ~10% draw of the same
cells: identical universe and split sizes, but test sets sharing only 3,195 / 31,354 = 10.2%
of members, what two independent 10% draws share by chance. A variance source rather than a
bias, but unpaired, so that figure carries a footnote saying so and is written to its own
``_legacysplit`` stem. The supplementary CSV keeps a per-class ``support`` column either
way, which is where the draw sizes can be read off. ``--suffix`` is not available here, so
the legacy ``ct_broad`` labels count preCiliated cells as Secretory.

Two outputs
-----------
``gp_f1_per_class_all.csv``  every task x class x method: mean, sd, per-replicate values
                             and test support. Includes the granular 8-class WNT task,
                             which the figure does not plot.
``gp_f1_summary.{pdf,png}``  figsize 4x4, x = method, one bar per GP (+ ``_values.csv``).

Environment: any venv with pandas + matplotlib (e.g. lightning2). No GPU, no embeddings.

Usage:
    python plot_gp_f1_summary.py
    python plot_gp_f1_summary.py --arm Tripso_GF_frozen     # if that arm has been scored
    python plot_gp_f1_summary.py --ylim01
    python plot_gp_f1_summary.py --suffix _fixciliated   # linear_probing_seeds_fixciliated/
                                                       # -> linear_probing_fixciliated/
"""

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_ROOT = os.path.dirname(HERE)              # 02_benchmarking_revision_figures
REPRO_ROOT = os.path.dirname(FIG_ROOT)

sys.path.insert(0, FIG_ROOT)
from gp_f1_summary_core import (              # noqa: E402
    N_REPS_EXPECTED, build_figure, per_class_table, summary_table,
)

TRIPSO_PROBE = os.path.join(REPRO_ROOT, "02.2_benchmark_scFM_endom", "evaluation_metrics",
                            "linear_probing_seeds")
BASELINE_PROBE = os.path.join(REPRO_ROOT, "02.1_benchmarking_repeat", "endometrium",
                              "evaluation_metrics")
OUT_DIR = os.path.join(HERE, "linear_probing")

SEEDS = [0, 1, 2]
RUNS = ["run_1", "run_2", "run_3"]

# GP key -> (probe result filename, figure label). The GP key is the name used everywhere
# else in these figures (scGraph, gpdb); the filename encodes which label column was
# predicted from it.
TASKS = {
    "TGFb": ("stage_id_from_TGFb.csv", "TGFb → stage"),
    "WNT": ("ct_broad_id_from_WNT.csv", "WNT → cell type"),
    # Scored and tabulated but not plotted: 8 granular epithelial classes, several of them
    # small (preCiliated n=47 in the tripso test draw). Kept in the CSV because it is the
    # more discriminating task.
    "WNT_granular": ("celltype_id_from_WNT.csv", "WNT → cell type (8-class)"),
}
PLOT_GPS = ["TGFb", "WNT"]

# tripso arm label (as registered by eval_tripso_arms.py / run_scgraph_endom.py) -> the
# name it gets on the figure.
ARMS = {
    "Tripso_GF_train": "Geneformer-512",
    "Tripso_GF_frozen": "Geneformer-512 (frozen)",
    "Tripso_STATE_train": "STATE",
    "Tripso_STATE_frozen": "STATE (frozen)",
}
BASELINES = {"expimap": "Expimap", "spectra": "Spectra"}

# Where the Expimap / Spectra probe results come from. Two sources, and the choice decides
# whether the figure is a paired comparison:
#
#   aligned  (default) 02.2 linear_probing_seeds/{Expimap,Spectra}/seed_N/ -- scored on
#            TRIPSO's split, so every bar describes the same test cells. Expimap was
#            RETRAINED on that split (02.2/run_expimap.py); Spectra only re-probed, which
#            is exact because it is fitted on all cells anyway (02.2/eval_baselines_splits.py).
#   legacy   the 02.1 run_{1,2,3}/ outputs, on the 02.1 split (split seed 2). This
#            figure carries a footnote saying the comparison is unpaired.
BASELINE_SOURCES = {
    "aligned": {
        "root": os.path.join(REPRO_ROOT, "02.2_benchmark_scFM_endom", "evaluation_metrics",
                             "linear_probing_seeds"),
        # {method label}/seed_N/logistic_regression -- the same shape as the tripso arms.
        "dirs": {name: [(f"seed_{s}", os.path.join(name, f"seed_{s}")) for s in SEEDS]
                 for name in BASELINES.values()},
        "footnote": None,
    },
    "legacy": {
        "root": os.path.join(REPRO_ROOT, "02.1_benchmarking_repeat", "endometrium",
                             "evaluation_metrics"),
        "dirs": {name: [(r, os.path.join(folder, r)) for r in RUNS]
                 for folder, name in BASELINES.items()},
        # Printed under the axes, not only in the caption: the bars are not a paired
        # comparison, and that has to travel with the figure.
        "footnote": (
            "PRELIMINARY — baselines on the 02.1 split.\n"
            "tripso and the baselines are scored on different 10% test draws of the same\n"
            "313,527 cells (test sets overlap 3,195/31,354 = 10.2%), so the comparison is\n"
            "unpaired. See 02.2_benchmark_scFM_endom/compare_probe_splits.py."
        ),
    },
}


def read_report(path):
    """[(class, f1, support), ...] from one probe result file, or None if it is absent."""
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path, keep_default_na=False)
    f1 = df[df["metric"] == "f1-score"].set_index("output_class")["value"]
    sup = df[df["metric"] == "support"].set_index("output_class")["value"]
    return [(str(c), float(f1[c]), float(sup.get(c, float("nan")))) for c in f1.index]


def load_rows(arm, baselines="aligned", suffix=""):
    """Tidy per-class F1 rows for the named tripso arm plus the two baselines.

    ``baselines`` selects a BASELINE_SOURCES entry -- which split the Expimap / Spectra
    numbers were produced on. See that dict for what the choice means.
    """
    rows = []
    src = BASELINE_SOURCES[baselines]
    tripso_probe = TRIPSO_PROBE + suffix
    baseline_root = src["root"] + suffix

    def add(method, key, source, gp, replicate, report):
        for cls, val, support in report:
            rows.append({"method": method, "method_key": key, "source": source,
                         "gp": gp, "gp_label": TASKS[gp][1], "replicate": replicate,
                         "output_class": cls, "f1": val, "support": support})

    label = f"tripso ({ARMS[arm]})"
    for seed in SEEDS:
        for gp, (fname, _) in TASKS.items():
            rep = read_report(os.path.join(tripso_probe, arm, f"seed_{seed}",
                                           "logistic_regression", fname))
            if rep is None:
                print(f"  [warn] missing: {arm}/seed_{seed}/logistic_regression/{fname}")
                continue
            add(label, "tripso", f"{arm}/seed_{seed}", gp, f"seed_{seed}", rep)

    for name, entries in src["dirs"].items():
        for replicate, subdir in entries:
            for gp, (fname, _) in TASKS.items():
                rep = read_report(os.path.join(baseline_root, subdir,
                                               "logistic_regression", fname))
                if rep is None:
                    print(f"  [warn] missing: {subdir}/logistic_regression/{fname}")
                    continue
                add(name, name, subdir, gp, replicate, rep)

    return pd.DataFrame(rows), label


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="Tripso_GF_train", choices=list(ARMS),
                    help="Which tripso arm the figure's tripso bar is (default: the "
                         "trainable Geneformer arm, matching the scGraph panel).")
    ap.add_argument("--baselines", default="aligned", choices=list(BASELINE_SOURCES),
                    help="Which Expimap/Spectra numbers to use: 'aligned' (default, "
                         "trained on tripso's split) or 'legacy' (the 02.1 "
                         "outputs on the 02.1 split, which makes the figure unpaired and "
                         "adds a footnote saying so).")
    ap.add_argument("--ylim01", action="store_true",
                    help="Force a 0-1 y axis instead of scaling to the data.")
    ap.add_argument("--out-dir", default=None,
                    help=f"Default: {OUT_DIR}{{suffix}}.")
    ap.add_argument("--suffix", default="",
                    help="Read linear_probing_seeds{suffix}/ (tripso and aligned baselines) "
                         "and write linear_probing{suffix}/. Aligned baselines only.")
    args = ap.parse_args()
    if args.suffix and args.baselines != "aligned":
        ap.error("--suffix only applies to --baselines aligned (the 02.1 tree has no "
                 "suffixed outputs)")
    if args.out_dir is None:
        args.out_dir = OUT_DIR + args.suffix

    src = BASELINE_SOURCES[args.baselines]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== endometrium GP linear probing ===")
    print(f"  tripso    : {TRIPSO_PROBE}{args.suffix}/{args.arm}/seed_*")
    print(f"  baselines : [{args.baselines}] {src['root']}{args.suffix}\n")

    df, tripso_label = load_rows(args.arm, args.baselines, args.suffix)
    if df.empty:
        raise SystemExit("no probe results found -- has eval_tripso_arms.py been run?")

    for gp in TASKS:
        cls = sorted(df.loc[df["gp"] == gp, "output_class"].unique())
        print(f"  {gp}: {len(cls)} class(es) -- {', '.join(cls)}")

    # per_class_table keeps only the columns it aggregates, so support is merged back on:
    # it is the number the split caveat is read off, and belongs in the supplementary CSV.
    per_class = per_class_table(df)
    support = (df.groupby(["gp", "output_class", "method"])["support"]
               .apply(lambda s: ";".join(f"{v:.0f}" for v in s))
               .rename("support_per_replicate").reset_index())
    per_class = per_class.merge(support, on=["gp", "output_class", "method"], how="left")

    csv_path = os.path.join(args.out_dir, "gp_f1_per_class_all"
                            + ("" if args.baselines == "aligned" else "_legacysplit")
                            + ".csv")
    per_class.to_csv(csv_path, index=False)
    print(f"\n  per-class table -> {csv_path}  ({len(per_class)} rows)")
    short = per_class[per_class["n_reps"] < N_REPS_EXPECTED]
    if len(short):
        print(f"  {len(short)} row(s) below {N_REPS_EXPECTED} replicates:")
        for _, r in short.iterrows():
            print(f"    - {r['method']:<28} {r['gp']:<14} {r['output_class']:<26} "
                  f"n={r['n_reps']}")

    methods = [tripso_label] + list(BASELINES.values())
    keys = {tripso_label: "tripso", **{v: v for v in BASELINES.values()}}
    axis = {tripso_label: f"tripso\n({ARMS[args.arm]})"}

    summary = summary_table(df, PLOT_GPS, methods)
    # The aligned figure uses the plain stem and the legacy one gets ``_legacysplit``, so
    # the two never overwrite each other.
    stem = os.path.join(args.out_dir, "gp_f1_summary"
                        + ("" if args.baselines == "aligned" else "_legacysplit"))
    summary.to_csv(f"{stem}_values.csv", index=False)
    print(f"\n--- {args.arm} ({ARMS[args.arm]}) ---")
    print(summary[["method", "gp", "n_classes", "n_reps", "f1_mean", "f1_sd"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    build_figure(summary, methods, PLOT_GPS, keys,
                 title=f"GP linear probing — tripso {ARMS[args.arm]}",
                 out_stem=stem, ylabel="Mean F1 over the task's classes",
                 ylim01=args.ylim01, axis_labels=axis, footnote=src["footnote"])
    print(f"  [ok] {os.path.basename(stem)}_values.csv")


if __name__ == "__main__":
    sys.exit(main())
