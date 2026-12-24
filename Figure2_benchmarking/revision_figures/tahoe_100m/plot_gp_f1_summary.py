"""Tahoe GP linear probing, collapsed to one average-F1 number per (method, GP).

The summary companion to
``10_revisions_tahoe/evaluation_metrics_linear/linear_probing_seeds/plot_gp_moa_f1.py``,
which draws one panel per (GP, MoA class). That figure answers "which drug class does each
method separate"; this one answers "how well does each method's GP representation separate
its program's drugs overall", in a single 4x4 axes that can sit beside the scGraph summary.

The aggregation, palette and figure live in ``../gp_f1_summary_core.py``, shared with the
endometrium panel; this file is the tahoe loader plus its scope decisions.

Two outputs
-----------
``gp_moa_f1_per_class_all.csv``
    The full supplementary table: every GP key scored by eval_linear_layer_seeds.py
    (MAPK, MAPK_all, G2M_checkpoint, UPR) x every MoA class in that GP x all four methods,
    with the across-seed mean, sd and the individual seed values. Both tripso gene-embedding
    arms are rows of the same file (the ``method`` column separates them), so there is one
    table rather than one per arm. The plot below reads a subset of exactly these numbers.

``gp_moa_f1_summary{_GF}.{pdf,png}``
    figsize 4x4. x = method (tripso / Expimap / Spectra), one bar per GP within each
    method. Bar = mean over model seeds 0/1/2 of that seed's mean over the GP's MoA classes,
    error bar = sd over seeds, one dot per seed.

Scope decisions, all deliberate
-------------------------------
* **The DMSO control class is dropped before averaging.** It is the empty string in
  ``moa_fine``, and it is the largest and by far the easiest class (F1 ~0.74 where the drug
  classes sit at 0.27-0.59), so including it compresses every method towards a common high
  value and rewards a representation for separating "drug" from "no drug" rather than for
  separating the program's drug classes from each other. This is also why the figure is not
  built on classification_report.csv's ``macro avg`` row, which includes it.
* **Plotted GPs are MAPK_all and UPR** -- the same two the scGraph summary averages, so the
  two figures describe the same cells. ``MAPK_all`` (MEK + RAF + Other MAPK) rather than
  ``MAPK`` (MEK only) is the definition the 17-GP scGraph run uses; the restricted MAPK and
  G2M_checkpoint stay in the CSV.
* **SPECTRA has no UPR factor at seeds 1 and 2** (its factor labelling is not stable across
  seeds), so its UPR bar is seed 0 only. The core annotates it ``n=1`` and draws no error
  bar; that is a property of SPECTRA, not a gap in this figure.

Reads  ``linear_probing_seeds/{folder}__seed{N}/{gp}/moa_fine/classification_report.csv``
Writes ``tahoe_100m/linear_probing/`` (CSV + both figures)

Environment: any venv with pandas + matplotlib (e.g. lightning2). No GPU, no embeddings.

Usage:
    python plot_gp_f1_summary.py                 # both arms' figures + the shared CSV
    python plot_gp_f1_summary.py --arm Tripso_S  # just the STATE-2048 figure
    python plot_gp_f1_summary.py --ylim01        # force a 0-1 y axis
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

PROBE_DIR = os.path.join(REPRO_ROOT, "10_revisions_tahoe", "evaluation_metrics_linear",
                         "linear_probing_seeds")
OUT_DIR = os.path.join(HERE, "linear_probing")

SEEDS = [0, 1, 2]

# Every GP key eval_linear_layer_seeds.py scores. The CSV covers all of them; the figure
# plots PLOT_GPS.
ALL_GPS = ["MAPK", "MAPK_all", "G2M_checkpoint", "UPR"]
PLOT_GPS = ["MAPK_all", "UPR"]
# MAPK_all is spelled out because "all" is the whole point of it.
GP_LABEL = {"MAPK": "MAPK (MEK only)", "MAPK_all": "MAPK (all)",
            "G2M_checkpoint": "G2M checkpoint", "UPR": "UPR"}

# Result-folder prefix -> the tripso arm it is. Both are the trainable-word-embedding runs
# (runs_gene_emb/*_update_emb); the frozen arms have seed 0 only and are not probed.
ARMS = {"Tripso_S": "STATE-2048", "Tripso_GF": "Geneformer-512"}
BASELINES = {"expimap": "Expimap", "spectra": "Spectra"}

# Rows of classification_report.csv that are not a MoA class. The empty string is the DMSO
# control class -- see the module docstring for why it is not part of the average.
NON_CLASS_ROWS = {"", "macro avg", "weighted avg"}


def method_label(folder):
    """``Tripso_S`` -> ``tripso (STATE-2048)``; baselines keep their display name."""
    return f"tripso ({ARMS[folder]})" if folder in ARMS else BASELINES[folder]


def axis_label(folder):
    """The same name broken over two lines, so the widest group fits a 4-inch axis."""
    return f"tripso\n({ARMS[folder]})" if folder in ARMS else BASELINES[folder]


def load_rows():
    """Tidy per-class F1 rows for every (method, seed, GP, class) on disk."""
    rows = []
    for folder in list(ARMS) + list(BASELINES):
        for seed in SEEDS:
            for gp in ALL_GPS:
                path = os.path.join(PROBE_DIR, f"{folder}__seed{seed}", gp, "moa_fine",
                                    "classification_report.csv")
                if not os.path.isfile(path):
                    continue
                # keep_default_na=False: the DMSO control class is the empty string, which
                # pandas would otherwise read back as NaN and drop.
                df = pd.read_csv(path, keep_default_na=False)
                f1 = df[df["metric"] == "f1-score"]
                for cls, val in zip(f1["output_class"], f1["value"]):
                    if str(cls) in NON_CLASS_ROWS:
                        continue
                    rows.append({
                        "method": method_label(folder),
                        "method_key": "tripso" if folder in ARMS else BASELINES[folder],
                        "source": f"{folder}__seed{seed}",
                        "gp": gp, "gp_label": GP_LABEL[gp],
                        "replicate": seed, "output_class": str(cls), "f1": float(val),
                    })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--ylim01", action="store_true",
                    help="Force a 0-1 y axis instead of scaling to the data.")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_rows()
    if df.empty:
        raise SystemExit(f"no classification_report.csv found under {PROBE_DIR}")

    print(f"=== tahoe GP linear probing | {PROBE_DIR} ===")
    for gp in ALL_GPS:
        cls = sorted(df.loc[df["gp"] == gp, "output_class"].unique())
        print(f"  {gp}: {len(cls)} MoA class(es) -- {', '.join(cls)}")

    per_class = per_class_table(df)
    csv_path = os.path.join(args.out_dir, "gp_moa_f1_per_class_all.csv")
    per_class.to_csv(csv_path, index=False)
    print(f"\n  per-class table -> {csv_path}  ({len(per_class)} rows)")
    short = per_class[per_class["n_reps"] < N_REPS_EXPECTED]
    if len(short):
        print(f"  {len(short)} row(s) below {N_REPS_EXPECTED} seeds:")
        for _, r in short.iterrows():
            print(f"    - {r['method']:<24} {r['gp']:<15} {r['output_class']:<28} "
                  f"n={r['n_reps']}")

    for arm in args.arm:
        methods = [method_label(f) for f in [arm] + list(BASELINES)]
        keys = {method_label(f): ("tripso" if f in ARMS else BASELINES[f])
                for f in [arm] + list(BASELINES)}
        axis = {method_label(f): axis_label(f) for f in [arm] + list(BASELINES)}

        summary = summary_table(df, PLOT_GPS, methods)
        suffix = "" if arm == "Tripso_S" else "_GF"
        stem = os.path.join(args.out_dir, f"gp_moa_f1_summary{suffix}")
        summary.to_csv(f"{stem}_values.csv", index=False)

        print(f"\n--- {arm} ({ARMS[arm]}) ---")
        print(summary[["method", "gp", "n_classes", "n_reps", "f1_mean", "f1_sd"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        build_figure(summary, methods, PLOT_GPS, keys,
                     title=f"GP linear probing — tripso {ARMS[arm]}",
                     out_stem=stem, ylabel="Mean F1 over the GP's MoA classes",
                     ylim01=args.ylim01, axis_labels=axis)
        print(f"  [ok] {os.path.basename(stem)}_values.csv")


if __name__ == "__main__":
    sys.exit(main())
