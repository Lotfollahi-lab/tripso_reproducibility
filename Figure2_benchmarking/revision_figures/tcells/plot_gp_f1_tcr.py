"""Linear-probing F1 for the T_tcr-activation GP: tripso vs expiMap vs SPECTRA.

The counterpart of ``11.2_zhu_tcells/evaluations/plots/plot_tcr_f1.py``,
whose visual grammar it keeps: x = method, y = F1, three-shade blue palette with tripso
darkest, bar = mean over model seeds 0/1/2 with one dot per seed and an sd error bar, and a
dashed grey line marking what a random classifier would score.

What is plotted
---------------
ONE panel: **balanced, multiclass, macro-average F1, from the sklearn arm**, on the
``tcr_paper_top10`` gene set. Each of those four choices is load-bearing.

``top10``      the published paper's curated TCR-activation regulators, restricted to the 10
               with the largest downstream response (``n_total_de_genes`` at Stim8hr). 11
               label classes: the 10 perturbed genes plus NTC.

``multiclass`` "which perturbation is this cell carrying", not "is it perturbed at all". The
               binary task is close to tied between methods on this gene set (macro F1 0.77 /
               0.71 / 0.73), so it does not discriminate; the multiclass task does.

``balanced``   NTC is downsampled to the median per-gene cell count, drawn once per
               (gene set, task, split) and shared by every method and seed, so all methods
               are scored on identical cells. Without it NTC is 95-99% of cells and the
               macro average collapses towards "how well do you find controls".

``sklearn``    NOT the canonical torch probe. expiMap and SPECTRA expose a single scalar per
               GP, and on the small balanced sets the torch probe never fits them: at 324
               training cells it gets ~2 gradient steps per epoch at lr=1e-3, runs all 100
               epochs and ends with val_loss pinned at ln(2), i.e. chance. sklearn's lbfgs
               solves the same problem exactly. Everywhere the torch probe does converge the
               two agree to within 0.04, so this is a fix to the baselines' numbers, not a
               change of method. See 11.2_zhu_tcells/README.md.

The random line
---------------
A uniform-random classifier over ``n`` balanced classes scores macro F1 = 1/n, so the line
sits at 1/11 = 0.091. It matters here: expiMap lands at 0.112, barely above it, which a bare
bar chart starting at zero would not convey.

Caveat
------
expiMap and SPECTRA have **1 feature** per GP against tripso's 512. One scalar cannot
separate 11 classes -- their confusion matrices collapse onto two predicted columns -- so
this panel measures representational capacity as much as representational quality. The
figure states the feature counts on the x axis for exactly that reason.

Reads  11.2_zhu_tcells/evaluations/linear_probing/gene_sets/<set>/balanced/
           <model>__seed<N>/<GP>/perturbation_multiclass/sklearn/classification_report.csv
Writes gp_f1_tcr.{pdf,png} + gp_f1_tcr_values.csv, in linear_probing/ beside this script.

Usage:
    python plot_gp_f1_tcr.py
    python plot_gp_f1_tcr.py --arm tripso_state_learned    # -> gp_f1_tcr_STATE.*
    python plot_gp_f1_tcr.py --classifier torch            # the canonical probe, see above
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams.update({"font.size": 13})

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_ROOT = os.path.dirname(HERE)                     # 02_benchmarking_revision_figures
REPRO_ROOT = os.path.dirname(FIG_ROOT)
PROBE_ROOT = os.path.join(REPRO_ROOT, "11.2_zhu_tcells", "evaluations",
                          "linear_probing", "gene_sets")

SEEDS = [0, 1, 2]
GP = "T_tcr-activation"
GENE_SET = "tcr_paper_top10"
BALANCE = "balanced"
TASK = "perturbation_multiclass"
AVERAGE = "macro avg"

# result-dir prefix -> display label. '__ARM__' is substituted with --arm. x-tick order
# follows this list; plot_tcr_f1.py's order and palette, so a method keeps one colour
# across every F1 panel.
METHODS = [("__ARM__", "tripso"), ("expimap", "Expimap"), ("spectra", "Spectra")]
PALETTE = {"tripso": "#25527c", "Expimap": "#9eadcc", "Spectra": "#c1dbed"}

ARM_LABELS = {"tripso": "Geneformer-512", "tripso_state_learned": "STATE-2048"}


def leaf(model, seed, classifier, gene_set, balance):
    d = os.path.join(PROBE_ROOT, gene_set, balance, f"{model}__seed{seed}", GP, TASK)
    return os.path.join(d, "sklearn") if classifier == "sklearn" else d


def read_seed(model, seed, classifier, gene_set, balance):
    """(macro F1, n_classes, n_features) for one run, or (None, None, None)."""
    d = leaf(model, seed, classifier, gene_set, balance)
    report = os.path.join(d, "classification_report.csv")
    if not os.path.isfile(report):
        return None, None, None
    # keep_default_na=False: a class label can legitimately be the empty string in sibling
    # studies, and pandas would turn it into NaN.
    df = pd.read_csv(report, keep_default_na=False)
    row = df[(df["output_class"] == AVERAGE) & (df["metric"] == "f1-score")]
    if not len(row):
        return None, None, None
    f1 = float(row["value"].iloc[0])

    # Class and feature counts come from the report and summary rather than being assumed,
    # so a changed gene set shows up in the axis labels instead of silently mislabelling.
    classes = df[~df["output_class"].isin(["macro avg", "weighted avg"])]
    n_classes = classes["output_class"].nunique()
    n_features = None
    summary = os.path.join(d, "summary.json")
    if os.path.isfile(summary):
        import json
        n_features = json.load(open(summary)).get("n_features")
    return f1, n_classes, n_features


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="tripso", choices=list(ARM_LABELS))
    ap.add_argument("--classifier", default="sklearn", choices=["sklearn", "torch"])
    ap.add_argument("--gene-set", default=GENE_SET)
    ap.add_argument("--balance", default=BALANCE, choices=["balanced", "full"])
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "linear_probing"))
    ap.add_argument("--out", default=None, help="Output filename stem.")
    args = ap.parse_args()

    gene_set, balance = args.gene_set, args.balance
    methods = [((args.arm if k == "__ARM__" else k), v) for k, v in METHODS]

    labels, values, errs, colors, per_seed, records = [], [], [], [], [], []
    n_classes_seen, missing = set(), []

    for folder, label in methods:
        vals, feats = [], set()
        for seed in SEEDS:
            f1, n_cls, n_feat = read_seed(folder, seed, args.classifier,
                                          gene_set, balance)
            if f1 is None:
                missing.append(f"{label} ({folder}) seed {seed}")
                continue
            vals.append(f1)
            if n_cls:
                n_classes_seen.add(n_cls)
            if n_feat:
                feats.add(n_feat)

        # The feature count goes on the axis because it is a live confounder here: 1 vs
        # 512/2048 is most of why the baselines cannot do multiclass at all.
        feat = f"\n({sorted(feats)[0]}-d)" if len(feats) == 1 else ""
        labels.append(f"{label}{feat}")
        values.append(np.mean(vals) if vals else np.nan)
        errs.append(np.std(vals) if len(vals) > 1 else 0.0)
        per_seed.append(vals)
        colors.append(PALETTE[label])
        records.append({
            "gene_set": gene_set, "balance": balance, "task": TASK,
            "average": AVERAGE, "classifier": args.classifier, "arm": args.arm,
            "method": label, "folder": folder, "n_seeds": len(vals),
            "n_features": sorted(feats)[0] if len(feats) == 1 else np.nan,
            "f1_mean": np.mean(vals) if vals else np.nan,
            "f1_sd": np.std(vals) if len(vals) > 1 else np.nan,
            "f1_per_seed": ";".join(f"{v:.4f}" for v in vals),
        })

    if len(n_classes_seen) > 1:
        raise SystemExit(f"methods disagree on the class count: {sorted(n_classes_seen)} "
                         "-- they are not being scored on the same cells")
    n_classes = n_classes_seen.pop() if n_classes_seen else None

    # 4x4, the figsize the other F1 panels use (gp_f1_summary_core.py).
    fig, ax = plt.subplots(figsize=(4, 4))
    rng = np.random.default_rng(0)

    ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5,
           yerr=errs, capsize=3, error_kw=dict(lw=0.8))
    for k, vals in enumerate(per_seed):
        if vals:
            ax.scatter(k + rng.uniform(-0.08, 0.08, size=len(vals)), vals,
                       color="black", s=14, zorder=6, edgecolors="white", linewidths=0.4)

    # A uniform-random classifier over n balanced classes scores macro F1 = 1/n.
    chance = 1.0 / n_classes if n_classes else None
    if chance is not None and balance == "balanced":
        ax.axhline(chance, ls="--", lw=1.1, color="#666666", zorder=7)
        # The line crosses the bars wherever it falls, so give the label a white backing
        # box rather than trying to find empty space.
        ax.text(len(labels) - 0.45, chance, f"random ({chance:.2f})",
                va="bottom", ha="right", fontsize=8, color="#555555", zorder=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.85))

    # Scale to the data plus the chance line; never exceed 1.0, the F1 ceiling.
    tops = [v + e for v, e in zip(values, errs) if not np.isnan(v)]
    top = max(tops + ([chance] if chance is not None else []) + [0.05])
    ax.set_ylim(0, min(1.0, top * 1.35))

    ax.set_xlabel("Method")
    ax.set_ylabel("macro F1")
    cls = f"{n_classes} classes" if n_classes else "multiclass"
    ax.set_title(f"Which perturbation ({cls})\n"
                 f"{GP}, top-10 DE genes", fontsize=11)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    os.makedirs(args.fig_dir, exist_ok=True)
    stem = args.out or ("gp_f1_tcr"
                        + ("" if args.arm == "tripso" else "_STATE")
                        + ("" if args.classifier == "sklearn" else "_torch")
                        + ("" if balance == "balanced" else "_full"))
    for ext in ("pdf", "png"):
        path = os.path.join(args.fig_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)

    df = pd.DataFrame(records)
    csv_path = os.path.join(args.fig_dir, f"{stem}_values.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    print()
    print(df[["method", "n_features", "n_seeds", "f1_mean", "f1_sd"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if chance is not None:
        print(f"\nrandom baseline (1/{n_classes}) = {chance:.4f}")
    if missing:
        print(f"\n{len(missing)} run(s) missing:")
        for m in missing:
            print(f"  - {m}")


if __name__ == "__main__":
    sys.exit(main())
