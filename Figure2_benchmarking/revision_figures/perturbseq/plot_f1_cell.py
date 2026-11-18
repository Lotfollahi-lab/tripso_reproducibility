"""Perturb-seq cell-level F1 panel (publication figure).

Barplot of F1 for classifying ``target_pathway`` from the whole-cell representation, one
group per output class (TNFa, TGFb) and one bar per model, mean +- SD over three
replicates.

Tripso is the run ``geneformer_h512_update_emb`` (seeds 0/1/2, CSVs written by
``eval_cell_token.py`` next door); Expimap and Spectra are read from the 02.1 perturbseq
tree (run_1/2/3), following the same cross-tree loading pattern as ``plot_f1.ipynb`` in
this directory. Both trees share the CSV format (``output_class, metric, value,
accuracy``).

Logistic regression only; the kNN results exist on disk but are not plotted.

No compute: reads nine small CSVs.
"""

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

matplotlib.rcParams["pdf.fonttype"] = 42  # editable text in PDFs
matplotlib.rcParams.update({"font.size": 13})  # larger, legible fonts for print

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(os.path.dirname(HERE))
FIG_DIR = os.path.join(HERE, "figures")

TRIPSO_ROOT = os.path.join(HERE, "eval_cell", "tripso")
BASELINE_ROOT = os.path.join(
    REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq", "evaluation_metrics"
)

CSV_NAME = "target_pathway_id_from_cell_token.csv"
EVAL_TYPE = "logistic_regression"

# --------------------------------------------------------------------------------------
# Styling -- same palette and order as plot_f1.ipynb, so the panels read as one figure.
# --------------------------------------------------------------------------------------
MODEL_ORDER = ["Tripso", "Expimap", "Spectra"]
PALETTE = {"Tripso": "#25527c", "Expimap": "#9eadcc", "Spectra": "#c1dbed"}
CLASS_ORDER = ["TNFa", "TGFb"]


def load_model(model_label, rep_dirs, rep_base):
    """Load the cell_token F1 CSVs for one model across replicates."""
    frames = []
    for rep in rep_dirs:
        path = os.path.join(rep_base(rep), EVAL_TYPE, CSV_NAME)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found ({model_label}, {rep})")
        df = pd.read_csv(path)
        df["model"] = model_label
        df["rep"] = rep
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_all(seeds):
    return pd.concat(
        [
            load_model("Tripso", [f"seed_{s}" for s in seeds],
                       lambda r: os.path.join(TRIPSO_ROOT, r)),
            load_model("Expimap", ["run_1", "run_2", "run_3"],
                       lambda r: os.path.join(BASELINE_ROOT, "expimap", r)),
            load_model("Spectra", ["run_1", "run_2", "run_3"],
                       lambda r: os.path.join(BASELINE_ROOT, "spectra", r)),
        ],
        ignore_index=True,
    )


def plot(results, out_path):
    sub = results[
        (results["metric"] == "f1-score") & (results["output_class"].isin(CLASS_ORDER))
    ].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=MODEL_ORDER, ordered=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    sns.barplot(
        data=sub, x="output_class", y="value", hue="model",
        order=CLASS_ORDER, hue_order=MODEL_ORDER,
        palette=PALETTE, errorbar="sd", capsize=0.1, ax=ax,
    )
    ax.set_title(
        "Mean F1 score for pathway stimulation\nfrom cell representation", fontsize=14
    )
    ax.set_xlabel("Output class")
    ax.set_ylabel("F1-score")
    ax.tick_params(axis="x", rotation=90)

    for p in ax.patches:
        h = p.get_height()
        if not pd.isna(h):
            ax.annotate(
                f"{h:.2f}", (p.get_x() + p.get_width() / 2, h),
                ha="center", va="bottom", fontsize=10,
                xytext=(0, 3), textcoords="offset points",
            )
    heights = [p.get_height() for p in ax.patches if not pd.isna(p.get_height())]
    ax.set_ylim(0, max(heights) * 1.15)
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    print("wrote", out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default=os.path.join(FIG_DIR, "f1_cell.pdf"))
    args = parser.parse_args()

    results = load_all(args.seeds)
    print(results.groupby(["model"], observed=True)["rep"].nunique())
    plot(results, args.out)


if __name__ == "__main__":
    main()
