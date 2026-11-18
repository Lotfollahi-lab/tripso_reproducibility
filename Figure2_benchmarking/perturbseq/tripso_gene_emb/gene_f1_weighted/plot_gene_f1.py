"""Weighted-F1 genetic-perturbation panels (balanced + unbalanced).

One line plot per (GP x balance arm): weighted-average F1 of classifying the perturbed
gene identity from the GP representation, against the number of top-K strongest-effect
genes competing, mean +- SD over three replicates. The y value is the ``weighted avg``
F1 (not the F1 of the ``NT`` class alone).

Reads only the small CSVs written by ``eval_gene_f1.py``; no compute.

Usage
-----
    python plot_gene_f1.py
    python plot_gene_f1.py --balance balanced --gps TGFb
"""

import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42  # editable text in PDFs
matplotlib.rcParams.update({"font.size": 13})  # larger, legible fonts for print

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")

# --------------------------------------------------------------------------------------
# Styling -- identical to plot_f1.ipynb / plot_f1_cell.py.
# --------------------------------------------------------------------------------------
MODEL_ORDER = ["Tripso", "Expimap", "Spectra"]
PALETTE = {"Tripso": "#25527c", "Expimap": "#9eadcc", "Spectra": "#c1dbed"}
REPS = {
    "Tripso": ["seed_0", "seed_1", "seed_2"],
    "Expimap": ["run_1", "run_2", "run_3"],
    "Spectra": ["run_1", "run_2", "run_3"],
}
GPS = ["TNFa", "TGFb"]
TOPK = [1, 2, 3, 4, 5]
BALANCES = ["unbalanced", "balanced"]


def load_results(balance, gps, topks):
    """Collect the weighted-avg rows for one balance arm."""
    frames = []
    for model in MODEL_ORDER:
        for rep in REPS[model]:
            for gp in gps:
                for k in topks:
                    path = os.path.join(
                        RESULTS_DIR, balance, model, rep,
                        f"logistic_regression_top_{k}", f"gene_id_from_{gp}.csv",
                    )
                    if not os.path.isfile(path):
                        print(f"  [missing] {path}")
                        continue
                    df = pd.read_csv(path)
                    df["model"] = model
                    df["rep"] = rep
                    df["gp"] = gp
                    df["gene_top_k"] = k
                    df["balance"] = balance
                    frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No results found under {RESULTS_DIR}/{balance}")
    return pd.concat(frames, ignore_index=True)


def plot_panel(results, gp, balance, out_stem):
    """Line+dot+errorbar of weighted F1 vs top-K, one line per model."""
    sub = results[
        (results["gp"] == gp)
        & (results["metric"] == "f1-score")
        & (results["output_class"] == "weighted avg")
    ].copy()
    if sub.empty:
        print(f"  [skip] no weighted-avg rows for {gp} / {balance}")
        return

    summary = (
        sub.groupby(["gene_top_k", "model"], observed=True)["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for model in MODEL_ORDER:
        m = summary[summary["model"] == model].sort_values("gene_top_k")
        if m.empty:
            continue
        ax.plot(m["gene_top_k"], m["mean"], label=model, color=PALETTE[model],
                linewidth=2)
        ax.scatter(m["gene_top_k"], m["mean"], color=PALETTE[model], s=40)
        ax.errorbar(m["gene_top_k"], m["mean"], yerr=m["std"], fmt="o",
                    capsize=3, color=PALETTE[model])
    # Broken after "genetic-perturbation": the plot_f1.ipynb wording plus "weighted" and
    # the arm name overflows the 5.5in width on one line and the title gets clipped.
    ax.set_title(
        "Mean weighted F1 for genetic-perturbation\n"
        f"classification from {gp} ({balance})",
        fontsize=14,
    )
    ax.set_xlabel("Genes with top-K strongest perturbation effect")
    ax.set_ylabel("Weighted F1-score")
    ax.set_xticks(sorted(summary["gene_top_k"].unique()))
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = f"{out_stem}.{ext}"
        plt.savefig(out, dpi=200)
        print("wrote", out)
    plt.close(fig)

    summary.to_csv(f"{out_stem}_values.csv", index=False)
    print("wrote", f"{out_stem}_values.csv")

    short = summary[summary["count"] != len(REPS["Tripso"])]
    if not short.empty:
        print("  [WARN] incomplete replicates (SD is understated):")
        print(short.to_string(index=False))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gps", nargs="+", default=GPS, choices=GPS)
    p.add_argument("--topk", nargs="+", type=int, default=TOPK)
    p.add_argument("--balance", nargs="+", default=BALANCES, choices=BALANCES)
    return p.parse_args()


def main():
    args = parse_args()
    for balance in args.balance:
        print(f"\n=== {balance} ===")
        results = load_results(balance, args.gps, args.topk)
        for gp in args.gps:
            stem = os.path.join(
                FIG_DIR, f"gene_f1_weighted_{gp.lower()}_{balance}"
            )
            plot_panel(results, gp, balance, stem)


if __name__ == "__main__":
    main()
