"""
Held-out-donor vs random split, endometrium — the two-task figure.

A single-column (90 mm) figure with two panels:

    Ciliated vs Secretory      per-class logistic-regression F1 from the WNT program
    Menstrual stage            per-class logistic-regression F1 from the TGFb program
                               (Proliferative vs Secretory, Mesenchymal cells)

Both arms are the same Tripso GF-512 model, so both are drawn in the repo's Tripso
navy (``plot_scgraph_bars.TRIPSO_COLOR``). The arms are told apart by fill, not hue:

    solid   random 80/10/10 cell-level split (cells of one donor on both sides)
    hollow  held-out donors (test donors never seen in training)

That is the same encoding `plot_scgraph_bars.bar_style` already uses for the gpMean
ablation — same model, drawn subordinate to the solid bar it is compared against — and it
keeps the panel monochrome, so a reader never has to decide whether a second hue means a
second method.

Under every class sits ``n train / n test`` for both arms, marked with the same filled and
hollow squares. The two arms do not share a label balance (a random split puts every donor
on both sides, so its train and test shares match by construction; the donor holdout
leaves Ciliated with 3,201 train and 113 test cells, or 3,587 and 154 with
``--suffix _fixciliated``), so an F1 gap cannot be read as donor generalisation without the
counts sitting next to it.

The granular 8-class epithelial task scored by the source arm is not drawn here. Every
number the figure draws, including the classes it does not plot, is in the source
directory's own ``figures/summary_long.csv``.

``--suffix _fixciliated`` reads the source outputs in which preCiliated cells count as
Ciliated in the Ciliated vs Secretory task.

Inputs (read, never written)
----------------------------
    02.2_benchmark_scFM_endom/split_by_donor/evaluation_metrics/{arm}/seed_{0,1,2}/
        logistic_regression/{ct_broad_id_from_WNT,stage_id_from_TGFb}.csv
    02.2_benchmark_scFM_endom/split_by_donor/figures/class_distribution.csv

The per-class F1 comes from the raw per-seed probe CSVs rather than the source
``summary_long.csv``, so this figure does not depend on the source arm's plotting script
having been re-run. ``support`` in those CSVs is cross-checked against the test counts in
``class_distribution.csv``; a mismatch means the two were produced from different
evaluations and is reported loudly.

Outputs
-------
    figures/donor_holdout_f1.pdf / .png
    figures/donor_holdout_f1_values.csv     per-seed F1, mean, SD, n train, n test

Usage
-----
    source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
    python plot_donor_holdout.py
    python plot_donor_holdout.py --no-value-labels --width 3.15
    python plot_donor_holdout.py --suffix _fixciliated   # source evaluation_metrics_fixciliated/
                                  # + figures_fixciliated/class_distribution.csv -> figures_fixciliated/
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42       # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt                # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402
from matplotlib.patches import Rectangle       # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENDOM_DIR = os.path.dirname(HERE)                        # .../endometrium
FIG_ROOT = os.path.dirname(ENDOM_DIR)                    # 02_benchmarking_revision_figures
REPRO_ROOT = os.path.dirname(FIG_ROOT)

SRC = os.path.join(REPRO_ROOT, "02.2_benchmark_scFM_endom", "split_by_donor")
EVAL_DIR = os.path.join(SRC, "evaluation_metrics")
COUNTS_CSV = os.path.join(SRC, "figures", "class_distribution.csv")

# The Tripso navy the other figures here use (plot_scgraph_bars.TRIPSO_COLOR /
# gp_f1_summary_core.PALETTE["tripso"]), and its darker step for the seed dots. Both arms
# are Tripso GF-512, so both get this colour and the arm is carried by the fill instead.
TRIPSO_COLOR = "#25527c"
DOT_COLOR = "#17325C"
HOLLOW_LW = 1.2                                # cf. plot_scgraph_bars.MEAN_BAR_LW (1.5),
                                               # stepped down for a 90 mm figure

INK = "#1a1a1a"
MUTED = "#7a7a7a"
GRID = "#d8d8d8"

SEEDS = (0, 1, 2)
ARMS = ["random_split", "donor_split"]
ARM_LABEL = {
    "random_split": "Random 80/10/10",
    "donor_split": "Held-out donors",
}
# facecolor, edgecolor, linewidth — the hollow bar is the held-out-donor arm.
ARM_STYLE = {
    "random_split": (TRIPSO_COLOR, "none", 0.0),
    "donor_split": ("none", TRIPSO_COLOR, HOLLOW_LW),
}
# The marker that prefixes each arm's count line, matching its bar.
ARM_GLYPH = {"random_split": "■", "donor_split": "□"}

# (label column, GP, panel title, GP subtitle, class order).
# `label` + `gp` name the probe CSV: f"{label}_from_{gp}.csv".
TASKS = [
    ("ct_broad_id", "WNT", "Ciliated vs Secretory", "WNT program", ["Ciliated", "Secretory"]),
    ("stage_id", "TGFb", "Menstrual stage", "TGFb, Mesenchymal", ["Proliferative", "Secretory"]),
]


# ── Loading ──────────────────────────────────────────────────────────────────

def load_f1(eval_dir=EVAL_DIR):
    """{(label, arm, class): {seed: f1}} plus {(label, arm, class): support} and accuracy.

    Reads the per-seed probe CSVs directly. A missing file is fatal rather than a gap in
    the figure: three seeds averaged into a bar that silently became one seed is exactly
    the kind of thing a bar chart hides.
    """
    f1, support, acc = {}, {}, {}
    for label, gp, _, _, classes in TASKS:
        for arm in ARMS:
            for seed in SEEDS:
                path = os.path.join(eval_dir, arm, f"seed_{seed}", "logistic_regression",
                                    f"{label}_from_{gp}.csv")
                if not os.path.exists(path):
                    sys.exit(f"missing probe result: {path}\n"
                             f"  run {SRC}/job_scripts/submit_eval.sh first")
                df = pd.read_csv(path)
                acc[(label, arm, seed)] = float(df["accuracy"].iloc[0])
                for cls in classes:
                    rows = df[df["output_class"] == cls]
                    if rows.empty:
                        sys.exit(f"class {cls!r} not scored in {path}")
                    f1.setdefault((label, arm, cls), {})[seed] = float(
                        rows.loc[rows["metric"] == "f1-score", "value"].iloc[0])
                    support[(label, arm, cls, seed)] = int(
                        rows.loc[rows["metric"] == "support", "value"].iloc[0])
    return f1, support, acc


def load_counts(support, counts_csv=COUNTS_CSV):
    """{(label, arm, class): (n_train, n_test)} from the source class-balance table.

    The counts are a property of the arm, not of the training seed, so seed 0 is taken and
    the other seeds are asserted to agree — the source script makes the same check when it
    writes the file, and disagreement here would mean the file was assembled from runs with
    different splits. `support` from the probe CSVs is cross-checked against n_test: the
    two come from different scripts, and if they disagree the bars and the counts under
    them describe different populations.
    """
    if not os.path.exists(counts_csv):
        sys.exit(f"missing class counts: {counts_csv}\n"
                 f"  run: bash {SRC}/job_scripts/submit_eval.sh dist")
    cd = pd.read_csv(counts_csv)
    out, problems = {}, []
    for label, _, _, _, classes in TASKS:
        for arm in ARMS:
            for cls in classes:
                sel = cd[(cd["arm"] == arm) & (cd["task"] == label)
                         & (cd["output_class"] == cls)]
                counts = {}
                for split in ("train", "test"):
                    n = sel.loc[sel["split"] == split, "n"].unique()
                    if len(n) == 0:
                        sys.exit(f"no {split} count for {arm}/{label}/{cls} in {counts_csv}")
                    if len(n) > 1:
                        problems.append(f"{arm}/{label}/{cls} {split}: seeds disagree {n.tolist()}")
                    counts[split] = int(n[0])
                out[(label, arm, cls)] = (counts["train"], counts["test"])

                sup = {support[(label, arm, cls, s)] for s in SEEDS}
                if sup != {counts["test"]}:
                    problems.append(
                        f"{arm}/{label}/{cls}: probe support {sorted(sup)} != "
                        f"class_distribution n_test {counts['test']}")
    if problems:
        print("  [WARN] counts and probe results do not line up:")
        for p in problems:
            print(f"    {p}")
    return out


# ── Drawing ──────────────────────────────────────────────────────────────────

def fmt_n(n):
    """Count as it appears under a class.

    Exact below 10,000; above it, one decimal and a k. At 90 mm each class has ~18 mm for
    its two count lines, and the Mesenchymal stage task runs to five digits on both sides
    of the slash -- written out, those lines collide with the neighbouring class. The
    choice is therefore between abbreviating and dropping below ~4.5 pt, and the exact
    integers are one column away in donor_holdout_f1_values.csv either way.
    """
    return f"{n/1000:.1f}k" if n >= 10_000 else f"{n:,}"


def style_axes(ax, ylabel, show_yticklabels):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=MUTED, labelsize=6, length=2, width=0.7, pad=2)
    for lbl in ax.get_yticklabels():
        lbl.set_color(INK)
    if not show_yticklabels:
        ax.set_yticklabels([])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7, color=INK, labelpad=2)


def draw_panel(ax, task, f1, counts, first, value_labels):
    label, gp, title, subtitle, classes = task
    x = np.arange(len(classes))
    width = 0.34
    gap = 0.04

    for i, arm in enumerate(ARMS):
        offset = (i - 0.5) * (width + gap)
        face, edge, lw = ARM_STYLE[arm]
        means, sds = [], []
        for cls in classes:
            vals = np.array([f1[(label, arm, cls)][s] for s in SEEDS], dtype=float)
            means.append(vals.mean())
            sds.append(vals.std(ddof=1))

        ax.bar(x + offset, means, width, label=ARM_LABEL[arm],
               facecolor=face, edgecolor=edge, linewidth=lw, zorder=2)
        ax.errorbar(x + offset, means, yerr=sds, fmt="none", ecolor=INK,
                    elinewidth=0.7, capsize=0, zorder=3)

        for j, cls in enumerate(classes):
            vals = np.array([f1[(label, arm, cls)][s] for s in SEEDS], dtype=float)
            # Deterministic jitter, so re-running the script reproduces the figure exactly.
            jitter = np.linspace(-width / 5, width / 5, len(vals))
            ax.scatter(x[j] + offset + jitter, vals, s=3.5, color="white",
                       edgecolor=DOT_COLOR, linewidth=0.5, zorder=4)
            if value_labels:
                top = max(means[j] + sds[j], vals.max())
                ax.text(x[j] + offset, top + 0.03, f"{means[j]:.2f}", ha="center",
                        va="bottom", fontsize=5, color=MUTED, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=6.5)
    ax.set_xlim(-0.6, len(classes) - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    style_axes(ax, "F1" if first else "", first)
    # After style_axes: its tick_params(colors=MUTED) would otherwise repaint these. The
    # class names are content, not chrome, so they stay ink-black.
    for lbl in ax.get_xticklabels():
        lbl.set_color(INK)

    # n train / n test, one line per arm, directly under the class it belongs to. x in data
    # coordinates so each block tracks its class; y in axes coordinates so the two panels
    # put their counts on the same baseline regardless of their data.
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for j, cls in enumerate(classes):
        for i, arm in enumerate(ARMS):
            n_train, n_test = counts[(label, arm, cls)]
            ax.text(x[j], -0.135 - 0.085 * i,
                    f"{ARM_GLYPH[arm]} {fmt_n(n_train)}/{fmt_n(n_test)}",
                    transform=tr, ha="center", va="top", fontsize=5,
                    color=TRIPSO_COLOR, clip_on=False)

    ax.set_title(title, fontsize=7, color=INK, pad=9)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=5.5, color=MUTED)


def make_figure(f1, counts, out_stem, width, height, dpi, value_labels):
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    for k, (ax, task) in enumerate(zip(axes, TASKS)):
        draw_panel(ax, task, f1, counts, first=(k == 0), value_labels=value_labels)

    # Legend is built by hand: the bar artists carry the right fills, but a two-column
    # figure legend drawn from ax[0] would inherit its handle sizes, which are too big for
    # a 90 mm figure.
    handles = [Rectangle((0, 0), 1, 1, facecolor=ARM_STYLE[a][0], edgecolor=ARM_STYLE[a][1],
                         linewidth=ARM_STYLE[a][2]) for a in ARMS]
    fig.legend(handles, [ARM_LABEL[a] for a in ARMS], loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6,
               handlelength=1.4, handleheight=0.8, columnspacing=1.4, handletextpad=0.5)

    fig.tight_layout()
    # tight_layout sizes the axes for the tick labels only; the count block hangs below
    # them in axes coordinates and is invisible to it, hence the explicit bottom band.
    fig.subplots_adjust(top=0.80, bottom=0.30, wspace=0.18)
    # y just under the lower count line (axes bottom 0.30, minus ~0.15 of figure height for
    # the class name and the two count rows) -- bbox_inches="tight" crops outside the
    # drawn content, so a footnote parked at y=0 leaves the whitespace above it in place.
    fig.text(0.008, 0.075,
             "Under each class: n cells train/test  "
             f"({ARM_GLYPH['random_split']} random, {ARM_GLYPH['donor_split']} held-out donors). "
             "Bars are the mean of model seeds 0/1/2, whiskers ±1 SD, dots the seeds.",
             fontsize=4.6, color=MUTED, ha="left", va="bottom")

    os.makedirs(os.path.dirname(out_stem), exist_ok=True)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {out_stem}.pdf")
    print(f"  [ok] {out_stem}.png")


def write_values(f1, counts, acc, path):
    rows = []
    for label, gp, title, _, classes in TASKS:
        for arm in ARMS:
            accs = np.array([acc[(label, arm, s)] for s in SEEDS], dtype=float)
            for cls in classes:
                vals = np.array([f1[(label, arm, cls)][s] for s in SEEDS], dtype=float)
                n_train, n_test = counts[(label, arm, cls)]
                rows.append({
                    "task": title, "label_column": label, "gp": gp, "output_class": cls,
                    "arm": arm, "arm_label": ARM_LABEL[arm],
                    **{f"f1_seed{s}": f1[(label, arm, cls)][s] for s in SEEDS},
                    "f1_mean": vals.mean(), "f1_sd": vals.std(ddof=1),
                    "n_train": n_train, "n_test": n_test,
                    "accuracy_mean": accs.mean(), "accuracy_sd": accs.std(ddof=1),
                })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  [ok] {path}  ({len(df)} rows)")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None, help="Default: figures{suffix}/ here.")
    ap.add_argument("--suffix", default="",
                    help="Read the source evaluation_metrics{suffix}/ and "
                         "figures{suffix}/class_distribution.csv; write figures{suffix}/.")
    ap.add_argument("--stem", default="donor_holdout_f1")
    ap.add_argument("--width", type=float, default=3.54, help="inches (default 90 mm)")
    ap.add_argument("--height", type=float, default=2.55, help="inches")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--no-value-labels", dest="value_labels", action="store_false",
                    help="drop the printed mean above each bar")
    args = ap.parse_args()
    eval_dir = EVAL_DIR + args.suffix
    counts_csv = os.path.join(SRC, "figures" + args.suffix, "class_distribution.csv")
    if args.out_dir is None:
        args.out_dir = os.path.join(HERE, "figures" + args.suffix)

    print("=== endometrium: held-out donors vs random split ===")
    print(f"  probe results : {eval_dir}/{{{','.join(ARMS)}}}/seed_*/logistic_regression")
    print(f"  class counts  : {counts_csv}")

    f1, support, acc = load_f1(eval_dir)
    counts = load_counts(support, counts_csv)

    for label, _, title, _, classes in TASKS:
        for arm in ARMS:
            means = {c: np.mean([f1[(label, arm, c)][s] for s in SEEDS]) for c in classes}
            print(f"  {title:<22s} {ARM_LABEL[arm]:<16s} "
                  + "  ".join(f"{c} {m:.3f}" for c, m in means.items()))

    os.makedirs(args.out_dir, exist_ok=True)
    write_values(f1, counts, acc, os.path.join(args.out_dir, f"{args.stem}_values.csv"))
    make_figure(f1, counts, os.path.join(args.out_dir, args.stem),
                args.width, args.height, args.dpi, args.value_labels)


if __name__ == "__main__":
    main()
