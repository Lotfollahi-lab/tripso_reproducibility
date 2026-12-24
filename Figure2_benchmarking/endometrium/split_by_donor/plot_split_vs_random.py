"""
Plot the held-out-donor arm against the random-split arm (endometrium, Tripso GF-512).

Reads the CSVs written by eval_split.py for both arms and all seeds, and produces:

    figures/summary_long.csv       every metric, tidy, one row per class per seed
    figures/lr_tasks.pdf           logistic-regression F1 per class, all tasks (headline)
    figures/knn_tasks.pdf          the kNN counterpart

Bars are the mean over seeds 0/1/2, error bars +/- 1 SD, and each seed is drawn as a
point so three runs are never hidden behind a summary.

The donor holdout is close to size-matched -- it targets the same 80/10/10 the random arm
used -- so a gap here is much more readable as donor generalisation than as a
training-set-size effect. The exact sizes are printed under the title either way.

Usage
-----
    python plot_split_vs_random.py
    python plot_split_vs_random.py --suffix _fixciliated   # evaluation_metrics_fixciliated/
                                                         # -> figures_fixciliated/
A tree scored with --lr-only has no kNN CSVs; the kNN figure is then skipped.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42       # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402

ROOT_DIR = Path(__file__).parent.resolve()
EVAL_DIR = ROOT_DIR / "evaluation_metrics"
FIG_DIR = ROOT_DIR / "figures"
META_PATH = ROOT_DIR / "splits" / "donor_holdout_meta.json"

# Two arms, so two categorical hues, assigned to the entity and never cycled. Same pair
# as split_by_batch/, already in use in the repo's other figures; adjacent-pair dE 25.3
# under protanopia, 33.0 at normal vision, both >= 3:1 on white.
ARMS = ["random_split", "donor_split"]
ARM_LABEL = {
    "random_split": "Random 80/10/10",
    "donor_split": "Held-out donors",
}
ARM_COLOR = {"random_split": "#27509B", "donor_split": "#cc6600"}

INK = "#1a1a1a"
MUTED = "#7a7a7a"
GRID = "#d8d8d8"

# (label, GP, human-readable task name), in the order the panels appear.
TASKS = [
    ("ct_broad_id", "WNT", "Ciliated vs Secretory"),
    ("celltype_id", "WNT", "Epithelial cell type"),
    ("stage_id", "TGFb", "Menstrual stage (Mesenchymal)"),
]


# -- Collection ---------------------------------------------------------------

DIR_RE = re.compile(r"^(knn|logistic_regression|linear_layer)(?:_top_(\d+))?$")
FILE_RE = re.compile(r"^(.+)_from_(.+)\.csv$")


def collect() -> pd.DataFrame:
    """Walk evaluation_metrics/{arm}/seed_{n}/{subdir}/*.csv into one tidy frame."""
    rows = []
    for arm in ARMS:
        arm_dir = EVAL_DIR / arm
        if not arm_dir.exists():
            print(f"  [WARN] {arm_dir} does not exist")
            continue
        for seed_dir in sorted(arm_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_")[1])
            for sub in sorted(seed_dir.iterdir()):
                m = DIR_RE.match(sub.name)
                if not sub.is_dir() or not m:
                    continue
                model_type, topk = m.group(1), m.group(2)
                for csv in sorted(sub.glob("*.csv")):
                    fm = FILE_RE.match(csv.name)
                    if not fm:
                        continue
                    df = pd.read_csv(csv)
                    df["arm"] = arm
                    df["seed"] = seed
                    df["model_type"] = model_type
                    df["topk"] = int(topk) if topk else np.nan
                    df["label"] = fm.group(1)
                    df["gp"] = fm.group(2)
                    rows.append(df)
    if not rows:
        raise SystemExit(f"No evaluation CSVs found under {EVAL_DIR}. Run eval_split.py first.")
    return pd.concat(rows, ignore_index=True)


def size_caption() -> str:
    if not META_PATH.exists():
        return ""
    meta = json.loads(META_PATH.read_text())
    ref = meta.get("reference_random_split", {})
    n_donors = meta.get("n_donors", {})
    return (
        f"train n = {meta['n_train']:,} ({n_donors.get('train', '?')} donors) vs "
        f"{ref.get('n_train', 0):,} (random); test n = {meta['n_test']:,} "
        f"({n_donors.get('test', '?')} donors) vs {ref.get('n_test', 0):,}. "
        "Donors are disjoint across splits and every study is present on both sides."
    )


# -- Drawing helpers ----------------------------------------------------------

def style_axes(ax, ylabel):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)


def grouped_bars(ax, groups, stats, ylabel, rotate=0, ylim=(0, 1.05)):
    """stats[(arm, group)] -> array of per-seed values."""
    x = np.arange(len(groups))
    # Direct-label only sparse panels. With two arms, a panel of 8 classes would carry 16
    # numbers whose text overlaps the neighbouring bar; every value is in
    # figures/summary_long.csv regardless.
    label_values = len(groups) <= 4
    n_arms = len(ARMS)
    # 2px surface gap between adjacent fills at the sizes these render at.
    width = 0.78 / n_arms - 0.02

    for i, arm in enumerate(ARMS):
        offset = (i - (n_arms - 1) / 2) * (width + 0.02)
        means, sds = [], []
        for g in groups:
            vals = np.asarray(stats.get((arm, g), []), dtype=float)
            means.append(vals.mean() if len(vals) else np.nan)
            sds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)

        ax.bar(x + offset, means, width, label=ARM_LABEL[arm],
               color=ARM_COLOR[arm], edgecolor="none", zorder=2)
        ax.errorbar(x + offset, means, yerr=sds, fmt="none", ecolor=INK,
                    elinewidth=1.0, capsize=0, zorder=3)

        for j, g in enumerate(groups):
            vals = np.asarray(stats.get((arm, g), []), dtype=float)
            if not len(vals):
                continue
            # Jitter is deterministic so the figure is reproducible.
            jitter = np.linspace(-width / 5, width / 5, len(vals))
            ax.scatter(x[j] + offset + jitter, vals, s=7, color="white",
                       edgecolor=INK, linewidth=0.7, zorder=4)
            if label_values:
                ax.text(x[j] + offset, means[j] + sds[j] + 0.025, f"{means[j]:.3f}",
                        ha="center", va="bottom", fontsize=6.5, color=MUTED, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8, rotation=rotate,
                       ha="right" if rotate else "center")
    ax.set_ylim(*ylim)
    style_axes(ax, ylabel)


def finish(fig, title, subtitle, path_stem, bottom=0.16):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(0.995, 0.995), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11, color=INK, x=0.012, ha="left", y=0.975)
    fig.text(0.012, 0.925, subtitle, fontsize=7, color=MUTED, ha="left", va="top")
    # tight_layout first for sane left/right margins and inter-panel spacing, then pin the
    # vertical band explicitly -- tight_layout(rect=...) alone leaves the axes floating in
    # the middle of the canvas with dead space above and below. `bottom` is caller-set
    # because rotated multi-word tick labels need far more room than horizontal ones.
    fig.tight_layout()
    fig.subplots_adjust(top=0.80, bottom=bottom)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # bbox_inches="tight" crops the outer margin to what is actually drawn. Safe here
    # because subplots_adjust has already fixed the internal proportions; it also means a
    # class name longer than `bottom` allows for is cropped around rather than clipped.
    fig.savefig(FIG_DIR / f"{path_stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{path_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote figures/{path_stem}.{{pdf,png}}")


# -- Panels -------------------------------------------------------------------

def plot_tasks(df, model_type, caption):
    """One panel per task: per-class F1, plus a final panel of per-task accuracy."""
    widths, panels = [], []
    for lab, gp, name in TASKS:
        sub = df[(df.model_type == model_type) & df.topk.isna()
                 & (df.label == lab) & (df.gp == gp) & (df.metric == "f1-score")]
        if sub.empty:
            continue
        sub = sub.assign(output_class=sub.output_class.astype(str))
        groups = sorted(sub.output_class.unique())
        stats = {(a, g): s.value.to_numpy()
                 for (a, g), s in sub.groupby(["arm", "output_class"], observed=True)}
        panels.append((f"{name}\n({gp} GP)", groups, stats))
        widths.append(max(len(groups), 1))

    if not panels:
        print(f"  [SKIP] no {model_type} rows")
        return

    acc = (df[(df.model_type == model_type) & df.topk.isna()]
           .assign(task=lambda d: d.label.str.replace("_id", "", regex=False))
           .groupby(["arm", "task", "seed"], observed=True)["accuracy"].first().reset_index())
    acc_groups = sorted(acc.task.unique())
    acc_stats = {(a, g): s.accuracy.to_numpy()
                 for (a, g), s in acc.groupby(["arm", "task"], observed=True)}
    panels.append(("Accuracy per task", acc_groups, acc_stats))
    widths.append(max(len(acc_groups), 1))

    # ~0.55in per bar group plus fixed margins. A per-group width much above this makes
    # the figure wider than a page (the celltype panel alone has 8 classes) and leaves the
    # two-class panels stranded in whitespace.
    fig_w = min(0.55 * sum(widths) + 3.0, 14.0)
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w, 4.2),
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    any_rotated = False
    for ax, (title, groups, stats) in zip(axes[0], panels):
        ylabel = "Accuracy" if title.startswith("Accuracy") else "F1"
        rotate = 35 if max(len(str(g)) for g in groups) > 10 else 0
        any_rotated = any_rotated or bool(rotate)
        grouped_bars(ax, groups, stats, ylabel, rotate=rotate)
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=6)

    name = "Logistic regression" if model_type == "logistic_regression" else "kNN (k=15)"
    finish(fig,
           f"Endometrium - Tripso GF-512 - random vs held-out-donor split ({name})",
           caption,
           f"{'lr' if model_type == 'logistic_regression' else 'knn'}_tasks",
           bottom=0.24 if any_rotated else 0.13)


def main():
    global EVAL_DIR, FIG_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", default="",
                    help="Read evaluation_metrics{suffix}/, write figures{suffix}/.")
    args = ap.parse_args()
    EVAL_DIR = EVAL_DIR.with_name(EVAL_DIR.name + args.suffix)
    FIG_DIR = FIG_DIR.with_name(FIG_DIR.name + args.suffix)

    print(f"Collecting from {EVAL_DIR}")
    df = collect()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIG_DIR / "summary_long.csv", index=False)
    print(f"  Wrote {FIG_DIR.name}/summary_long.csv ({len(df)} rows)")
    print("  arms x seeds present: "
          + ", ".join(f"{a}:{sorted(g.seed.unique())}" for a, g in df.groupby("arm")))

    caption = size_caption()
    plot_tasks(df, "logistic_regression", caption)
    plot_tasks(df, "knn", caption)
    print("\nDone.")


if __name__ == "__main__":
    main()
