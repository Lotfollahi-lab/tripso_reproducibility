"""
Class distribution of the logistic-regression tasks, train vs test, for both split arms.

The F1 numbers in figures/lr_tasks.pdf are only interpretable next to the label balance
the classifier actually saw, and the two arms do not share one: a random 80/10/10 splits
every donor across train and test, so the two columns are near-identical by construction,
whereas a held-out-donor split can hand a class most of its cells in train and almost none
in test (Ciliated: 3,201 train vs 113 test). A rare-class F1 that drops between arms is
then a support artefact as much as a generalisation failure, and the reader needs to see
which.

Counts are recomputed from the embeddings that were actually scored -- the same
`load_from_disk` datasets `eval.py` reads -- with `eval.py`'s own subset filters
reapplied, so a row here is exactly the population behind the matching row of
evaluation_metrics/{arm}/seed_N/logistic_regression/*.csv:

    ct_broad_id  (WNT)   celltype matches Glandular|Luminal|Ciliated;  Ciliated vs Secretory
    celltype_id  (WNT)   same subset;                                  the epithelial types
    stage_id     (TGFb)  lineage is Mesenchymal and Binary Stage in {Proliferative, Secretory}

This is deliberately not read from splits/donor_holdout_summary.csv, which carries no task
filters and has no random-arm counterpart.

Colour is each class's share of its own column (so a column sums to 100% and train is
comparable to test regardless of the 8x size difference); the raw n is printed beneath,
because a percentage alone hides that 2.5% of the donor-arm test set is 113 cells.

Reading the arrow datasets needs a compute node, not the login node -- submit via
`STAGE=dist bash job_scripts/submit_eval.sh`. Replotting is cheap: the collected counts
are cached to figures/class_distribution.csv, and `--from-cache` re-renders from it
without touching the embeddings.

Usage
-----
    python plot_class_distribution.py
    python plot_class_distribution.py --seeds 0
    python plot_class_distribution.py --from-cache
    python plot_class_distribution.py --suffix _fixciliated   # -> figures_fixciliated/
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42       # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402

ROOT_DIR = Path(__file__).parent.resolve()
PARENT_DIR = ROOT_DIR.parent                  # .../02.2_benchmark_scFM_endom
FIG_DIR = ROOT_DIR / "figures"
CACHE_PATH = FIG_DIR / "class_distribution.csv"

SEEDS = [0, 1, 2]

# arm -> directory holding seed_{n}/output_base/embeddings/. Same mapping as eval_split.py;
# the random arm's embeddings live in the parent tree, not here.
ARM_RUN_ROOT = {
    "random_split": PARENT_DIR / "runs_tripso" / "geneformer",
    "donor_split": ROOT_DIR / "runs" / "geneformer_donor_holdout",
}
ARMS = ["random_split", "donor_split"]
ARM_LABEL = {"random_split": "Random 80/10/10", "donor_split": "Held-out donors"}
SPLITS = ["train", "test"]

# Shared with plot_split_vs_random.py so the two figures read as one pair.
INK = "#1a1a1a"
MUTED = "#7a7a7a"
CMAP = plt.get_cmap("Blues")                  # matches make_f1_table.ipynb

# Points between the top of a panel's cells and its arm headers; the panel title is padded
# to clear the headers, so the two are set together.
HEADER_PAD = 5

# The obs columns eval.py's filters need. Anything else in the dataset is left on disk.
OBS_COLS = ["celltype", "lineage", "Binary Stage"]

# (task, GP, human-readable name) in panel order, mirroring TASKS in plot_split_vs_random.py.
TASKS = [
    ("ct_broad_id", "WNT", "Ciliated vs Secretory"),
    ("celltype_id", "WNT", "Epithelial cell type"),
    ("stage_id", "TGFb", "Menstrual stage (Mesenchymal)"),
]
# Fixed row order for the binary tasks; celltype_id is ordered by size at plot time.
CLASS_ORDER = {
    "ct_broad_id": ["Ciliated", "Secretory"],
    "stage_id": ["Proliferative", "Secretory"],
}


# -- Collection ---------------------------------------------------------------

def task_labels(obs: pd.DataFrame) -> dict:
    """Apply eval.py's subset filters and return {task: label Series}.

    Kept a line-for-line echo of eval.py's run_evaluation -- the WNT regex, the
    Ciliated-vs-rest collapse (eval.ct_broad_labels itself, preCiliated counted as
    Ciliated), the Mesenchymal + binary-stage filter -- because the whole point of this
    figure is that its rows are the classifier's rows.
    """
    import sys                            # lazy, so --from-cache still needs no tripso env
    sys.path.insert(0, str(PARENT_DIR))
    from eval import ct_broad_labels

    epi = obs[obs["celltype"].str.contains("Glandular|Luminal|Ciliated", na=False)]
    mes = obs[(obs["lineage"].str.contains("Mesenchymal", na=False))
              & (obs["Binary Stage"].isin(["Proliferative", "Secretory"]))]
    return {
        "ct_broad_id": ct_broad_labels(epi["celltype"]),
        "celltype_id": epi["celltype"].to_numpy(),
        "stage_id": mes["Binary Stage"].to_numpy(),
    }


def collect(seeds) -> pd.DataFrame:
    """Walk {arm}/seed_{n}/output_base/embeddings/{train,test}_set into tidy counts."""
    from datasets import load_from_disk   # imported here so --from-cache needs no env

    rows = []
    for arm in ARMS:
        for seed in seeds:
            emb_dir = ARM_RUN_ROOT[arm] / f"seed_{seed}" / "output_base" / "embeddings"
            for split in SPLITS:
                path = emb_dir / f"{split}_set"
                if not path.exists():
                    print(f"  [SKIP] {arm} seed {seed} {split}: {path} does not exist")
                    continue
                print(f"  reading {path}")
                obs = load_from_disk(str(path)).select_columns(OBS_COLS).to_pandas()
                for task, labels in task_labels(obs).items():
                    counts = pd.Series(labels).value_counts()
                    for cls, n in counts.items():
                        rows.append({"arm": arm, "seed": seed, "split": split,
                                     "task": task, "output_class": str(cls), "n": int(n)})
    if not rows:
        raise SystemExit(
            f"No embeddings found under {list(ARM_RUN_ROOT.values())}. "
            "Run job_scripts/submit_gpu.sh first."
        )
    df = pd.DataFrame(rows)
    # Share of the column the cell sits in, which is what the colour encodes.
    df["pct"] = 100 * df["n"] / df.groupby(["arm", "seed", "split", "task"])["n"].transform("sum")
    return df


def check_seed_invariance(df: pd.DataFrame) -> pd.DataFrame:
    """A split is a property of the arm, not the training seed -- assert that, then keep one.

    The donor arm reads one fixed .npz for every seed and the random arm re-draws with a
    fixed data seed, so the per-class counts must agree across seeds. If they do not, the
    embeddings were generated with mismatched splits and the F1 comparison is unsound, so
    this warns loudly rather than silently averaging the disagreement away.
    """
    key = ["arm", "split", "task", "output_class"]
    spread = df.groupby(key)["n"].nunique()
    disagreeing = spread[spread > 1]
    if len(disagreeing):
        print(f"  [WARN] {len(disagreeing)} class counts differ across seeds -- the arms' "
              "embeddings do not all use the same split:")
        for k in disagreeing.index[:10]:
            vals = df.set_index(key).loc[k, ["seed", "n"]]
            print(f"    {k}: {vals.to_dict('records')}")
    else:
        print(f"  class counts agree across seeds {sorted(df.seed.unique())}")
    keep = sorted(df.seed.unique())[0]
    return df[df.seed == keep].copy()


def cross_check(df: pd.DataFrame) -> None:
    """Warn if the classes here do not match the ones the metric CSVs actually scored.

    A class present in test but absent from train gets no label id in eval.py (the
    train-fitted conv_dict maps it to NaN), so it can appear as a row here and not there.
    Better surfaced than left for the reader to notice.
    """
    long_path = FIG_DIR / "summary_long.csv"
    if not long_path.exists():
        return
    scored = pd.read_csv(long_path)
    scored = scored[(scored.model_type == "logistic_regression") & scored.topk.isna()]
    for task, _, _ in TASKS:
        here = set(df[df.task == task].output_class)
        there = set(scored[scored.label == task].output_class.astype(str))
        if there and here != there:
            print(f"  [WARN] {task}: classes here but not scored {sorted(here - there)}; "
                  f"scored but not here {sorted(there - here)}")


# -- Drawing ------------------------------------------------------------------

def column_keys():
    """The four heatmap columns, left to right, grouped by arm."""
    return [(arm, split) for arm in ARMS for split in SPLITS]


def draw_panel(ax, sub, classes, cols, title):
    """One task: rows = classes, columns = (arm, split), colour = % of column."""
    pct = np.full((len(classes), len(cols)), np.nan)
    cnt = np.full((len(classes), len(cols)), np.nan)
    lut = sub.set_index(["arm", "split", "output_class"])
    for j, (arm, split) in enumerate(cols):
        for i, cls in enumerate(classes):
            if (arm, split, cls) in lut.index:
                row = lut.loc[(arm, split, cls)]
                pct[i, j] = float(row["pct"])
                cnt[i, j] = float(row["n"])

    # Per-panel normalisation: the 8-class panel tops out near 40% while the binary panels
    # reach 98%, so one shared scale would flatten the former into a single pale block.
    vmax = np.nanmax(pct) if np.isfinite(pct).any() else 100.0
    im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")

    for i in range(len(classes)):
        for j in range(len(cols)):
            if not np.isfinite(pct[i, j]):
                # Absent class: eval.py would score this row with no support.
                ax.text(j, i, "absent", ha="center", va="center", fontsize=6.5,
                        color=MUTED, style="italic")
                continue
            # White text on the dark end of the ramp, ink on the pale end.
            colour = "white" if pct[i, j] > 0.6 * vmax else INK
            ax.text(j, i, f"{pct[i, j]:.1f}%", ha="center", va="bottom", fontsize=7.5,
                    color=colour, fontweight="bold")
            ax.text(j, i, f"n = {cnt[i, j]:,.0f}", ha="center", va="top", fontsize=6.5,
                    color=colour)

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=7.5, color=INK)
    ax.set_xticks(range(len(cols)))
    # The column total is the denominator behind every percentage in that column, and it
    # differs per panel because each task subsets the cells differently.
    totals = np.nansum(cnt, axis=0)
    ax.set_xticklabels([f"{s}\nn = {t:,.0f}" for (_, s), t in zip(cols, totals)],
                       fontsize=8, color=INK)
    ax.tick_params(colors=MUTED, length=0)

    # Arm headers above the cells, on every panel: the figure is tall enough that a single
    # header row at the top would be off-screen by the time the reader reaches panel 3.
    # Offset in points, not axes fraction -- a fraction is ~4x further from the axes in the
    # 8-row panel than the 2-row one, which walked this text into the panel title.
    for i, arm in enumerate(ARMS):
        centre = i * len(SPLITS) + (len(SPLITS) - 1) / 2
        ax.annotate(ARM_LABEL[arm], xy=(centre, 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, HEADER_PAD), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK,
                    fontweight="bold", annotation_clip=False)
    for side in ax.spines.values():
        side.set_visible(False)
    # White gridlines between cells, and a heavier rule between the two arms.
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.axvline(len(SPLITS) - 0.5, color="white", linewidth=4)
    # pad clears the arm headers, which sit between the title and the cells.
    ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=HEADER_PAD + 11)

    # shrink keeps the bar a similar physical length in a 2-row and an 8-row panel; without
    # it the tall panel gets a colourbar four times the height of its neighbours'.
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                              shrink=min(1.0, 3.0 / len(classes)))
    cbar.set_label("% of split", fontsize=7, color=MUTED)
    cbar.ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    cbar.outline.set_visible(False)


def plot(df: pd.DataFrame) -> None:
    cols = column_keys()
    panels = []
    for task, gp, name in TASKS:
        sub = df[df.task == task]
        if sub.empty:
            print(f"  [SKIP] no rows for {task}")
            continue
        if task in CLASS_ORDER:
            classes = [c for c in CLASS_ORDER[task] if c in set(sub.output_class)]
            classes += sorted(set(sub.output_class) - set(classes))
        else:
            # Largest first, by the random arm's train column: a stable, readable order
            # that puts the classes carrying the F1 at the top.
            ref = (sub[(sub.arm == "random_split") & (sub.split == "train")]
                   .set_index("output_class")["n"])
            classes = sorted(set(sub.output_class),
                             key=lambda c: -ref.get(c, 0))
        panels.append((sub, classes, f"{name}  ({gp} GP)"))

    if not panels:
        raise SystemExit("Nothing to plot.")

    # Panels stack vertically so all four columns line up under one pair of arm headers;
    # height_ratios keep the cells the same size in a 2-class and an 8-class panel.
    heights = [len(c) for _, c, _ in panels]
    fig_h = 0.62 * sum(heights) + 1.6 * len(panels) + 1.2
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.6, fig_h),
                            gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, (sub, classes, title) in zip(axes[:, 0], panels):
        draw_panel(ax, sub, classes, cols, title)

    # Title band, sized in inches so it stays put however tall the panels make the figure.
    # tight_layout(rect=...) rather than subplots_adjust(top=...): the latter positions the
    # *axes* top, which leaves each panel's title and arm headers to land above it -- in the
    # caption. rect makes tight_layout fit the whole panel decoration inside the band.
    header_h = 0.95 / fig_h
    fig.suptitle("Endometrium - class balance of the logistic-regression tasks",
                 fontsize=11, color=INK, x=0.012, ha="left", y=1 - 0.22 * header_h)
    fig.text(0.012, 1 - 0.62 * header_h,
             "Colour is the class's share of its own column; n is the cell count behind it. "
             "Rows are exactly the classes\nscored in "
             "evaluation_metrics/{arm}/seed_N/logistic_regression/.",
             fontsize=7, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - header_h))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
        fig.savefig(FIG_DIR / f"class_distribution.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  Wrote {FIG_DIR.name}/class_distribution.{{pdf,png}}")


# -- Entry point --------------------------------------------------------------

def main():
    global FIG_DIR, CACHE_PATH
    p = argparse.ArgumentParser(
        description="Heatmap the class balance of the LR tasks, train vs test, both arms.")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--from-cache", action="store_true",
                   help=f"Replot from {CACHE_PATH.name} instead of reading the embeddings.")
    p.add_argument("--suffix", default="",
                   help="Read and write figures{suffix}/ (cache, summary_long cross-check, "
                        "heatmap).")
    args = p.parse_args()
    FIG_DIR = FIG_DIR.with_name(FIG_DIR.name + args.suffix)
    CACHE_PATH = FIG_DIR / CACHE_PATH.name

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.from_cache:
        if not CACHE_PATH.exists():
            raise SystemExit(f"{CACHE_PATH} does not exist -- run without --from-cache first.")
        print(f"Reading {CACHE_PATH}")
        df = pd.read_csv(CACHE_PATH)
    else:
        print("Collecting class counts from the scored embeddings")
        df = collect(args.seeds)
        df.to_csv(CACHE_PATH, index=False)
        print(f"  Wrote {FIG_DIR.name}/{CACHE_PATH.name} ({len(df)} rows)")

    df = check_seed_invariance(df)
    cross_check(df)
    plot(df)
    print("\nDone.")


if __name__ == "__main__":
    main()
