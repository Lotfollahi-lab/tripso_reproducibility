"""GPfinder module-score violins for the discovered gene programs (publication panel).

For each discovered GP (``gp_0`` .. ``gp_4``) of a GPfinder run, scores every cell with
``sc.tl.score_genes`` over that program's genes and draws a split violin: cell type on the
x-axis, split by ``target_pathway`` (TGFb vs TNFa). One grid figure per pathway arm.

Alongside each grid, a companion panel for one program (``--pooled-program``): the same
module score and the same palette, but with every cell type pooled so the figure shows only
the TGFb-vs-TNFa contrast -- one box per pathway. The box summary statistics are written
next to it as ``*_stats.csv``.

Which program that should be differs per embedding arm, so by default it is chosen from the
data rather than named: ``--pooled-program auto`` takes the program with the largest mean
module-score difference *in favour of the pathway whose GPfinder run produced it* -- the
biggest separation and on the right side of it (see ``pathway_discrimination``). That is
``gp_4`` for the ``geneformer`` arm and ``gp_0`` for ``geneformer_trainable``. The full
per-program ranking is written as ``module_scores_{arm}_discrimination_{emb}.csv`` either
way.

Output conventions:

- **every** output filename carries the embedding-arm suffix, so runs for different arms
  do not overwrite each other;
- score columns are named symmetrically, ``{gp_n}_{TGFb,TNFa}_module_score``, so panel
  titles read e.g. "gp 0 TGFb module score";
- ``sns.violinplot``'s ``scale=`` was renamed to ``density_norm=`` in seaborn 0.13, so the
  call goes through a small compatibility shim.

**Scope.** Module-score delta-AUC panels are not drawn. They would read
``attention_simple/module_score_auc_{GP}_vs_spectra.csv``, which ``04_calc_module_score_auc.py``
does not produce for these runs: it fails with "Multiple clusters found for target class ...
in Spectra" (``spectra_repeat`` yields e.g. ``['2-X-TGFb-X-HVG', '3-X-TGFb-X-TNFa']``). The
violin grids below need only ``gpdb_clusters_corr.csv`` and so are self-contained.

The ``geneformer`` arm read here was trained with **frozen** gene embeddings
(``00_run_gpfinder_gene_emb.py`` leaves ``freeze_word_embeddings`` unset), unlike the
benchmark's ``_update_emb`` run. GPfinder is a separate task and tree; the arms are not
meant to be the same model.

``--gpfinder_rev`` (or the GPFINDER_REV env var) picks the GPfinder tree under 05_gpfinder:
``REVISIONS_tripso_hparam`` (default) or ``REVISIONS_2blocks`` (GPfinder with n_blocks=2).
A non-default tree appends e.g. ``_2blocks`` to every output filename.

Compute-heavy: reads a 19 GB h5ad and scores 623k cells -> run on LSF, not the login node.
"""

import argparse
import inspect
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns
from anndata import AnnData

matplotlib.rcParams["pdf.fonttype"] = 42  # editable text in PDFs

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(os.path.dirname(HERE))
FIG_DIR = os.path.join(HERE, "figures")

# Which GPfinder tree to read; see the docstring. Set from --gpfinder_rev in main().
DEFAULT_GPFINDER_REV = "REVISIONS_tripso_hparam"
GPFINDER_REV = os.environ.get("GPFINDER_REV", DEFAULT_GPFINDER_REV)


def gpfinder_root(rev):
    return os.path.join(REPRO_ROOT, "05_gpfinder", rev, "gene_emb")


def rev_tag(rev):
    """'' for the default tree, else e.g. '_2blocks', so outputs never collide."""
    return "" if rev == DEFAULT_GPFINDER_REV else "_" + rev.removeprefix("REVISIONS_")


GPFINDER_ROOT = gpfinder_root(GPFINDER_REV)
# Already normalize_total(1e4) + log1p'd; the notebook's preprocessing cell is a no-op copy.
EXPR_PATH = os.path.join(REPRO_ROOT, "05_gpfinder", "benchmark_repeat", "Jiang_log_norm.h5ad")

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
PATHWAY_PALETTE = {"TGFb": "#3A68AE", "TNFa": "#E07F80"}
GP_DISPLAY = {"tgfb": "TGFb", "tnfa": "TNFa"}

# seaborn >=0.13 renamed `scale` to `density_norm`.
_VIOLIN_WIDTH_KW = (
    "density_norm"
    if "density_norm" in inspect.signature(sns.violinplot).parameters
    else "scale"
)


def clusters_path(emb_name, gp, seed):
    return os.path.join(
        GPFINDER_ROOT, emb_name, gp, f"output_gpfinder_{seed}",
        "attention_simple", "gpdb_clusters_corr.csv",
    )


def test_set_path(emb_name, gp, seed):
    return os.path.join(
        GPFINDER_ROOT, emb_name, gp, f"output_gpfinder_{seed}",
        "attention", "HVG_attention_test_set.h5ad",
    )


def plot_split_violin_module_score(
    adata: AnnData,
    module: str,
    cell_type_col: str = "cell_type",
    pathway_col: str = "target_pathway",
    palette=None,
    inner: str = "quartile",
    cut: float = 0,
    scale: str = "width",
    ax=None,
):
    """Split violin of one module score: cell type on x, split by target pathway.

    Carried over from 06_plot_expr.ipynb. seaborn's split violins require exactly two hue
    levels.
    """
    df = adata.obs[[module, cell_type_col, pathway_col]].rename(
        columns={module: "module_score", cell_type_col: "cell_type", pathway_col: "pathway"}
    )
    df["pathway"] = df["pathway"].astype("category")

    pathway_levels = df["pathway"].cat.categories
    if len(pathway_levels) != 2:
        raise ValueError(
            f"Split violins require exactly 2 levels in '{pathway_col}', "
            f"but found {len(pathway_levels)}: {list(pathway_levels)}"
        )

    if isinstance(palette, list):
        if len(palette) != len(pathway_levels):
            raise ValueError(
                "If `palette` is a list, its length must match the number of "
                f"pathway levels ({len(pathway_levels)}), but got {len(palette)}."
            )
        palette = {lvl: col for lvl, col in zip(pathway_levels, palette)}

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    sns.violinplot(
        data=df,
        x="cell_type",
        y="module_score",
        hue="pathway",
        split=True,
        palette=palette,
        inner=inner,
        cut=cut,
        ax=ax,
        **{_VIOLIN_WIDTH_KW: scale},
    )

    ax.set_ylabel("Module score")
    ax.set_xlabel(cell_type_col)
    ax.set_title(f"{module.replace('_', ' ')}")
    ax.legend(title=pathway_col, bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=90)
    return ax


def plot_pooled_box_module_score(
    adata: AnnData,
    module: str,
    pathway_col: str = "target_pathway",
    palette=None,
    ax=None,
):
    """One box per target pathway for a single module, pooling every cell type.

    The companion to the split-violin grid: same module score, same palette, but cell type
    is collapsed so the panel shows only the TGFb-vs-TNFa contrast. Boxes are drawn without
    flier points -- at 623k cells the outlier cloud is a solid bar that hides the box.
    """
    df = adata.obs[[module, pathway_col]].rename(
        columns={module: "module_score", pathway_col: "pathway"}
    )
    order = [lvl for lvl in (palette or {}) if lvl in set(df["pathway"])] or None

    if ax is None:
        _, ax = plt.subplots(figsize=(3.2, 4))

    sns.boxplot(
        data=df,
        x="pathway",
        y="module_score",
        hue="pathway",
        order=order,
        hue_order=order,
        palette=palette,
        showfliers=False,
        legend=False,
        ax=ax,
    )

    ax.set_ylabel("Module score")
    ax.set_xlabel(pathway_col)
    ax.set_title(f"{module.replace('_', ' ')}\n(all cell types)")
    return ax


RANK_STATS = ("mean_diff", "cohens_d", "auroc")


def pathway_discrimination(
    adata: AnnData, modules, target_level, pathway_col: str = "target_pathway",
    rank_by="mean_diff",
):
    """Rank each module score by how far it is raised in ``target_level``'s cells.

    Which discovered program is "the" pathway program differs per embedding arm -- ``gp_4``
    for ``geneformer``, ``gp_0`` for ``geneformer_trainable`` -- so the pooled companion
    panel picks its program from this table rather than from a hardcoded name.

    ``discrimination`` is **signed towards ``target_level``**, the pathway whose GPfinder run
    produced these programs: positive means the program scores higher in that pathway's
    cells, negative means it scores higher in the other one. Ranking on the signed value
    rather than its magnitude is what makes the choice correct rather than merely extreme --
    the TNFa grids' largest separations are programs raised in *TGFb*, which are the wrong
    program for a TNFa panel no matter how well they separate. A program only wins if it is
    both the biggest separation and on the right side of it, and if nothing is raised in
    ``target_level`` at all the caller is told rather than handed a backwards panel.

    - ``rank_by="mean_diff"`` (default): the raw difference in mean module score,
      ``mean[target] - mean[other]``, in module-score units.
    - ``rank_by="cohens_d"``: the same difference over the pooled SD.
    - ``rank_by="auroc"``: ``AUROC - 0.5``, from the module score read as a one-feature
      classifier of pathway, oriented so positive favours ``target_level``.

    All three are always computed and written out; ``rank_by`` only decides which one sorts.
    AUROC is the one to avoid on these scores: across all four (arm, grid) tables every
    program lands in AUROC 0.45-0.62, so the top two sit ~0.01 apart and the argmax is
    noise. The mean difference recovers both independently known answers -- gp_4 for
    ``geneformer`` (the notebook's hardcoded pick) and gp_0 for ``geneformer_trainable``.
    ``median_diff`` is reported alongside as the quantity the pooled box plot actually
    draws, so the ranking can be checked against the figure.

    Returns a DataFrame indexed by program name, sorted by discrimination, descending.
    """
    if rank_by not in RANK_STATS:
        raise ValueError(f"rank_by must be one of {RANK_STATS}, got {rank_by!r}")
    obs = adata.obs
    # Levels actually present: --test-set-only subsets, which can leave a categorical
    # carrying a level with no cells behind it.
    levels = sorted(pd.unique(obs[pathway_col].astype(str)))
    if len(levels) != 2:
        raise ValueError(
            f"pathway discrimination needs exactly 2 levels in '{pathway_col}', "
            f"found {len(levels)}: {levels}"
        )
    if target_level not in levels:
        raise ValueError(
            f"target_level {target_level!r} is not a level of '{pathway_col}': {levels}"
        )
    # Everything below is oriented "target vs the other one", so every statistic is signed
    # towards the pathway this grid is about.
    pos_level = target_level
    neg_level = next(lvl for lvl in levels if lvl != target_level)
    is_pos = (obs[pathway_col].astype(str) == pos_level).values
    n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())

    rows = {}
    for name, module in modules.items():
        x = obs[module]
        # Mann-Whitney U from midpoint ranks -> AUROC, ties handled by the ranking.
        rank_sum = x.rank(method="average")[is_pos].sum()
        auroc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        x_pos, x_neg = x[is_pos], x[~is_pos]
        m_pos, m_neg = x_pos.mean(), x_neg.mean()
        s_pos, s_neg = x_pos.std(), x_neg.std()
        pooled_sd = ((n_pos - 1) * s_pos**2 + (n_neg - 1) * s_neg**2) / (n_pos + n_neg - 2)
        pooled_sd = pooled_sd**0.5
        cohens_d = (m_pos - m_neg) / pooled_sd if pooled_sd > 0 else float("nan")

        # What the pooled box plot draws, so the ranking can be checked against the figure.
        med_pos, med_neg = x_pos.median(), x_neg.median()

        mean_diff = m_pos - m_neg
        stat = {"mean_diff": mean_diff, "cohens_d": cohens_d, "auroc": auroc - 0.5}
        rows[name] = {
            "discrimination": stat[rank_by],
            "mean_diff": mean_diff,
            "cohens_d": cohens_d,
            "auroc": auroc,
            "median_diff": med_pos - med_neg,
            "higher_in": pos_level if mean_diff >= 0 else neg_level,
            f"mean_{pos_level}": m_pos,
            f"mean_{neg_level}": m_neg,
            f"median_{pos_level}": med_pos,
            f"median_{neg_level}": med_neg,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "program"
    out.attrs["rank_by"] = rank_by
    out.attrs["target_level"] = target_level
    return out.sort_values("discrimination", ascending=False)


def load_expr(path, subset_to=None):
    print(f"reading {path}")
    expr = sc.read_h5ad(path)
    print(f"  {expr.n_obs} cells x {expr.n_vars} genes")
    if subset_to is not None:
        print(f"  subsetting to the test split from {subset_to}")
        attn = sc.read_h5ad(subset_to)
        expr = expr[attn.obs["idx"].values, :].copy()
        print(f"  -> {expr.n_obs} cells")
    print(expr.obs["target_pathway"].value_counts().to_string())
    return expr


def run_gp(expr, emb_name, gp, seed, fig_dir, pooled_program="auto", rank_by="mean_diff"):
    path = clusters_path(emb_name, gp, seed)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"cluster table not found: {path}")
    clusters = pd.read_csv(path)
    gp_list = clusters.columns.tolist()
    print(f"\n=== {emb_name} | {gp} | seed {seed} | {len(gp_list)} programs: {gp_list} ===")

    suffix = f"_{GP_DISPLAY[gp]}"
    arm_tag = f"{emb_name}{rev_tag(GPFINDER_REV)}"  # output filenames only
    for name in gp_list:
        genes = clusters[name].dropna().tolist()
        print(f"  scoring {name} ({len(genes)} genes)")
        sc.tl.score_genes(expr, gene_list=genes, score_name=f"{name}{suffix}_module_score")

    n_cols = len(gp_list)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    axes = axes.flatten() if n_cols > 1 else [axes]
    for ax, name in zip(axes, gp_list):
        plot_split_violin_module_score(
            expr, module=f"{name}{suffix}_module_score",
            palette=PATHWAY_PALETTE, ax=ax,
        )
    plt.tight_layout()

    os.makedirs(fig_dir, exist_ok=True)
    out = os.path.join(fig_dir, f"module_scores_{gp}_grid_{arm_tag}.pdf")
    plt.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")
    plt.close(fig)

    # Companion panel: one program, cell types pooled, coloured by target pathway.
    if pooled_program is None:
        return

    # How far each program is raised in this grid's own pathway -- written out for every
    # arm, whether or not it picked the program, so the choice in the panel is auditable.
    disc = pathway_discrimination(
        expr, {name: f"{name}{suffix}_module_score" for name in gp_list},
        target_level=GP_DISPLAY[gp], rank_by=rank_by,
    )
    disc_out = os.path.join(
        fig_dir, f"module_scores_{gp}_discrimination_{arm_tag}.csv"
    )
    os.makedirs(fig_dir, exist_ok=True)
    disc.to_csv(disc_out)
    print(f"  wrote {disc_out}")
    print(disc.to_string())

    if pooled_program == "auto":
        target = GP_DISPLAY[gp]
        best = disc.index[0]
        if disc.loc[best, "discrimination"] <= 0:
            print(
                f"  [SKIP] pooled panel: no program of the {gp} run scores higher in "
                f"{target} than in the other pathway (best is {best}, "
                f"{rank_by} {disc.loc[best, 'discrimination']:+.4f}). A panel here would "
                f"show the contrast backwards; pass --pooled-program explicitly to force one."
            )
            return
        pooled_program = best
        runner_up = disc.index[1] if len(disc) > 1 else None
        print(
            f"  pooled panel: auto-selected {pooled_program} -- largest {rank_by} in favour "
            f"of {target} ({disc.loc[pooled_program, 'discrimination']:+.4f}; "
            f"mean diff {disc.loc[pooled_program, 'mean_diff']:+.4f}, "
            f"Cohen's d {disc.loc[pooled_program, 'cohens_d']:+.3f}, "
            f"AUROC {disc.loc[pooled_program, 'auroc']:.3f})"
        )
        if runner_up is not None:
            print(
                f"    runner-up {runner_up}: "
                f"{rank_by} {disc.loc[runner_up, 'discrimination']:+.4f}"
            )
    elif pooled_program not in gp_list:
        print(f"  [SKIP] pooled panel: {pooled_program!r} not among {gp_list}")
        return

    module = f"{pooled_program}{suffix}_module_score"
    fig, ax = plt.subplots(figsize=(3.2, 4))
    plot_pooled_box_module_score(expr, module=module, palette=PATHWAY_PALETTE, ax=ax)
    plt.tight_layout()
    out = os.path.join(
        fig_dir, f"module_scores_{gp}_{pooled_program}_pooled_{arm_tag}.pdf"
    )
    plt.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")
    plt.close(fig)

    # The numbers behind the boxes, so the panel can be quoted without re-reading 19 GB.
    stats = (
        expr.obs.groupby("target_pathway", observed=True)[module]
        .describe()[["count", "mean", "50%", "std", "25%", "75%"]]
        .rename(columns={"50%": "median", "25%": "q1", "75%": "q3"})
    )
    stats_out = out.replace(".pdf", "_stats.csv")
    stats.to_csv(stats_out)
    print(f"  wrote {stats_out}")
    print(stats.to_string())


def main():
    global GPFINDER_REV, GPFINDER_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emb_name", default="geneformer",
                        choices=["geneformer", "state_learned", "geneformer_trainable"])
    parser.add_argument("--gpfinder_rev", default=GPFINDER_REV,
                        help=("GPfinder tree under 05_gpfinder (default: $GPFINDER_REV, else "
                              f"{DEFAULT_GPFINDER_REV}). Non-default trees tag every output."))
    parser.add_argument("--gps", nargs="+", default=["tgfb", "tnfa"],
                        choices=["tgfb", "tnfa"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--test-set-only", action="store_true",
        help=("Score only the GPfinder test split. Off by default, reproducing the "
              "notebook, which computes on all cells."),
    )
    parser.add_argument("--expr", default=EXPR_PATH)
    parser.add_argument("--fig-dir", default=FIG_DIR)
    parser.add_argument(
        "--pooled-program", default="auto",
        help=("Extra panel: a single box plot of one program's module score with every "
              "cell type pooled, coloured by target pathway. 'auto' (the default) picks "
              "the program whose score is raised most in this grid's own pathway -- gp_4 "
              "for the geneformer arm, gp_0 for geneformer_trainable; see "
              "pathway_discrimination(). A program name pins it instead, 'none' disables "
              "the panel."),
    )
    parser.add_argument(
        "--rank-by", default="mean_diff", choices=list(RANK_STATS),
        help=("Statistic behind '--pooled-program auto', signed towards the grid's own "
              "pathway. See pathway_discrimination() for why the default is the raw mean "
              "difference and why AUROC is degenerate on these scores."),
    )
    args = parser.parse_args()
    GPFINDER_REV = args.gpfinder_rev
    GPFINDER_ROOT = gpfinder_root(GPFINDER_REV)
    if not os.path.isdir(GPFINDER_ROOT):
        parser.error(f"no GPfinder tree at {GPFINDER_ROOT}")
    print(f"GPfinder runs: {GPFINDER_ROOT}")
    pooled = None if args.pooled_program.lower() == "none" else args.pooled_program

    # The test split is per (gp, seed); with more than one GP requested it would differ
    # between them, so load and subset once per GP in that case.
    if args.test_set_only:
        for gp in args.gps:
            expr = load_expr(args.expr, subset_to=test_set_path(args.emb_name, gp, args.seed))
            run_gp(expr, args.emb_name, gp, args.seed, args.fig_dir, pooled_program=pooled,
                   rank_by=args.rank_by)
            del expr
    else:
        expr = load_expr(args.expr)
        for gp in args.gps:
            run_gp(expr, args.emb_name, gp, args.seed, args.fig_dir, pooled_program=pooled,
                   rank_by=args.rank_by)

    print("\nDone.")


if __name__ == "__main__":
    main()
