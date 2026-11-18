"""GP importance bar plots using rank_genes_groups + plot_logfold_bar_with_pval_colorbar.

Plot 1 — Erythroid (saved as gp_importance_erythroid.pdf):
    2 rows × 2 cols.
    Rows : Early Erythroid (top), Late Erythroid (bottom).
    Cols : main (averaged across seeds 0-2, left), no_gata2 (averaged across seeds 0-2, right).
    Each panel: top-5 GPs by importance score.

Plot 2 — pDC (saved as gp_importance_pdc.pdf):
    1 row × 3 cols.
    Cols : main, no_irf1, no_irf2  (all averaged across seeds 0-2).
    Each panel: top-5 GPs by importance score.

Data source: evaluations/gp_importance/{run}/seed_{s}/{train,val,test}_set.h5ad
    .X = GP importance scores (cells × GPs)
    .var_names = GP names
    .obs['AuthorCellType_Broad'] = cell type labels

Usage:
    python scripts/plots/plot_gp_importance.py
"""

import os
import sys

import anndata as ad
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import ROOT_DIR, TRAINING_RUNS, get_eval_dir

SPLITS = ['train', 'val', 'test']
CELL_TYPE_COL = 'AuthorCellType_Broad'

# Ablation-eval subdirectory the loaders read from. Default is the vanilla
# (learned-embedding) ablation. Sibling scripts monkeypatch this to
# 'with_gp_ablation_rand' to plot the random-embedding version without
# duplicating any of the plotting logic below.
ABLATION_SUBDIR = 'with_gp_ablation'


# ── data loading ──────────────────────────────────────────────────────────────

def load_importance_adata(run: str, seed: int) -> ad.AnnData | None:
    """Load and concatenate train/val/test h5ads for one (run, seed)."""
    parts = []
    for split in SPLITS:
        path = os.path.join(get_eval_dir('gp_importance', run, seed),
                            ABLATION_SUBDIR, f'{split}_set.h5ad')
        if not os.path.exists(path):
            print(f'  [warn] missing: {path}')
            return None
        parts.append(ad.read_h5ad(path))
    return ad.concat(parts, merge='same')


def _cell_ids(adata: ad.AnnData) -> np.ndarray:
    """Stable unique per-cell id, so seeds can be aligned despite split shuffling."""
    if 'idx' in adata.obs.columns:
        return adata.obs['idx'].astype(str).values
    return adata.obs_names.astype(str).values


def average_importance_across_seeds(run: str) -> ad.AnnData | None:
    """Average .X across seeds, aligning cells by obs['idx'].

    Each seed's ablation eval used its own random train/val/test split, so the
    concatenated rows are in a different cell order per seed (and a naive
    row-wise mean mixes different cells). Rows are reindexed to the cells
    present in every seed, in seed-0 order, and obs/var are taken from there.
    """
    seeds = TRAINING_RUNS[run]['seeds']
    adatas = []
    for s in seeds:
        a = load_importance_adata(run, s)
        if a is not None:
            a.obs_names = _cell_ids(a)
            a = a[~a.obs_names.duplicated()].copy()
            adatas.append(a)
    if not adatas:
        print(f'[error] No data found for run "{run}".')
        return None
    if len(adatas) == 1:
        return adatas[0]

    common_cells = set(adatas[0].obs_names)
    common_gps = set(adatas[0].var_names)
    for a in adatas[1:]:
        common_cells &= set(a.obs_names)
        common_gps &= set(a.var_names)
    cells = [c for c in adatas[0].obs_names if c in common_cells]
    gps = [g for g in adatas[0].var_names if g in common_gps]
    n_max = max(a.n_obs for a in adatas)
    print(f'  [{run}] aligned {len(adatas)} seeds on {len(cells)}/{n_max} cells, '
          f'{len(gps)} GPs')

    stack = []
    for a in adatas:
        X = a[cells, gps].X
        stack.append(X.toarray() if hasattr(X, 'toarray') else np.asarray(X))
    ref = adatas[0][cells, gps].copy()
    ref.X = np.mean(stack, axis=0)
    return ref


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_logfold_bar_with_pval_colorbar(
        df, top_n=5, color_map='Blues', ax=None, title_label=None):
    """Horizontal bar chart of top-N GPs, coloured by -log10(adj p-value).

    Parameters
    ----------
    df : DataFrame with columns names, scores, logfoldchanges, pvals, pvals_adj
         (format produced by sc.get.rank_genes_groups_df).
    top_n : number of top GPs to show (sorted by logfoldchanges descending).
    color_map : matplotlib colormap name.
    ax : existing Axes to draw into (or None for a new figure).
    title_label : panel title string.
    """
    df = df.sort_values('logfoldchanges', ascending=False).head(top_n)

    neg_log_pval = -np.log10(df['pvals_adj'].clip(lower=1e-300).values)
    norm = mcolors.Normalize(vmin=neg_log_pval.min(), vmax=neg_log_pval.max())
    cmap = cm.get_cmap(color_map)
    colors = [cmap(norm(v)) for v in neg_log_pval]

    standalone = ax is None
    if standalone:
        fig_h = 0.15 * top_n + 2
        fig, ax = plt.subplots(figsize=(5, fig_h))
    else:
        fig = ax.get_figure()

    y_pos = np.arange(top_n)
    ax.barh(y_pos, df['logfoldchanges'].values, color=colors, edgecolor='white')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['names'].values, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Log-fold change', fontsize=9)
    if title_label:
        ax.set_title(title_label, fontsize=10)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label('-log10(Adj. p-value)', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    if standalone:
        plt.tight_layout()
        return fig
    return ax


def get_ranked_df(adata: ad.AnnData, cell_type: str) -> pd.DataFrame | None:
    """Run rank_genes_groups on adata and return df for the given cell_type."""
    if cell_type not in adata.obs[CELL_TYPE_COL].values:
        print(f'  [warn] cell type "{cell_type}" not found in adata.')
        return None
    sc.tl.rank_genes_groups(adata, groupby=CELL_TYPE_COL, method='wilcoxon',
                             use_raw=False)
    return sc.get.rank_genes_groups_df(adata, group=cell_type)


def _merge_lfc(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """Merge two ranked dfs on shared GP names, returning aligned logfoldchanges."""
    return df_a[['names', 'logfoldchanges']].merge(
        df_b[['names', 'logfoldchanges']], on='names', suffixes=('_a', '_b'))


def spearman_label(df_a: pd.DataFrame, df_b: pd.DataFrame) -> str:
    """Spearman ρ on logfoldchanges ranks of two ranked dfs on shared GP names."""
    merged = _merge_lfc(df_a, df_b)
    if len(merged) < 3:
        return 'ρ = n/a'
    rho, pval = spearmanr(merged['logfoldchanges_a'], merged['logfoldchanges_b'])
    p_str = 'p < 0.001' if pval < 0.001 else f'p = {pval:.3f}'
    return f'ρ = {rho:.2f} ({p_str})'


def mean_importance_vector(adata: ad.AnnData, cell_type: str) -> pd.Series | None:
    """Mean GP importance score across cells of cell_type. Returns Series(GP_name -> mean)."""
    mask = adata.obs[CELL_TYPE_COL] == cell_type
    if mask.sum() == 0:
        return None
    x = adata[mask].X
    if hasattr(x, 'toarray'):
        x = x.toarray()
    return pd.Series(x.mean(axis=0), index=adata.var_names)


def differential_importance_vector(adata: ad.AnnData, cell_type: str) -> pd.Series | None:
    """Mean GP importance in cell_type minus mean in all other cell types."""
    mask_in = adata.obs[CELL_TYPE_COL] == cell_type
    if mask_in.sum() == 0:
        return None
    x_in = adata[mask_in].X
    if hasattr(x_in, 'toarray'):
        x_in = x_in.toarray()
    mean_in = x_in.mean(axis=0)
    mask_out = ~mask_in
    if mask_out.sum() > 0:
        x_out = adata[mask_out].X
        if hasattr(x_out, 'toarray'):
            x_out = x_out.toarray()
        mean_out = x_out.mean(axis=0)
    else:
        mean_out = np.zeros(mean_in.shape)
    return pd.Series(mean_in - mean_out, index=adata.var_names)


def pearson_label(ser_a: pd.Series, ser_b: pd.Series) -> str:
    """Pearson r on mean GP importance values aligned on shared GP names."""
    shared = ser_a.index.intersection(ser_b.index)
    if len(shared) < 3:
        return 'r = n/a'
    r, pval = pearsonr(ser_a[shared], ser_b[shared])
    p_str = 'p < 0.001' if pval < 0.001 else f'p = {pval:.3f}'
    return f'r = {r:.2f} ({p_str})'


K_RANGE = list(range(1, 16))


def top_k_overlap_fractions(vec_a: pd.Series, vec_b: pd.Series) -> list:
    """Fraction of top-K GPs shared between two mean-importance vectors, for K in K_RANGE."""
    shared = vec_a.index.intersection(vec_b.index)
    va = vec_a[shared].sort_values(ascending=False)
    vb = vec_b[shared].sort_values(ascending=False)
    fracs = []
    for k in K_RANGE:
        top_a = set(va.head(k).index)
        top_b = set(vb.head(k).index)
        fracs.append(len(top_a & top_b) / k)
    return fracs


def expected_overlap_fractions(n_total: int) -> list:
    """Expected top-K overlap fraction by chance = K/N (hypergeometric mean)."""
    return [k / n_total for k in K_RANGE]


# ── plot 1: Erythroid ─────────────────────────────────────────────────────────

def plot_erythroid(out_dir: str):
    cell_types = ['Early Erythroid', 'Late Erythroid']
    columns = [('main', None), ('no_gata2', None)]   # None → average seeds
    col_titles = ['Main (avg. 3 seeds)', 'No GATA2 (avg. 3 seeds)']

    # Pre-load and rank once per (run, cell_type) to avoid redundant IO.
    ranked = {}    # (run, cell_type) -> ranked DataFrame or None
    mean_vecs = {} # (run, cell_type) -> mean importance Series or None
    for run, seed in columns:
        if seed is None:
            adata = average_importance_across_seeds(run)
        else:
            adata = load_importance_adata(run, seed)
        if adata is None:
            for ct in cell_types:
                ranked[(run, ct)] = None
                mean_vecs[(run, ct)] = None
            continue
        for ct in cell_types:
            mean_vecs[(run, ct)] = mean_importance_vector(adata, ct)
            ranked[(run, ct)] = get_ranked_df(adata.copy(), ct)

    fig, axes = plt.subplots(
        nrows=len(cell_types), ncols=len(columns),
        figsize=(5 * len(columns), (0.15 * 5 + 2.5) * len(cell_types)),
    )

    for row, ct in enumerate(cell_types):
        for col, (run, _seed) in enumerate(columns):
            ax = axes[row, col]
            df = ranked.get((run, ct))
            if df is None:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                ax.axis('off')
                continue
            title = f'{col_titles[col]}\n{ct}'
            plot_logfold_bar_with_pval_colorbar(df, top_n=5, ax=ax,
                                                title_label=title)

    # Spearman ρ on logfoldchange ranks; Pearson r on mean GP importance values.
    corr_lines = []
    for ct in cell_types:
        df_main = ranked.get(('main', ct))
        df_cmp  = ranked.get(('no_gata2', ct))
        sv_main = mean_vecs.get(('main', ct))
        sv_cmp  = mean_vecs.get(('no_gata2', ct))
        if df_main is not None and df_cmp is not None:
            parts = [spearman_label(df_main, df_cmp)]
            if sv_main is not None and sv_cmp is not None:
                parts.append(pearson_label(sv_main, sv_cmp))
            corr_lines.append(f'{ct}: ' + ',  '.join(parts))
    corr_text = '   |   '.join(corr_lines)

    fig.suptitle('GP Importance — Erythroid', fontsize=12, y=1.01)
    plt.tight_layout()
    if corr_text:
        fig.text(0.5, -0.02,
                 f'Main vs No GATA2  [Spearman rank / Pearson mean importance]:  {corr_text}',
                 ha='center', va='top', fontsize=8, style='italic')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_erythroid.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


# ── plot 2: pDC ───────────────────────────────────────────────────────────────

def plot_pdc(out_dir: str):
    cell_type = 'pDC'
    columns = [('main', None), ('no_irf1', None), ('no_irf2', None)]
    col_titles = ['Main (avg. 3 seeds)', 'No IRF1 (avg. 3 seeds)', 'No IRF2 (avg. 3 seeds)']

    # Pre-load and rank to allow pairwise correlation computation afterwards.
    ranked = {}    # run -> ranked DataFrame or None
    mean_vecs = {} # run -> mean importance Series or None
    for run, seed in columns:
        if seed is None:
            adata = average_importance_across_seeds(run)
        else:
            adata = load_importance_adata(run, seed)
        if adata is None:
            ranked[run] = None
            mean_vecs[run] = None
        else:
            mean_vecs[run] = mean_importance_vector(adata, cell_type)
            ranked[run] = get_ranked_df(adata, cell_type)

    fig, axes = plt.subplots(
        nrows=1, ncols=len(columns),
        figsize=(5 * len(columns), 0.15 * 5 + 2.5),
    )

    for col, (run, _seed) in enumerate(columns):
        ax = axes[col]
        df = ranked[run]
        if df is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.axis('off')
            continue
        plot_logfold_bar_with_pval_colorbar(df, top_n=5, ax=ax,
                                            title_label=col_titles[col])

    # All pairwise Spearman ρ (rank) + Pearson r (mean importance) between conditions.
    run_keys = [r for r, _ in columns]
    pairs = [(run_keys[i], col_titles[i], run_keys[j], col_titles[j])
             for i in range(len(run_keys)) for j in range(i + 1, len(run_keys))]
    corr_parts = []
    for ra, la, rb, lb in pairs:
        if ranked[ra] is not None and ranked[rb] is not None:
            parts = [spearman_label(ranked[ra], ranked[rb])]
            if mean_vecs[ra] is not None and mean_vecs[rb] is not None:
                parts.append(pearson_label(mean_vecs[ra], mean_vecs[rb]))
            corr_parts.append(f'{la} vs {lb}: ' + ',  '.join(parts))
    corr_text = '   |   '.join(corr_parts)

    fig.suptitle(f'GP Importance — {cell_type}', fontsize=12)
    plt.tight_layout()
    if corr_text:
        fig.text(0.5, -0.02,
                 f'[Spearman rank / Pearson mean importance]:  {corr_text}',
                 ha='center', va='top', fontsize=8, style='italic')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_pdc.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


# ── overlap plots ─────────────────────────────────────────────────────────────

def plot_overlap_erythroid(out_dir: str):
    cell_types = ['Early Erythroid', 'Late Erythroid']
    columns = [('main', None), ('no_gata2', None)]

    mean_vecs = {}
    for run, seed in columns:
        adata = average_importance_across_seeds(run) if seed is None else load_importance_adata(run, seed)
        for ct in cell_types:
            mean_vecs[(run, ct)] = mean_importance_vector(adata, ct) if adata is not None else None

    n_ct = len(cell_types)
    fig, axes = plt.subplots(2, n_ct, figsize=(5 * n_ct, 7),
                             gridspec_kw={'height_ratios': [3, 2]})

    for col, ct in enumerate(cell_types):
        ax_plot = axes[0, col]
        ax_text = axes[1, col]

        va = mean_vecs.get(('main', ct))
        vb = mean_vecs.get(('no_gata2', ct))
        if va is None or vb is None:
            ax_plot.text(0.5, 0.5, 'No data', ha='center', va='center',
                         transform=ax_plot.transAxes)
            ax_plot.axis('off')
            ax_text.axis('off')
            continue

        shared = va.index.intersection(vb.index)
        ax_plot.plot(K_RANGE, top_k_overlap_fractions(va, vb), marker='o',
                     label='Main vs No GATA2')
        ax_plot.plot(K_RANGE, expected_overlap_fractions(len(shared)), linestyle='--',
                     color='gray', label='Expected by chance')
        ax_plot.set_xlabel('K (top-K GPs)')
        ax_plot.set_ylabel('Fraction overlap')
        ax_plot.set_title(ct)
        ax_plot.set_ylim(0, 1.05)
        ax_plot.legend(fontsize=8)

        # Top-5 for each run independently (each run's own GP universe).
        col_w = 22
        ax_text.axis('off')
        lines = [f'{"Main":<{col_w}}No GATA2']
        top5_a = va.sort_values(ascending=False).head(5).index.tolist()
        top5_b = vb.sort_values(ascending=False).head(5).index.tolist()
        for i, (ga, gb) in enumerate(zip(top5_a, top5_b), 1):
            lines.append(f'{i}. {ga:<{col_w - 3}}{i}. {gb}')
        ax_text.text(0.02, 0.95, '\n'.join(lines), transform=ax_text.transAxes,
                     fontsize=8, va='top', fontfamily='monospace')

    fig.suptitle('Top-K GP Overlap — Erythroid (Main vs No GATA2)', fontsize=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_overlap_erythroid.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


def plot_overlap_pdc(out_dir: str):
    cell_types = ['pDC', 'cDC']
    columns = [('main', None), ('no_irf1', None), ('no_irf2', None)]
    col_labels = ['Main', 'No IRF1', 'No IRF2']
    run_keys = [r for r, _ in columns]
    pairs = [(run_keys[i], col_labels[i], run_keys[j], col_labels[j])
             for i in range(len(run_keys)) for j in range(i + 1, len(run_keys))]

    mean_vecs = {}
    for run, seed in columns:
        adata = average_importance_across_seeds(run) if seed is None else load_importance_adata(run, seed)
        for ct in cell_types:
            mean_vecs[(run, ct)] = mean_importance_vector(adata, ct) if adata is not None else None

    n_ct = len(cell_types)
    fig, axes = plt.subplots(2, n_ct, figsize=(6 * n_ct, 9),
                             gridspec_kw={'height_ratios': [3, 2]})

    for col, ct in enumerate(cell_types):
        ax_plot = axes[0, col]
        ax_text = axes[1, col]

        vecs = {r: mean_vecs.get((r, ct)) for r in run_keys}
        valid = [v for v in vecs.values() if v is not None]
        if len(valid) < 2:
            ax_plot.text(0.5, 0.5, 'No data', ha='center', va='center',
                         transform=ax_plot.transAxes)
            ax_plot.axis('off')
            ax_text.axis('off')
            continue

        # 3-way intersection used for the expected-by-chance baseline and shared-universe text.
        shared_all = valid[0].index
        for v in valid[1:]:
            shared_all = shared_all.intersection(v.index)

        for ra, la, rb, lb in pairs:
            va, vb = vecs.get(ra), vecs.get(rb)
            if va is None or vb is None:
                continue
            ax_plot.plot(K_RANGE, top_k_overlap_fractions(va, vb), marker='o',
                         label=f'{la} vs {lb}')

        ax_plot.plot(K_RANGE, expected_overlap_fractions(len(shared_all)), linestyle='--',
                     color='gray', label='Expected by chance')
        ax_plot.set_xlabel('K (top-K GPs)')
        ax_plot.set_ylabel('Fraction overlap')
        ax_plot.set_title(ct)
        ax_plot.set_ylim(0, 1.05)
        ax_plot.legend(fontsize=8)

        col_w = 18
        ax_text.axis('off')
        # Full-universe top-5 (each run's own GP set, unfiltered).
        lines = ['Full universe top-5:']
        lines.append(''.join(f'{lbl:<{col_w}}' for lbl in col_labels))
        top5s_full = [vecs[r].sort_values(ascending=False).head(5).index.tolist()
                      if vecs.get(r) is not None else [] for r in run_keys]
        for i in range(5):
            lines.append(''.join(
                f'{i + 1}. {top5s_full[j][i]:<{col_w - 3}}' if i < len(top5s_full[j])
                else ' ' * col_w for j in range(len(run_keys))
            ))
        lines.append('')
        # Shared-universe top-5: 3-way intersection, consistent with expected-by-chance line.
        lines.append(f'Shared universe top-5 (n={len(shared_all)}):')
        lines.append(''.join(f'{lbl:<{col_w}}' for lbl in col_labels))
        top5s_shared = [vecs[r][shared_all].sort_values(ascending=False).head(5).index.tolist()
                        if vecs.get(r) is not None else [] for r in run_keys]
        for i in range(5):
            lines.append(''.join(
                f'{i + 1}. {top5s_shared[j][i]:<{col_w - 3}}' if i < len(top5s_shared[j])
                else ' ' * col_w for j in range(len(run_keys))
            ))
        ax_text.text(0.02, 0.98, '\n'.join(lines), transform=ax_text.transAxes,
                     fontsize=7.5, va='top', fontfamily='monospace')

    fig.suptitle('Top-K GP Overlap — pDC & cDC', fontsize=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_overlap_pdc.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


# ── differential-importance overlap plots ─────────────────────────────────────

def plot_difference_overlap_erythroid(out_dir: str):
    cell_types = ['Early Erythroid', 'Late Erythroid']
    columns = [('main', None), ('no_gata2', None)]

    diff_vecs = {}
    for run, seed in columns:
        adata = average_importance_across_seeds(run) if seed is None else load_importance_adata(run, seed)
        for ct in cell_types:
            diff_vecs[(run, ct)] = differential_importance_vector(adata, ct) if adata is not None else None

    n_ct = len(cell_types)
    fig, axes = plt.subplots(2, n_ct, figsize=(5 * n_ct, 9),
                             gridspec_kw={'height_ratios': [3, 2]})

    for col, ct in enumerate(cell_types):
        ax_plot = axes[0, col]
        ax_text = axes[1, col]

        va = diff_vecs.get(('main', ct))
        vb = diff_vecs.get(('no_gata2', ct))
        if va is None or vb is None:
            ax_plot.text(0.5, 0.5, 'No data', ha='center', va='center',
                         transform=ax_plot.transAxes)
            ax_plot.axis('off')
            ax_text.axis('off')
            continue

        shared = va.index.intersection(vb.index)
        ax_plot.plot(K_RANGE, top_k_overlap_fractions(va, vb), marker='o',
                     label='Main vs No GATA2')
        ax_plot.plot(K_RANGE, expected_overlap_fractions(len(shared)), linestyle='--',
                     color='gray', label='Expected by chance')
        ax_plot.set_xlabel('K (top-K GPs)')
        ax_plot.set_ylabel('Fraction overlap')
        ax_plot.set_title(ct)
        ax_plot.set_ylim(0, 1.05)
        ax_plot.legend(fontsize=8)

        col_w = 22
        ax_text.axis('off')
        # Full-universe top-5 (each run's own GP set, unfiltered).
        lines = ['Full universe top-5:']
        lines.append(f'{"Main":<{col_w}}No GATA2')
        top5_a_full = va.sort_values(ascending=False).head(5).index.tolist()
        top5_b_full = vb.sort_values(ascending=False).head(5).index.tolist()
        for i, (ga, gb) in enumerate(zip(top5_a_full, top5_b_full), 1):
            lines.append(f'{i}. {ga:<{col_w - 3}}{i}. {gb}')
        lines.append('')
        # Shared-universe top-5: same filtering used to compute the overlap fractions.
        lines.append(f'Shared universe top-5 (overlap basis, n={len(shared)}):')
        lines.append(f'{"Main":<{col_w}}No GATA2')
        va_shared = va[shared].sort_values(ascending=False)
        vb_shared = vb[shared].sort_values(ascending=False)
        top5_a = va_shared.head(5).index.tolist()
        top5_b = vb_shared.head(5).index.tolist()
        for i, (ga, gb) in enumerate(zip(top5_a, top5_b), 1):
            lines.append(f'{i}. {ga:<{col_w - 3}}{i}. {gb}')
        ax_text.text(0.02, 0.98, '\n'.join(lines), transform=ax_text.transAxes,
                     fontsize=7.5, va='top', fontfamily='monospace')

    fig.suptitle('Top-K GP Overlap (differential importance) — Erythroid (Main vs No GATA2)',
                 fontsize=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_difference_overlap_erythroid.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


def plot_difference_overlap_pdc(out_dir: str):
    cell_types = ['pDC', 'cDC']
    columns = [('main', None), ('no_irf1', None), ('no_irf2', None)]
    col_labels = ['Main', 'No IRF1', 'No IRF2']
    run_keys = [r for r, _ in columns]
    pairs = [(run_keys[i], col_labels[i], run_keys[j], col_labels[j])
             for i in range(len(run_keys)) for j in range(i + 1, len(run_keys))]

    diff_vecs = {}
    for run, seed in columns:
        adata = average_importance_across_seeds(run) if seed is None else load_importance_adata(run, seed)
        for ct in cell_types:
            diff_vecs[(run, ct)] = differential_importance_vector(adata, ct) if adata is not None else None

    n_ct = len(cell_types)
    fig, axes = plt.subplots(2, n_ct, figsize=(6 * n_ct, 9),
                             gridspec_kw={'height_ratios': [3, 2]})

    for col, ct in enumerate(cell_types):
        ax_plot = axes[0, col]
        ax_text = axes[1, col]

        vecs = {r: diff_vecs.get((r, ct)) for r in run_keys}
        valid = [v for v in vecs.values() if v is not None]
        if len(valid) < 2:
            ax_plot.text(0.5, 0.5, 'No data', ha='center', va='center',
                         transform=ax_plot.transAxes)
            ax_plot.axis('off')
            ax_text.axis('off')
            continue

        # 3-way intersection used for the expected-by-chance baseline and shared-universe text.
        shared_all = valid[0].index
        for v in valid[1:]:
            shared_all = shared_all.intersection(v.index)

        for ra, la, rb, lb in pairs:
            va, vb = vecs.get(ra), vecs.get(rb)
            if va is None or vb is None:
                continue
            ax_plot.plot(K_RANGE, top_k_overlap_fractions(va, vb), marker='o',
                         label=f'{la} vs {lb}')

        ax_plot.plot(K_RANGE, expected_overlap_fractions(len(shared_all)), linestyle='--',
                     color='gray', label='Expected by chance')
        ax_plot.set_xlabel('K (top-K GPs)')
        ax_plot.set_ylabel('Fraction overlap')
        ax_plot.set_title(ct)
        ax_plot.set_ylim(0, 1.05)
        ax_plot.legend(fontsize=8)

        col_w = 18
        ax_text.axis('off')
        # Full-universe top-5 (each run's own GP set, unfiltered).
        lines = ['Full universe top-5:']
        lines.append(''.join(f'{lbl:<{col_w}}' for lbl in col_labels))
        top5s_full = [vecs[r].sort_values(ascending=False).head(5).index.tolist()
                      if vecs.get(r) is not None else [] for r in run_keys]
        for i in range(5):
            lines.append(''.join(
                f'{i + 1}. {top5s_full[j][i]:<{col_w - 3}}' if i < len(top5s_full[j])
                else ' ' * col_w for j in range(len(run_keys))
            ))
        lines.append('')
        # Shared-universe top-5: 3-way intersection, consistent with expected-by-chance line.
        lines.append(f'Shared universe top-5 (n={len(shared_all)}):')
        lines.append(''.join(f'{lbl:<{col_w}}' for lbl in col_labels))
        top5s_shared = [vecs[r][shared_all].sort_values(ascending=False).head(5).index.tolist()
                        if vecs.get(r) is not None else [] for r in run_keys]
        for i in range(5):
            lines.append(''.join(
                f'{i + 1}. {top5s_shared[j][i]:<{col_w - 3}}' if i < len(top5s_shared[j])
                else ' ' * col_w for j in range(len(run_keys))
            ))
        ax_text.text(0.02, 0.98, '\n'.join(lines), transform=ax_text.transAxes,
                     fontsize=7.5, va='top', fontfamily='monospace')

    fig.suptitle('Top-K GP Overlap (differential importance) — pDC & cDC', fontsize=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gp_importance_difference_overlap_pdc.pdf')
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved -> {out_path}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    os.chdir(ROOT_DIR)
    out_dir = os.path.join(ROOT_DIR, 'evaluations', 'plots')
    plot_erythroid(out_dir)
    plot_pdc(out_dir)
    plot_overlap_erythroid(out_dir)
    plot_overlap_pdc(out_dir)
    plot_difference_overlap_erythroid(out_dir)
    plot_difference_overlap_pdc(out_dir)


if __name__ == '__main__':
    main()
