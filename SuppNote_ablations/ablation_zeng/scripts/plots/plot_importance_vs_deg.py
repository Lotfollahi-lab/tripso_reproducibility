"""Scatter of tripso differential gene importance vs. pseudobulk LFC, per scenario.

For each scenario:
  x-axis = differential importance = effect_size (mean_query - mean_ref) of the
           gene->GP cosine similarity, from calculate_gene_significance, averaged
           over main seeds 0,1,2.
  y-axis = pseudobulk DESeq2 log2FoldChange (query vs ref) from 10_pseudobulk_deg.py.
Each point is one GP gene present in both; annotated with the Pearson correlation.

Depends on the outputs of:
  scripts/09_gene_importance_cosim.py  (evaluations/gene_cosim/main/seed_{s}/{scenario}/)
  scripts/10_pseudobulk_deg.py         (evaluations/pseudobulk_deg/{scenario}/deg.csv)

Runs in the tripso env (imports calculate_gene_significance).

Usage:
    python scripts/plots/plot_importance_vs_deg.py

Outputs:
    evaluations/plots/importance_vs_deg_{scenario}.pdf
    evaluations/plots/importance_vs_deg_all.pdf   (combined 1xN panel)
"""

import os
import sys

import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import (
    ROOT_DIR, SCENARIOS, IMPORTANCE_DEG_RUN, IMPORTANCE_DEG_SEEDS,
    IMPORTANCE_DEG_CELLTYPE_COL, get_eval_dir,
)

from tripso.Evaluate.downstream import calculate_gene_significance

plt.rcParams['pdf.fonttype'] = 42  # editable text in vector output
SPLITS = ['train', 'val', 'test']


def _cell_ids(adata):
    """Stable unique per-cell id, so seeds can be aligned despite split shuffling."""
    if 'idx' in adata.obs.columns:
        return adata.obs['idx'].astype(str).values
    return adata.obs_names.astype(str).values


def load_seed_adata(scenario_name, gp, seed):
    """Concatenate the train/val/test cosim h5ads for one seed into one AnnData."""
    cosim_dir = os.path.join(get_eval_dir('gene_cosim', IMPORTANCE_DEG_RUN, seed),
                             scenario_name)
    parts = []
    for split in SPLITS:
        f = os.path.join(cosim_dir,
                         f'gene_to_{gp}_cosine_similarity_{split}_set.h5ad')
        if os.path.exists(f):
            parts.append(ad.read_h5ad(f))
    if not parts:
        return None  # no cosim output for this seed yet
    adata = ad.concat(parts, join='outer')
    adata.obs_names = _cell_ids(adata)
    # Guard against duplicated ids after concat.
    adata = adata[~adata.obs_names.duplicated()].copy()
    return adata


def average_importance_over_seeds(scenario_name, gp):
    """Average per-cell gene->GP cosine similarity over the seeds that exist,
    aligned by cell id. Returns None if no seed has cosim output yet."""
    seed_adatas = [load_seed_adata(scenario_name, gp, s) for s in IMPORTANCE_DEG_SEEDS]
    seed_adatas = [a for a in seed_adatas if a is not None]
    if not seed_adatas:
        return None
    print(f'  averaging importance over {len(seed_adatas)} seed(s)')

    # Common cells (present in every seed) and common genes, in a fixed order.
    common_cells = set(seed_adatas[0].obs_names)
    common_genes = set(seed_adatas[0].var_names)
    for a in seed_adatas[1:]:
        common_cells &= set(a.obs_names)
        common_genes &= set(a.var_names)
    cells = [c for c in seed_adatas[0].obs_names if c in common_cells]
    genes = [g for g in seed_adatas[0].var_names if g in common_genes]

    stack = []
    for a in seed_adatas:
        sub = a[cells, genes]
        X = sub.X
        X = np.asarray(X.todense()) if hasattr(X, 'todense') else np.asarray(X)
        stack.append(X)
    mean_X = np.mean(stack, axis=0)

    ref = seed_adatas[0][cells, genes]
    out = ad.AnnData(X=mean_X, obs=ref.obs.copy(),
                     var=pd.DataFrame(index=genes))
    return out


def differential_importance(scenario_name):
    """Per-gene effect_size (mean_query - mean_ref) of averaged importance.
    Returns None if no cosim output exists for this scenario."""
    sc = SCENARIOS[scenario_name]
    adata = average_importance_over_seeds(scenario_name, sc['gp'])
    if adata is None:
        return None
    adata.obs['group'] = np.where(
        adata.obs[IMPORTANCE_DEG_CELLTYPE_COL].isin(sc['query']), 'query', 'ref')
    res = calculate_gene_significance(
        adata,
        obs_col='group',
        obs_value_ref='ref',
        obs_value_query='query',
        adata_gene_threshold=0.9,
    )
    return res.set_index('gene')  # columns incl. effect_size, p_adjusted


def load_deg(scenario_name):
    """DESeq2 results indexed by gene symbol, or None if not yet computed."""
    f = os.path.join(ROOT_DIR, 'evaluations', 'pseudobulk_deg', scenario_name, 'deg.csv')
    if not os.path.exists(f):
        return None
    return pd.read_csv(f, index_col=0)


def build_table(scenario_name):
    """Joined importance/LFC table, or None if either input is missing/empty."""
    imp = differential_importance(scenario_name)
    if imp is None:
        print('  [skip] no gene-cosim output found')
        return None
    deg = load_deg(scenario_name)
    if deg is None:
        print('  [skip] no pseudobulk DEG (deg.csv) found')
        return None
    df = pd.DataFrame({
        'importance_diff': imp['effect_size'],
        'lfc': deg['log2FoldChange'],
    }).dropna()
    if len(df) < 2:
        print(f'  [skip] only {len(df)} overlapping gene(s) with finite values')
        return None
    return df


def scatter(ax, df, scenario_name):
    sc = SCENARIOS[scenario_name]
    r, p = pearsonr(df['importance_diff'], df['lfc'])
    ax.scatter(df['importance_diff'], df['lfc'], s=18, alpha=0.7,
               edgecolor='none', color='#2b6cb0')
    ax.axhline(0, color='grey', lw=0.6, ls='--')
    ax.axvline(0, color='grey', lw=0.6, ls='--')
    ax.set_xlabel('Δ gene importance (query − ref)')
    ax.set_ylabel('log2 fold-change (query vs ref)')
    q = '+'.join(sc['query'])
    rf = '+'.join(sc['ref'])
    ax.set_title(f'{sc["gp"]}: {q} vs {rf}\n'
                 f'Pearson r = {r:.2f}  (p = {p:.1e}, n = {len(df)})',
                 fontsize=9)
    return r, p


def main():
    out_dir = os.path.join(ROOT_DIR, 'evaluations', 'plots')
    os.makedirs(out_dir, exist_ok=True)

    names = list(SCENARIOS.keys())
    tables = {}
    for name in names:
        print(f'=== {name} ===')
        try:
            df = build_table(name)
        except Exception as e:  # noqa: BLE001 - keep going on any per-scenario failure
            print(f'  [skip] error building table: {e}')
            df = None
        if df is None:
            continue
        tables[name] = df

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        r, p = scatter(ax, df, name)
        out = os.path.join(out_dir, f'importance_vs_deg_{name}.pdf')
        fig.savefig(out, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f'  n={len(df)}  Pearson r={r:.3f}  p={p:.2e}  -> {out}')

    if not tables:
        print('\nNo scenarios had complete results; nothing plotted.')
        return

    # Combined panel over only the scenarios that produced a plot.
    done = list(tables.keys())
    fig, axes = plt.subplots(1, len(done), figsize=(4.5 * len(done), 4.5))
    if len(done) == 1:
        axes = [axes]
    for ax, name in zip(axes, done):
        scatter(ax, tables[name], name)
    out = os.path.join(out_dir, 'importance_vs_deg_all.pdf')
    fig.savefig(out, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'\nSaved combined panel ({len(done)}/{len(names)} scenarios) -> {out}')


if __name__ == '__main__':
    main()
