##############################################
# (s) GP importance: entropy and % variance explained by cell type
#     main (Base frozen in Global) vs no_freeze (Base unfrozen in Global)
##############################################
#
# Input: the (cell, GP) importance matrix from the tripso GP ablation,
#     importance[cell, k] = 1 - cos(cell emb with GP k ablated, full cell emb)
# for both ablation modes:
#     mask  evaluations/gp_importance/<run>/seed_<s>/with_gp_ablation/       (GP emb set to 0)
#     rand  evaluations/gp_importance/<run>/seed_<s>/with_gp_ablation_rand/  (GP emb set to noise)
# Each seed is stored as {train,val,test}_set.h5ad (262,946 cells x 38 GPs).
#
# Steps, per (run, mode):
#   1. load seeds 0/1/2 and concatenate train/val/test
#   2. align cells on obs['idx']. Each seed used its own split, so the row order differs
#      between seeds. Every seed is reindexed to seed 0's idx order, and the cell set, GP order
#      and per-cell cell type must match.
#   3. average the 3 aligned matrices cell by cell
#   4. on the seed-averaged matrix:
#      a) entropy: for each cell, clip importances < 0 to 0, normalise to sum 1 over the 38 GPs,
#         take the Shannon entropy and divide by log(38). 1 = flat (all GPs equally important),
#         0 = one GP carries everything. Then mean per cell type (23 classes), and the
#         average of those 23 means (each cell type weighted equally). The plain mean over all
#         cells is also saved, for reference.
#      b) eta^2: for each GP, the fraction of its variance across cells explained by cell type
#         (AuthorCellType_Broad, 23 classes): between-cell-type SS / total SS (one-way ANOVA R^2).
#         Summary = median (and mean) over the 38 GPs.
#
# Outputs (output_plots/):
#   s_gp_importance_entropy_eta2_summary.csv   one row per (mode, run)
#   s_gp_importance_eta2_per_gp.csv            eta^2 per (mode, run, GP)
#   s_gp_importance_entropy_per_class.csv      mean entropy per (mode, run, cell type)
#   s_gp_importance_entropy_eta2.pdf           rows = mode, cols = entropy | eta^2
#       bar = summary value (entropy: average of the 23 cell-type means; eta^2: median over GPs)
#       dots = entropy per cell type (23) | eta^2 per GP (38)
#       main = dark grey, no_freeze = dark grey + dotted hatch
#
# Run from output_plots/ in tripso_env_2026 (needs anndata only):
#     python plot_s_gp_importance_entropy_eta2.py

import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from _plot_common import OUT_DIR, savefig, get_eval_dir

RUNS = ['main', 'no_freeze']
SEEDS = [0, 1, 2]
SPLITS = ['train', 'val', 'test']
MODES = {'mask': 'with_gp_ablation', 'rand': 'with_gp_ablation_rand'}
MODE_LABEL = {'mask': 'Zero-embedding ablation', 'rand': 'Random-embedding ablation'}
CT = 'AuthorCellType_Broad'

RUN_LABEL = {'main': 'tripso', 'no_freeze': 'tripso\nno-freeze'}
BAR_COLOR = '0.25'
HATCH = {'main': None, 'no_freeze': '....'}   # same dotted hatch as c_f1_vs_nofreeze

# Drawn small: large text so it survives being shrunk in the figure layout.
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND = 12, 12, 11, 10.5


##############################################
# Load and align
##############################################

def load_seed(run, seed, mode):
    """train/val/test of one (run, seed, mode), cells keyed on obs['idx']."""
    parts = []
    for split in SPLITS:
        path = os.path.join(get_eval_dir('gp_importance', run, seed), MODES[mode],
                            f'{split}_set.h5ad')
        parts.append(ad.read_h5ad(path))
    adata = ad.concat(parts, merge='same')
    adata.obs_names = adata.obs['idx'].astype(str).values
    adata = adata[~adata.obs_names.duplicated()].copy()

    X = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.asarray(adata.X)
    if not np.isfinite(X).all():
        raise ValueError(f'{run} seed {seed} {mode}: non-finite importance values')
    adata.X = X.astype(np.float64)
    return adata


def average_seeds(run, mode):
    """Cell-by-cell mean over seeds after aligning every seed to seed 0's idx order."""
    adatas = [load_seed(run, s, mode) for s in SEEDS]
    ref = adatas[0]
    cells = ref.obs_names

    for seed, adata in zip(SEEDS[1:], adatas[1:]):
        if set(adata.obs_names) != set(cells):
            raise RuntimeError(f'{run} {mode} seed {seed}: cell set differs from seed 0')
        if list(adata.var_names) != list(ref.var_names):
            raise RuntimeError(f'{run} {mode} seed {seed}: GP order differs from seed 0')
        aligned = adata[cells]
        if not np.array_equal(aligned.obs[CT].astype(str).values, ref.obs[CT].astype(str).values):
            raise RuntimeError(f'{run} {mode} seed {seed}: cell types disagree after alignment')
        n_moved = int((adata.obs_names != cells).sum())
        print(f'  [{run}/{mode}] seed {seed}: {n_moved}/{len(cells)} rows reordered to seed 0')

    out = ref.copy()
    out.X = np.mean([a[cells].X for a in adatas], axis=0)
    return out


##############################################
# Metrics
##############################################

def cell_entropy(X):
    """Normalised Shannon entropy of each row (cell) over the GPs, in [0, 1]."""
    X = np.clip(X, 0, None)
    total = X.sum(1, keepdims=True)
    P = np.divide(X, total, out=np.full_like(X, 1.0 / X.shape[1]), where=total > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        H = -np.where(P > 0, P * np.log(P), 0.0).sum(1)
    return H / np.log(X.shape[1])


def eta2_per_gp(X, cell_types):
    """Per GP: between-cell-type sum of squares / total sum of squares."""
    grand_mean = X.mean(0)
    ss_total = ((X - grand_mean) ** 2).sum(0)
    ss_between = np.zeros(X.shape[1])
    for ct in np.unique(cell_types):
        m = cell_types == ct
        ss_between += m.sum() * (X[m].mean(0) - grand_mean) ** 2
    return ss_between / ss_total


##############################################
# Figure
##############################################

def plot(summary, eta2_df, ent_df):
    rng = np.random.default_rng(0)
    modes = list(MODES)
    fig, axes = plt.subplots(len(modes), 2, figsize=(5.4, 2.7 * len(modes)), squeeze=False)

    panels = [
        # (column, per-item df, value col, summary col, y label)
        (0, ent_df,  'entropy', 'mean_entropy_celltypes', 'GP-importance entropy'),
        (1, eta2_df, 'eta2',    'median_eta2',            'Var. explained by\ncell type (η²)'),
    ]
    for row, mode in enumerate(modes):
        for col, df, val, summ, ylabel in panels:
            ax = axes[row, col]
            for i, run in enumerate(RUNS):
                height = summary.loc[(mode, run), summ]
                ax.bar(i, height, 0.65, color=BAR_COLOR, hatch=HATCH[run],
                       edgecolor='white', linewidth=0.6)
                pts = df[(df['mode'] == mode) & (df['run'] == run)][val].values
                ax.scatter(i + rng.uniform(-0.13, 0.13, len(pts)), pts, s=16, color='k',
                           edgecolors='white', linewidths=0.5, zorder=5)
            ax.set_xticks(range(len(RUNS)))
            ax.set_xticklabels([RUN_LABEL[r] for r in RUNS], fontsize=FS_TICK)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.tick_params(labelsize=FS_TICK)
            ax.set_ylabel(ylabel, fontsize=FS_LABEL)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.set_title(MODE_LABEL[mode], fontsize=FS_TITLE, loc='left', x=-0.3, pad=14)

    legend = [
        Patch(facecolor=BAR_COLOR, edgecolor='white', label='tripso'),
        Patch(facecolor=BAR_COLOR, hatch=HATCH['no_freeze'], edgecolor='white',
              label='tripso no-freeze'),
    ]
    fig.legend(handles=legend, fontsize=FS_LEGEND, loc='upper center',
               bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    fig.tight_layout()
    savefig(fig, 's_gp_importance_entropy_eta2.pdf')
    plt.close(fig)


##############################################
# Main
##############################################

def main():
    summary_rows, eta2_rows, ent_rows = [], [], []
    for mode in MODES:
        for run in RUNS:
            print(f'*** {run} / {mode} ***')
            adata = average_seeds(run, mode)
            X = adata.X
            cell_types = adata.obs[CT].astype(str).values

            H = cell_entropy(X)
            ent = pd.Series(H).groupby(cell_types).agg(['mean', 'size'])
            eta2 = eta2_per_gp(X, cell_types)

            summary_rows.append({
                'mode': mode, 'run': run,
                'n_cells': X.shape[0], 'n_gps': X.shape[1],
                'n_celltypes': len(ent),
                'mean_entropy_celltypes': ent['mean'].mean(),
                'mean_entropy_all_cells': H.mean(),
                'median_eta2': np.median(eta2),
                'mean_eta2': eta2.mean(),
            })
            eta2_rows += [{'mode': mode, 'run': run, 'gp': gp, 'eta2': v}
                          for gp, v in zip(adata.var_names, eta2)]
            ent_rows += [{'mode': mode, 'run': run, 'cell_type': ct,
                          'entropy': r['mean'], 'n_cells': int(r['size'])}
                         for ct, r in ent.iterrows()]

    summary = pd.DataFrame(summary_rows)
    eta2_df = pd.DataFrame(eta2_rows)
    ent_df = pd.DataFrame(ent_rows)

    summary.to_csv(os.path.join(OUT_DIR, 's_gp_importance_entropy_eta2_summary.csv'), index=False)
    eta2_df.to_csv(os.path.join(OUT_DIR, 's_gp_importance_eta2_per_gp.csv'), index=False)
    ent_df.to_csv(os.path.join(OUT_DIR, 's_gp_importance_entropy_per_class.csv'), index=False)

    print('')
    print('*** Seed-averaged summary ***')
    print(summary.round(4).to_string(index=False))

    plot(summary.set_index(['mode', 'run']), eta2_df, ent_df)


if __name__ == '__main__':
    main()
