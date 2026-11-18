"""Assemble the linear-baseline boxplots into one figure.

Rows = methods (score_genes, AUCell, ssGSEA on metacells with >=10 cells, VIPER),
column 1 = JAK-STAT in LT-HSC/ST-HSC/MPP, column 2 = GP_IKZF1 in LMPP/CLP (CB dropped).
Filtering and styling mirror visualize_linear_baselines.ipynb; the tissue legend is drawn once.
"""
import os
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams.update({
    'font.size': 20,
    'axes.titlesize': 24,
    'axes.labelsize': 22,
    'xtick.labelsize': 20,
    'ytick.labelsize': 18,
    'legend.fontsize': 20,
    'legend.title_fontsize': 22,
})

here = 'tripso_reproducibility/04.6_HSC_revisions/linear_baselines'

TISSUE_ORDER = ['YS', 'FL', 'FBM', 'CB', 'PBM', 'ABM_29-50y', 'ABM_+60y']
TISSUE_COLORS = {
    'YS': 'thistle', 'FL': 'bisque', 'FBM': 'lightcoral', 'CB': 'darkred',
    'PBM': 'darkcyan', 'ABM_29-50y': 'lightblue', 'ABM_+60y': 'navy',
}

# (dir, row label, min cells per (cell_type, tissue)) -- as in the notebook
METHODS = [
    ('score_genes', 'score_genes', 10),
    ('aucell', 'AUCell', 10),
    ('ssgsea_min10', 'ssGSEA (≥10 cells)', 1),
    ('viper', 'VIPER', 1),
]
PANELS = [
    ('jak_stat', 'JAK-STAT', ['1_LT-HSC', '2_ST-HSC', '3_MPP'], ()),
    ('ikzf1', 'GP_IKZF1', ['9_LMPP', '10_CLP'], ('CB',)),
]


def strip_prefix(ct):
    head, _, tail = ct.partition('_')
    return tail if head.isdigit() else ct


def prepare(method_dir, panel, gp, cell_types, drop_tissues, min_cells):
    adata = sc.read_h5ad(os.path.join(here, method_dir, f'{panel}_scores.h5ad'))
    adata = adata[adata.obs['cell_type'].isin(cell_types)
                  & ~adata.obs['tissue'].isin(drop_tissues)]
    X = adata[:, adata.var.index == gp].X
    X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
    df = pd.DataFrame({
        'cell_type': adata.obs['cell_type'].astype(str).values,
        'tissue': adata.obs['tissue'].astype(str).values,
        'score': X.flatten(),
    })
    counts = df.groupby(['cell_type', 'tissue']).size()
    keep = counts[counts >= min_cells].index
    dropped = counts[counts < min_cells]
    for (ct, t), n in dropped.items():
        print(f'  [{method_dir}/{panel}] dropping {ct}, {t}: {n} cells')
    df = df[df.set_index(['cell_type', 'tissue']).index.isin(keep)]
    df['cell_type'] = df['cell_type'].map(strip_prefix)
    return df


n_rows, n_cols = len(METHODS), len(PANELS)
fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(20, 5.2 * n_rows),
    gridspec_kw={'width_ratios': [3, 2]}, squeeze=False,
)
present_tissues = set()

for i, (mdir, mlabel, min_cells) in enumerate(METHODS):
    for j, (panel, gp, cell_types, drop_tissues) in enumerate(PANELS):
        ax = axes[i, j]
        df = prepare(mdir, panel, gp, cell_types, drop_tissues, min_cells)
        order = [strip_prefix(c) for c in cell_types if strip_prefix(c) in set(df['cell_type'])]
        tissues = [t for t in TISSUE_ORDER if t in set(df['tissue'])]
        present_tissues.update(tissues)
        sns.boxplot(
            data=df, x='cell_type', y='score', hue='tissue',
            order=order, hue_order=tissues,
            palette=[TISSUE_COLORS[t] for t in tissues], ax=ax,
        )
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.tick_params(axis='x', labelrotation=0)
        ax.set_xlabel('Cell type' if i == n_rows - 1 else '')
        ax.set_ylabel(f'{gp} activity score')
        ax.set_title(f'{mlabel} - {gp}')

# one legend, styled like the per-panel seaborn legend of the original plots
handles = [Patch(facecolor=TISSUE_COLORS[t], edgecolor='0.2', label=t)
           for t in TISSUE_ORDER if t in present_tissues]
fig.tight_layout(rect=[0, 0, 0.85, 1])
fig.legend(handles=handles, title='Tissue', loc='upper left',
           bbox_to_anchor=(0.855, axes[0, -1].get_position().y1))

for ext in ('pdf', 'png'):
    out = os.path.join(here, f'linear_baselines_assembled.{ext}')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print('saved', out)
