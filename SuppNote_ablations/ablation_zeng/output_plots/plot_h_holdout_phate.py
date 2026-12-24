"""(h) Effect of holding out data — erythroid PHATE, main vs no_mep.

3×2 grid of PHATE embeddings of the GP_GATA1 representation over the erythroid
lineage (HSC MPP / MEP / Early / Late Erythroid):
    columns = main (all cells seen)  |  no_mep (MEP held out during training)
    rows    = coloured by cell type  |  age group  |  study
PHATE is computed once per column (on that run's GP_GATA1 embedding) and the
same 2-D coordinates are recoloured across the three rows.

Runs in the tripso venv:
    source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
    python output_plots/plot_h_holdout_phate.py

A second figure is a single row of four panels:
    main coloured by cell type | main with MEP highlighted (red vs lightgrey) |
    no_mep coloured by cell type | no_mep with MEP highlighted.

Scatter dots are rasterised (crisp at 400 dpi) while all text/axes stay vector,
so the PDFs remain editable without exploding in size.

Output: output_plots/h_holdout_phate_erythroid.pdf
        output_plots/h_holdout_phate_erythroid_mep_row.pdf
"""

import os
import sys

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scanpy as sc  # noqa: E402
from datasets import concatenate_datasets, load_from_disk  # noqa: E402

from _plot_common import ROOT_DIR, OUT_DIR  # noqa: E402

sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts'))
from config import get_model_dir  # noqa: E402

from tripso.Evaluate.downstream import compute_phate  # noqa: E402

RUNS = [('main', 'Main (all cells)'), ('no_mep', 'No MEP (held out)')]
GP = 'GP_GATA1'
SEED = 0
SPLITS = ['train_set', 'val_set', 'test_set']

ERYTHROID_LINEAGE = ['HSC MPP', 'MEP', 'Early Erythroid', 'Late Erythroid']
CELLTYPE_KEY = 'AuthorCellType_Broad'

# (obs column, human title, category order or None for auto)
ROWS = [
    (CELLTYPE_KEY, 'Cell type', ERYTHROID_LINEAGE),
    ('age_group',  'Age group', ['18-20', '24-60', '65+']),
    ('Study',      'Study',     None),
]

CELLTYPE_COLORS = {
    'HSC MPP': '#4C72B0', 'MEP': '#DD8452',
    'Early Erythroid': '#C44E52', 'Late Erythroid': '#8172B3',
}
AGE_COLORS = {'18-20': '#66c2a5', '24-60': '#fc8d62', '65+': '#8da0cb'}


def load_run(run, seed):
    """Return (phate_coords, obs_dict) for the erythroid-lineage cells."""
    emb_dir = os.path.join(get_model_dir(run, seed), 'embeddings')
    ds = concatenate_datasets([load_from_disk(os.path.join(emb_dir, s)) for s in SPLITS])
    ct = np.array(ds[CELLTYPE_KEY])
    rows = np.where(np.isin(ct, ERYTHROID_LINEAGE))[0].tolist()
    ds = ds.select(rows)
    print(f'  {run}: {len(ds):,} erythroid-lineage cells')
    adata = sc.AnnData(X=np.array(ds[GP], dtype=np.float32))
    coords = compute_phate(adata)
    obs = {col: np.array(ds[col]).astype(str) for col, _t, _o in ROWS}
    return coords, obs


def color_map_for(column, values, order):
    """Return (ordered_categories, {category: color})."""
    if column == CELLTYPE_KEY:
        cats = [c for c in order if c in set(values)]
        return cats, {c: CELLTYPE_COLORS[c] for c in cats}
    if column == 'age_group':
        cats = [c for c in order if c in set(values)]
        return cats, {c: AGE_COLORS[c] for c in cats}
    cats = sorted(set(values))
    cmap = plt.get_cmap('tab10')
    return cats, {c: cmap(i % 10) for i, c in enumerate(cats)}


SAVE_DPI = 400   # rasterised dots stay crisp; text/axes remain vector


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, bbox_inches='tight', dpi=SAVE_DPI)
    print(f'Saved -> {out}')
    plt.close(fig)


def plot_grid(data):
    """Main figure: rows = cell type / age group / study, cols = main | no_mep."""
    shared = {}
    for column, _title, order in ROWS:
        allvals = np.concatenate([data[run][1][column] for run, _ in RUNS])
        shared[column] = color_map_for(column, allvals, order)

    fig, axes = plt.subplots(len(ROWS), len(RUNS),
                             figsize=(5.2 * len(RUNS), 4.6 * len(ROWS)))

    for r, (column, title, _order) in enumerate(ROWS):
        cats, cmap = shared[column]
        for c, (run, run_lbl) in enumerate(RUNS):
            ax = axes[r, c]
            coords, obs = data[run]
            vals = obs[column]
            for cat in cats:
                m = vals == cat
                ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.7,
                           color=cmap[cat], edgecolors='none', rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel('PHATE 1', fontsize=8)
            ax.set_ylabel('PHATE 2', fontsize=8)
            if r == 0:
                ax.set_title(run_lbl, fontsize=11)
            if c == 0:
                ax.text(-0.12, 0.5, title, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontsize=11, fontweight='bold')
        handles = [plt.Line2D([0], [0], marker='o', ls='', ms=6, color=cmap[c])
                   for c in cats]
        axes[r, -1].legend(handles, cats, fontsize=7, loc='center left',
                           bbox_to_anchor=(1.01, 0.5), frameon=False, title=title,
                           title_fontsize=8)

    fig.suptitle(f'Erythroid PHATE ({GP}) — effect of holding out MEP cells', y=1.0)
    fig.tight_layout()
    _save(fig, 'h_holdout_phate_erythroid.pdf')


def plot_mep_row(data):
    """Single row of four panels highlighting where MEP cells land."""
    allvals = np.concatenate([data[run][1][CELLTYPE_KEY] for run, _ in RUNS])
    cats, _ = color_map_for(CELLTYPE_KEY, allvals, ERYTHROID_LINEAGE)
    # Binned magma along the erythroid trajectory (HSC/MPP -> Late Erythroid),
    # trimming the extreme ends of the colormap for legibility.
    magma = plt.get_cmap('magma')
    positions = np.linspace(0.15, 0.85, len(cats))
    cmap = {c: magma(p) for c, p in zip(cats, positions)}
    # Highlight MEP with its OWN magma colour, so MEP matches across both panels.
    MEP_C, OTHER_C = cmap.get('MEP', 'red'), 'lightgray'

    panels = [
        ('main',   'celltype', 'Main — cell type'),
        ('main',   'mep',      'Main — MEP highlight'),
        ('no_mep', 'celltype', 'No MEP — cell type'),
        ('no_mep', 'mep',      'No MEP — MEP highlight'),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for ax, (run, mode, title) in zip(axes, panels):
        coords, obs = data[run]
        vals = obs[CELLTYPE_KEY]
        if mode == 'celltype':
            for cat in cats:
                m = vals == cat
                ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.7,
                           color=cmap[cat], edgecolors='none', rasterized=True)
        else:
            other, mep = vals != 'MEP', vals == 'MEP'
            ax.scatter(coords[other, 0], coords[other, 1], s=6, alpha=0.6,
                       color=OTHER_C, edgecolors='none', rasterized=True)
            ax.scatter(coords[mep, 0], coords[mep, 1], s=9, alpha=0.9,
                       color=MEP_C, edgecolors='none', rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel('PHATE 1', fontsize=8)
        ax.set_ylabel('PHATE 2', fontsize=8)
        ax.set_title(title, fontsize=11)

    ct_handles = [plt.Line2D([0], [0], marker='o', ls='', ms=6, color=cmap[c]) for c in cats]
    fig.legend(ct_handles, cats, loc='lower center', ncol=len(cats),
               bbox_to_anchor=(0.32, -0.06), frameon=False, fontsize=8, title='Cell type')
    mep_handles = [plt.Line2D([0], [0], marker='o', ls='', ms=6, color=MEP_C),
                   plt.Line2D([0], [0], marker='o', ls='', ms=6, color=OTHER_C)]
    fig.legend(mep_handles, ['MEP', 'Other'], loc='lower center', ncol=2,
               bbox_to_anchor=(0.8, -0.06), frameon=False, fontsize=8, title='Highlight')

    fig.suptitle(f'Erythroid PHATE ({GP}) — where do MEP cells land? (MEP held out in "No MEP")',
                 y=1.02)
    fig.tight_layout()
    _save(fig, 'h_holdout_phate_erythroid_mep_row.pdf')


def main():
    data = {run: load_run(run, SEED) for run, _lbl in RUNS}
    plot_grid(data)
    plot_mep_row(data)


if __name__ == '__main__':
    main()
