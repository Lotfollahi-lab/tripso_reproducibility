"""
QC plots for the trained spectra model on the Tahoe data.

Produces:
  a) UMAP of the spectra latent (train_latent.h5ad), colored by cell line and
     by moa_fine.
  b) Boxplots of the spectra latent score for each gene program, comparing cells
     treated with the drug class (moa_fine) mapped to that program against DMSO
     control cells (e.g. RESPONSE_TO_PROSTAGLANDIN latent for cells stimulated
     with 'Cyclooxygenase inhibitor' vs DMSO_TF).

All plots are written to  <root>/qc_plots.
"""

import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

######################################
# Paths / config
######################################

root_dir = 'tripso_reproducibility/10_revisions_tahoe/spectra'

# --run_seed only selects which run directory to plot: seed 0 lives in <root_dir>,
# other seeds in <root_dir>/seed_<n>. The plotting RNG (SEED below) stays
# fixed so the UMAP subsample is the same set of cells for every seed.
parser = argparse.ArgumentParser(description='QC plots for one spectra run.')
parser.add_argument('--run_seed', type=int, default=0,
                    help='Seed of the run to plot (default: 0).')
parser.add_argument('--out_dir', default=None,
                    help='Run directory. Default: <root_dir> for run_seed 0, '
                         '<root_dir>/seed_<run_seed> otherwise.')
cli_args = parser.parse_args()

out_dir = cli_args.out_dir or (
    root_dir if cli_args.run_seed == 0 else os.path.join(root_dir, f'seed_{cli_args.run_seed}')
)

LATENT_PATH = os.path.join(out_dir, 'spectra_latent.h5ad')
PLOT_DIR = os.path.join(out_dir, 'qc_plots')
os.makedirs(PLOT_DIR, exist_ok=True)

CONTROL_DRUG = 'DMSO_TF'      # exact match; 'Trametinib (DMSO_TF solvate)' is NOT control
UMAP_SUBSAMPLE = 200_000      # cells used for the (expensive) UMAP; set None to use all
SEED = 0

# moa_fine -> gene program (spectra latent dimension). None = no matching program.
moa_fine_map = {
    'unclear': None,
    'Proteasome inhibitor': 'UPR',
    'Adrenoceptor agonist': None,
    'DNA synthesis/repair inhibitor': 'dna_repair',
    'Cyclooxygenase inhibitor': 'response_to_prostaglandin',
    'Other MAPK inhibitor': 'MAPK',
    'JAK/STAT inhibitor': 'JAK-STAT',
    'HDAC inhibitor': 'epigenetic_modification',
    'Multi-TK inhibitor': None,
    'Protein synthesis inhibitor': 'UPR',
    'PI3K/AKT inhibitor': 'PI3K',
    'DNA methyltransferase inhibitor': 'epigenetic_modification',
    'Other TK inhibitor': None,
    'GSK3 inhibitor': 'WNT',
    'MEK inhibitor': 'MAPK',
    'RAS inhibitor': 'KRAS',
    'CDK inhibitor': 'G2M_checkpoint',
    'Retinoic receptor agonist': 'retinoic_acid',
    'RAF inhibitor': 'MAPK',
    'Androgen receptor antagonist': 'Androgen',
    'MTOR inhibitor': 'MTORC1_signaling',
    'Glucose transporter inhibitor': 'glucose_metabolism_and_transport',
    'EGFR/ERBB inhibitor': 'EGFR',
    'Microtubule inhibitor': 'G2M_checkpoint',
    'Glucocorticoid receptor agonist': 'glucocorticoid_receptor_pathway',
    'Sonic inhibitor': 'Hedgehog',
}

######################################
# Load latent
######################################

print('Loading', LATENT_PATH)
adata = sc.read_h5ad(LATENT_PATH)
print('Latent:', adata.shape)

# latent dimensions (gene programs) are the var names; make them upper-case-comparable
term_names = list(adata.var_names)
term_lookup = {t.upper(): i for i, t in enumerate(term_names)}
X = np.asarray(adata.X)

######################################
# a) UMAP colored by cell line and moa_fine
######################################

adata_u = adata
if UMAP_SUBSAMPLE is not None and adata.n_obs > UMAP_SUBSAMPLE:
    rng = np.random.default_rng(SEED)
    sel = rng.choice(adata.n_obs, size=UMAP_SUBSAMPLE, replace=False)
    sel.sort()
    adata_u = adata[sel].copy()
    print(f'UMAP on subsample of {adata_u.n_obs} cells')
else:
    print(f'UMAP on all {adata_u.n_obs} cells')

# use the spectra latent itself as the representation
adata_u.obsm['X_latent'] = np.asarray(adata_u.X)

# tidy an empty moa_fine label for readability
if 'moa_fine' in adata_u.obs:
    moa = adata_u.obs['moa_fine'].astype(str).replace({'': 'none/DMSO'})
    adata_u.obs['moa_fine_plot'] = pd.Categorical(moa)

sc.pp.neighbors(adata_u, use_rep='X_latent', random_state=SEED)
sc.tl.umap(adata_u, random_state=SEED)

for color, fname in [
    ('cell_line', 'umap_cell_line.png'),
    ('moa_fine_plot', 'umap_moa_fine.png'),
]:
    if color not in adata_u.obs:
        print('skip umap color (missing):', color)
        continue
    fig = sc.pl.umap(
        adata_u, color=color, show=False, return_fig=True,
        legend_fontsize=5, size=3, frameon=False,
        title=color.replace('_plot', ''),
    )
    fig.savefig(os.path.join(PLOT_DIR, fname), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', fname)

######################################
# b) Boxplots: program latent score, moa_fine cells vs DMSO control
######################################

drug = adata.obs['drug'].astype(str).values
moa_all = adata.obs['moa_fine'].astype(str).values
ctrl_mask = drug == CONTROL_DRUG
print(f'{ctrl_mask.sum()} control ({CONTROL_DRUG}) cells')

# (moa, program, latent col index) for entries with a valid, present program
entries = []
present_moa = set(np.unique(moa_all))
for moa_name, program in moa_fine_map.items():
    if program is None:
        continue
    col = term_lookup.get(program.upper())
    if col is None:
        print(f'skip: program {program!r} not a latent dimension')
        continue
    if moa_name not in present_moa:
        print(f'skip: moa {moa_name!r} not present in data')
        continue
    entries.append((moa_name, program.upper(), col))

print(f'{len(entries)} moa/program comparisons')

ctrl_scores_by_col = {}


def _control_scores(col):
    if col not in ctrl_scores_by_col:
        ctrl_scores_by_col[col] = X[ctrl_mask, col]
    return ctrl_scores_by_col[col]


def _boxplot(ax, moa_name, program, col):
    treated = X[moa_all == moa_name, col]
    control = _control_scores(col)
    ax.boxplot(
        [control, treated], showfliers=False,
        labels=[f'{CONTROL_DRUG}\n(n={control.size})',
                f'{moa_name}\n(n={treated.size})'],
        patch_artist=True,
        boxprops=dict(facecolor='#cfd8e3'),
        medianprops=dict(color='#1f4e79'),
    )
    title = program
    if treated.size and control.size:
        try:
            _, p = mannwhitneyu(treated, control, alternative='two-sided')
            title = f'{program}\nMWU p={p:.1e}'
        except ValueError:
            pass
    ax.set_title(title, fontsize=9)
    ax.set_ylabel('latent score')
    ax.tick_params(axis='x', labelsize=7)


# individual figures
for moa_name, program, col in entries:
    fig, ax = plt.subplots(figsize=(4, 4))
    _boxplot(ax, moa_name, program, col)
    safe = moa_name.replace('/', '-').replace(' ', '_')
    fname = f'box_{program}__{safe}.png'
    fig.savefig(os.path.join(PLOT_DIR, fname), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', fname)

# combined grid
n = len(entries)
if n:
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (moa_name, program, col) in zip(axes, entries):
        _boxplot(ax, moa_name, program, col)
    for ax in axes[n:]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, 'box_all_programs.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote box_all_programs.png')

print('Done. Plots in', PLOT_DIR)
