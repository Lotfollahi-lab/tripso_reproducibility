import argparse
import os
import random

import numpy as np
import pandas as pd
import scanpy as sc
from mofapy2.run.entry_point import mofa
import mofax as mfx

######################################
# CLI
######################################
# Run this script once per (holdout, seed) combination so the replicates are
# kept in separate output folders, e.g.:
#   python run_mofa.py --holdout TGFb --seed 0
#   python run_mofa.py --holdout TNFa --seed 0
#
# Like cNMF, MOFA+ is run fully unsupervised: NO prior gene program is provided
# and NO group structure is given during training. The two flavors differ only
# in the input gene set (same "retained GP or HVG" set as expiMap / cNMF). The
# target_pathway label is used ONLY downstream, to pick the factor that best
# explains the pathway we are trying to recover.

parser = argparse.ArgumentParser(
    description="Run MOFA+ (unsupervised) on the perturbseq data using the same "
                "input genes as the other methods, for a given seed."
)
parser.add_argument('--seed', type=int, required=True,
                    help='Random seed for MOFA. Also names the output sub-folder (seed_<seed>).')
parser.add_argument('--holdout', required=True, choices=['TGFb', 'TNFa'],
                    help='Program to (try to) recover. Selects the input gene set (the OTHER '
                         'program\'s GP genes plus HVGs) AND the target_pathway group whose '
                         'variance-explained is used to pick the relevant factor.')
parser.add_argument(
    '--root-dir',
    default='tripso_reproducibility/'
            '05_gpfinder/REVISIONS_additional_methods/mofax',
    help='Base directory. Outputs go to <root_dir>/holdout_<holdout>/seed_<seed>/.'
)
parser.add_argument('--n-factors', type=int, default=10, help='Number of MOFA factors.')
parser.add_argument('--n-iterations', type=int, default=1000, help='Max training iterations.')
parser.add_argument('--convergence-mode', default='fast', choices=['fast', 'medium', 'slow'],
                    help='MOFA convergence mode.')
args = parser.parse_args()

SEED = args.seed
HOLDOUT = args.holdout
root_dir = args.root_dir
GROUP_LABEL = 'target_pathway'  # cell metadata column; values are TGFb / TNFa

# per-holdout, per-seed output directory keeps replicates separate
out_dir = os.path.join(root_dir, f'holdout_{HOLDOUT}', f'seed_{SEED}')
os.makedirs(out_dir, exist_ok=True)

# set seed
random.seed(SEED)
np.random.seed(SEED)

######################################
# Load + normalize data (full transcriptome, then subset to input genes)
######################################

# raw counts, full transcriptome, same 623k cells as the other methods
adata = sc.read_h5ad('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad')
adata.obs_names_make_unique()

# log-normalize for MOFA's gaussian likelihood (matches the spectra recover_* prep)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

######################################
# Select input genes (same set as the matching expiMap / cNMF config)
######################################

gpdb = pd.read_csv('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/gpdb_progeny_tnfa_tgfb.csv')
gpdb.columns = [c.replace(" ", "_") for c in gpdb.columns]
assert HOLDOUT in gpdb.columns, f'{HOLDOUT} not in gpdb columns {list(gpdb.columns)}'

# the program whose genes we keep as input (the other one, HOLDOUT, is what we
# hope MOFA rediscovers de novo from the HVGs)
RETAINED = [c for c in gpdb.columns if c != HOLDOUT][0]
print(f'Recovering "{HOLDOUT}"; input genes = {RETAINED} GP or HVG.')

# retained program's genes OR highly-variable genes (matches expiMap / cNMF)
keep = adata.var_names.isin(gpdb[RETAINED]) | adata.var['highly_variable'].values
adata = adata[:, keep].copy()
print('Genes kept (retained GP or HVG):', adata.shape[1])
print('Cells:', adata.shape[0])

######################################
# Train MOFA+ (single group, unsupervised)
######################################

model_fn = os.path.join(out_dir, 'mofa_model.hdf5')

mofa(
    adata,
    groups_label=None,          # single group -> unsupervised, no prior structure
    use_raw=False,              # use the log-normalized adata.X
    likelihood='gaussian',
    n_factors=args.n_factors,
    n_iterations=args.n_iterations,
    convergence_mode=args.convergence_mode,
    use_float32=True,
    save_data=True,             # needed for downstream per-group R2
    save_metadata=True,         # keep target_pathway for downstream R2
    seed=SEED,
    outfile=model_fn,
    quiet=False,
)

######################################
# Downstream: pick the factor explaining the most variance in the target pathway
######################################

model = mfx.mofa_model(model_fn)

# R2 per factor, stratified post-hoc by target_pathway (label used only here)
r2 = model.get_r2(group_label=GROUP_LABEL, per_factor=True)
r2.to_csv(os.path.join(out_dir, 'r2_by_target_pathway.csv'), index=False)

# factor with the greatest variance explained in the group we are recovering
r2_target = r2[r2['Group'] == HOLDOUT]
best_row = r2_target.loc[r2_target['R2'].idxmax()]
best_factor = best_row['Factor']
print(f'Best factor for target_pathway=={HOLDOUT}: {best_factor} (R2={best_row["R2"]:.4f})')

with open(os.path.join(out_dir, 'selected_factor.txt'), 'w') as f:
    f.write(f'holdout={HOLDOUT}\n')
    f.write(f'best_factor={best_factor}\n')
    f.write(f'R2={best_row["R2"]}\n')

# loadings (features x factors); rank the selected factor's genes by |loading|
weights = model.get_weights(df=True)
ranked = weights[[best_factor]].copy()
ranked.columns = ['loading']
ranked['abs_loading'] = ranked['loading'].abs()
ranked = ranked.sort_values('abs_loading', ascending=False)
ranked.index.name = 'gene'
ranked.to_csv(os.path.join(out_dir, 'selected_factor_ranked_loadings.csv'))

######################################
# Track number of genes with non-zero loadings per factor
######################################

# MOFA's spike-slab posterior weights are rarely exactly 0, so count loadings
# above a small magnitude threshold rather than strictly != 0.
NONZERO_THRESHOLD = 1e-8
nonzero = (weights.abs() > NONZERO_THRESHOLD).sum(axis=0)
nonzero_df = nonzero.rename('n_nonzero_loadings').to_frame()
nonzero_df.index.name = 'factor'
nonzero_df['n_features'] = weights.shape[0]
nonzero_df['threshold'] = NONZERO_THRESHOLD
nonzero_df.to_csv(os.path.join(out_dir, 'nonzero_loadings_per_factor.csv'))
print('Non-zero loadings per factor:')
print(nonzero_df)

model.close()
print(f'Done. Outputs written to {out_dir}')
