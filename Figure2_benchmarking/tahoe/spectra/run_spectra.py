import scanpy as sc
import numpy as np
import pandas as pd
import os

import Spectra as spc
from Spectra import Spectra_util as spc_tl

import argparse
import random
import torch

######################################
# Paths / seed
######################################

root_dir = 'tripso_reproducibility/10_revisions_tahoe/spectra'

parser = argparse.ArgumentParser(description='Fit SPECTRA on TAHOE for one seed.')
parser.add_argument('--seed', type=int, default=0,
                    help='RNG seed for factor init / training (default: 0).')
parser.add_argument('--out_dir', default=None,
                    help='Output directory. Default: <root_dir> for seed 0 (the original '
                         'run), <root_dir>/seed_<seed> otherwise.')
args = parser.parse_args()

SEED = args.seed
out_dir = args.out_dir or (root_dir if SEED == 0 else os.path.join(root_dir, f'seed_{SEED}'))
os.makedirs(out_dir, exist_ok=True)
print(f'seed={SEED}  out_dir={out_dir}')

# est_spectra takes no seed argument, so the run is seeded through the global RNGs it uses.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_PATH = '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/10_revisions_tahoe/data/processed/input_h5ad/tahoe_gp_genes.h5ad'
GPDB_PATH = 'tripso_reproducibility/10_revisions_tahoe/gpdb_tahoe.csv'

######################################
# Load gene set dictionary (17 GPs)
######################################

gpdb = pd.read_csv(GPDB_PATH)

gene_set_dict = {
    'global': {col: gpdb[col].dropna().tolist() for col in gpdb.columns},
}

######################################
# Load and preprocess data
######################################

adata = sc.read_h5ad(DATA_PATH)
adata.obs_names_make_unique()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

print('adata:', adata.shape)

######################################
# Add dummy cell-line entries and validate gene sets
######################################

obs_key = 'cell_line'

for cell_line in adata.obs[obs_key].unique():
    if cell_line not in gene_set_dict:
        gene_set_dict[cell_line] = {}

annotations = spc_tl.check_gene_set_dictionary(
    adata,
    gene_set_dict,
    obs_key=obs_key,
    global_key='global',
)

adata.var['spectra_vocab'] = True

######################################
# Fit SPECTRA
######################################

model = spc.est_spectra(
    adata=adata,
    gene_set_dictionary=annotations,
    use_highly_variable=False,
    cell_type_key=obs_key,
    use_weights=True,
    lam=0.1,
    delta=0.001,
    kappa=None,
    rho=0.001,
    use_cell_types=True,
    n_top_vals=50,
    label_factors=True,
    overlap_threshold=0.2,
    clean_gs=True,
    min_gs_num=3,
    num_epochs=1_000, #6_000,
)

adata.write_h5ad(os.path.join(out_dir, 'adata_spectra.h5ad'))
model.save(os.path.join(out_dir, 'spectra_model_compact'))

######################################
# Save latent (cell scores) for evaluation
######################################

# Same wrangling as wrangle_output.py, which writes the seed-0 latent: the factor names
# must be the SPECTRA_overlap index, because the evaluation scripts select a GP with
# var.index.str.contains(gp).
cell_scores = adata.obsm['SPECTRA_cell_scores']
index_labels = adata.uns['SPECTRA_overlap'].index

spectra_latent = sc.AnnData(
    X=cell_scores,
    obs=adata.obs,
    var=pd.DataFrame({'index_label': index_labels}).set_index('index_label'),
)
spectra_latent.write_h5ad(os.path.join(out_dir, 'spectra_latent.h5ad'))

print('Done. Outputs saved to', out_dir)
