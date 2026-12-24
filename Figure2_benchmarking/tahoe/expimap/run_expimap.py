import scanpy as sc
import scarches as sca
import numpy as np
import pandas as pd
import os

import argparse
import torch
import random

######################################
# Paths / seed
######################################

root_dir = 'tripso_reproducibility/10_revisions_tahoe/expimap'

parser = argparse.ArgumentParser(description='Train EXPIMAP on TAHOE for one seed.')
parser.add_argument('--seed', type=int, default=0,
                    help='RNG seed for model init / training (default: 0).')
parser.add_argument('--out_dir', default=None,
                    help='Output directory. Default: <root_dir> for seed 0 (the original '
                         'run), <root_dir>/seed_<seed> otherwise.')
args = parser.parse_args()

SEED = args.seed
out_dir = args.out_dir or (root_dir if SEED == 0 else os.path.join(root_dir, f'seed_{SEED}'))
os.makedirs(out_dir, exist_ok=True)
print(f'seed={SEED}  out_dir={out_dir}')

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_PATH = '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/10_revisions_tahoe/data/processed/input_h5ad/tahoe_gp_genes.h5ad'
GPDB_PATH = 'tripso_reproducibility/10_revisions_tahoe/gpdb_tahoe.csv'
EMB_DIR   = 'tripso_reproducibility/10_revisions_tahoe/TAHOE_global_model/embeddings'

######################################
# Load GP database
######################################

gpdb = pd.read_csv(GPDB_PATH)
gpdb.columns = [c.replace(" ", "_") for c in gpdb.columns]

gp_gmt = gpdb.T
# written per-run so concurrent seed jobs never race on the same file
gp_gmt.to_csv(os.path.join(out_dir, 'gpdb_tahoe_T.txt'), sep='\t')

######################################
# Load data (backed to avoid full load)
######################################

adata_full = sc.read_h5ad(DATA_PATH, backed='r')

# add gene-program annotations (operates on gene metadata, safe in backed mode)
sca.utils.add_annotations(
    adata_full,
    os.path.join(out_dir, 'gpdb_tahoe_T.txt'),
    min_genes=1,
    clean=False,
)

# keep only genes present in at least one annotation
genes_to_keep = adata_full.var_names[adata_full.varm['I'].sum(1) > 0]

######################################
# Get train / test cell indices
######################################

from datasets import load_from_disk

x_train = load_from_disk(os.path.join(EMB_DIR, 'train_set'))
x_test  = load_from_disk(os.path.join(EMB_DIR, 'test_set'))

train_idx = set(x_train['idx'])
test_idx  = set(x_test['idx'])

######################################
# Load subsets into memory
######################################

# obs_names of adata_full must match idx in embeddings
obs_in_train = adata_full.obs_names[adata_full.obs_names.isin(train_idx)]
obs_in_test  = adata_full.obs_names[adata_full.obs_names.isin(test_idx)]

adata      = adata_full[obs_in_train, genes_to_keep].to_memory()
adata_test = adata_full[obs_in_test,  genes_to_keep].to_memory()

adata.X      = adata.X.astype(np.float32)
adata_test.X = adata_test.X.astype(np.float32)

print('Training data:', adata.shape)
print('Test data:',     adata_test.shape)

######################################
# Train EXPIMAP
######################################

intr_cvae = sca.models.EXPIMAP(
    adata=adata,
    condition_key='plate',
    hidden_layer_sizes=[256, 256],
    recon_loss='nb',
)

early_stopping_kwargs = {
    'early_stopping_metric': 'val_unweighted_loss',
    'threshold': 0,
    'patience': 50,
    'reduce_lr': True,
    'lr_patience': 13,
    'lr_factor': 0.1,
}

intr_cvae.train(
    n_epochs=100,
    alpha_epoch_anneal=50,
    alpha=0.7,
    alpha_kl=0.01,
    weight_decay=0.,
    early_stopping_kwargs=early_stopping_kwargs,
    use_early_stopping=True,
    monitor_only_val=False,
    seed=SEED,
)

os.makedirs(os.path.join(out_dir, 'model'), exist_ok=True)
intr_cvae.save(os.path.join(out_dir, 'model/'), overwrite=True)

######################################
# Extract latent representations
######################################

adata.obsm['X_cvae'] = intr_cvae.get_latent(
    adata.X, adata.obs['plate'], mean=False, only_active=False
)

train_latent = sc.AnnData(X=adata.obsm['X_cvae'], obs=adata.obs)
train_latent.var.index = adata.uns['terms']
train_latent.write_h5ad(os.path.join(out_dir, 'train_latent.h5ad'))

adata_test.obsm['X_cvae'] = intr_cvae.get_latent(
    adata_test.X, adata_test.obs['plate'], mean=False, only_active=False
)

test_latent = sc.AnnData(X=adata_test.obsm['X_cvae'], obs=adata_test.obs)
test_latent.var.index = adata.uns['terms']
test_latent.write_h5ad(os.path.join(out_dir, 'test_latent.h5ad'))

print('Done. Latents saved to', out_dir)
