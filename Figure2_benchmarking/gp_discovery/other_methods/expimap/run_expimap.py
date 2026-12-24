import argparse
import os
import random

import numpy as np
import pandas as pd
import scanpy as sc
import scarches as sca
import torch
import matplotlib.pyplot as plt

# Change the default figure size (width, height) in inches
plt.rcParams['figure.figsize'] = (5, 6)


######################################
# CLI
######################################
# Run this script once per (holdout, seed) combination so the replicates are
# kept in separate output folders, e.g.:
#   python run_expimap.py --holdout TGFb --seed 0
#   python run_expimap.py --holdout TNFa --seed 0
# Two flavors: hold out TGFb (only TNFa is annotated) or hold out TNFa (only
# TGFb is annotated). The held-out program is removed from the annotation so the
# single unconstrained (de novo) node has a chance to rediscover it.

parser = argparse.ArgumentParser(
    description="Train expiMap on the perturbseq run_3 split with one unconstrained "
                "(de novo) gene program node, holding out one annotated program, "
                "for a given random seed."
)
parser.add_argument('--seed', type=int, required=True,
                    help='Random seed. Also names the output sub-folder (seed_<seed>).')
parser.add_argument('--holdout', required=True, choices=['TGFb', 'TNFa'],
                    help='Annotated gene program to hold out (remove from the '
                         'annotation). The other program stays annotated.')
parser.add_argument(
    '--root-dir',
    default='tripso_reproducibility/'
            '05_gpfinder/REVISIONS_additional_methods/expimap',
    help='Base directory. Outputs go to <root_dir>/holdout_<holdout>/seed_<seed>/.'
)
args = parser.parse_args()

SEED = args.seed
HOLDOUT = args.holdout
root_dir = args.root_dir

# per-holdout, per-seed output directory keeps replicates separate
out_dir = os.path.join(root_dir, f'holdout_{HOLDOUT}', f'seed_{SEED}')
os.makedirs(out_dir, exist_ok=True)

# set seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

######################################
# Load the data
######################################

# counts: union of HVG and GP genes
adata_full = sc.read_h5ad('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/processed/input_h5ad/perturbseq_gp_genes.h5ad')
# convert to float32 for pytorch
adata_full.X = adata_full.X.astype(np.float32)

######################################
# Load the GP
######################################

# convert database to .gmt format
gpdb = pd.read_csv('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/gpdb_progeny_tnfa_tgfb.csv')

# remove spaces in columns for annotation function
gpdb.columns = [c.replace(" ", "_") for c in gpdb.columns]

assert HOLDOUT in gpdb.columns, f'{HOLDOUT} not in gpdb columns {list(gpdb.columns)}'

# the program we keep annotated (the other one is held out to be rediscovered)
RETAINED = [c for c in gpdb.columns if c != HOLDOUT][0]
print(f'Holding out "{HOLDOUT}"; retained annotated program: {RETAINED}')

# --- Gene set: retained program's genes OR highly-variable genes ---
# We keep the held-out program OUT of the annotation, but its genes can still
# enter the model via the HVG set, giving the de novo (unconstrained) node a
# chance to rediscover it. E.g. when recovering TGFb we filter to TNFa GP genes
# or HVGs (mirrors the spectra recover_* setup).
keep = adata_full.var_names.isin(gpdb[RETAINED]) | adata_full.var['highly_variable'].values
adata_full._inplace_subset_var(keep)
print('Genes kept (retained GP or HVG):', adata_full.shape[1])

# --- Annotation mask: only the retained program (held-out program removed) ---
# add_annotations builds varm['I'] and uns['terms'] over the current gene set.
# for comparison with other methods, min_genes is decreased to 1
gpdb_heldout = gpdb.drop(columns=[HOLDOUT])
gmt_path = os.path.join(out_dir, 'gpdb_manual_T.txt')
gpdb_heldout.T.to_csv(gmt_path, sep="\t")

sca.utils.add_annotations(adata_full, gmt_path, min_genes=1, clean=False)

# Split into train and test set
from datasets import load_from_disk
x_train = load_from_disk('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/run_3/output_global/embeddings/train_set')
x_test = load_from_disk('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/run_3/output_global/embeddings/test_set')

adata = adata_full[adata_full.obs.index.isin(x_train['idx'])]
adata_test = adata_full[adata_full.obs.index.isin(x_test['idx'])]

print('Training data', adata.shape)

######################################
# Model: one-stop training with a de novo (unconstrained) gene program
######################################
# Following the "advanced" expiMap pipeline, we allow the model to discover a
# novel gene program by adding unconstrained latent nodes. Here we are NOT doing
# reference->query surgery, so the unconstrained node is added directly in the
# constructor (n_ext) and learned in a single training run. We only want ONE
# unconstrained node, so n_ext=1.
N_EXT = 1  # number of unconstrained (de novo) gene programs

intr_cvae = sca.models.EXPIMAP(
    adata=adata,
    condition_key='Batch_info',
    hidden_layer_sizes=[256, 128, 32],
    recon_loss='nb',
    n_ext=N_EXT,          # one unconstrained / de novo node
    use_hsic=True,        # keep the de novo node independent of the annotated terms
    hsic_one_vs_all=True,
)

ALPHA = 0.2

# regularization for the de novo (unconstrained) node (advanced tutorial values)
GAMMA_EXT = 0.7           # L1 sparsity on the unconstrained node
GAMMA_EPOCH_ANNEAL = 50   # anneal gamma_ext over this many epochs
BETA = 3.0                # HSIC independence coefficient

early_stopping_kwargs = {
    "early_stopping_metric": "val_unweighted_loss",
    "threshold": 0,
    "patience": 50,
    "reduce_lr": True,
    "lr_patience": 13,
    "lr_factor": 0.1,
}

intr_cvae.train(
    n_epochs=100,
    alpha_epoch_anneal=50,
    alpha=ALPHA,
    alpha_kl=0.01,
    weight_decay=0.,
    early_stopping_kwargs=early_stopping_kwargs,
    use_early_stopping=True,
    monitor_only_val=False,
    seed=SEED,
    # de novo gene program learning
    gamma_ext=GAMMA_EXT,
    gamma_epoch_anneal=GAMMA_EPOCH_ANNEAL,
    beta=BETA,
)

intr_cvae.save(os.path.join(out_dir, "model/"), overwrite=True)

# append the de novo term name(s) (e.g. 'unconstrained_0') to adata.uns['terms']
# so the latent dimensions line up with the term labels below.
intr_cvae.update_terms()
terms = list(adata.uns['terms'])

# save the genes driving the discovered de novo program(s) for interpretation
for i in range(N_EXT):
    term_name = f'unconstrained_{i}'
    genes_df = intr_cvae.term_genes(term_name)
    genes_df.to_csv(os.path.join(out_dir, f'{term_name}_genes.csv'), index=False)

MEAN = False

## for training set
adata.obsm['X_cvae'] = intr_cvae.get_latent(adata.X,
                                            adata.obs['Batch_info'],
                                            mean=MEAN,
                                            only_active=False)

latent = sc.AnnData(X=adata.obsm['X_cvae'],
                    obs=adata.obs)

latent.var.index = terms

latent.write_h5ad(os.path.join(out_dir, 'train_latent.h5ad'))

# for test set
adata_test.obsm['X_cvae'] = intr_cvae.get_latent(adata_test.X,
                                            adata_test.obs['Batch_info'],
                                            mean=MEAN,
                                            only_active=False)

latent = sc.AnnData(X=adata_test.obsm['X_cvae'],
                    obs=adata_test.obs)

latent.var.index = terms

latent.write_h5ad(os.path.join(out_dir, 'test_latent.h5ad'))

print(f'Done. Outputs written to {out_dir}')
