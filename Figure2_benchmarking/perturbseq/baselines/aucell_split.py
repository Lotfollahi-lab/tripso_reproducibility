##############################################
# AUCell baseline - build AnnData + train/test split
#
# Second half of the AUCell pipeline: takes the per-cell AUC scores written by
# aucell.R and assembles them into the same output format as ssgsea.py /
# scanpy_score_genes.py (scores in .X, split by the Tripso run_1 embedding idx).
##############################################

import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from datasets import load_from_disk

root_dir = 'tripso_reproducibility/02.1_benchmarking_repeat/perturbseq'
output_dir = os.path.join(root_dir, 'baselines', 'aucell')

# AUC scores from aucell.R: cell barcode index, one column per gene program
auc = pd.read_csv(os.path.join(output_dir, 'auc_scores.csv'), index_col=0)
programs = list(auc.columns)

# obs from the source data (backed -> don't load the big X into memory)
obs = ad.read_h5ad(os.path.join(root_dir, 'data', 'Jiang.h5ad'), backed='r').obs.copy()

# aucell.R emits cells in the same order as the h5ad, so this should hold;
# assert rather than silently mis-align if that ever changes
assert list(auc.index) == list(obs.index), 'AUC cell order does not match Jiang.h5ad obs'

# create anndata object with AUCell scores in .X
adata_scores = sc.AnnData(
    X=np.array(auc[programs].values, dtype=np.float32),
    obs=obs,
    var=pd.DataFrame(index=programs),
)

# split in train/val/test using the same reference indices as the other baselines
emb = load_from_disk(os.path.join(root_dir, 'run_1/output_global/embeddings/train_set'))
train_idx = emb['idx']

emb = load_from_disk(os.path.join(root_dir, 'run_1/output_global/embeddings/test_set'))
test_idx = emb['idx']

# save (named *_latent.h5ad so they plug into the expimap path of the eval)
adata_scores[train_idx].write_h5ad(os.path.join(output_dir, 'train_latent.h5ad'))
adata_scores[test_idx].write_h5ad(os.path.join(output_dir, 'test_latent.h5ad'))
