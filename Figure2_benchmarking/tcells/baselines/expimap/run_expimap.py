"""expiMap baseline on the Zhu/Marson CD4+ T-cell Perturb-seq data, one seed per run.

Setup:

  data          data/processed/input_h5ad/zhu_tcells_gp_genes.h5ad (raw counts,
                2.90M cells x 2,067 genes = the GP-gene union + HVGs)
  gene programs gpdb_zhu_tcells.csv (7 cytopus GPs) -> one expiMap latent dimension each
  condition     config.BATCH_KEY = donor_id (D1-D4)
  split         the CANONICAL tripso split: the seed-0 `main` run's embeddings
                (runs/main/seed_0/output_base/embeddings/{train,test}_set), joined on `idx`.
                Every baseline seed therefore trains and is scored on exactly the same
                cells as tripso and as the scFM gpMean baselines.

Only model init / training RNG varies with --seed; the split above is fixed.

Usage:
    python run_expimap.py --seed 0
    python run_expimap.py --seed 1 --out_dir /somewhere/else

Outputs (per seed):
    baselines/expimap/seed_{N}/model/
    baselines/expimap/seed_{N}/train_latent.h5ad
    baselines/expimap/seed_{N}/test_latent.h5ad
"""

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import scarches as sca
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ZHU_ROOT = os.path.dirname(os.path.dirname(HERE))          # .../11.2_zhu_tcells
sys.path.insert(0, os.path.join(ZHU_ROOT, 'scripts'))
from config import (  # noqa: E402
    GPDB_PATH, BATCH_KEY, get_input_h5ad_dir, get_base_model_dir,
)

DATA_PATH = os.path.join(get_input_h5ad_dir(), 'zhu_tcells_gp_genes.h5ad')
# Seed 0 of the `main` tripso run defines the canonical train/val/test partition
# (see scripts/04_eval_embeddings.py); every model in this study is scored on it.
EMB_DIR = os.path.join(get_base_model_dir('main', 0), 'embeddings')


def parse_args():
    p = argparse.ArgumentParser(description='Train expiMap on the Zhu T-cell data.')
    p.add_argument('--seed', type=int, default=0,
                   help='RNG seed for model init / training (default: 0).')
    p.add_argument('--out_dir', default=None,
                   help='Output directory (default: <this dir>/seed_<seed>).')
    return p.parse_args()


def main():
    args = parse_args()
    seed = args.seed
    out_dir = args.out_dir or os.path.join(HERE, f'seed_{seed}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'seed={seed}  out_dir={out_dir}')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ######################################
    # Load GP database -> GMT
    ######################################

    gpdb = pd.read_csv(GPDB_PATH)
    gpdb.columns = [c.replace(' ', '_') for c in gpdb.columns]

    # written per-run so concurrent seed jobs never race on the same file
    gmt_path = os.path.join(out_dir, 'gpdb_zhu_tcells_T.txt')
    gpdb.T.to_csv(gmt_path, sep='\t')

    ######################################
    # Load data (backed to avoid a full load)
    ######################################

    adata_full = sc.read_h5ad(DATA_PATH, backed='r')

    # gene-program annotations (gene metadata only, safe in backed mode)
    sca.utils.add_annotations(adata_full, gmt_path, min_genes=1, clean=False)

    # keep only genes present in at least one annotation
    genes_to_keep = adata_full.var_names[adata_full.varm['I'].sum(1) > 0]
    print(f'{len(genes_to_keep)} GP-annotated genes of {adata_full.n_vars}')

    ######################################
    # Train / test cell indices (canonical tripso split)
    ######################################

    from datasets import load_from_disk

    train_idx = set(load_from_disk(os.path.join(EMB_DIR, 'train_set'))['idx'])
    test_idx = set(load_from_disk(os.path.join(EMB_DIR, 'test_set'))['idx'])

    ######################################
    # Load subsets into memory
    ######################################

    # obs_names of the h5ad are the same strings as `idx` in the embedding datasets
    obs_in_train = adata_full.obs_names[adata_full.obs_names.isin(train_idx)]
    obs_in_test = adata_full.obs_names[adata_full.obs_names.isin(test_idx)]

    adata = adata_full[obs_in_train, genes_to_keep].to_memory()
    adata_test = adata_full[obs_in_test, genes_to_keep].to_memory()

    adata.X = adata.X.astype(np.float32)
    adata_test.X = adata_test.X.astype(np.float32)

    print('Training data:', adata.shape)
    print('Test data:', adata_test.shape)

    ######################################
    # Train expiMap
    ######################################

    intr_cvae = sca.models.EXPIMAP(
        adata=adata,
        condition_key=BATCH_KEY,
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
        seed=seed,
    )

    os.makedirs(os.path.join(out_dir, 'model'), exist_ok=True)
    intr_cvae.save(os.path.join(out_dir, 'model/'), overwrite=True)

    ######################################
    # Latent representations
    ######################################

    adata.obsm['X_cvae'] = intr_cvae.get_latent(
        adata.X, adata.obs[BATCH_KEY], mean=False, only_active=False
    )
    train_latent = sc.AnnData(X=adata.obsm['X_cvae'], obs=adata.obs)
    train_latent.var.index = adata.uns['terms']
    train_latent.write_h5ad(os.path.join(out_dir, 'train_latent.h5ad'))

    adata_test.obsm['X_cvae'] = intr_cvae.get_latent(
        adata_test.X, adata_test.obs[BATCH_KEY], mean=False, only_active=False
    )
    test_latent = sc.AnnData(X=adata_test.obsm['X_cvae'], obs=adata_test.obs)
    test_latent.var.index = adata.uns['terms']
    test_latent.write_h5ad(os.path.join(out_dir, 'test_latent.h5ad'))

    print('Done. Latents saved to', out_dir)


if __name__ == '__main__':
    main()
