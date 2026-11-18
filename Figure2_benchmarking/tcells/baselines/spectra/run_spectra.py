"""SPECTRA baseline on the Zhu/Marson CD4+ T-cell Perturb-seq data, one seed per run.

Setup:

  data          data/processed/input_h5ad/zhu_tcells_gp_genes.h5ad (raw counts,
                2.90M cells x 2,067 genes = the GP-gene union + HVGs)
  gene sets     gpdb_zhu_tcells.csv (7 cytopus GPs) -> 7 (+1 free) factors
  cell types    NONE. use_cell_types=False, i.e. a single global factor set.
                The Tahoe run stratifies by cell_line, but this dataset is one cell type
                (primary CD4+ T cells); the only candidate keys are donor_id (a batch
                covariate) and culture_condition — and culture_condition is the label the
                downstream evaluations predict, so conditioning factors on it would leak.
  split         none at fit time. SPECTRA is fitted on all cells, exactly as in Tahoe;
                the canonical tripso train/test split is applied at evaluation time by
                joining on `idx` (adata.obs_names == the embeddings' `idx`).

LIBRARY-SIZE NORMALISATION
--------------------------
The size factor is the FULL-transcriptome count per cell, NOT the row sum of these 2,067
genes. perturbseq/spectra/run_*/run_spectra.py gets this by
normalising the whole Jiang matrix and only then subsetting to the GP+HVG genes. Here the
full matrix is data/processed/zhu_tcells.h5ad (2.90M x 18,121 genes, 141 GB), so the same
thing is applied directly instead of re-reading it: obs['n_counts'] is the per-cell total
over all genes (scripts/01_prepare_data.py copies it from `total_counts`, computed on the
full matrix in 00_preprocessing.py), so scaling each row by 1e4 / n_counts and taking
log1p equals sc.pp.normalize_total(full, 1e4) + sc.pp.log1p(full) restricted to these
genes.

This matters: measured on 300 random cells, these 2,067 genes carry a median of only
8.2% of each cell's counts, and that fraction varies cell to cell — normalising the
subset in place would divide every cell by its own GP+HVG capture rate instead of its
library size. (n_counts agrees with the 18,121-gene row sums to ~0.1%, max 136 counts on
those cells; the remainder sits in genes dropped during preprocessing, so n_counts is the
true original library size.)

est_spectra() takes no seed argument, so the run is seeded through the global RNGs it uses.

Usage:
    python run_spectra.py --seed 0
    python run_spectra.py --seed 1 --out_dir /somewhere/else
    python run_spectra.py --seed 0 --subsample 5000 --num_epochs 2 \
        --out_dir /tmp/spectra_smoke          # smoke test of this exact code path

Outputs (per seed):
    baselines/spectra/seed_{N}/adata_spectra.h5ad     (factors/markers/overlap in .uns)
    baselines/spectra/seed_{N}/spectra_model_compact
    baselines/spectra/seed_{N}/spectra_latent.h5ad    (cell scores, one column per factor)
"""

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

import Spectra as spc
from Spectra import Spectra_util as spc_tl

HERE = os.path.dirname(os.path.abspath(__file__))
ZHU_ROOT = os.path.dirname(os.path.dirname(HERE))          # .../11.2_zhu_tcells
sys.path.insert(0, os.path.join(ZHU_ROOT, 'scripts'))
from config import GPDB_PATH, get_input_h5ad_dir  # noqa: E402

DATA_PATH = os.path.join(get_input_h5ad_dir(), 'zhu_tcells_gp_genes.h5ad')

N_EPOCHS = 1_000       # the Tahoe setting; ~6.4 d there on 3.8M x 5.4k, this is smaller
TARGET_SUM = 1e4
LIB_SIZE_COL = 'n_counts'   # full-transcriptome counts per cell (see module docstring)


def load_gene_sets():
    """Flat {gene set name: [genes]} — no cell-type nesting (use_cell_types=False)."""
    gpdb = pd.read_csv(GPDB_PATH)
    return {col: gpdb[col].dropna().tolist() for col in gpdb.columns}


def normalise_full_library(adata):
    """CPM-style scaling by the FULL-transcriptome count per cell, then log1p.

    Equivalent to sc.pp.normalize_total(full_matrix, TARGET_SUM) + log1p, restricted to
    the genes present here — see the module docstring.
    """
    if LIB_SIZE_COL not in adata.obs.columns:
        raise KeyError(
            f"obs['{LIB_SIZE_COL}'] (full-transcriptome counts per cell) is required to "
            f"normalise correctly; found {list(adata.obs.columns)}. Without it the size "
            f"factor would be the row sum of this gene subset, which is wrong."
        )

    counts = adata.obs[LIB_SIZE_COL].to_numpy(dtype=np.float64)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError(f"obs['{LIB_SIZE_COL}'] has non-positive or non-finite values")

    subset_sums = np.asarray(adata.X.sum(axis=1)).ravel()
    frac = np.median(subset_sums / counts)
    print(f'library size: median full-transcriptome counts = {np.median(counts):,.0f}; '
          f'these {adata.n_vars} genes hold a median {frac:.1%} of them')

    scale = (TARGET_SUM / counts).astype(np.float32)
    if sp.issparse(adata.X):
        adata.X = sp.diags(scale) @ adata.X.tocsr()
    else:
        adata.X = adata.X * scale[:, None]

    sc.pp.log1p(adata)
    return adata


def load_adata(subsample=None, seed=0):
    adata = sc.read_h5ad(DATA_PATH)
    adata.obs_names_make_unique()

    if subsample and subsample < adata.n_obs:
        rows = np.sort(np.random.default_rng(seed).choice(
            adata.n_obs, size=subsample, replace=False))
        adata = adata[rows].copy()
        print(f'SUBSAMPLE: {adata.n_obs:,} cells (smoke test, not a real run)')

    print('adata:', adata.shape)
    return normalise_full_library(adata)


def parse_args():
    p = argparse.ArgumentParser(description='Fit SPECTRA on the Zhu T-cell data.')
    p.add_argument('--seed', type=int, default=0,
                   help='RNG seed for factor init / training (default: 0).')
    p.add_argument('--out_dir', default=None,
                   help='Output directory (default: <this dir>/seed_<seed>).')
    p.add_argument('--num_epochs', type=int, default=N_EPOCHS)
    p.add_argument('--subsample', type=int, default=None,
                   help='Fit on N random cells instead of all — smoke tests only.')
    return p.parse_args()


def main():
    args = parse_args()
    seed = args.seed
    out_dir = args.out_dir or os.path.join(HERE, f'seed_{seed}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'seed={seed}  out_dir={out_dir}  num_epochs={args.num_epochs}')

    # est_spectra has no seed argument — seed the global RNGs it draws from.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    gene_set_dict = load_gene_sets()
    adata = load_adata(subsample=args.subsample, seed=seed)

    annotations = spc_tl.check_gene_set_dictionary(
        adata,
        gene_set_dict,
        global_key='global',
        use_cell_types=False,
    )
    print('gene sets kept:', {k: len(v) for k, v in annotations.items()})
    dropped = set(gene_set_dict) - set(annotations)
    if dropped:
        print(f'WARNING: gene sets dropped (<3 genes in the data): {sorted(dropped)}')

    adata.var['spectra_vocab'] = True

    ######################################
    # Fit SPECTRA
    ######################################

    model = spc.est_spectra(
        adata=adata,
        gene_set_dictionary=annotations,
        use_highly_variable=False,
        use_cell_types=False,          # single cell type -> one global factor set
        use_weights=True,
        lam=0.1,
        delta=0.001,
        kappa=None,
        rho=0.001,
        n_top_vals=50,
        label_factors=True,
        overlap_threshold=0.2,
        clean_gs=True,
        min_gs_num=3,
        num_epochs=args.num_epochs,
    )

    adata.write_h5ad(os.path.join(out_dir, 'adata_spectra.h5ad'))
    model.save(os.path.join(out_dir, 'spectra_model_compact'))

    ######################################
    # Save latent (cell scores) for evaluation
    ######################################

    # Factor names are the SPECTRA_overlap index ("<i>-X-global-X-<gene set>"), the same
    # labelling as the Tahoe SPECTRA output (tahoe/spectra/wrangle_output.py) — evaluations
    # pick a GP out of the latent with a substring match on these names.
    cell_scores = adata.obsm['SPECTRA_cell_scores']
    index_labels = adata.uns['SPECTRA_overlap'].index
    print('factor labels:', list(index_labels))

    unlabelled = [str(l) for l in index_labels
                  if not any(gp in str(l) for gp in gene_set_dict)]
    if unlabelled:
        print(f'WARNING: {len(unlabelled)} factor(s) carry no gene-set label '
              f'(overlap_threshold=0.2 not met): {unlabelled}')

    spectra_latent = sc.AnnData(
        X=cell_scores,
        obs=adata.obs,
        var=pd.DataFrame({'index_label': index_labels}).set_index('index_label'),
    )
    spectra_latent.write_h5ad(os.path.join(out_dir, 'spectra_latent.h5ad'))

    print('Done. Outputs saved to', out_dir)


if __name__ == '__main__':
    main()
