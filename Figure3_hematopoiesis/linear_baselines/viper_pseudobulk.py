##############################################
# VIPER baseline for HSC GP-activity scoring - step 1: export metacells.
#
# Metacells are built exactly as in ssgsea.py (per-gene CLR across cells -> mean
# per {donor}_{tissue}_{cell_type}), importing its helpers, but over the ENTIRE
# cd34.h5ad (all Isobe_CD34 cells, all cell types) rather than per config: viper.R
# z-scores each gene across all metacells, and the per-config outputs are then
# row subsets (viper_to_adata.py). Metacells with < MIN_CELLS cells are dropped
# before the z-score (same filter as ssgsea.py --min-cells 10 -> ssgsea_min10/).
#
# The *unscaled* CLR means are saved (dense, metacells x genes); the per-gene
# z-score is applied in R.
##############################################

import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy.sparse import issparse, csr_matrix

from ssgsea import clr_normalize_per_gene, metacell_means, GROUP_COLUMNS

here = os.path.dirname(os.path.abspath(__file__))
adata_path = os.path.join(here, 'data', 'cd34.h5ad')
output_dir = os.path.join(here, 'viper')

MIN_CELLS = 10


def main():
    os.makedirs(output_dir, exist_ok=True)

    adata = sc.read_h5ad(adata_path)
    adata = adata[adata.obs['study'] == 'Isobe_CD34']
    gene_names = adata.var_names.to_list()                    # ensembl ids

    obs = adata.obs.reset_index(drop=True)                    # positional (barcodes not unique)
    X = adata.layers['counts'] if 'counts' in adata.layers else adata.X
    X = X.tocsr() if issparse(X) else csr_matrix(X)

    # composite metacell key {donor}_{tissue}_{cell_type}, as in ssgsea.py
    composite = obs[GROUP_COLUMNS[0]].astype(str)
    for col in GROUP_COLUMNS[1:]:
        composite = composite.str.cat(obs[col].astype(str), sep='_')
    composite = composite.values

    Xnorm = clr_normalize_per_gene(X)
    metacells, codes, groups = metacell_means(Xnorm, composite, gene_names)  # genes x metacells
    del Xnorm

    # one obs row per metacell (GROUP_COLUMNS are constant within a metacell)
    obs['_metacell'] = composite
    obs_meta = obs.groupby('_metacell', observed=True)[GROUP_COLUMNS].first()
    obs_meta['n_cells'] = np.bincount(codes)[pd.Index(groups).get_indexer(obs_meta.index)]
    obs_meta = obs_meta.reindex(metacells.columns)

    # drop small metacells (CLR above is still over all cells)
    keep = (obs_meta['n_cells'] >= MIN_CELLS).values
    print(f'keeping {keep.sum()}/{len(keep)} metacells with >= {MIN_CELLS} cells', flush=True)
    metacells = metacells.loc[:, keep]
    obs_meta = obs_meta[keep]
    obs_meta.index.name = None                                # store index as obs/_index

    out = ad.AnnData(
        X=np.ascontiguousarray(metacells.values.T, dtype=np.float32),
        obs=obs_meta,
        var=pd.DataFrame(index=pd.Index(metacells.index.astype(str), name=None)),
    )
    print(f'{out.n_obs} metacells x {out.n_vars} genes; cells per metacell: '
          f'median {int(obs_meta["n_cells"].median())}, min {int(obs_meta["n_cells"].min())}, '
          f'max {int(obs_meta["n_cells"].max())}', flush=True)

    out.write_h5ad(os.path.join(output_dir, 'metacells_clr_mean.h5ad'))
    print('Finished viper_pseudobulk', flush=True)


if __name__ == '__main__':
    main()
