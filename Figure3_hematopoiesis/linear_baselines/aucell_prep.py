##############################################
# AUCell pipeline, step 0 (Python): prepare the input matrix for aucell.R.
#
# aucell.R reads X/data, X/indices, X/indptr directly via rhdf5 and needs X to be
# a sparse CSR (cells x genes) group with raw counts and ensembl var/_index. We
# therefore write a subset h5ad restricted to the union of the relevant cell types
# (study=='Isobe_CD34'), with raw counts as a CSR .X and layers/obsm stripped to
# keep the file small. AUCell ranks genes within each cell, so restricting to the
# relevant cells does not change their per-cell scores.
##############################################

import os

import scanpy as sc
from scipy.sparse import csr_matrix

here = os.path.dirname(os.path.abspath(__file__))
adata_path = os.path.join(here, 'data', 'cd34.h5ad')
out_path = os.path.join(here, 'aucell', 'cd34_relevant.h5ad')

# union of the cell types used by any config (JAK-STAT HSCs + IKZF1 lymphoid)
RELEVANT_CELL_TYPES = ['1_LT-HSC', '2_ST-HSC', '3_MPP', '9_LMPP', '10_CLP']

os.makedirs(os.path.dirname(out_path), exist_ok=True)

adata = sc.read_h5ad(adata_path)
adata = adata[
    (adata.obs['study'] == 'Isobe_CD34') & (adata.obs['cell_type'].isin(RELEVANT_CELL_TYPES))
].copy()

# raw counts as CSR in .X (cd34.h5ad .X is already raw counts; 'counts' layer is
# the canonical raw copy -> use it explicitly), drop everything else for size
X = adata.layers['counts'] if 'counts' in adata.layers else adata.X
adata.X = csr_matrix(X)
adata.layers.clear()
adata.obsm.clear()
adata.varm.clear()
adata.obsp.clear()
adata.uns.clear()

adata.write_h5ad(out_path)
print(f'wrote {out_path}  ({adata.n_obs} cells x {adata.n_vars} genes)', flush=True)
print(adata.obs['cell_type'].value_counts(), flush=True)
