"""Shared data prep for the in vitro -> in vivo erythroid OT, used by run_mapping_cells.py.

Cell-type vocabulary, in vivo/in vitro merges, 10-cell filter, per-label
downsampling, and the neighbours/UMAP/PCA calls.

NOTE: run_mapping_viz.py keeps its own inline copy of this prep, so a change to the
cell-type merges or filters has to be made in both files.

The embeddings are those of the run_1 model (EMBEDDINGS_DIR, under
04.5_HSC_post_qc/run_1_by_study/output_global/).
"""

import os

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from datasets import concatenate_datasets, load_from_disk

from tripso.Utils.utils import sample_cells

HERE = os.path.dirname(os.path.abspath(__file__))
REVISIONS_DIR = os.path.dirname(HERE)
REPRO_DIR = os.path.dirname(REVISIONS_DIR)

# run_1 embeddings.
EMBEDDINGS_DIR = os.path.join(
    REPRO_DIR, '04.5_HSC_post_qc', 'run_1_by_study', 'output_global', 'embeddings'
)

# gpdb_tf.csv here is a symlink into 04.5_HSC_post_qc, i.e. the table the model was
# trained on.
GPDB_TF = os.path.join(REVISIONS_DIR, 'gpdb_tf.csv')

# In vivo (reference) stages, after the numeric prefixes are stripped and the CD34
# Early_Ery/Late_Ery labels are folded onto the MNC vocabulary. 9 labels.
ORDER_SOURCE = [
    'LT-HSC', 'ST-HSC', 'MPP', 'MEMP',
    'BFU-E/CFU-E',
    'Early_erythroblast', 'Mid_erythroblast',
    'Late_erythroblast',
    'HBE+_embryonic_erythrocyte',
]

# In vitro (target) stages. 6 labels -- so a centroid-level plan has at most
# 9 x 6 = 54 entries.
ORDER_TARGET = [
    'HSC/MPP 1', 'HSC/MPP 2', 'MEMP', 'Early Erythroid', 'Mid Erythroid',
    'Late Erythroid',
]

# Raw labels kept before the merge, as they appear in the embedding obs.
_ORDER_SOURCE1 = [  # MNC
    '1_HSC_MPP', '2_MEMP', '4_BFU-E/CFU-E', '5_Early_erythroblast',
    '6_Mid_erythroblast', '7_Late_erythroblast', '8_HBE+_embryonic_erythrocyte',
]
_ORDER_SOURCE2 = [  # CD34
    '1_LT-HSC', '2_ST-HSC', '3_MPP', '4_MEMP',
    '6_Early_Ery', '7_Late_Ery',
]


def build_adata(gp, load_train=False, num_cells=100, verbose=False):
    """Return the 50-PC AnnData the OT runs on, plus the label orders.

    `pdata.X` is `X_pca` (50 comps) and carries `X_umap` in obsm and the
    neighbour graph in obsp/uns, matching what `compute_centroid_mapping`
    expects. `obs['source']` is 'in vivo' / 'in vitro' and `obs['mapping_label']`
    is the cell-type label the plan is aggregated over.
    """
    if load_train:
        emb1 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'train_set'))

    emb2 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'val_set'))
    emb3 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'test_set'))

    if load_train:
        emb = concatenate_datasets([emb1, emb2, emb3])
    else:
        emb = concatenate_datasets([emb2, emb3])

    adata = sc.AnnData(
        X=np.array(emb[gp]),
        obs=emb.select_columns([
            'idx', 'source', 'cell_type', 'tissue', 'study',
            'age_general'
        ]).to_pandas()
    )

    adata = adata[adata.obs['study'].isin(['Isobe_CD34', 'Isobe_MNC', 'Gao_CB'])]

    adata = adata[adata.obs['cell_type'].isin(
        _ORDER_SOURCE1 + _ORDER_SOURCE2 + ORDER_TARGET)]

    # wrangle in vivo cell types
    invitro = adata[adata.obs['source'] == 'in vitro'].copy()
    invivo = adata[adata.obs['source'] == 'in vivo'].copy()

    invivo.obs['cell_type'] = invivo.obs['cell_type'].replace(
        {
            '6_Early_Ery': '6_BFU-E/CFU-E',
            '7_Late_Ery': '7_Early_erythroblast',
        }
    )

    invivo.obs['cell_type'] = invivo.obs['cell_type'].str.replace(
        r'^\d+_', '', regex=True)

    invivo = invivo[invivo.obs['cell_type'] != 'HSC_MPP']

    invivo.obs['cell_type'] = pd.Categorical(
        invivo.obs['cell_type'],
        categories=ORDER_SOURCE,
        ordered=True
    )

    # rejoin
    adata = ad.concat([invitro, invivo])

    adata.obs['mapping_tissue'] = np.where(
        adata.obs['source'] == 'in vivo',
        adata.obs['tissue'],
        ''
    )

    adata.obs['mapping_label'] = adata.obs['cell_type'].astype(str)

    # drop categories with less than 10 observations
    adata = adata[adata.obs['mapping_label'].map(
        adata.obs['mapping_label'].value_counts()) > 10]

    if verbose:
        print('\n\n\n Before downsampling, number of cells per category')
        print(adata.obs['mapping_label'].value_counts())
        print('\n\n\n')

    # balance cell numbers
    adata = sample_cells(adata, 'mapping_label', num_cells)

    if verbose:
        print('\n\n\n Number of cells per category')
        print(adata.obs['mapping_label'].value_counts())
        print(adata.obs['study'].value_counts())
        print('\n\n\n')

    sc.pp.neighbors(adata, use_rep='X')
    sc.tl.umap(adata)
    sc.tl.pca(adata, n_comps=50)

    # convert to PCA instead
    pdata = sc.AnnData(
        X=adata.obsm['X_pca'],
        obs=adata.obs
    )

    # transfer obsm
    pdata.obsm['X_umap'] = adata.obsm['X_umap']

    # transfer obsp
    pdata.obsp['distances'] = adata.obsp['distances']
    pdata.obsp['connectivities'] = adata.obsp['connectivities']
    pdata.uns['neighbors'] = adata.uns['neighbors']

    return pdata, ORDER_SOURCE, ORDER_TARGET
