
import scanpy as sc
import decoupler as dc

# Only needed for processing
import numpy as np
import pandas as pd

# Needed for some plotting
import matplotlib.pyplot as plt

# Plotting options, change to your liking
sc.settings.set_figure_params(dpi=200, frameon=False)
sc.set_figure_params(dpi=200)
sc.set_figure_params(figsize=(4, 4))


import anndata as ad
import gc
import scanpy as sc
import anndata as ad


sakurai = sc.read_h5ad(
    'tripso_reproducibility/04.5_HSC_post_qc/data/raw/sakurai_hsc.h5ad'
)

print(sakurai)

ct_df = pd.read_csv(
    '../sakurai_cell_types.csv',
)

sakurai.obs['cell_type'] = sakurai.obs['seurat_clusters'].astype(int).map(
    dict(zip(ct_df['seurat_clusters'], ct_df['cell_type']))
)

hsc = sakurai[sakurai.obs['cell_type'].str.contains('HSPC') #| (sakurai.obs['cell_type'] == 'CD34+GATA2+ Prog')
              ].copy()

hsc.obs['celltype'] = hsc.obs['cell_type'].copy()

hsc.obs['media'] = hsc.obs['orig.ident'].copy()

hsc.layers['counts'] = hsc.X.copy()

# Get pseudo-bulk profile
pdata = dc.pp.pseudobulk(
    hsc,
    sample_col='media',
    groups_col='celltype',
    layer='counts',
    mode='sum',
)


### DEG
# Import DESeq2
from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats

# Build DESeq2 object
inference = DefaultInference(n_cpus=1)


dds = DeseqDataSet(
    adata=pdata,
    design_factors=['media'],
    ref_level=['media', 'Soluplus'],
    refit_cooks=True,
    inference=inference,
)


# Compute LFCs
dds.deseq2()

for ct in ['SR1', 'UM171']:
    # Extract contrast 
    stat_res = DeseqStats(
        dds,
        contrast=["media", ct, 'Soluplus'],
        inference=inference,
    )

    # Compute Wald test
    stat_res.summary()

    # Extract results
    results_df = stat_res.results_df


    results_df.to_csv(f'{ct}_vs_Soluplus_hspc_deg.csv')






