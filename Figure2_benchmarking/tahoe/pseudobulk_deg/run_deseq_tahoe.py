
import scanpy as sc
import decoupler as dc

# Only needed for processing
import numpy as np
import pandas as pd
from tqdm import tqdm

import anndata as ad
import gc

# Import DESeq2
from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
H5AD = '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/tahoe_subset_moa147_dmso_10pct.h5ad'
CONTROL_DRUG = 'DMSO_TF'
OUTDIR = '.'
N_CPUS = 4

# moa_fine -> class label. None classes are skipped.
moa_fine_map = {
    'unclear': None,
    'Proteasome inhibitor': 'UPR',
    'Adrenoceptor agonist': None,
    'DNA synthesis/repair inhibitor': 'dna_repair',
    'Cyclooxygenase inhibitor': 'response_to_prostaglandin',
    'Other MAPK inhibitor': 'MAPK',
    'JAK/STAT inhibitor': 'JAK-STAT',
    'HDAC inhibitor': 'epigenetic_modification',
    'Multi-TK inhibitor': None,
    'Protein synthesis inhibitor': 'UPR',
    'PI3K/AKT inhibitor': 'PI3K',
    'DNA methyltransferase inhibitor': 'epigenetic_modification',
    'Other TK inhibitor': None,
    'GSK3 inhibitor': 'WNT',
    'MEK inhibitor': 'MAPK',
    'RAS inhibitor': 'KRAS',
    'CDK inhibitor': 'G2M_checkpoint',
    'Retinoic receptor agonist': 'retinoic_acid',
    'RAF inhibitor': 'MAPK',
    'Androgen receptor antagonist': 'Androgen',
    'MTOR inhibitor': 'MTORC1_signaling',
    'Glucose transporter inhibitor': 'glucose_metabolism_and_transport',
    'EGFR/ERBB inhibitor': 'EGFR',
    'Microtubule inhibitor': 'G2M_checkpoint',
    'Glucocorticoid receptor agonist': 'glucocorticoid_receptor_pathway',
    'Sonic inhibitor': 'Hedgehog',
}

# ---------------------------------------------------------------------------
# Load (raw counts in X)
# ---------------------------------------------------------------------------
adata = sc.read_h5ad(H5AD)
adata.layers['counts'] = adata.X

# ---------------------------------------------------------------------------
# Filter to genes with a valid gene symbol
#   drop: missing gene_symbol, empty gene_symbol, or symbol starting with ENSG
# ---------------------------------------------------------------------------
gs = adata.var['gene_symbol'].astype('object')
valid_gene = (
    gs.notna()
    & (gs.str.strip() != '')
    & (~gs.str.startswith('ENSG'))
)
print(f'Keeping {valid_gene.sum()} / {adata.n_vars} genes with a valid symbol')
adata = adata[:, valid_gene.values]
gc.collect()

# ---------------------------------------------------------------------------
# Pseudobulk sample column = cell_line_id + sample + plate
# ---------------------------------------------------------------------------
adata.obs['pseudobulk'] = (
    adata.obs['cell_line_id'].astype(str)
    + '_' + adata.obs['sample'].astype(str)
    + '_' + adata.obs['plate'].astype(str)
)

# Aggregate to pseudobulk once (sum of raw counts per pseudobulk sample).
pdata = dc.pp.pseudobulk(
    adata,
    sample_col='pseudobulk',
    groups_col=None,
    layer='counts',
    mode='sum',
)

# Attach drug / moa_fine / cell_line metadata to each pseudobulk sample.
# (a given cell_line_id+sample+plate belongs to a single drug/moa.)
meta = (
    adata.obs.groupby('pseudobulk')[['drug', 'moa_fine', 'cell_line_id']]
    .agg('first')
)
pdata.obs['drug'] = meta.loc[pdata.obs_names, 'drug'].values
pdata.obs['moa_fine'] = meta.loc[pdata.obs_names, 'moa_fine'].values
pdata.obs['cell_line_id'] = meta.loc[pdata.obs_names, 'cell_line_id'].values

del adata
gc.collect()

# ---------------------------------------------------------------------------
# Per moa-fine class: DESeq2 contrast (moa class vs DMSO control)
# ---------------------------------------------------------------------------
inference = DefaultInference(n_cpus=N_CPUS)

ctrl_mask = (pdata.obs['drug'] == CONTROL_DRUG).values

for k, v in tqdm(moa_fine_map.items()):
    if v is None:
        continue

    treat_mask = (pdata.obs['moa_fine'] == k).values
    if treat_mask.sum() == 0:
        print(f'[skip] no pseudobulk samples for moa_fine="{k}"')
        continue

    sub = pdata[treat_mask | ctrl_mask].copy()
    sub.obs['condition'] = np.where(
        sub.obs['drug'] == CONTROL_DRUG, 'control', 'treatment'
    )

    n_ctrl = int((sub.obs['condition'] == 'control').sum())
    n_treat = int((sub.obs['condition'] == 'treatment').sum())
    print(f'[{k} -> {v}] control={n_ctrl} treatment={n_treat} pseudobulks')

    # Drop lowly-expressed genes for this contrast
    genes = dc.pp.filter_by_expr(
        sub, group='condition', min_count=10, min_total_count=15, inplace=False
    )
    sub = sub[:, genes].copy()

    # Block on cell_line_id (paired across cell lines), test condition.
    dds = DeseqDataSet(
        adata=sub,
        design_factors=['cell_line_id', 'condition'],
        ref_level=['condition', 'control'],
        refit_cooks=True,
        inference=inference,
    )
    dds.deseq2()

    stat_res = DeseqStats(
        dds,
        contrast=['condition', 'treatment', 'control'],
        inference=inference,
    )
    stat_res.summary()
    results_df = stat_res.results_df

    safe_k = k.replace('/', '_').replace(' ', '_')
    results_df.to_csv(f'{OUTDIR}/deg_{v}__{safe_k}_vs_{CONTROL_DRUG}.csv')

    del sub, dds, stat_res
    gc.collect()
