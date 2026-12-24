#########################################################################################
# This script is for preprocessing and tokenizing the anndata object
#########################################################################################

import tripso

import numpy as np
import pandas as pd
import scanpy as sc

from geneformer import ENSEMBL_MAPPING_FILE

ADATA_FN = 'tripso_reproducibility/05_gpfinder/skin/data/adata_scrna.h5ad'
BATCH_KEY = 'dataset_id'
GENES_TO_KEEP_FN = 'tripso_reproducibility/05_gpfinder/skin/genes_to_keep.csv'
ADATA_PROCESSED_FN = 'tripso_reproducibility/05_gpfinder/skin/data/adata_scrna_processed.h5ad'

INPUT_SIZE = 4096
OUTPUT_DIR = 'tripso_reproducibility/05_gpfinder/skin'
OBS_TO_KEEP = ['lvl4_annotation', 'gpfinder_populations', 'Patient_status']

###################################
# Define genes to keep (GP genes + Xenium genes)
###################################

adata_xenium = sc.read_h5ad('tripso_reproducibility/05_gpfinder/skin/data/adata_xenium.h5ad')
genes_xenium = adata_xenium.var_names.tolist()

gpdb = pd.read_csv('gpdb_progeny_200.csv')

all_genes = set()
for i in gpdb.columns:
    all_genes.update(gpdb[i].dropna().values)
all_genes.update(genes_xenium)
all_genes = list(all_genes)

genes_to_keep_df = pd.DataFrame({'genes_to_keep': all_genes})
genes_to_keep_df.to_csv(GENES_TO_KEEP_FN, index = False)

genes_to_keep = pd.read_csv(GENES_TO_KEEP_FN)['genes_to_keep'].tolist()

###################################
# Prepare adata
###################################

# load adata
adata = sc.read_h5ad(ADATA_FN)

# assign variables
adata.obs['idx'] = adata.obs.index
adata.obs['batch_key'] = adata.obs[BATCH_KEY]

# Add n_counts column
adata.obs['n_counts'] = adata.X.sum(axis=1)

# remove genes with no ensembl id
num_genes_initial = adata.shape[1]
name_to_ens = pd.read_pickle(ENSEMBL_MAPPING_FILE)
adata.var['ensembl_id'] = adata.var.index.map(name_to_ens)
adata = adata[:, ~adata.var['ensembl_id'].isna()]
print(f'{num_genes_initial} genes before removal; {adata.shape[1]} genes after removal.')

# filter genes to include only genes_to_keep (GP genes + Xenium genes)
genes_to_keep = pd.read_csv(GENES_TO_KEEP_FN)['genes_to_keep'].tolist()
genes_to_keep = [gene for gene in genes_to_keep if gene in adata.var_names]
adata = adata[:, genes_to_keep]
print(f'{adata.shape[1]} genes after filtering.')

# Remove zero-gene cells
cell_sums = np.array(adata.X.sum(axis=1)).ravel()
nonzero_mask = cell_sums > 0
adata = adata[nonzero_mask]

# Save processed adata file
adata.write_h5ad(ADATA_PROCESSED_FN)

###################################
# Tokenize
###################################

tripso.pp_and_tokenize(
    root_dir=OUTPUT_DIR,
    adata_path=ADATA_PROCESSED_FN,
    vars_to_keep=OBS_TO_KEEP + ['batch_key'],
    batch_keys=BATCH_KEY,
    calculate_hvg=False,
    subsample_by=None,
    cov_to_encode=OBS_TO_KEEP,
    save_gp_genes_object=True, 
    name_tag='progeny_200',
    input_size=INPUT_SIZE,
    gp_genes_union=genes_to_keep,
    use_gp_tokenizer=True,
    do_tokenization=True
)