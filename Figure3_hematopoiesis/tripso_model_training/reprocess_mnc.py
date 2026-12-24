
import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
import os
import shutil
from datasets import load_from_disk, concatenate_datasets

mnc = sc.read_h5ad(
    'tripso_reproducibility/04.5_HSC_post_qc/data/raw/MNC_RNA_79583cells_rm_stroma_annotated.h5ad'
)

# Reset raw counts
mnc.X = mnc.layers['counts']

# Drop cells not present in previous object
adata_old = sc.read_h5ad(
    'tripso_reproducibility/04.5_HSC_post_qc/data/raw/MNC_Protein_80393cells_to_share.h5ad'
)

mnc = mnc[mnc.obs_names.isin(adata_old.obs_names), :]

print('Number of cells in MNC after subsetting:', mnc.n_obs)

# Rename ensembl ID 
# and set as index for merging
mnc.var = mnc.var.rename(columns = {'gene_ids' : 'ensembl_id'})

mnc = mnc[:, mnc.var['ensembl_id'].notnull()]
duplicate_genes = mnc.var[mnc.var['ensembl_id'].duplicated()]['ensembl_id'].values
mnc = mnc[:, ~mnc.var['ensembl_id'].isin(duplicate_genes)]

mnc.var = mnc.var.reset_index()
mnc.var = mnc.var.set_index('ensembl_id', drop = False)

# Wrangle obs columns

mnc_cols = [
    'runid_mrna_sample', 'sorting', 'biological_replicate_labID',
    'age', 'sex', 'tissue', 'age_general',
     'phase',
     'celltype', 'donor_tissue'
    # 'assignment_id', 'mrna_samples', 'runid',  'runid_prot_samples', 'prot_samples',  'n_genes_by_counts', 'log1p_n_genes_by_counts', 'total_counts', 'log1p_total_counts', 'pct_counts_in_top_20_genes', 'total_counts_mt', 'log1p_total_counts_mt', 'pct_counts_mt', 'S_score', 'G2M_score', 'celltype_v1', 'leiden',
       ]

mnc.obs = mnc.obs[mnc_cols]
mnc.obs = mnc.obs.rename(columns = {'celltype' : 'cell_type'})
mnc.obs['tissue'] = mnc.obs['donor_tissue'].str.split('_', n=2).str[1]
mnc.obs['source'] = 'in vivo'
mnc.obs['tissue_source'] = mnc.obs['source'].astype(str) + '_' + mnc.obs['tissue'].astype(str)

# Recalculate total counts
mnc.obs['n_counts'] = mnc.X.sum(axis = 1)

# Drop extra fields
del mnc.uns
del mnc.obsm
del mnc.obsp

# Save
mnc.obs['study'] = 'Isobe_MNC'
mnc.write_h5ad('data/processed/mnc.h5ad')

##############################################
# --------------- STEP 2 ---------------- #
##############################################


from geneformer import ENSEMBL_DICTIONARY_FILE
ensembl_dict = pd.read_pickle(ENSEMBL_DICTIONARY_FILE)

mnc = sc.read_h5ad('data/processed/mnc.h5ad')

print('mnc.X max', mnc.X.max())

mnc.obs['donor'] = mnc.obs['donor_tissue'].str.extract(r'^([^_]+)_')


# update obs to match Tomo
mnc.obs['tissue'] = np.where(
    mnc.obs['tissue'] == 'EL',
    'FL', 
    mnc.obs['tissue']
)

# separate young and aged in adult BM
# categorise age groups { end with PCW : 'Fetal, 0-15: Pediatric, 16-30 : Young Adult, 31-50:  Middle Age, 50+: Aged}
mnc.obs['age_group'] = None
mnc.obs.loc[(mnc.obs['age'].str.contains('PCW')) , 'age_group'] = 'Fetal'
mnc.obs.loc[(mnc.obs['age']=='0') , 'age_group'] = 'Cord Blood'
# replace all PCW rows with empty string, e.g. 14PCW -> ''
mnc.obs['age'] = mnc.obs['age'].str.replace(r'\d+PCW', '', regex=True)
mnc.obs['age'] = mnc.obs['age'].replace('', np.nan)
mnc.obs['age'] = mnc.obs['age'].astype(float)

# distinguish between aged bone marrow Aged (60+) and young (<60)
mnc.obs['tissue'] = pd.Categorical(mnc.obs['tissue'])
mnc.obs['tissue'] = mnc.obs['tissue'].cat.add_categories(['ABM_+60y', 'ABM_29-50y']) # 'PBM'
mnc.obs.loc[mnc.obs['age'] >= 60, 'tissue'] = 'ABM_+60y'
mnc.obs.loc[(mnc.obs['age'] < 60) & (mnc.obs['age'] >= 17), 'tissue'] = 'ABM_29-50y'

mnc.obs['tissue'] = mnc.obs['tissue'].cat.remove_unused_categories()


mnc.obs['tissue'] = mnc.obs['tissue'].cat.reorder_categories(
    ['YS', 'FL', 'FBM', 'CB', 'ABM_29-50y', 'ABM_+60y']
    )

print('In MNC dataset, the tissue categories are:')
print(mnc.obs['tissue'].value_counts(dropna = False))

ct_to_stage = {
    '1_HSC_MPP' : 'stem', 
    '2_MEMP' : 'intermediate', 
    '3_MK' : 'terminal', 
    '4_BFU-E/CFU-E': 'intermediate', 
    '5_Early_erythroblast': 'terminal', 
    '6_Mid_erythroblast': 'terminal', 
    '7_Late_erythroblast': 'terminal', 
    '8_HBE+_embryonic_erythrocyte' : 'terminal', 
    '9_BaEoMa': 'terminal', 
    '10_CLP':'intermediate',
    '11_Pro_B': 'terminal', 
    '12_Cycling_Pro_B': 'terminal', 
    '13_Large_Pre_B': 'terminal', 
    '14_Small_Pre_B': 'terminal', 
    '15_Immature_B': 'terminal', 
    '16_Mature_B': 'terminal', 
    '17_Plasma': 'terminal', 
    '18_CD4_T': 'terminal',
    '19_CD8_T': 'terminal', 
    '20_NK': 'terminal', 
    '21_GMP': 'terminal', 
    '22_pDC': 'terminal',  
    '23_Mono_Pre': 'terminal',  
    '24_CD14_Mono': 'terminal',  
    '25_CD16_Mono': 'terminal',  
    '26_DC_pre': 'terminal', 
    '27_cDC1': 'terminal',  
    '28_cDC2': 'terminal',  
    '29_Mac' : 'terminal', 
}


mnc.obs['cell_type_stage'] = mnc.obs['cell_type'].map(ct_to_stage)


mnc.obs['tissue_cell_cat'] = mnc.obs['tissue'].astype(str) + '_' + mnc.obs['cell_type_stage'].astype(str)


mnc.write_h5ad('data/processed/mnc.h5ad')

##############################################
# --------------- Tokenize ---------------- #
##############################################

import tripso
from geneformer import ENSEMBL_DICTIONARY_FILE

var_df = pd.read_csv('data/processed/merged_adata_hvg.csv', index_col = 0)
var_df = var_df[var_df['highly_variable']]
hvg = var_df.index.tolist()

gpdb = pd.read_csv('gpdb_tf.csv')
    
all_genes = set()

for i in gpdb.columns:
    all_genes.update(gpdb[i].dropna().values)
    
all_genes.update(hvg)
all_genes = list(all_genes)

print('Number of genes', len(all_genes))

root_dir = 'tripso_reproducibility/04.5_HSC_post_qc'
os.chdir(root_dir)

print('---------- Tokenize Tomo MNC ----------')

mnc = sc.read_h5ad(os.path.join(root_dir, 'data/processed/mnc.h5ad'))
mnc_cols = list(mnc.obs.columns)

tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/mnc.h5ad'),
                          vars_to_keep = mnc_cols,
                          cov_to_encode = ['cell_type', 'source'],
                          batch_keys = 'study',
                          subsample_by = None,
                          name_tag='tf',
                          save_gp_genes_object = True,
                          calculate_hvg = False,
                          input_size = 4096,
                          use_gp_tokenizer = True,
                          gp_genes_union = all_genes, 
                          do_ensembl_conversion = False,
                          tissue = 'HSPC'
                          )


# Rename GP genes object
os.rename(os.path.join(root_dir, 'data/processed/input_h5ad/HSPC_gp_genes.h5ad'), 
          os.path.join(root_dir, 'data/processed/mnc_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/mnc'))



##################################################
# 4. Merge
##################################################

from datasets import Value

def change_ncounts_to_int(dataset):
    new_features = dataset.features.copy()
    new_features["n_counts"] = Value("int64")
    dataset = dataset.cast(new_features)
    return dataset
    

# load each tokenized dataset
cd34 = load_from_disk(os.path.join(root_dir, 'data/processed/cd34'))
cd34 = change_ncounts_to_int(cd34)

mnc = load_from_disk(os.path.join(root_dir, 'data/processed/mnc'))
mnc = change_ncounts_to_int(mnc)
      
cb = load_from_disk(os.path.join(root_dir, 'data/processed/cb'))
cb = change_ncounts_to_int(cb)
      
hsc = load_from_disk(os.path.join(root_dir, 'data/processed/sakurai_hsc'))
hsc = change_ncounts_to_int(hsc)

zeng = load_from_disk(os.path.join(root_dir, 'data/processed/zeng'))
zeng = change_ncounts_to_int(zeng)

li = load_from_disk(os.path.join(root_dir, 'data/processed/li'))
li = change_ncounts_to_int(li)

# merge
tk_data = concatenate_datasets([cd34, mnc, cb, hsc, zeng, li])
tk_data.save_to_disk(os.path.join(root_dir, 'data/processed/input_dataset'))

# sanity check
data = load_from_disk(os.path.join(root_dir, 'data/processed/input_dataset'))
print('\n\nNumber of cells', len(data), '\n\n')

# merge GP genes object
cd34_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/cd34_gp_genes.h5ad'))
mnc_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/mnc_gp_genes.h5ad'))
cb_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/cb_gp_genes.h5ad'))
hsc_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/sakurai_hsc_gp_genes.h5ad'))
zeng_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/zeng_gp_genes.h5ad'))
li_h5ad = sc.read_h5ad(os.path.join(root_dir, 'data/processed/li_gp_genes.h5ad'))

# wrangle var to match
cd34_h5ad.var = cd34_h5ad.var.drop(columns = cd34_h5ad.var.columns)
mnc_h5ad.var = mnc_h5ad.var.drop(columns = mnc_h5ad.var.columns)
cb_h5ad.var = cb_h5ad.var.drop(columns = cb_h5ad.var.columns)
hsc_h5ad.var = hsc_h5ad.var.drop(columns = hsc_h5ad.var.columns)
zeng_h5ad.var = zeng_h5ad.var.drop(columns = zeng_h5ad.var.columns)
li_h5ad.var = li_h5ad.var.drop(columns = li_h5ad.var.columns)

# rename index
cd34_h5ad.var.index.names = ['ensembl_id']
mnc_h5ad.var.index.names = ['ensembl_id']
cb_h5ad.var.index.names = ['ensembl_id']
hsc_h5ad.var.index.names = ['ensembl_id']
zeng_h5ad.var.index.names = ['ensembl_id']
li_h5ad.var.index.names = ['ensembl_id']

gp_genes = ad.concat([cd34_h5ad, 
                        mnc_h5ad,
                        cb_h5ad,
                        hsc_h5ad,
                        zeng_h5ad,
                        li_h5ad
                      ], join='outer')

# drop problematic column since we dont use obs here anyway
gp_genes.obs = gp_genes.obs.drop(columns = 'seurat_clusters')

gp_genes.write(os.path.join(root_dir, 'data/processed/joint_gp_genes.h5ad'))

###################################################
# Wrangling - avoid having NaN's in ID
# and re-encode shared varibales
###################################################

from tripso.Utils.utils import encode_labels

data = load_from_disk(os.path.join(root_dir, 'data/processed/input_dataset'))

print(data)
df = data.select_columns(['seurat_clusters', 'source', 'batch_key', 'cell_type']).to_pandas()
print(df['seurat_clusters'].unique())
print(df['seurat_clusters'].value_counts())

new_fet = data.features.copy()
new_fet['seurat_clusters'] = Value('string')
data = data.cast(new_fet)

data = data.remove_columns(["source_id", "cell_type_id", 'batch_key_id'])

data = encode_labels(data, 'source', 'source_id')
data = encode_labels(data, 'batch_key', 'batch_key_id')
data = encode_labels(data, 'cell_type', 'cell_type_id')

# add study_tissue
data = data.map(lambda x: {'tissue_study': f"{x['tissue']}_{x['study']}"})

data.save_to_disk(os.path.join(root_dir, 'data/processed/input_dataset_fixed'))
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_dataset'))
os.rename(os.path.join(root_dir, 'data/processed/input_dataset_fixed'), 
          os.path.join(root_dir, 'data/processed/input_dataset'))


