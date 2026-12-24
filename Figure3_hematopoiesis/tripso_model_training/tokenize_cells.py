# =======================================================
# Load gene sets
# =======================================================

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import os
import shutil
from datasets import load_from_disk, concatenate_datasets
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

# =======================================================
print('---------- Tokenize Tomo MNC ----------')
# =======================================================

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



# =======================================================
print('---------- Tokenize Tomo CD34 ----------')
# =======================================================

cd34 = sc.read_h5ad(os.path.join(root_dir, 'data/processed/cd34.h5ad'))
cd34_cols = list(cd34.obs.columns)

tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/cd34.h5ad'),
                          vars_to_keep = cd34_cols,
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
          os.path.join(root_dir, 'data/processed/cd34_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/cd34'))


# =======================================================
print('---------- Tokenize CB ----------')
# =======================================================

cb = sc.read_h5ad(os.path.join(root_dir, 'data/processed/cb.h5ad'))
cb_cols = list(cb.obs.columns)

tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/cb.h5ad'),
                          vars_to_keep = cb_cols,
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


# Rename GP genes object
os.rename(os.path.join(root_dir, 'data/processed/input_h5ad/HSPC_gp_genes.h5ad'), 
          os.path.join(root_dir, 'data/processed/cb_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

# Rename tokenized data
os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/cb'))



# =======================================================
print('---------- Tokenize HSC in vitro ----------')
# =======================================================

hsc = sc.read_h5ad(os.path.join(root_dir, 'data/processed/sakurai_hsc.h5ad'))
hsc_cols = list(hsc.obs.columns)

tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/sakurai_hsc.h5ad'),
                          vars_to_keep = hsc_cols,
                          cov_to_encode = ['source', 'cell_type'],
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


# Rename GP genes object
os.rename(os.path.join(root_dir, 'data/processed/input_h5ad/HSPC_gp_genes.h5ad'), 
          os.path.join(root_dir, 'data/processed/sakurai_hsc_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

# Rename tokenized data
os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/sakurai_hsc'))

# =======================================================
print('---------- Tokenize Zeng ----------')
# =======================================================

zeng = sc.read_h5ad(os.path.join(root_dir, 'data/processed/zeng.h5ad'))
zeng_cols = list(zeng.obs.columns)


tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/zeng.h5ad'),
                          vars_to_keep = zeng_cols,
                          cov_to_encode = ['source', 'cell_type'],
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


# Rename GP genes object
os.rename(os.path.join(root_dir, 'data/processed/input_h5ad/HSPC_gp_genes.h5ad'), 
          os.path.join(root_dir, 'data/processed/zeng_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

# Rename tokenized data
os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/zeng'))



# =======================================================
print('---------- Tokenize li ----------')
# =======================================================

li = sc.read_h5ad(os.path.join(root_dir, 'data/processed/li.h5ad'))
li_cols = list(li.obs.columns)

print('li obs', li.obs.head())
print('li var', li.var.head())

tripso.pp_and_tokenize(root_dir=root_dir,
                          adata_path = os.path.join(root_dir, 'data/processed/li.h5ad'),
                          vars_to_keep = li_cols,
                          cov_to_encode = ['source', 'cell_type'],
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


# Rename GP genes object
os.rename(os.path.join(root_dir, 'data/processed/input_h5ad/HSPC_gp_genes.h5ad'), 
          os.path.join(root_dir, 'data/processed/li_gp_genes.h5ad'))

# delete input_h5ad directory
shutil.rmtree(os.path.join(root_dir, 'data/processed/input_h5ad'))

# Rename tokenized data
os.rename(os.path.join(root_dir, 'data/processed/input_dataset'), 
          os.path.join(root_dir, 'data/processed/li'))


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


