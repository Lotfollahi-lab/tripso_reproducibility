##############################################
# scanpy score_genes baseline for HSC GP-activity scoring.
#
#   * input is the HSC CD34 atlas (cd34.h5ad, all study=='Isobe_CD34'),
#   * each gene program is scored ONLY within its own relevant cell types,
#   * no train/test split (concat the whole relevant subset),
#   * gene sets / var_names are ENSEMBL ids.
#
# One output AnnData per config: score_genes/{name}_scores.h5ad, with the single
# program score in .X and the full obs preserved (cell_type, tissue, donor, ...).
##############################################

import os

import numpy as np
import pandas as pd
import scanpy as sc

here = os.path.dirname(os.path.abspath(__file__))
adata_path = os.path.join(here, 'data', 'cd34.h5ad')
gpdb_path = os.path.join(here, 'gpdb_jakstat_ikzf1.csv')
output_dir = os.path.join(here, 'score_genes')

# each program scored only in its own relevant cell types (study is all Isobe_CD34)
CONFIGS = [
    {'name': 'jak_stat', 'program': 'JAK-STAT', 'cell_types': ['1_LT-HSC', '2_ST-HSC', '3_MPP']},
    {'name': 'ikzf1', 'program': 'GP_IKZF1', 'cell_types': ['9_LMPP', '10_CLP']},
]

os.makedirs(output_dir, exist_ok=True)
gpdb = pd.read_csv(gpdb_path)

for cfg in CONFIGS:
    program, name, cell_types = cfg['program'], cfg['name'], cfg['cell_types']
    print(f'=== score_genes | {program} in {cell_types} ===', flush=True)

    adata = sc.read_h5ad(adata_path)
    adata = adata[
        (adata.obs['study'] == 'Isobe_CD34') & (adata.obs['cell_type'].isin(cell_types))
    ].copy()

    # raw counts in .X -> library-size normalize + log1p, then score on .X
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    gene_list = gpdb[program].dropna().tolist()
    present = [g for g in gene_list if g in adata.var_names]
    print(f'{program}: {len(present)}/{len(gene_list)} genes present in var_names', flush=True)
    sc.tl.score_genes(adata, gene_list=gene_list, score_name=program, use_raw=False)

    adata_scores = sc.AnnData(
        X=np.array(adata.obs[[program]].values, dtype=np.float32),
        obs=adata.obs,
        var=pd.DataFrame(index=[program]),
    )
    out_path = os.path.join(output_dir, f'{name}_scores.h5ad')
    adata_scores.write_h5ad(out_path)
    print(f'wrote {out_path}  ({adata_scores.n_obs} cells)', flush=True)

print('Finished score_genes', flush=True)
