##############################################
# AUCell pipeline, step 2 (Python): build per-program AnnData from auc_scores.csv.
#
# No train/test split (concat the whole relevant subset). aucell.R scored the
# union of relevant cells; here we split those scores into one AnnData per config,
# selecting the program column and the config's cell types. AUCell ranks genes
# within each cell, so per-cell scores are identical to per-config scoring.
##############################################

import os

import numpy as np
import pandas as pd
import anndata as ad

here = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(here, 'aucell')
prep_path = os.path.join(output_dir, 'cd34_relevant.h5ad')

CONFIGS = [
    {'name': 'jak_stat', 'program': 'JAK-STAT', 'cell_types': ['1_LT-HSC', '2_ST-HSC', '3_MPP']},
    {'name': 'ikzf1', 'program': 'GP_IKZF1', 'cell_types': ['9_LMPP', '10_CLP']},
]

# AUC scores from aucell.R: cell barcode index, one column per program
auc = pd.read_csv(os.path.join(output_dir, 'auc_scores.csv'), index_col=0)

# obs from the prepared subset (backed -> don't load X). aucell.R emits cells in
# the same order as this h5ad, so align positionally (barcodes are not unique).
obs = ad.read_h5ad(prep_path, backed='r').obs.copy()
assert len(auc) == len(obs), f'row count mismatch: {len(auc)} auc vs {len(obs)} obs'

for cfg in CONFIGS:
    program, name, cell_types = cfg['program'], cfg['name'], cfg['cell_types']
    mask = (obs['study'] == 'Isobe_CD34') & (obs['cell_type'].isin(cell_types))
    mask = mask.values

    adata_scores = ad.AnnData(
        X=np.array(auc[program].values[mask].reshape(-1, 1), dtype=np.float32),
        obs=obs[mask].copy(),
        var=pd.DataFrame(index=[program]),
    )
    out_path = os.path.join(output_dir, f'{name}_scores.h5ad')
    adata_scores.write_h5ad(out_path)
    print(f'wrote {out_path}  ({adata_scores.n_obs} cells, program {program})', flush=True)

print('Finished aucell_to_adata', flush=True)
