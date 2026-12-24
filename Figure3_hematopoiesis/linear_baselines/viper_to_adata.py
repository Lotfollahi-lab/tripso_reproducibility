##############################################
# VIPER baseline for HSC GP-activity scoring - step 3: per-program AnnData.
#
# Same structure as aucell_to_adata.py (no train/test split). viper.R scored the
# entire-dataset metacells once; here each config keeps its program column and
# the metacells of its own cell types. Output format matches ssgsea/*_scores.h5ad
# (one row per metacell, obs = donor/tissue/cell_type/n_cells, score in .X).
##############################################

import os

import numpy as np
import pandas as pd
import anndata as ad

here = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(here, 'viper')

CONFIGS = [
    {'name': 'jak_stat', 'program': 'JAK-STAT', 'cell_types': ['1_LT-HSC', '2_ST-HSC', '3_MPP']},
    {'name': 'ikzf1', 'program': 'GP_IKZF1', 'cell_types': ['9_LMPP', '10_CLP']},
]

scores = pd.read_csv(os.path.join(output_dir, 'viper_scores.csv'), index_col=0)
obs = ad.read_h5ad(os.path.join(output_dir, 'metacells_clr_mean.h5ad'), backed='r').obs.copy()
assert list(scores.index) == list(obs.index), 'VIPER score order does not match metacells'

for cfg in CONFIGS:
    program, name, cell_types = cfg['program'], cfg['name'], cfg['cell_types']
    mask = obs['cell_type'].isin(cell_types).values

    adata_scores = ad.AnnData(
        X=np.array(scores[program].values[mask].reshape(-1, 1), dtype=np.float32),
        obs=obs[mask].copy(),
        var=pd.DataFrame(index=[program]),
    )
    out_path = os.path.join(output_dir, f'{name}_scores.h5ad')
    adata_scores.write_h5ad(out_path)
    print(f'wrote {out_path}  ({adata_scores.n_obs} metacells, program {program})', flush=True)

print('Finished viper_to_adata', flush=True)
