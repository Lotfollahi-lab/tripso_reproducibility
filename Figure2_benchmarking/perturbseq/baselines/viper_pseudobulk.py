##############################################
# VIPER baseline - step 1: export the ssGSEA metacells
#
# VIPER is scored on exactly the pseudobulks ssgsea.py builds, so the two
# baselines are directly comparable: per-gene CLR across all cells, then the
# mean per {cell_type}_{target_pathway}_{Batch_info}_{sample_ID}_{gene}
# metacell. We import the ssgsea.py parser rather than re-implementing it.
#
# ssgsea.py never saves the pseudobulk matrix (only the scores), so here we
# write it out (dense, metacells x genes) for viper.R. The *unscaled* CLR means
# are saved so the file is reusable; the per-gene z-score is applied in R.
##############################################

import os

import numpy as np
import pandas as pd
import anndata as ad

from ssgsea import JiangMetacellExpression, GROUP_COLUMNS, root_dir

output_dir = os.path.join(root_dir, 'baselines', 'viper')


def main():
    os.makedirs(output_dir, exist_ok=True)
    input_file = os.path.join(root_dir, 'data', 'Jiang.h5ad')

    expr = JiangMetacellExpression(input_file, GROUP_COLUMNS)
    expr.load()
    metacells = expr.metacells                                 # genes x metacells

    # one obs row per metacell, recovered exactly as in ssgsea.py
    cell_group = expr.group_labels
    obs = ad.read_h5ad(input_file, backed='r').obs
    cell_group = cell_group.reindex(obs.index)
    obs_meta = obs.groupby(cell_group, observed=True)[GROUP_COLUMNS].first()
    obs_meta['n_cells'] = cell_group.value_counts()
    obs_meta = obs_meta.reindex(metacells.columns)
    obs_meta.index.name = None                                 # store index as obs/_index

    var = pd.DataFrame(index=pd.Index(metacells.index.astype(str), name=None))

    adata = ad.AnnData(
        X=np.ascontiguousarray(metacells.values.T, dtype=np.float32),
        obs=obs_meta,
        var=var,
    )
    print(f'{adata.n_obs} metacells x {adata.n_vars} genes; '
          f'cells per metacell: median {int(obs_meta["n_cells"].median())}, '
          f'min {int(obs_meta["n_cells"].min())}')

    adata.write_h5ad(os.path.join(output_dir, 'metacells_clr_mean.h5ad'))


if __name__ == '__main__':
    main()
