##############################################
# VIPER baseline - step 3: build AnnData + train/val/test split
#
# Assembles the per-metacell VIPER scores from viper.R into the same output
# format as the ssGSEA baseline (one row per metacell, scores in .X,
# *_latent.h5ad).
#
# Split: the random 80/10/10 metacell split used for the ssGSEA probe
# (ssgsea_rerun_2509/metacell_split_RERUN_2509.csv), so both baselines are
# probed on an identical metacell partition.
##############################################

import os

import numpy as np
import pandas as pd
import anndata as ad

root_dir = 'tripso_reproducibility/02.1_benchmarking_repeat/perturbseq'
output_dir = os.path.join(root_dir, 'baselines', 'viper')
split_path = ('tripso_reproducibility/'
              '02_benchmarking_revision_figures/perturbseq/ssgsea_rerun_2509/'
              'metacell_split_RERUN_2509.csv')

PROGRAMS = ['TNFa', 'TGFb']
SUFFIX = '_RERUN_2509'


def main():
    scores = pd.read_csv(os.path.join(output_dir, 'viper_scores.csv'), index_col=0)
    obs = ad.read_h5ad(os.path.join(output_dir, 'metacells_clr_mean.h5ad'), backed='r').obs.copy()
    assert list(scores.index) == list(obs.index), 'VIPER score order does not match metacells'

    split = pd.read_csv(split_path, index_col='metacell')
    assert split.index.is_unique and set(split.index) == set(obs.index), \
        'VIPER metacells do not match the ssGSEA split'
    split = split.reindex(obs.index)
    for col in ['target_pathway', 'gene', 'cell_type']:
        assert (split[col].astype(str) == obs[col].astype(str)).all(), f'{col} mismatch'
    obs['split'] = pd.Categorical(split['split'], categories=['train', 'val', 'test'])

    adata_scores = ad.AnnData(
        X=np.array(scores[PROGRAMS].values, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=PROGRAMS),
    )
    print(pd.crosstab(obs['split'], obs['target_pathway']))

    for s in ['train', 'val', 'test']:
        adata_scores[(obs['split'] == s).values].write_h5ad(
            os.path.join(output_dir, f'{s}_latent{SUFFIX}.h5ad'))


if __name__ == '__main__':
    main()
