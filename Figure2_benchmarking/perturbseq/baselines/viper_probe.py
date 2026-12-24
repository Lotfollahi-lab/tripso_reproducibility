##############################################
# VIPER baseline - step 4: linear probing on the ssGSEA metacell split
#
# Reuses probe() from rescore_ssgsea_metacell_split.py (ssgsea_rerun_2509/)
# unchanged (train -> test, kNN k=30 and scaled logistic regression, pathway +
# top-k gene tasks), so VIPER and ssGSEA are evaluated with identical logic on an
# identical split. Only the output directory is redirected. Outputs carry the
# _RERUN_2509 suffix.
##############################################

import os
import sys

import anndata as ad

sys.path.insert(0, 'tripso_reproducibility/'
                   '02_benchmarking_revision_figures/perturbseq/ssgsea_rerun_2509')
import rescore_ssgsea_metacell_split as rs

root_dir = 'tripso_reproducibility/02.1_benchmarking_repeat/perturbseq'
viper_dir = os.path.join(root_dir, 'baselines', 'viper')

rs.EVAL_DIR = os.path.join(root_dir, 'evaluation_metrics', 'viper_rerun_2509')


def main():
    os.makedirs(rs.EVAL_DIR, exist_ok=True)
    train = ad.read_h5ad(os.path.join(viper_dir, f'train_latent{rs.SUFFIX}.h5ad'))
    test = ad.read_h5ad(os.path.join(viper_dir, f'test_latent{rs.SUFFIX}.h5ad'))
    print(f'{train.n_obs} train / {test.n_obs} test metacells')
    rs.probe(train, test)


if __name__ == '__main__':
    main()
