#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_ssgsea_min10.out # output file
#BSUB -e %J_ssgsea_min10.err # error file
#BSUB -M 100G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>100G] rusage[mem=100G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores (ssGSEA is CPU bound; scored in parallel over metacells)

source ~/.bashrc
set -eo pipefail

# hardcoded: under `bsub <` the script runs from a spool copy, so $0 is useless
cd tripso_reproducibility/04.6_HSC_revisions/linear_baselines

source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate
export NUMBA_CACHE_DIR=$PWD/ssgsea_min10/.numba_cache
mkdir -p $NUMBA_CACHE_DIR

# same as submit_ssgsea.sh, but drop metacells with < 10 cells (as VIPER does)
python ssgsea.py --min-cells 10 --output-dir ssgsea_min10

echo "Finished ssgsea_min10"
