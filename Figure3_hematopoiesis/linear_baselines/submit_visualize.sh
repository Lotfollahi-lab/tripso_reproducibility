#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_visualize.out # output file
#BSUB -e %J_visualize.err # error file
#BSUB -M 16G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>16G] rusage[mem=16G]' # RAM memory part 1. Default: 100MB
#BSUB -n 1 # number of cores

source ~/.bashrc
set -eo pipefail

# hardcoded: under `bsub <` the script runs from a spool copy, so $0 is useless
DIR=tripso_reproducibility/04.6_HSC_revisions/linear_baselines
cd $DIR

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
export NUMBA_CACHE_DIR=$DIR/viper/.numba_cache
export MPLCONFIGDIR=$DIR/viper/.mpl_cache
mkdir -p $NUMBA_CACHE_DIR $MPLCONFIGDIR

jupyter nbconvert --to notebook --execute --inplace visualize_linear_baselines.ipynb

echo "Finished visualize"
