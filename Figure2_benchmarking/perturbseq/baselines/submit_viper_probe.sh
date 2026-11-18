#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_viper_probe.out # output file
#BSUB -e %J_viper_probe.err # error file
#BSUB -M 8G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>8G] rusage[mem=8G]' # RAM memory part 1. Default: 100MB
#BSUB -n 1 # number of cores

# needs viper/viper_scores.csv + viper/metacells_clr_mean.h5ad from submit_viper.sh

source ~/.bashrc
set -eo pipefail

# hardcoded: under `bsub <` the script runs from a spool copy, so $0 is useless
DIR=tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/baselines
cd $DIR

# --- Step 3: build AnnData + train/val/test split (Python) ---
source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate
python viper_split.py
deactivate

# --- Step 4: linear probing (same probe() as the ssGSEA metacell probe) ---
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
export NUMBA_CACHE_DIR=$DIR/viper/.numba_cache
export MPLCONFIGDIR=$DIR/viper/.mpl_cache
mkdir -p $NUMBA_CACHE_DIR $MPLCONFIGDIR
python viper_probe.py

echo "Finished viper probe"
