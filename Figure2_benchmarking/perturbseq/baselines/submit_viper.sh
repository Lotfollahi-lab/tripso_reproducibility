#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_viper.out # output file
#BSUB -e %J_viper.err # error file
#BSUB -M 100G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>100G] rusage[mem=100G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

source ~/.bashrc
set -eo pipefail

# hardcoded: under `bsub <` the script runs from a spool copy, so $0 is useless
cd tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/baselines

# --- Step 1: export the ssGSEA metacells (Python) ---
source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate
python viper_pseudobulk.py

# --- Step 2: VIPER + PROGENy (R) ---
# run R in a subshell so its module env doesn't leak into the python step
(
  module load ISG/R/4.4.0
  export LD_LIBRARY_PATH=/software/isg/languages/R/4.4.0/exec/lib/R/lib:$LD_LIBRARY_PATH
  export R_LIBS_USER=/nfs/users/nfs_m/mm58/R/x86_64-pc-linux-gnu-library/4.4
  Rscript viper.R
)

# split (viper_split.py) + linear probing (viper_probe.py) run in
# submit_viper_probe.sh, on the ssgsea_rerun_2509 metacell split

echo "Finished viper"
