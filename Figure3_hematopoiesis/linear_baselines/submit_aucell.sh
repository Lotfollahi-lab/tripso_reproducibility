#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_aucell.out # output file
#BSUB -e %J_aucell.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 16 # number of cores (AUCell_buildRankings uses these)

source ~/.bashrc

# --- Step 0: prepare the subset matrix for R (Python, aucell_env) ---
source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate
# python aucell_prep.py

# --- Step 1: AUCell scoring (R) ---
# run R in a subshell so its module env doesn't leak into the python step
(
  module load ISG/R/4.4.0
  export LD_LIBRARY_PATH=/software/isg/languages/R/4.4.0/exec/lib/R/lib:$LD_LIBRARY_PATH
  export R_LIBS_USER=/nfs/users/nfs_m/mm58/R/x86_64-pc-linux-gnu-library/4.4
  Rscript aucell.R
)

# --- Step 2: build per-program AnnData (Python, aucell_env) ---
source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate
python aucell_to_adata.py

echo "Finished aucell"
