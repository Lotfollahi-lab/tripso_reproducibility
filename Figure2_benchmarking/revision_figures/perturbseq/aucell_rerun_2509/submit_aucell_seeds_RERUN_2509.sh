#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J aucell_seeds_2509[1-3]
#BSUB -o tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509/%J_%I_aucell_seed.out
#BSUB -e tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509/%J_%I_aucell_seed.err
#BSUB -M 150G
#BSUB -R "select[mem>150G] rusage[mem=150G]"
#BSUB -n 1

# AUCell at seeds 0/1/2 (array index 1/2/3). Single core: AUCell 1.28
# ignores nCores and ranks blocks serially in this process.

set -eo pipefail
SEED=$((LSB_JOBINDEX - 1))
cd tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/baselines
module load ISG/R/4.4.0
export LD_LIBRARY_PATH=/software/isg/languages/R/4.4.0/exec/lib/R/lib:$LD_LIBRARY_PATH
export R_LIBS_USER=/nfs/users/nfs_m/mm58/R/x86_64-pc-linux-gnu-library/4.4
Rscript aucell.R $SEED tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509/seed_$SEED/auc_scores_RERUN_2509.csv
echo "Finished aucell seed $SEED"
