#!/bin/bash
#BSUB -q normal # name of the partition to run job on (options: gpu-normal, gpu-huge, gpu-cellgeni-a100)
#BSUB -G team292 # groupname for billing
#BSUB -o %J_rds.out # output file
#BSUB -e %J_rds.err # error file
#BSUB -M 80G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>80G] rusage[mem=80G]' # RAM memory part 1. Default: 100MB
#BSUB -n 1 # number of cores

# activate conda environment
source ~/.bashrc

newgrp team292
module load cellgen/conda
module load ISG/R/4.4.0
export LD_LIBRARY_PATH=/software/isg/languages/R/4.4.0/exec/lib/R/lib:$LD_LIBRARY_PATH
export R_LIBS_USER=/nfs/users/nfs_m/mm58/R/x86_64-pc-linux-gnu-library/4.4

source /software/cellgen/team292/mm58/venvs/dca_env/bin/activate

# run file conversion
Rscript convert_to_h5ad.R

echo "Finished rds"
