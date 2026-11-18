#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_ssgsea.out # output file
#BSUB -e %J_ssgsea.err # error file
#BSUB -M 100G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>100G] rusage[mem=100G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores (ssGSEA is CPU bound; scored in parallel over metacells)

# activate conda environment
source ~/.bashrc

source /software/cellgen/team292/mm58/venvs/aucell_env/bin/activate

# run main script
python ssgsea.py

echo "Finished ssgsea"
