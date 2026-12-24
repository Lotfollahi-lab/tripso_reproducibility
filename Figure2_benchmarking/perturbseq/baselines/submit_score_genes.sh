#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_score.out # output file
#BSUB -e %J_score.err # error file
#BSUB -M 150G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>150G] rusage[mem=150G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# run main script
python scanpy_score_genes.py

echo "Finished sc"
