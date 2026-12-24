#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_cluster.out # output file
#BSUB -e %J_cluster.err # error file
#BSUB -M 200G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>200G] rusage[mem=200G]' # RAM memory part 1. Default: 100MB
#BSUB -n 1 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# run main script
# python run_prepare_and_tokenize.py
python run_1/run_clustering.py
python run_2_global/run_clustering.py

echo "Finished skin"
