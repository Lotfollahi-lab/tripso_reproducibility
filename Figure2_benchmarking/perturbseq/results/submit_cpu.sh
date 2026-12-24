#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_knn.out # output file
#BSUB -e %J_knn.err # error file
#BSUB -M 30G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>30G] rusage[mem=30G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# run main script
# python eval_knn.py
# python eval_knn_cell.py
# python eval_deepgsea.py
python simple_baseline.py

echo "Finished knn"
