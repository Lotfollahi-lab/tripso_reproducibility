#!/bin/bash
#BSUB -q basement
#BSUB -G team361
#BSUB -o %J_spectra.out
#BSUB -e %J_spectra.err
#BSUB -M 300G
#BSUB -R 'select[mem>300G] rusage[mem=300G]'
#BSUB -n 4

source ~/.bashrc
module load cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate

python run_spectra.py

echo "Finished spectra"
