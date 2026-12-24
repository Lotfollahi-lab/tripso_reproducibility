#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_deg.out # output file
#BSUB -e %J_deg.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate

# run main script
python deg_hsc.py
# python deg_dc.py
# python deg_large_pre_b.py
# python deg_hsc_in_vitro.py

echo "Finished deg"
