#!/bin/bash
#BSUB -q basement # name of the partition to run job on (options: gpu-normal, gpu-huge, gpu-cellgeni-a100)
#BSUB -G team292 # groupname for billing
#BSUB -o %J_spectra_2.out # output file
#BSUB -e %J_spectra_2.err # error file
#BSUB -M 100G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>100G] rusage[mem=100G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate

# run main script
python seed_2/run_spectra_recover_tgfb.py

echo "Finished spectra_TGFb2"
