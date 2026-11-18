#!/bin/bash
#BSUB -q gpu # name of the partition to run job on (options: gpu-normal, gpu-huge, gpu-cellgeni-a100)
#BSUB -gpu 'mode=shared:num=1:gmem=40G:gmodel=NVIDIAA100_SXM4_80GB' # request for exclusive access to gpu 
#BSUB -G team292 # groupname for billing
#BSUB -o %J_expimap.out # output file
#BSUB -e %J_expimap.err # error file
#BSUB -M 40G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>40G] rusage[mem=40G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

# source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate
newgrp team292
module load cellgen/conda
conda activate /software/cellgen/team292/mm58/envs/scarches-py310

cd tripso_reproducibility/05_gpfinder/REVISIONS_additional_methods/expimap

# run all 6 combinations: 2 holdout configs x 3 seeds
for holdout in TGFb TNFa; do
    for seed in 0 1 2; do
        echo "=== holdout=${holdout} seed=${seed} ==="
        python run_expimap.py --holdout "${holdout}" --seed "${seed}"
    done
done

echo "Finished expimapP"
