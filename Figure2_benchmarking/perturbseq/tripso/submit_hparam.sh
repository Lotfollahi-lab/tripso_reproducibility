#!/bin/bash
#BSUB -q gpu-lotfollahi # name of the partition to run job on (options: gpu-normal, gpu-lotfollahi)
#BSUB -gpu 'mode=exclusive_process:num=1' # request for exclusive access to gpu ; 'mode=shared:num=1:gmem=20G'
#BSUB -G team292 # groupname for billing
#BSUB -o %J_train.out # output file
#BSUB -e %J_train.err # error file
#BSUB -M 30G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>30G] rusage[mem=30G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# run main script
python run_1/run_gplearner.py --output_dir "output_base" --depth 2 --gp_latent_size 256 --n_epochs 20
python run_2/run_gplearner.py --output_dir "output_base" --depth 2 --gp_latent_size 256 --n_epochs 20
python run_3/run_gplearner.py --output_dir "output_base" --depth 2 --gp_latent_size 256 --n_epochs 20

echo "Finished pert_128"
