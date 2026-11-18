#!/bin/bash
#BSUB -q gpu
#BSUB -gpu 'mode=shared:num=1:gmem=40G:gmodel=NVIDIAA100_SXM4_80GB'
#BSUB -G team361
#BSUB -o %J_expimap.out
#BSUB -e %J_expimap.err
#BSUB -M 80G
#BSUB -R 'select[mem>80G] rusage[mem=80G]'
#BSUB -n 4

module load cuda-12.1.1
module load cellgen/conda
conda activate /software/cellgen/team292/mm58/envs/scarches-py310

python run_expimap.py
python output_qc.py

echo "Finished expimap"
