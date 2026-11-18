#!/bin/bash
# Preprocess the T-cell cell-level h5ads (filter + concat).
# Submit from this directory:  bsub < submit_cpu.sh
# NOTE: the raw files are enormous; if staging all at once this needs a big-mem host.
# For a download-and-filter loop instead, see data/README_download.txt.
#BSUB -q normal
#BSUB -G team292            # groupname for billing
#BSUB -o logs/preprocess/%J_pp.out
#BSUB -e logs/preprocess/%J_pp.err
#BSUB -M 200G              # RAM
#BSUB -R 'select[mem>200G] rusage[mem=200G]'
#BSUB -n 4                 # cores

source ~/.bashrc
source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate

cd tripso_reproducibility/11.2_zhu_tcells
mkdir -p logs/preprocess

python 00_preprocessing.py

echo "Finished preprocessing zhu_tcells"
