#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_mnc_deg.out # output file
#BSUB -e %J_mnc_deg.err # error file
#BSUB -M 100G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>100G] rusage[mem=100G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc

# pydeseq2 + decoupler live in spectra_env, not lightning2
source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate

# all 7 contrasts (ery_vs_mk, mk_vs_mono, mk_vs_gmp, memp_vs_gmp,
#                 mono_vs_cdc, pdc_vs_cdc, pdc_vs_mono)
python pseudobulk_deg_mnc.py

# single contrast, e.g.:
# python pseudobulk_deg_mnc.py memp_vs_gmp

echo "Finished MNC pseudobulk DEG"
