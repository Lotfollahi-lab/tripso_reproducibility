#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_mnc_impdeg.out # output file
#BSUB -e %J_mnc_impdeg.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc

# needs tripso (calculate_gene_significance) + geneformer (symbol map) -> lightning2
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# all 10 panels (4 GPs x ery_vs_mk, RUNX1 x 3, IRF1 x 3)
python plot_importance_vs_deg.py

# single panel, e.g.:
# python plot_importance_vs_deg.py GP_RUNX1 mk_vs_gmp

echo "Finished MNC importance vs DEG"
