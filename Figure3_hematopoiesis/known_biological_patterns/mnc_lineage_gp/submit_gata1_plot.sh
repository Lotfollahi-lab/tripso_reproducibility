#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_gata1_impdeg.out # output file
#BSUB -e %J_gata1_impdeg.err # error file
#BSUB -M 8G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>8G] rusage[mem=8G]' # RAM memory part 1. Default: 100MB
#BSUB -n 1 # number of cores

# activate conda environment
source ~/.bashrc

# pure matplotlib: reads the table plot_importance_vs_deg.py already wrote, so no
# tripso / geneformer import. lightning2 just for pandas + scipy + adjustText.
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

cd tripso_reproducibility/04.6_HSC_revisions/mnc_lineage_gp

python plot_gata1_importance_vs_deg_labelled.py

echo "Finished GATA1 importance vs DEG panel"
