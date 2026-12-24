#!/bin/bash
#BSUB -q normal
#BSUB -o %J_module_auc.out # output file
#BSUB -e %J_module_auc.err # error file
#BSUB -M 200G  # RAM: loads the ~19 GB log-normalised AnnData + module scoring
#BSUB -R 'select[mem>200G] rusage[mem=200G] span[hosts=1]'
#BSUB -n 4

# activate environment
source ~/.bashrc
newgrp team292
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

cd tripso_reproducibility/05_gpfinder/REVISIONS_additional_methods

python calc_module_score_auc_gpfinder_cnmf.py

echo "Finished module-score AUC (GPfinder vs cNMF)"
