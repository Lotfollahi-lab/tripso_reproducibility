#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -o logs/%J_list.out
#BSUB -e logs/%J_list.err
#BSUB -M 20G
#BSUB -R 'select[mem>20G] rusage[mem=20G]'
#BSUB -n 2

# Print the condition ordering that --condition_index refers to, with the cell
# count per condition, so the job array can be sized correctly.
#
# This is not cosmetic: `cond2` is `.unique()` over cell_type_by_tissue for the
# non-ABM_29-50y tissues, with '2_ST-HSC_ABM_29-50y' appended at the END, and it
# contains conditions that the < 200 cell filter drops (1_LT-HSC_FBM has 33).
# So the 8 comparisons that pass the filter are NOT the first 8 entries, and an
# array sized 1..8 would both waste tasks and miss the appended ST-HSC one.
#
# The list depends only on obs, not on the embedding values, so one gene program
# is enough.

source ~/.bashrc
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

export JAX_PLATFORMS=cpu

python calculate_sinkhorn_divergence_bidir_reported.py \
    --gp PI3K \
    --list_conditions

echo "Finished listing conditions"
