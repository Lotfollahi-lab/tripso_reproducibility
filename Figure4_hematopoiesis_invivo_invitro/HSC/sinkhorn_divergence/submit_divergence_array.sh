#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J div_rep[1-30]
#BSUB -o logs/%J_%I_div.out
#BSUB -e logs/%J_%I_div.err
#BSUB -M 20G
#BSUB -R 'select[mem>20G] rusage[mem=20G]'
#BSUB -n 2

# One (gene program, query condition) comparison per array task.
#
# Running several comparisons in one process fails with
#   simple_orc_jit.cc: allocateMappedMemory failed ... suballocation request
#   for 637
# XLA's CPU JIT mmaps an executable per distinct pair of input shapes and never
# releases it, so the failure is in mapping space, not data RAM, and raising -M
# does not help. One comparison per process means one pair of shapes compiled per
# process.
#
# Index layout: 3 gene programs x 10 conditions = 30 tasks, gene program varying
# slowest. A comparison whose CSV already exists is skipped, so the array is
# safe to resubmit.
#
# NCOND is 10, as printed by --list_conditions (submit_list_conditions.sh):
#
#   1  1_LT-HSC_FL            491
#   2  1_LT-HSC_ABM_+60y     2326
#   3  HSPC_Soluplus         4228
#   4  HSPC_UM171            1033
#   5  HSPC_SR1              1097
#   6  1_LT-HSC_CB           1366
#   7  1_LT-HSC_PBM          1013
#   8  1_LT-HSC_FBM            33   <- dropped by the < 200 cell filter
#   9  1_LT-HSC_YS              2   <- dropped by the < 200 cell filter
#  10  2_ST-HSC_ABM_29-50y   3834
#
# The 8 comparisons that pass the filter are indices 1-7 and 10: the ST-HSC one
# is appended last, so an array sized 1..8 would drop it and spend two tasks on
# the tiny ones. Tasks 8 and 9 exit in seconds.

GPS=(PI3K Hypoxia cell_token)
NCOND=10

I=$((LSB_JOBINDEX - 1))
GP=${GPS[$((I / NCOND))]}
COND=$((I % NCOND + 1))

source ~/.bashrc
module load cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# No GPU is requested on this queue, so keep JAX off the CUDA backend rather
# than letting it probe and fall back.
export JAX_PLATFORMS=cpu

echo "Task $LSB_JOBINDEX -> gp=$GP condition_index=$COND"

# Three arms, all on the same bootstrap draws so the comparison is paired:
#   none        the unscaled cost, as computed by tripso
#   mean        each of the three geometries divided by its own mean cost
#   shared_mean the x-vs-y mean cost applied to all three, which keeps the
#               three terms of the divergence commensurable
python calculate_sinkhorn_divergence_bidir_reported.py \
    --gp "$GP" \
    --condition_index "$COND" \
    --scale_cost none mean shared_mean \
    --seed 0

echo "Finished task $LSB_JOBINDEX ($GP, condition $COND)"
