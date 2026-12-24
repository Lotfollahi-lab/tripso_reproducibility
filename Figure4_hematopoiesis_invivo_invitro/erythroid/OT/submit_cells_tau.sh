#!/bin/bash
#BSUB -q normal
#BSUB -G team292 # groupname for billing
#BSUB -o %J_ot_cells.out # output file
#BSUB -e %J_ot_cells.err # error file
#BSUB -M 80G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>80G] rusage[mem=80G]' # RAM memory part 1. Default: 100MB
#BSUB -n 8 # number of cores

# CPU only. The cell-level plan is the big object here: at --num_cells 1000 it is
# roughly 9000 in vivo x 6000 in vitro, i.e. ~54M entries (~220MB) for the plan and
# the same again for the cost matrix, so 80G is comfortable.

source ~/.bashrc
module load  cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# ---------------------------------------------------------------- part 1: n=1000
# Centroid-level OT at num_cells=1000, epsilon=1e-3, scale_cost=mean. epsilon=1e-3
# is not expected to converge here. At centroid level the plan is 9 x 6 no matter
# how many cells are sampled, so num_cells only moves the 15 centroids.
python run_mapping_viz.py \
    --epsilon 1e-3 \
    --output_dir "viz_by_cell_type_epsilon_1e-3_n1000_scale_mean" \
    --threshold 1e-9 \
    --load_train True \
    --num_cells 1000 \
    --scale_cost mean

# ------------------------------------------------------------- part 2: tau sweep
# tau is the knob that decides whether the mapping is allowed to be less than 1:1.
# At tau -> 1 the plan is balanced: all 9 in vivo stages must export their full
# 1/9 share and all 6 in vitro stages must import their full 1/6 share, which
# forces a many-to-many spread no matter what the biology says. Lowering tau lets
# mass be destroyed, so a stage with no counterpart can drop out.
# Run at the cell level, at epsilon=1e-2.
for TAU in 0.999 0.99 0.95 0.9 0.8 0.5; do
    echo "=============== cells, tau=$TAU, epsilon=1e-2, n=500 ==============="
    python run_mapping_cells.py \
        --epsilon 1e-2 \
        --tau $TAU \
        --output_dir "cells_epsilon_1e-2_tau_${TAU}_n500" \
        --load_train True \
        --num_cells 500 \
        --scale_cost mean
done

# --------------------------------------------------- part 3: cell level at n=1000
# The two most informative tau values at full depth, to check the label-mass
# matrix is stable in the number of cells sampled.
for TAU in 0.999 0.9; do
    echo "=============== cells, tau=$TAU, epsilon=1e-2, n=1000 ==============="
    python run_mapping_cells.py \
        --epsilon 1e-2 \
        --tau $TAU \
        --output_dir "cells_epsilon_1e-2_tau_${TAU}_n1000" \
        --load_train True \
        --num_cells 1000 \
        --scale_cost mean
done

echo "Finished cell-level OT + tau sweep"
