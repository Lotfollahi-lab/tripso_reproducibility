#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -o logs/%J_plot.out
#BSUB -e logs/%J_plot.err
#BSUB -M 8G
#BSUB -R 'select[mem>8G] rusage[mem=8G]'
#BSUB -n 1

# Reads the compiled CSVs only -- no embeddings, no OT, no JAX.

source ~/.bashrc
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# --gps          : the epsilon = 1e-3 grid (gene program x arm), 3 GPs
# --sweep_gps    : the two sweep grids (PI3K and Hypoxia, see submit_eps_sweep.sh)
python plot_three_modes.py \
    --gps PI3K Hypoxia cell_token \
    --sweep_gps PI3K Hypoxia \
    --sweep_epsilons 1e-3 5e-3 1e-2 \
    --relative_epsilons 0.05 0.02 0.01

echo "Finished plotting the three modes"
