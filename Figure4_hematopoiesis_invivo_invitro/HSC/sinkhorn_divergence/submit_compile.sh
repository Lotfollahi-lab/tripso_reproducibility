#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -o logs/%J_compile.out
#BSUB -e logs/%J_compile.err
#BSUB -M 4G
#BSUB -R 'select[mem>4G] rusage[mem=4G]'
#BSUB -n 1

# Concatenate the per-comparison CSVs the array wrote into one table per gene
# program, and print the convergence rate of each arm. Reads CSVs only -- no OT,
# no embeddings, no JAX.

source ~/.bashrc
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

for GP in PI3K Hypoxia cell_token; do
    echo "=============== $GP ==============="
    python calculate_sinkhorn_divergence_bidir_reported.py \
        --gp "$GP" \
        --compile_only
done

echo "Finished compiling Sinkhorn divergence tables"
