#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -o logs/%J_compile_sweep.out
#BSUB -e logs/%J_compile_sweep.err
#BSUB -M 4G
#BSUB -R 'select[mem>4G] rusage[mem=4G]'
#BSUB -n 1

# Concatenate the epsilon-sweep CSVs and print convergence by (epsilon, arm),
# which is the table that answers "what converges". Reads CSVs only.

source ~/.bashrc
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

for GP in PI3K Hypoxia; do
    echo "=============== $GP ==============="
    python calculate_sinkhorn_divergence_bidir_reported.py \
        --gp "$GP" \
        --output_root output_bidir_eps_sweep \
        --compile_only
done

echo "Finished compiling the epsilon sweep"
