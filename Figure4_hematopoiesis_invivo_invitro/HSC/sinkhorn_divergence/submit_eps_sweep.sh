#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J div_eps[1-20]
#BSUB -o logs/%J_%I_eps.out
#BSUB -e logs/%J_%I_eps.err
#BSUB -M 20G
#BSUB -R 'select[mem>20G] rusage[mem=20G]'
#BSUB -n 2

# Epsilon sweep for the two gene programs that do not converge at 1e-3 on the
# rescaled arms: PI3K and Hypoxia. cell_token is left out -- it converges on both
# rescaled arms.
#
# Both epsilons run inside each task rather than as separate tasks. That is free:
# epsilon goes into PointCloud's children (`_epsilon_init`) and is therefore
# traced, so extra values add no XLA compilation. Only `scale_cost` is static
# aux_data, which is why the arms, not the epsilons, are what must be kept few
# per process.
#
# Index layout: 2 gene programs x 10 conditions = 20 tasks, gene program varying
# slowest. Conditions 8 and 9 (FBM 33 cells, YS 2 cells) exit in seconds on the
# < 200 cell filter; see submit_divergence_array.sh for the full listing.
#
# A separate --output_root is required, not cosmetic: the resume check keys on
# the per-comparison filename, which carries no epsilon, so writing into
# output_bidir_reported would skip every comparison as "already computed".

GPS=(PI3K Hypoxia)
NCOND=10

I=$((LSB_JOBINDEX - 1))
GP=${GPS[$((I / NCOND))]}
COND=$((I % NCOND + 1))

source ~/.bashrc
module load cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

export JAX_PLATFORMS=cpu

echo "Task $LSB_JOBINDEX -> gp=$GP condition_index=$COND"

# `none` is kept as a control. The unscaled cost has mean ~60-80, so even 1e-2
# is ~1e-4 of the typical cost and is very unlikely to converge; it shows whether
# raising epsilon alone, without rescaling, is enough.
python calculate_sinkhorn_divergence_bidir_reported.py \
    --gp "$GP" \
    --condition_index "$COND" \
    --scale_cost none mean shared_mean \
    --epsilons 5e-3 1e-2 \
    --output_root output_bidir_eps_sweep \
    --seed 0

echo "Finished task $LSB_JOBINDEX ($GP, condition $COND)"
