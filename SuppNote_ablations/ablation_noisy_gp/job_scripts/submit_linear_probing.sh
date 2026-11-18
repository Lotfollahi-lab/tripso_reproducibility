#!/bin/bash
# Run linear probing for all GP columns × all seeds.
# Each job handles one seed, running all 11 GPs sequentially.
# CPU only, 40 GB RAM per job.
# Usage: bash job_scripts/submit_linear_probing.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/linear_probing"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

# All 11 GP columns in the noisy GPDB (clean + 9 noisy + cardiac)
GPS=(
    GP_IKZF1
    GP_IKZF1_90
    GP_IKZF1_80
    GP_IKZF1_70
    GP_IKZF1_60
    GP_IKZF1_50
    GP_IKZF1_40
    GP_IKZF1_30
    GP_IKZF1_20
    GP_IKZF1_10
    REACTOME_CARDIAC_CONDUCTION
)

submit_seed() {
    local SEED=$1

    CMD="${ACTIVATE}"
    for GP in "${GPS[@]}"; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/05_linear_probing.py --seed ${SEED} --gp ${GP}"
    done

    bsub \
        -q normal -G team361 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/noisy_gp_seed${SEED}.out" \
        -e "${LOG_DIR}/noisy_gp_seed${SEED}.err" \
        -J "lp_noisy_gp_s${SEED}" \
        "${CMD}"
    echo "Submitted: linear_probing noisy_gp seed=${SEED} (${#GPS[@]} GPs)"
}

submit_seed 0
submit_seed 1
submit_seed 2
