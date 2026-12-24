#!/bin/bash
# GP-GP correlation matrix for the Lite base model, seeds 0-2.
# CPU only, 40 GB RAM per job (mirrors job_scripts/submit_gp_corr.sh).
# Usage: bash scripts_lite/job_scripts/submit_gp_corr_lite.sh

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/gp_corr_lite"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

submit_corr() {
    local SEED=$1
    bsub \
        -q normal -G team292 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/lite_seed${SEED}.out" \
        -e "${LOG_DIR}/lite_seed${SEED}.err" \
        -J "gpcorr_lite_s${SEED}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/06_gp_corr_matrix_lite.py --run lite --seed ${SEED}"
    echo "Submitted: gp_corr lite seed=${SEED}"
}

submit_corr 0
submit_corr 1
submit_corr 2
