#!/bin/bash
# Submit GP-GP correlation matrix jobs for main (seeds 0-2) and no_freeze (seeds 0-2).
# CPU only, 40 GB RAM per job.
# Usage: bash job_scripts/submit_gp_corr.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/gp_corr"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

submit_corr() {
    local RUN=$1
    local SEED=$2
    bsub \
        -q normal -G team292 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/${RUN}_seed${SEED}.out" \
        -e "${LOG_DIR}/${RUN}_seed${SEED}.err" \
        -J "gpcorr_${RUN}_s${SEED}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/06_gp_corr_matrix.py --run ${RUN} --seed ${SEED}"
    echo "Submitted: gp_corr ${RUN} seed=${SEED}"
}

submit_corr main     0
submit_corr main     1
submit_corr main     2
submit_corr no_freeze 0
submit_corr no_freeze 1
submit_corr no_freeze 2
