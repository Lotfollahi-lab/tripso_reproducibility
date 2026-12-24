#!/bin/bash
# Generate GP embeddings from the Base model for all three seeds.
# Requires: Base model checkpoint present for each seed.
# 1 GPU, 40 GB RAM per job.
# Usage: bash job_scripts/submit_eval_embed.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/eval_embed"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

submit_embed() {
    local SEED=$1
    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
        -o "${LOG_DIR}/noisy_gp_seed${SEED}.out" \
        -e "${LOG_DIR}/noisy_gp_seed${SEED}.err" \
        -J "embed_noisy_gp_s${SEED}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/03_eval_embeddings.py --seed ${SEED}"
    echo "Submitted: embed noisy_gp seed=${SEED}"
}

submit_embed 0
submit_embed 1
submit_embed 2
