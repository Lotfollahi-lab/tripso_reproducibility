#!/bin/bash
# Train noisy-GP ablation models: seeds 0-2 (Base only).
# Each job runs on 4 GPUs, 40 GB RAM.
# Prerequisites: tokenization must be complete before submitting.
# Usage: bash job_scripts/submit_train.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

ACTIVATE="source ${ENV} && module load cuda-12.1.1"

submit_seed() {
    local SEED=$1
    local CMD="${ACTIVATE} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --seed ${SEED}"

    bsub \
        -q training-parallel \
        -G s10396 \
        -gpu 'mode=exclusive_process:num=4' \
        -M 40G \
        -R 'select[mem>40G] rusage[mem=40G]' \
        -m 'farm-gpu0304' \
        -n 4 \
        -o "${LOG_DIR}/noisy_gp_seed${SEED}_base.out" \
        -e "${LOG_DIR}/noisy_gp_seed${SEED}_base.err" \
        -J "noisy_gp_s${SEED}" \
        "${CMD}"

    echo "Submitted: noisy_gp seed=${SEED}"
}

submit_seed 0
submit_seed 1
submit_seed 2
