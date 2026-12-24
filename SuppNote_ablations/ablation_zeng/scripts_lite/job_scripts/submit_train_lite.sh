#!/bin/bash
# Train the Tripso Lite base model (base only), seeds 0-2.
# Each job runs on 4 GPUs, 40 GB RAM (mirrors job_scripts/submit_train_batch1.sh).
# Usage: bash scripts_lite/job_scripts/submit_train_lite.sh

# ROOT_DIR = 10_ablation_zeng (this file is at scripts_lite/job_scripts/)
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/train_lite"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

submit_run() {
    local SEED=$1
    local CMD="${ACTIVATE} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train_lite.py --run lite --seed ${SEED}"

    bsub \
        -q training-parallel \
        -G s10396 \
        -gpu 'mode=exclusive_process:num=2' \
        -M 40G \
        -R 'select[mem>40G] rusage[mem=40G]' \
        -m 'farm-gpu0304' \
        -n 4 \
        -o "${LOG_DIR}/lite_seed${SEED}_base.out" \
        -e "${LOG_DIR}/lite_seed${SEED}_base.err" \
        -J "lite_s${SEED}" \
        "${CMD}"

    echo "Submitted: lite seed=${SEED}"
}

submit_run 0
submit_run 1
submit_run 2
