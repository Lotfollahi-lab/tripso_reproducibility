#!/bin/bash
# Batch 1: main run, seeds 0-2 (3 jobs: Base then Global sequentially per seed).
# Each job runs on 4 GPUs, 40 GB RAM.
# Usage: bash job_scripts/submit_train_batch1.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

ACTIVATE="source ${ENV} && module load cuda-12.1.1"

submit_run() {
    local RUN=$1
    local SEED=$2
    local CMD="${ACTIVATE} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Global"

    bsub \
        -q training-parallel \
        -G s10396 \
        -gpu 'mode=exclusive_process:num=4' \
        -M 40G \
        -R 'select[mem>40G] rusage[mem=40G]' \
        -m 'farm-gpu0304' \
        -n 4 \
        -o "${LOG_DIR}/${RUN}_seed${SEED}_base_global.out" \
        -e "${LOG_DIR}/${RUN}_seed${SEED}_base_global.err" \
        -J "${RUN}_s${SEED}" \
        "${CMD}"

    echo "Submitted: ${RUN} seed=${SEED}"
}

submit_run main 0
submit_run main 1
submit_run main 2
