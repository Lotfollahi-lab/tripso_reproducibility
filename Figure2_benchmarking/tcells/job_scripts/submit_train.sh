#!/bin/bash
# Train the T-cell tripso model (Base then Global) for seeds 0,1,2.
# One GPU job per seed; Base then Global chained in-job.
# Usage: bash job_scripts/submit_train.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

SEEDS=(0) # 1 2 

for SEED in "${SEEDS[@]}"; do
    CMD="${ACTIVATE} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/03_train.py --run main --seed ${SEED} --model_type Base && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/03_train.py --run main --seed ${SEED} --model_type Global"

    bsub \
        -q training-parallel -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
        -o "${LOG_DIR}/%J_main_seed${SEED}.out" \
        -e "${LOG_DIR}/%J_main_seed${SEED}.err" \
        -J "zhu_train_s${SEED}" \
        "${CMD}"
    echo "Submitted: zhu_train main seed=${SEED}"
done
