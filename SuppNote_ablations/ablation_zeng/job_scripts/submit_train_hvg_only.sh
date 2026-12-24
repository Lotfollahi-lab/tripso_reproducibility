#!/bin/bash
# HVG-only ablation: train the Base model, seed 0, on 2 GPUs.
# Requires tokenize_hvg_only to have completed first.
#
# Usage: bash job_scripts/submit_train_hvg_only.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=2' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/hvg_only_base.out" \
    -e "${LOG_DIR}/hvg_only_base.err" \
    -J hvg_only \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
echo '=== hvg_only seed=0 Base (2 GPU) ==='
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run hvg_only --seed 0 --model_type Base
"

echo "Submitted hvg_only (seed 0, Base only, 2 GPU)"
