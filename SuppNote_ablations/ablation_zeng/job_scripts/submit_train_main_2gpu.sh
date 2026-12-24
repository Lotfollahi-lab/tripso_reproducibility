#!/bin/bash
# 2-GPU run of the main model (main_2gpu), Base only, seed 0.
# For a head-to-head training-time (sec/epoch) comparison with tripso-lite,
# which also runs Base-only on 2 GPUs. Same architecture/data as 'main'; only
# the GPU count differs (2 here vs 4 for 'main').
#
# Usage: bash job_scripts/submit_train_main_2gpu.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=2' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/main_2gpu_base.out" \
    -e "${LOG_DIR}/main_2gpu_base.err" \
    -J main_2gpu \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
echo '=== main_2gpu seed=0 Base (2 GPU) ==='
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run main_2gpu --seed 0 --model_type Base
"

echo "Submitted main_2gpu (seed 0, Base only, 2 GPU)"
