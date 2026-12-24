#!/bin/bash
# 2-GPU sweep companions to main_2gpu, so training time can be plotted vs #GPs
# at matched 2-GPU hardware. Base only, seed 0, 2 GPU.
# GP counts: 1 (1gp_GATA1_2gpu), 5 (5gp_2gpu), 20 (20gp_2gpu). 38 = main_2gpu
# (submit_train_main_2gpu.sh). All run sequentially in one allocation.
#
# Usage: bash job_scripts/submit_train_2gpu_sweep.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=2' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/main_2gpu_sweep.out" \
    -e "${LOG_DIR}/main_2gpu_sweep.err" \
    -J main_2gpu_sweep \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
for RUN in 1gp_GATA1_2gpu 5gp_2gpu 20gp_2gpu; do
    echo \"=== \${RUN} seed=0 Base (2 GPU) ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \${RUN} --seed 0 --model_type Base
done
"

echo "Submitted main_2gpu_sweep (1gp_GATA1_2gpu, 5gp_2gpu, 20gp_2gpu; Base only, 2 GPU)"
