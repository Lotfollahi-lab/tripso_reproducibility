#!/bin/bash
# Warmup-collapse ablation. 5-GP Base model trained 75 epochs, with warmup
# (5gp_warmup75) and without warmup (5gp_nowarmup75), seed 0, on 2 GPUs.
# Both runs execute sequentially inside a single allocation.
#
# Usage: bash job_scripts/submit_train_warmup_ablation.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=2' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/warmup_ablation.out" \
    -e "${LOG_DIR}/warmup_ablation.err" \
    -J warmup_ablation \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
for RUN in 5gp_warmup75 5gp_nowarmup75; do
    echo \"=== \${RUN} seed=0 Base (75 epochs, 2 GPU) ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \${RUN} --seed 0 --model_type Base
done
"

echo "Submitted warmup_ablation (5gp_warmup75 + 5gp_nowarmup75, Base only, 2 GPU)"
