#!/bin/bash
# Batch 2: no_freeze (seeds 0-2) + no_gata2_irf1 (seeds 0-2) = 12 runs.
# All runs execute sequentially inside a single 4-GPU allocation.
# Usage: bash job_scripts/submit_train_batch2.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=4' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/batch2.out" \
    -e "${LOG_DIR}/batch2.err" \
    -J batch2 \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

run() {
    local RUN=\$1 SEED=\$2
    echo \"=== \${RUN} seed=\${SEED} Base ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Base
    echo \"=== \${RUN} seed=\${SEED} Global ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Global
}

run no_freeze     0
run no_freeze     1
run no_freeze     2
run no_gata2_irf1 0
run no_gata2_irf1 1
run no_gata2_irf1 2
"

echo "Submitted batch2 (12 runs sequential on 4 GPUs)"
