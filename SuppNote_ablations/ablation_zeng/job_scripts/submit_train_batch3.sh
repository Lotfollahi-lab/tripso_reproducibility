#!/bin/bash
# Batch 3: single-seed ablations — no_hvg, no_warmup, no_irf2, no_irf1, no_gata2 = 10 runs.
# All runs execute sequentially inside a single 4-GPU allocation.
# Usage: bash job_scripts/submit_train_batch3.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=4' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -m 'farm-gpu0304' \
    -o "${LOG_DIR}/batch3_repeats.out" \
    -e "${LOG_DIR}/batch3_repeats.err" \
    -J batch3 \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

run() {
    local RUN=\$1 SEED=\$2
    echo \"=== \${RUN} seed=\${SEED} Base ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Base
    echo \"=== \${RUN} seed=\${SEED} Global ===\"
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Global
}

# run no_hvg    0
# run no_warmup 0
# run no_irf2   0
# run no_irf1   0
# run no_gata2  0

run no_irf2   1
run no_irf1   1
run no_gata2  1

run no_irf2   2
run no_irf1   2
run no_gata2  2

"

echo "Submitted batch3 (10 runs sequential on 4 GPUs)"
