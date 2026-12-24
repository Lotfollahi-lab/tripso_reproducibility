#!/bin/bash
# Batch 4: GP count ablations — 1gp x5, 5gp, 20gp, 30gp = 16 runs.
# Usage: bash job_scripts/submit_train_batch4.sh
# All 16 runs execute sequentially inside a single 4-GPU allocation.

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q training-parallel -G s10396 \
    -gpu 'mode=exclusive_process:num=4' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/batch4.out" \
    -e "${LOG_DIR}/batch4.err" \
    -J batch4 \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

run() {
    local RUN=\$1 SEED=\$2
    echo \"=== \${RUN} seed=\${SEED} Base ===\"
    NCCL_P2P_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Base
    echo \"=== \${RUN} seed=\${SEED} Global ===\"
    NCCL_P2P_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run \"\${RUN}\" --seed \"\${SEED}\" --model_type Global
}

run 1gp_TAL1  0
run 1gp_HOXA9 0
run 1gp_MEIS1 0
run 1gp_GATA1 0
run 1gp_IKZF1 0
run 5gp       0
run 20gp      0
run 30gp      0
"

echo "Submitted batch4 (16 runs sequential on 4 GPUs)"
