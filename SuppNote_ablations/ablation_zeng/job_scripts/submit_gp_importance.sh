#!/bin/bash
# Submit GP importance (ablation eval) jobs.
# Runs: main, no_irf2, no_irf1, no_gata2 (one GPU job each; seeds 0-2 sequential).
# 1 GPU, 40 GB RAM per job.
# Usage: bash job_scripts/submit_gp_importance.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/gp_importance"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

# One GPU job per model (run). The three seeds run sequentially within the job.
submit_imp() {
    local RUN=$1
    local CMD="${ACTIVATE}"
    for SEED in 0 1 2; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/04.1_gp_importance_with_random.py --run ${RUN} --seed ${SEED}"
    done
    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 2 \
        -o "${LOG_DIR}/${RUN}.out" \
        -e "${LOG_DIR}/${RUN}.err" \
        -J "gpimp_${RUN}" \
        "${CMD}"
    echo "Submitted: gp_importance ${RUN} (seeds 0-2 sequential)"
}

submit_imp main
submit_imp no_irf2
submit_imp no_irf1
submit_imp no_gata2
