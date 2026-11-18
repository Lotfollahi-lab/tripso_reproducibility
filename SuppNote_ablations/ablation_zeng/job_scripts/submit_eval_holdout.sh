#!/bin/bash
# Generate embeddings for the 3 cell-holdout runs (seed 0 each).
# Each run evaluates on the FULL 'main' dataset (eval_tokenization='main').
# 1 GPU, 40 GB RAM per job. Requires the Global checkpoint per run.
# Usage: bash job_scripts/submit_eval_holdout.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/eval_embed"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

submit_eval() {
    local RUN=$1
    local SEED=$2
    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
        -o "${LOG_DIR}/${RUN}_seed${SEED}.out" \
        -e "${LOG_DIR}/${RUN}_seed${SEED}.err" \
        -J "embed_${RUN}_s${SEED}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED}"
    echo "Submitted: embed ${RUN} seed=${SEED}"
}

# submit_eval no_hca_bm     0
submit_eval no_granja2019 0
submit_eval no_mep        0
