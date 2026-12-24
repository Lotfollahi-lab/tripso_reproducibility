#!/bin/bash
# Generate GP embeddings from the Lite base model, seeds 0-2.
# Requires: Lite base checkpoint in each runs/lite/seed_{s}/output_base/.
# 1 GPU, 40 GB RAM per job (mirrors job_scripts/submit_eval_embed.sh).
# Usage: bash scripts_lite/job_scripts/submit_eval_embed_lite.sh

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/eval_embed_lite"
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
        "${ACTIVATE} && python ${SCRIPTS_DIR}/03_eval_embeddings_lite.py --run ${RUN} --seed ${SEED}"
    echo "Submitted: embed ${RUN} seed=${SEED}"
}

# Full-GP baseline (seeds 0-2), commented out:
# submit_eval lite 0
# submit_eval lite 1
# submit_eval lite 2

# GP-count runs (seed 0 each):
submit_eval lite_1gp_TAL1  0
submit_eval lite_1gp_HOXA9 0
submit_eval lite_1gp_MEIS1 0
submit_eval lite_1gp_GATA1 0
submit_eval lite_1gp_IKZF1 0
submit_eval lite_5gp  0
submit_eval lite_20gp 0
