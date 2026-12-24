#!/bin/bash
# Submit embedding generation jobs for all (run, seed) pairs.
# Requires: Global model checkpoint present in each run dir.
# 1 GPU, 40 GB RAM per job.
# Usage: bash job_scripts/submit_eval_embed.sh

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

# # main
# submit_eval main 0
# submit_eval main 1
# submit_eval main 2

# # no_hvg
# submit_eval no_hvg 0

# # no_freeze
# submit_eval no_freeze 0
# submit_eval no_freeze 1
# submit_eval no_freeze 2

# # no_warmup
# submit_eval no_warmup 0

# # 1gp variants
# submit_eval 1gp_TAL1  0
# submit_eval 1gp_HOXA9 0
# submit_eval 1gp_MEIS1 0
# submit_eval 1gp_GATA1 0
# submit_eval 1gp_IKZF1 0

# # multi-GP
# submit_eval 5gp  0
# submit_eval 20gp 0
# submit_eval 30gp 0

# # no_gata2_irf1
# submit_eval no_gata2_irf1 0
# submit_eval no_gata2_irf1 1
# submit_eval no_gata2_irf1 2

# # GP-removal variants
# submit_eval no_irf2  0
# submit_eval no_irf1  0
# submit_eval no_gata2 0

# GP-removal variants
submit_eval no_irf2  1
submit_eval no_irf1  1
submit_eval no_gata2 1

submit_eval no_irf2  2
submit_eval no_irf1  2
submit_eval no_gata2 2
