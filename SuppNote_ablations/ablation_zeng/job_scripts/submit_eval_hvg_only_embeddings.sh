#!/bin/bash
# HVG-only ablation, eval step 1: generate GP embeddings (03) from the Base
# model. Inference queue, 1 GPU. Run probing (submit_eval_hvg_only_probing.sh)
# AFTER this finishes.
#
# Usage: bash job_scripts/submit_eval_hvg_only_embeddings.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/hvg_only_eval"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q inference -G s10396 \
    -gpu 'mode=exclusive_process:num=1' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/embed.out" \
    -e "${LOG_DIR}/embed.err" \
    -J hvg_only_embed \
    "source ${ENV} && module load cuda-12.1.1 && \
     python ${SCRIPTS_DIR}/03_eval_embeddings.py --run hvg_only --seed 0"

echo "Submitted: hvg_only_embed (inference, 1 GPU)"
