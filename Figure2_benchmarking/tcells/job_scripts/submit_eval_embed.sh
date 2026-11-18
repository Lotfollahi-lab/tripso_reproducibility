#!/bin/bash
# Generate tripso embeddings (train/val/test) of the `main` run for the seeds in SEEDS.
# seed 0 defines the canonical split.
# Usage: bash job_scripts/submit_eval_embed.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/eval_embed"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

SEEDS=(0) # 1 2 

for SEED in "${SEEDS[@]}"; do
    bsub \
        -q training-parallel -G s10396 \
        -gpu 'mode=shared:num=1:gmem=40000' \
        -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
        -o "${LOG_DIR}/%J_main_seed${SEED}.out" \
        -e "${LOG_DIR}/%J_main_seed${SEED}.err" \
        -J "zhu_embed_s${SEED}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/04_eval_embeddings.py --run main --seed ${SEED}"
    echo "Submitted: zhu_embed main seed=${SEED}"
done

# -q inference -G s10396 \
# -q gpu -G team361 \