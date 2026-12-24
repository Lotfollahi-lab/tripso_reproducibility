#!/bin/bash
# Evaluate scFM baseline GP embeddings (endometrium) — one job per model.
# Run after all embed submit_*.sh jobs have completed.
#
# Usage: bash job_scripts/submit_eval.sh [model_name]
#   model_name  optional: submit only for this model (default: all)

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# for all
# ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
# for tahoe
ENV="/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate"


ALL_MODELS=(tahoe_70m geneformer) #scgpt state

if [[ -n "$1" ]]; then
    MODELS=("$1")
else
    MODELS=("${ALL_MODELS[@]}")
fi

for MODEL in "${MODELS[@]}"; do
    bsub \
        -q normal -G team361 \
        -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 1 \
        -o "${LOG_DIR}/eval_${MODEL}.out" \
        -e "${LOG_DIR}/eval_${MODEL}.err" \
        -J "scfm_endom_eval_${MODEL}" \
        /bin/bash -c "
source ${ENV}
python ${ROOT_DIR}/eval.py --model_name ${MODEL}
"
    echo "Submitted: ${MODEL} → ${ROOT_DIR}/evaluation_metrics/${MODEL}/"
done
