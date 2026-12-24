#!/bin/bash
# Run kNN + logistic regression evaluation — one job per embedding type.
# Run after all training jobs have completed (all output_global/embeddings/ exist).
#
# Usage: bash job_scripts/submit_eval.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

EMB_NAMES=(
    # "random_update_emb"
    # "geneformer"
    # "scgpt"
    # "tahoe_70m"
    # "tahoe_1b"
    # "state_raw"
    # "state_learned"
    # "geneformer_h512"
    # "tahoe_70m_h512"
    "geneformer_h512_update_emb"
    "tahoe_70m_h512_update_emb"

)

for EMB in "${EMB_NAMES[@]}"; do
    bsub \
        -q normal -G team361 \
        -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
        -o "${LOG_DIR}/eval_${EMB}.out" \
        -e "${LOG_DIR}/eval_${EMB}.err" \
        -J "eval_${EMB}" \
        /bin/bash -c "
source ${ENV}
python ${ROOT_DIR}/eval.py --emb_names ${EMB}
"
    echo "Submitted: ${EMB}"
done

echo "All evaluation jobs submitted → ${ROOT_DIR}/evaluation_metrics/"
