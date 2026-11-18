#!/bin/bash
# Generate Geneformer scFM baseline GP embeddings (endometrium).
# Zero-shot: averages Geneformer gene embeddings per gene program.
#
# Usage: bash job_scripts/submit_geneformer.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q gpu -G team361 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/geneformer.out" \
    -e "${LOG_DIR}/geneformer.err" \
    -J scfm_endom_geneformer \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${ROOT_DIR}/run_baseline.py --model_name geneformer --batch_size 128
"

echo "Submitted geneformer baseline → ${ROOT_DIR}/runs/geneformer/"
