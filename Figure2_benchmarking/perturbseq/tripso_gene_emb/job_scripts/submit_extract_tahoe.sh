#!/bin/bash
# Extract Tahoe-x1 gene embeddings for both 70m and 1b model sizes.
# No GPU needed — static embedding weights are read from the model.
# Models are downloaded automatically from HuggingFace.
# Outputs: gene_embeddings/raw/tahoe_x1_70m_gene_embeddings.h5
#          gene_embeddings/raw/tahoe_x1_1b_gene_embeddings.h5
#
# Usage: bash job_scripts/submit_extract_tahoe.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/extract"
mkdir -p "${LOG_DIR}"

EXTRACT_SCRIPT="${ROOT_DIR}/scripts/extract_tahoe_gene_emb.py"
OUT_DIR="${ROOT_DIR}/gene_embeddings/raw"
ENV="/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate"

bsub \
    -q normal -G team361 \
    -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
    -o "${LOG_DIR}/extract_tahoe.out" \
    -e "${LOG_DIR}/extract_tahoe.err" \
    -J extract_tahoe \
    /bin/bash -c "
source ${ENV}
python ${EXTRACT_SCRIPT} \
    --model_sizes 70m 1b \
    --out_dir     ${OUT_DIR}
"

echo "Submitted Tahoe extraction (70m + 1b) → ${OUT_DIR}"
