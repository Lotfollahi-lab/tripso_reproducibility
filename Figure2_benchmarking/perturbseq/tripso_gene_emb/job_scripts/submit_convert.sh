#!/bin/bash
# Convert all extracted HDF5 gene embeddings to Tripso .pt format.
# Run this after all submit_extract_*.sh jobs have completed.
#
# Outputs in gene_embeddings/tripso/:
#   scgpt.pt          (20275, 512)
#   tahoe_70m.pt      (20275, <dim>)
#   tahoe_1b.pt       (20275, <dim>)
#   state_raw.pt      (20275, 5120)
#   state_learned.pt  (20275, 512)
#
# Usage: bash job_scripts/submit_convert.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/extract"
mkdir -p "${LOG_DIR}"

CONVERT_SCRIPT="${ROOT_DIR}/scripts/convert_to_tripso_emb.py"
RAW_DIR="${ROOT_DIR}/gene_embeddings/raw"
OUT_DIR="${ROOT_DIR}/gene_embeddings/tripso"
ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q normal -G team361 \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 2 \
    -o "${LOG_DIR}/convert_emb.out" \
    -e "${LOG_DIR}/convert_emb.err" \
    -J convert_emb \
    /bin/bash -c "
source ${ENV}

echo '--- scGPT ---'
python ${CONVERT_SCRIPT} \
    --h5_path       ${RAW_DIR}/scgpt.h5 \
    --output        ${OUT_DIR}/scgpt.pt \
    --embedding_key embeddings

echo '--- Tahoe 70m ---'
python ${CONVERT_SCRIPT} \
    --h5_path       ${RAW_DIR}/tahoe_x1_70m_gene_embeddings.h5 \
    --output        ${OUT_DIR}/tahoe_70m.pt \
    --embedding_key embeddings

echo '--- Tahoe 1b ---'
python ${CONVERT_SCRIPT} \
    --h5_path       ${RAW_DIR}/tahoe_x1_1b_gene_embeddings.h5 \
    --output        ${OUT_DIR}/tahoe_1b.pt \
    --embedding_key embeddings

echo '--- STATE raw (ESM-2) ---'
python ${CONVERT_SCRIPT} \
    --h5_path       ${RAW_DIR}/state.h5 \
    --output        ${OUT_DIR}/state_raw.pt \
    --embedding_key raw_embeddings

echo '--- STATE learned ---'
python ${CONVERT_SCRIPT} \
    --h5_path       ${RAW_DIR}/state.h5 \
    --output        ${OUT_DIR}/state_learned.pt \
    --embedding_key learned_embeddings

echo 'All conversions complete.'
"

echo "Submitted conversion job → ${OUT_DIR}"
