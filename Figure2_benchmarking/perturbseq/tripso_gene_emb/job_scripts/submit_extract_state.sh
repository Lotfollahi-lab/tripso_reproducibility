#!/bin/bash
# Extract STATE gene embeddings (both raw ESM-2 and learned projections).
# Requires GPU for the forward pass through gene_embedding_layer.
# Output: gene_embeddings/raw/state.h5
#   /raw_embeddings     (n_genes, 5120)  ESM-2 vectors
#   /learned_embeddings (n_genes, 512)   after STATE encoder projection
#
# Usage: bash job_scripts/submit_extract_state.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/extract"
mkdir -p "${LOG_DIR}"

EXTRACT_SCRIPT="${ROOT_DIR}/scripts/extract_state_gene_emb.py"
CHECKPOINT="${ROOT_DIR}/models/state/SE-600M/se600m_epoch16.ckpt"
PROTEIN_EMBEDS="${ROOT_DIR}/models/state/SE-600M/protein_embeddings.pt"
OUTPUT_H5="${ROOT_DIR}/gene_embeddings/raw/state.h5"
ENV="/software/cellgen/team292/mm58/venvs/state_2026/bin/activate"

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
    -o "${LOG_DIR}/extract_state.out" \
    -e "${LOG_DIR}/extract_state.err" \
    -J extract_state \
    /bin/bash -c "
source ${ENV}
module load cuda-12.1.1
python ${EXTRACT_SCRIPT} \
    --checkpoint     ${CHECKPOINT} \
    --protein_embeds ${PROTEIN_EMBEDS} \
    --output         ${OUTPUT_H5} \
    --device         cuda
"

echo "Submitted STATE extraction → ${OUTPUT_H5}"
