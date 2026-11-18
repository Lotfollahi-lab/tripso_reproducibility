#!/bin/bash
# gpMean baseline: scGPT GP cell embeddings (AverageNonZero) for Zhu T-cells.
# Split + metadata taken verbatim from the zhu geneformer gpMean run (test set only).
# Usage: bash job_scripts/submit_scgpt.sh
#        SMOKE=1 bash job_scripts/submit_scgpt.sh   # 256 cells/split

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scgpt_2026/bin/activate"

SCRIPT="${ROOT_DIR}/baselines/gpmean/scgpt_gp_cell_embeddings.py"
SCGPT_ROOT="/software/cellgen/team292/mm58/scGPT"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
SCGPT_MODEL_DIR="/lustre/scratch126/cellgen/lotfollahi/hk11/scGPT_models/scGPT_human"
GPDB="${ROOT_DIR}/gpdb_zhu_tcells.csv"
H5AD="${ROOT_DIR}/data/processed/zhu_tcells.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/scgpt_gp"

MAX_CELLS_FLAG=""
JOB_TAG="zhu_scgpt_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="zhu_scgpt_gp_smoke"
fi

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
    -o "${LOG_DIR}/%J_${JOB_TAG}.out" \
    -e "${LOG_DIR}/%J_${JOB_TAG}.err" \
    -J "${JOB_TAG}" \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${SCRIPT} \
    --dataset-name jiang \
    --scgpt-root ${SCGPT_ROOT} \
    --tripso-root ${TRIPSO_ROOT} \
    --load-model ${SCGPT_MODEL_DIR} \
    --gp-database ${GPDB} \
    --h5ad ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --data-is-raw \
    --chunk-size 8192 \
    --emb-batch-size 32 \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/test_set"
