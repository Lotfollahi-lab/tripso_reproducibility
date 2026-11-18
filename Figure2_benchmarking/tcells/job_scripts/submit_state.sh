#!/bin/bash
# gpMean baseline: STATE (SE-600M) GP cell embeddings (AverageNonZero) for Zhu T-cells.
# Split + metadata taken verbatim from the zhu geneformer gpMean run (test set only).
# Usage: bash job_scripts/submit_state.sh
#        SMOKE=1 bash job_scripts/submit_state.sh   # 256 cells/split

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/state_2026/bin/activate"

SCRIPT="${ROOT_DIR}/baselines/gpmean/state_gp_cell_embeddings.py"
STATE_ROOT="/software/cellgen/team292/mm58/state"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
MODEL_FOLDER="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/models/state/SE-600M"
GPDB="${ROOT_DIR}/gpdb_zhu_tcells.csv"
H5AD="${ROOT_DIR}/data/processed/zhu_tcells.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/state_gp"

MAX_CELLS_FLAG=""
JOB_TAG="zhu_state_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="zhu_state_gp_smoke"
fi

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 300G -R 'select[mem>300G] rusage[mem=300G]' -n 4 \
    -o "${LOG_DIR}/%J_${JOB_TAG}.out" \
    -e "${LOG_DIR}/%J_${JOB_TAG}.err" \
    -J "${JOB_TAG}" \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${SCRIPT} \
    --state-root ${STATE_ROOT} \
    --tripso-root ${TRIPSO_ROOT} \
    --model-folder ${MODEL_FOLDER} \
    --gp-database ${GPDB} \
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --chunk-size 8192 \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/test_set"

# 