#!/bin/bash
# Generate State (SE-600M) GP cell embeddings for the endometrium dataset and write
# them out as HuggingFace datasets mirroring the FM-baseline layout
# (embeddings/train_set, embeddings/test_set).
#
# Zero-shot: for each gene program, averages State's per-gene embeddings over the GP
# genes present (and expressed) in each cell's sentence (AverageNonZero baseline). The
# train/test split and all passthrough metadata (idx, celltype, lineage, Binary Stage,
# ...) are taken verbatim (joined on `idx` == heca obs_names) from the existing
# geneformer scFM baseline run (runs/geneformer/embeddings).
#
# Usage: bash job_scripts/submit_state_gp.sh
#        SMOKE=1 bash job_scripts/submit_state_gp.sh   # 256 cells/split, quick check

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/state_2026/bin/activate"

SCRIPT="${ROOT_DIR}/model_custom_scripts/state/state_gp_cell_embeddings.py"
STATE_ROOT="/software/cellgen/team292/mm58/state"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
MODEL_FOLDER="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/models/state/SE-600M"
GPDB="${ROOT_DIR}/gpdb_progeny_200.csv"
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/endometrium/data/processed/heca.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/state_gp"

# Optional smoke test: process only a handful of cells per split.
MAX_CELLS_FLAG=""
JOB_TAG="state_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="state_gp_smoke"
fi

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 200G -R 'select[mem>200G] rusage[mem=200G]' -n 4 \
    -o "${LOG_DIR}/${JOB_TAG}_${LSB_JOBID}.out" \
    -e "${LOG_DIR}/${JOB_TAG}_${LSB_JOBID}.err" \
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

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
