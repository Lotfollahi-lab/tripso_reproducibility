#!/bin/bash
# Generate scGPT GP cell embeddings for the Jiang perturb-seq dataset and write them
# out as HuggingFace datasets mirroring the tripso FM-baseline layout
# (embeddings/train_set, embeddings/test_set).
#
# Zero-shot: for each gene program, averages scGPT's per-gene contextual embeddings
# over the GP genes present in each cell (AverageNonZero baseline). The train/test
# split and all passthrough metadata are taken verbatim (joined on `idx`) from an
# existing tripso geneformer run.
#
# Usage: bash job_scripts/submit_scgpt_gp.sh
#        SMOKE=1 bash job_scripts/submit_scgpt_gp.sh   # 256 cells/split, quick check

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scgpt_2026/bin/activate"

SCRIPT="${ROOT_DIR}/../../shared/scfm_wrappers/scgpt_gp_cell_embeddings.py"
SCGPT_ROOT="/software/cellgen/team292/mm58/scGPT"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
SCGPT_MODEL_DIR="/lustre/scratch126/cellgen/lotfollahi/hk11/scGPT_models/scGPT_human"
GPDB="${ROOT_DIR}/gpdb_progeny_tnfa_tgfb.csv"
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad"
SPLIT_EMB_DIR="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/runs/geneformer/seed_0/output_global/embeddings"
OUT_DIR="${ROOT_DIR}/runs/scgpt_gp"

# Optional smoke test: process only a handful of cells per split.
MAX_CELLS_FLAG=""
JOB_TAG="scgpt_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="scgpt_gp_smoke"
fi

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
    -o "${LOG_DIR}/${JOB_TAG}.out" \
    -e "${LOG_DIR}/${JOB_TAG}.err" \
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

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
