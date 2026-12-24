#!/bin/bash
# gpMean baseline: Tahoe-x1 (70m, "from tutorial") GP cell embeddings (AverageNonZero)
# for Zhu T-cells. Split + metadata taken verbatim from the zhu geneformer gpMean run
# (test set only). Uses the full tahoe_x1 ComposerTX model (-> runs/tahoe_from_tuto).
# Usage: bash job_scripts/submit_tahoe.sh
#        SMOKE=1 bash job_scripts/submit_tahoe.sh   # 256 cells/split

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate"

SCRIPT="${ROOT_DIR}/baselines/gpmean/tahoe_gp_cell_embeddings.py"
TAHOE_ROOT="/software/cellgen/team292/mm58/tahoe-x1"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
# Tahoe-x1 weights: reuse the HF cache populated by the gene-embedding ablation.
HF_CACHE="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/job_scripts/hf_cache"
GPDB="${ROOT_DIR}/gpdb_zhu_tcells.csv"
H5AD="${ROOT_DIR}/data/processed/zhu_tcells.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/tahoe_from_tuto"

MAX_CELLS_FLAG=""
JOB_TAG="zhu_tahoe_from_tuto"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="zhu_tahoe_from_tuto_smoke"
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
export HF_HUB_CACHE=${HF_CACHE}
export HF_HUB_OFFLINE=1   # all Tahoe-x1 70m files are pre-cached; no network needed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation
python ${SCRIPT} \
    --tahoe-root ${TAHOE_ROOT} \
    --tripso-root ${TRIPSO_ROOT} \
    --hf-repo-id tahoebio/Tahoe-x1 \
    --hf-model-size 70m \
    --gp-database ${GPDB} \
    --gene-id-key ensembl_id \
    --gene-symbol-key gene_name \
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --attn-impl torch \
    --chunk-size 8192 \
    --batch-size 16 \
    --num-workers 4 \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/test_set"
