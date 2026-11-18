#!/bin/bash
# gpMean baseline: Tahoe-x1 (70m, "from tutorial") GP cell embeddings (AverageNonZero)
# for the endometrium (heca) dataset, written as HuggingFace datasets mirroring the
# FM-baseline layout (embeddings/train_set, embeddings/test_set).
#
# This is the expression-aware Tahoe extraction (real tahoe_x1 ComposerTX + expression
# values), the analogue of runs/scgpt_gp and runs/state_gp. Output: runs/tahoe_from_tuto.
#
# Split + all passthrough metadata are taken verbatim (joined on `idx` == heca
# obs_names) from the geneformer scFM baseline run's embeddings.
#
# Usage: bash job_scripts/submit_tahoe_from_tuto.sh
#        SMOKE=1 bash job_scripts/submit_tahoe_from_tuto.sh   # 256 cells/split (run first!)
#        SPLITS="test" bash job_scripts/submit_tahoe_from_tuto.sh   # only test split

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate"

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/tahoe_gp_cell_embeddings.py"
TAHOE_ROOT="/software/cellgen/team292/mm58/tahoe-x1"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
# Tahoe-x1 70m weights: reuse the HF cache populated by the gene-embedding ablation.
HF_CACHE="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/job_scripts/hf_cache"
# 14 GP columns (incl. Trail); only WNT/TGFb are used downstream, the rest are harmless.
GPDB="${ROOT_DIR}/gpdb_progeny_200.csv"
# heca.h5ad: var index = gene symbols, with an `ensembl_id` column (Tahoe-x1 vocab
# namespace). obs_names == embeddings `idx`.
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/endometrium/data/processed/heca.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/tahoe_from_tuto"

# Downstream (scIB) pools train+test, so compute BOTH by default.
SPLITS="${SPLITS:-train test}"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="endom_tahoe_from_tuto"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="endom_tahoe_from_tuto_smoke"
    MEM="40G"
fi

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
    -o "${LOG_DIR}/%J_${JOB_TAG}.out" \
    -e "${LOG_DIR}/%J_${JOB_TAG}.err" \
    -J "${JOB_TAG}" \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export HF_HUB_CACHE=${HF_CACHE}
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python ${SCRIPT} \
    --tahoe-root ${TAHOE_ROOT} \
    --tripso-root ${TRIPSO_ROOT} \
    --hf-repo-id tahoebio/Tahoe-x1 \
    --hf-model-size 70m \
    --gp-database ${GPDB} \
    --gene-id-key ensembl_id \
    --gene-symbol-key gene_symbols \
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --attn-impl torch \
    --chunk-size 8192 \
    --batch-size 16 \
    --num-workers 4 \
    --splits ${SPLITS} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
