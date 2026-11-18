#!/bin/bash
# gpMean baseline: Tahoe-x1 (70m, "from tutorial") GP cell embeddings (AverageNonZero)
# for TAHOE.
# Split + metadata taken verbatim from the TAHOE global tripso run
# (TAHOE_global_model/embeddings), joined on `idx` (== h5ad obs_names).
#
# FULL TRANSCRIPTOME: expression is read from `tahoe_subset_moa147_dmso_10pct.h5ad`
# (3,772,166 x 62,710 raw counts), not `tahoe_gp_genes.h5ad` (the 5,394-gene union over the
# 17 GPs); results go to runs/tahoe_from_tuto_fullgex.
#
# Why: library size is a whole-cell property, so normalising within the GP union is wrong --
# the same reason evaluation_metrics/scgraph/run_scgraph_tahoe.py uses the full file. Measured
# on 2,000 shared cells, the GP-union file gives 3.17x smaller library sizes (718 vs 2,278
# counts) and 4.76x shorter model input (280 vs 1,334 genes/cell). Because these models emit
# CONTEXTUAL per-gene embeddings, a cell truncated to GP genes changes every embedding, not
# just the per-cell scale. Same cells, same row order, obs_names == embeddings `idx`.
#
# Usage: bash job_scripts/submit_tahoe_fullgex.sh
#        SMOKE=1 bash job_scripts/submit_tahoe_fullgex.sh   # 256 cells/split (run this first!)

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate"

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/tahoe_gp_cell_embeddings.py"
TAHOE_ROOT="/software/cellgen/team292/mm58/tahoe-x1"
TRIPSO_ROOT="/nfs/team361/mm58/RENAMING/tripso"
# Tahoe-x1 weights: reuse the HF cache populated by the gene-embedding ablation.
HF_CACHE="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/job_scripts/hf_cache"
GPDB="${ROOT_DIR}/gpdb_tahoe.csv"
# Full-transcriptome raw-count AnnData (62,710 genes). var_names are numeric IDs, with
# `gene_symbol` and `ensembl_id` var columns. obs_names == embeddings `idx`.
H5AD="/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/tahoe_subset_moa147_dmso_10pct.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/TAHOE_global_model/embeddings"
OUT_DIR="${ROOT_DIR}/runs/tahoe_from_tuto_fullgex"

# TAHOE is ~3.77M cells. The writer streams each chunk straight to disk
# (see shared/scfm_wrappers/_jiang_stream.py), so peak RAM is one chunk regardless of cell
# count; ~120 GB is ample headroom for the model + chunk I/O. Run SMOKE=1 first.
MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="tahoe_tahoe_from_tuto_fullgex"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="tahoe_tahoe_from_tuto_fullgex_smoke"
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
export HF_HUB_OFFLINE=1   # all Tahoe-x1 70m files are pre-cached; no network needed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation
python ${SCRIPT} \
    --tahoe-root ${TAHOE_ROOT} \
    --tripso-root ${TRIPSO_ROOT} \
    --hf-repo-id tahoebio/Tahoe-x1 \
    --hf-model-size 70m \
    --gp-database ${GPDB} \
    --gene-id-key ensembl_id \
    --gene-symbol-key gene_symbol \
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --attn-impl torch \
    --chunk-size 8192 \
    --batch-size 16 \
    --num-workers 4 \
    --splits ${SPLITS:-test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
