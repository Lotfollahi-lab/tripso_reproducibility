#!/bin/bash
# gpMean baseline: scFoundation GP cell embeddings (AverageNonZero) for TAHOE.
# Split + metadata taken verbatim from the TAHOE global tripso run
# (TAHOE_global_model/embeddings), joined on `idx` (== h5ad obs_names).
#
# Zero-shot: for each gene program, averages scFoundation's per-gene ENCODER embeddings
# over the GP genes expressed in each cell. scFoundation's encoder only ever sees a
# cell's NONZERO genes (gatherData packs them), so the average is intrinsically over
# expressed GP genes -- matching AverageNonZero exactly.
#
# Notes
#   * Runs in the scfoundation_2026 venv: tripso_env_2026 + `local_attention`, which
#     scFoundation's performer encoder imports (see model/pretrainmodels/performer.py).
#   * Model code: /software/cellgen/team292/mm58/scFoundation (biomap-research/scFoundation).
#     Panel: OS_scRNA_gene_index.19264.tsv. Checkpoint: the shared copy at CKPT below,
#     key='cell'.
#   * EXPRESSION INPUT -- full transcriptome, not the GP-gene subset. We read
#     `tahoe_subset_moa147_dmso_10pct.h5ad` (3,772,166 x 62,710 raw counts), the same file
#     evaluation_metrics/scgraph/run_scgraph_tahoe.py uses, rather than
#     `tahoe_gp_genes.h5ad`, which holds only the 5,394-gene union over the 17 GPs:
#     normalising within that union is wrong because library size is a whole-cell
#     property. On 2,000 shared cells the GP-union file gives 3.17x smaller
#     library sizes (718 vs 2,278 counts) and 4.76x shorter encoder sequences (280 vs 1,334
#     panel genes/cell). Both matter here -- scFoundation consumes library size EXPLICITLY
#     as its log10(count) S token, AND its per-gene embeddings are contextual, so feeding
#     it a cell truncated to GP genes changes every embedding, not just the scale.
#     The two files are the same cells in the same row order, obs_names == the
#     embeddings' `idx`, and 19,151 of the 19,264 panel genes are covered (vs 3,764 from
#     the GP-gene file). Raw integer counts, so --pre-normalized F, and the row sum is the
#     true library size (no --total-count-key needed).
#     The scGPT / STATE / Tahoe-x1 gpMean baselines use the same full matrix
#     (submit_{scgpt,state,tahoe}_fullgex.sh -> runs/*_fullgex). There is no
#     runs/scfoundation_gp_fullgex: runs/scfoundation_gp already IS the full-transcriptome
#     extraction, and evaluation_metrics/scgraph/run_scgraph_tahoe.py registers it
#     alongside the three *_fullgex dirs.
#   * var_names in this h5ad are numeric IDs, so --gene-symbol-key gene_symbol is REQUIRED
#     (that column is unique, 62,710/62,710). 2,598/2,726 gpdb genes are in the panel.
#
# Usage: bash job_scripts/submit_scfoundation.sh
#        SMOKE=1 bash job_scripts/submit_scfoundation.sh   # 256 cells/split (run first!)
#        SPLITS='train test' bash job_scripts/submit_scfoundation.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/scfoundation_gp_cell_embeddings.py"
SCF_ROOT="/software/cellgen/team292/mm58/scFoundation"
# single shared 1.4 GB checkpoint (not duplicated per benchmark dir)
CKPT="tripso_reproducibility/02.2_benchmark_scFM/model_custom_scripts/scfoundation/model_ckpt/models.ckpt"
GPDB="${ROOT_DIR}/gpdb_tahoe.csv"
# Full-transcriptome raw-count AnnData (obs_names == embeddings `idx`); the same file
# evaluation_metrics/scgraph uses. See the EXPRESSION INPUT note above for why this
# is used instead of .../input_h5ad/tahoe_gp_genes.h5ad.
H5AD="/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/tahoe_subset_moa147_dmso_10pct.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/TAHOE_global_model/embeddings"
OUT_DIR="${ROOT_DIR}/runs/scfoundation_gp"

# TAHOE is ~3.77M cells (test alone ~377k). The writer streams each chunk straight to
# disk (shared/scfm_wrappers/_jiang_stream.py), so peak RAM is one chunk regardless of cell
# count; ~120 GB is ample headroom for the model + chunk I/O. Encoder sequences here are
# SHORTER than Jiang's (measured: median 1,178, p99 3,568, max 5,407 panel genes/cell vs
# Jiang's median 2,266 / max ~8,200), so the attention budget will mostly pack full
# --batch-size 32 batches. Defaults to the test split, like the other TAHOE gpMean
# baselines. Run SMOKE=1 first.
MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="tahoe_scfoundation_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="tahoe_scfoundation_gp_smoke"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python ${SCRIPT} \
    --model-dir ${SCF_ROOT}/model \
    --gene-index ${SCF_ROOT}/OS_scRNA_gene_index.19264.tsv \
    --ckpt-path ${CKPT} \
    --key cell \
    --gp-database ${GPDB} \
    --gp-gene-format symbol \
    --gene-symbol-key gene_symbol \
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --pre-normalized F \
    --input-type singlecell \
    --tgthighres t4 \
    --chunk-size 8192 \
    --batch-size 32 \
    --attn-budget ${ATTN_BUDGET:-1e8} \
    --splits ${SPLITS:-test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
