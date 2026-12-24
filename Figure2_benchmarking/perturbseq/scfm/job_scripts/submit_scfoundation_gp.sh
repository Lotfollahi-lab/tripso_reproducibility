#!/bin/bash
# Generate scFoundation GP cell embeddings for the Jiang perturb-seq dataset and write
# them out as HuggingFace datasets mirroring the tripso FM-baseline layout
# (embeddings/train_set, embeddings/test_set).
#
# Zero-shot: for each gene program, averages scFoundation's per-gene ENCODER embeddings
# over the GP genes expressed in each cell (AverageNonZero baseline). scFoundation's
# encoder only ever sees a cell's NONZERO genes (gatherData packs them), so the average
# is intrinsically over expressed GP genes -- matching AverageNonZero exactly. The
# train/test split and all passthrough metadata are taken verbatim (joined on `idx`)
# from the existing tripso geneformer run.
#
# Notes
#   * Runs in the scfoundation_2026 venv: tripso_env_2026 + `local_attention`, which
#     scFoundation's performer encoder imports (see model/pretrainmodels/performer.py).
#   * Model code: /software/cellgen/team292/mm58/scFoundation (biomap-research/scFoundation).
#     Panel: OS_scRNA_gene_index.19264.tsv. Checkpoint: 02.2_benchmark_scFM/model_custom_scripts/scfoundation/
#     model_ckpt/models.ckpt, key='cell' (the version='ce' cell-embedding sub-model whose
#     encoder the paper pools).
#   * Jiang.h5ad var_names are HGNC symbols; 16,979/23,083 map onto the 19,264 panel and
#     377/397 gpdb genes are in the panel. X is raw counts -> --pre-normalized F, which
#     applies scFoundation's own log1p-CPM-1e4 + [t4, log10(count)] tokens per cell.
#
# Usage: bash job_scripts/submit_scfoundation_gp.sh
#        SMOKE=1 bash job_scripts/submit_scfoundation_gp.sh   # 256 cells/split, run first
#        SPLITS=test bash job_scripts/submit_scfoundation_gp.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"

SCRIPT="${ROOT_DIR}/../../shared/scfm_wrappers/scfoundation_gp_cell_embeddings.py"
SCF_ROOT="/software/cellgen/team292/mm58/scFoundation"
CKPT="tripso_reproducibility/02.2_benchmark_scFM/model_custom_scripts/scfoundation/model_ckpt/models.ckpt"
GPDB="${ROOT_DIR}/gpdb_progeny_tnfa_tgfb.csv"
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad"
SPLIT_EMB_DIR="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/runs/geneformer/seed_0/output_global/embeddings"
OUT_DIR="${ROOT_DIR}/runs/scfoundation_gp"

# The encoder is FULL attention (config encoder.module_type == 'transformer', 12 layers,
# 768-dim) over one token per EXPRESSED gene (+2 resolution tokens). Measured on Jiang:
# median 2,266 tokens/cell, p99 5,365, max ~8,200 (bounded by nFeature_RNA max 9,961).
# Attention is therefore the memory driver and it scales as seq_len^2, so a fixed
# --batch-size can OOM (e.g. at --batch-size 4 when one ~7,900-token cell lands in a
# batch). Batches are packed under --attn-budget (max batch_size * seq_len^2);
# --batch-size is only the upper cap for short-sequence batches. Lower ATTN_BUDGET if a
# smaller card still OOMs. The writer streams each chunk straight to disk
# (shared/scfm_wrappers/_jiang_stream.py), so peak host RAM is one chunk.
MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="scfoundation_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="scfoundation_gp_smoke"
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
    --input ${H5AD} \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --pre-normalized F \
    --input-type singlecell \
    --tgthighres t4 \
    --chunk-size 8192 \
    --batch-size 32 \
    --attn-budget ${ATTN_BUDGET:-1e8} \
    --splits ${SPLITS:-train test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
