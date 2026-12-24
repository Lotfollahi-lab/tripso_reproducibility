#!/bin/bash
# gpMean baseline: Geneformer GP cell embeddings under Geneformer's NATIVE tokenization,
# for the Zhu CD4+ T-cell Perturb-seq screen. Test split only.
#
# NATIVE TOKENIZATION
#   The `runs/geneformer` arm (baselines/gpmean/run_baseline.py -> tripso
#   gpEvalFMBaseline) reads data/processed/input_dataset, tokenized by scripts/02_tokenize.py
#   with `use_gp_tokenizer=True`. tripso's GPTokenizer computes Geneformer's rank-value
#   encoding and then keeps ONLY the tokens that are gpdb-or-HVG genes, so Geneformer sees a
#   short subsequence with shifted ranks and absolute positions and the rest of the
#   transcriptome removed from attention. Its per-gene embeddings are contextual, so that
#   changes every embedding. This job extracts with the NATIVE full-transcriptome rank
#   encoding on the SAME checkpoint.
#
# Notes
#   * ENV is scfoundation_2026 (a thin overlay on tripso_env_2026 whose only real content is
#     anndata 0.11.4), NOT tripso_env_2026: the latter pairs anndata 0.10.9 with scipy 1.15.3,
#     which breaks EVERY backed h5ad read, and _jiang_stream.py streams the input in backed
#     mode. The script imports no tripso code, only reads its dictionary pickles by path.
#   * Gene indexing: zhu_tcells.h5ad's var index is `gene_name` and holds ALIAS symbols
#     (TSPAN-6, CHM1L, PACE1, ...), which is why the symbol join used by the
#     scGPT/STATE/Tahoe extractors loses genes. Geneformer indexes on var['ensembl_id']
#     instead: 18,057/18,121 columns are in the model vocabulary, with ZERO duplicate Ensembl
#     ids, and 137/138 gpdb tokens land on the var axis.
#   * Reads only the needed cells: _jiang_stream.py maps the reference `idx` values to h5ad
#     rows and reads ONLY those. With --splits test that is 290,446 of 2,904,455 cells,
#     instead of a full contiguous scan of the 141 GB file.
#   * Reference split: runs/geneformer/embeddings, which has test_set ONLY (290,446 cells).
#     That is the GP-filtered geneformer run, used here purely as the split + metadata
#     source, as submit_scgpt.sh / submit_state.sh / submit_tahoe.sh use it.
#
# Usage: bash job_scripts/submit_gpmean_geneformer_native.sh
#        SMOKE=1 bash job_scripts/submit_gpmean_geneformer_native.sh   # 256 cells, run first
#        QUEUE=inference GROUP=s10396 bash job_scripts/submit_gpmean_geneformer_native.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"   # = tripso_env_2026 + anndata 0.11.4

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/geneformer_gp_cell_embeddings.py"
MODEL_DIR="/nfs/team361/mm58/Geneformer/gf-12L-95M-i4096"
GPDB="${ROOT_DIR}/gpdb_zhu_tcells.csv"
H5AD="${ROOT_DIR}/data/processed/zhu_tcells.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/geneformer_gp"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="zhu_geneformer_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="zhu_geneformer_gp_smoke"
    MEM="40G"
fi

bsub \
    -q "${QUEUE:-gpu}" -G "${GROUP:-team361}" \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
    -o "${LOG_DIR}/%J_${JOB_TAG}.out" \
    -e "${LOG_DIR}/%J_${JOB_TAG}.err" \
    -J "${JOB_TAG}" \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUMBA_CACHE_DIR=${ROOT_DIR}/../.numba_cache
python ${SCRIPT} \
    --model-dir ${MODEL_DIR} \
    --gp-database ${GPDB} \
    --gp-gene-format symbol \
    --input ${H5AD} \
    --ensembl-id-key ensembl_id \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --emb-layer -1 \
    --dtype ${DTYPE:-fp32} \
    --chunk-size 8192 \
    --forward-batch-size ${BATCH:-16} \
    --token-budget ${TOKEN_BUDGET:-4e8} \
    --splits ${SPLITS:-test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/test_set"
