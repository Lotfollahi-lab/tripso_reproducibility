#!/bin/bash
# gpMean baseline: Geneformer GP cell embeddings under Geneformer's NATIVE tokenization,
# for TAHOE. Test split only (runs/* here have no train_set).
#
# NATIVE TOKENIZATION
#   The `runs/geneformer` arm (submit_gpmean_geneformer.sh ->
#   baselines/gpmean/run_baseline.py -> tripso gpEvalFMBaseline) reads the tokenized dataset
#   built by 01_tokenize_tahoe.py with `use_gp_tokenizer=True`. tripso's GPTokenizer computes
#   Geneformer's rank-value encoding and then keeps ONLY the tokens that are gpdb-or-HVG
#   genes, so Geneformer sees a short subsequence with shifted ranks and absolute positions
#   and the rest of the transcriptome removed from attention. Its per-gene embeddings are
#   contextual, so that changes every embedding.
#
#   This job instead feeds the full-transcriptome rank-value encoding (the token-axis
#   counterpart of the full-expression *_fullgex runs; Geneformer takes no
#   expression-magnitude input, but it is affected by a GP-filtered token axis). Same
#   checkpoint as runs/geneformer, so the only thing that changes is the tokenization.
#
# Notes
#   * ENV is scfoundation_2026 (a thin overlay on tripso_env_2026 whose only real content is
#     anndata 0.11.4), NOT tripso_env_2026: the latter pairs anndata 0.10.9 with scipy 1.15.3,
#     which breaks EVERY backed h5ad read, and _jiang_stream.py streams the input in backed
#     mode. The script imports no tripso code, only reads its dictionary pickles by path.
#   * INPUT IS THE FULL-TRANSCRIPTOME FILE, not tahoe_gp_genes.h5ad. Geneformer's rank
#     encoding normalises each cell by its library size, and the GP-union file's row sum is
#     ~1/3 of the true one (median 410 vs 1,312 counts/cell) -- the same reason
#     submit_scfoundation.sh and the *_fullgex runs use this file.
#   * --ensembl-id-key ensembl_id is REQUIRED: this file's var_names are numeric `token_id`
#     strings. 20,052 of the 62,710 var columns are in the model vocabulary, collapsing to
#     20,035 unique Ensembl ids -- so this is the one site where the tokenizer's gene-ID
#     COLLAPSING branch fires (duplicate ids have their counts summed, as upstream does).
#   * obs has NO n_counts here, so the script falls back to the row sum over all 62,710 genes.
#     On a full-transcriptome file that IS the true library size, which is exactly what
#     Geneformer expects.
#   * gpdb coverage is perfect: all 2,974 in-vocab GP tokens are present on the var axis.
#   * Reference split: TAHOE_global_model/embeddings (train 3,017,732 / test 377,218), the
#     same source the scfoundation / *_fullgex extractors join on.
#
# Usage: bash job_scripts/submit_geneformer_native.sh
#        SMOKE=1 bash job_scripts/submit_geneformer_native.sh   # 256 cells/split, run first
#        SPLITS="train test" bash job_scripts/submit_geneformer_native.sh
#        QUEUE=inference GROUP=s10396 bash job_scripts/submit_geneformer_native.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"   # = tripso_env_2026 + anndata 0.11.4

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/geneformer_gp_cell_embeddings.py"
MODEL_DIR="/nfs/team361/mm58/Geneformer/gf-12L-95M-i4096"
GPDB="${ROOT_DIR}/gpdb_tahoe.csv"
H5AD="/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/tahoe_subset_moa147_dmso_10pct.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/TAHOE_global_model/embeddings"
OUT_DIR="${ROOT_DIR}/runs/geneformer_gp"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="tahoe_geneformer_gp"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="tahoe_geneformer_gp_smoke"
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
export NUMBA_CACHE_DIR=${ROOT_DIR}/.numba_cache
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
