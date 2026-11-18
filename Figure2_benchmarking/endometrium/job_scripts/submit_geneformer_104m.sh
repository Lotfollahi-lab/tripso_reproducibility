#!/bin/bash
# Generate native-tokenization Geneformer-104M GP cell embeddings for the endometrium (heca)
# dataset and write them out as HuggingFace datasets mirroring the FM-baseline layout
# (embeddings/train_set, embeddings/test_set).
#
# Checkpoint: Geneformer-V2-104M. This runs the same script over the same native tokenization
# as submit_geneformer_gp.sh (runs/geneformer_gp), changing only the weights:
#
#     Geneformer-V2-104M   12 layers, 768-dim, 12 heads, FFN 3072   <- this job
#     gf-12L-95M-i4096     12 layers, 512-dim,  8 heads, FFN 1024   <- runs/geneformer_gp
#
#   Both are V2: vocab_size 20,275 and max_position_embeddings 4096, i.e. the same token
#   dictionary and the same 4096-token window. So the rank-value encodings the two jobs feed
#   the model are byte-identical and only the forward pass differs. (Check: the `length`
#   column of this run must equal runs/geneformer_gp's cell for cell.)
#
#   768-d/12-head/3072-FFN is ~2.5-3x the 512-d model's FLOPs, and one attention matrix at
#   batch 16 x 4096 tokens goes 8.6 GB -> 12.9 GB (12 heads vs 8). If it OOMs on a 40 GB card,
#   lower it with BATCH=8 or TOKEN_BUDGET=2e8 (both are env overrides below).
#
# Tokenization: Geneformer's native full-transcriptome rank-value encoding. tripso's
# GPTokenizer (used by run_baseline.py -> gpEvalFMBaseline for runs/geneformer) keeps only
# gpdb-or-HVG tokens, so Geneformer would see a short subsequence with shifted ranks and
# positions; because Geneformer's per-gene embeddings are contextual, that is not a
# zero-shot Geneformer baseline.
#
# Notes
#   * ENV is scfoundation_2026 (= tripso_env_2026 + anndata 0.11.4), NOT tripso_env_2026: the
#     latter pairs anndata 0.10.9 with scipy 1.15.3, which breaks every backed h5ad read, and
#     _jiang_stream.py streams the input in backed mode. The script imports no tripso code,
#     only reads its dictionary pickles by path.
#   * heca.h5ad: 313,527 x 16,133 raw counts. var_names are canonical HGNC symbols and
#     var['ensembl_id'] (categorical) holds Ensembl IDs -- Geneformer's native namespace.
#     15,379 var columns are in the model vocabulary; obs['n_counts'] is present.
#   * --gp-exclude Trail is REQUIRED: run_baseline.py drops the Trail column
#     (`gp_inputs = [g for g in gpdb.columns if g != "Trail"]`) and the reference splits carry
#     13 of the 14 GPs, so including it would not match the reference schema.
#   * Reference splits: runs/geneformer/embeddings (train 250,821 / test 31,354), the
#     GP-filtered run_baseline.py geneformer run, used here only as the split + metadata
#     source, as in the scgpt / state / tahoe / scfoundation gpMean submits.
#
# Usage: bash job_scripts/submit_geneformer_104m.sh
#        SMOKE=1 bash job_scripts/submit_geneformer_104m.sh   # 256 cells/split, run first
#        SPLITS=test bash job_scripts/submit_geneformer_104m.sh
#        QUEUE=inference GROUP=s10396 bash job_scripts/submit_geneformer_104m.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"   # = tripso_env_2026 + anndata 0.11.4

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/geneformer_gp_cell_embeddings.py"
MODEL_DIR="/nfs/team361/mm58/RENAMING/Geneformer/Geneformer-V2-104M"
GPDB="${ROOT_DIR}/gpdb_progeny_200.csv"
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/endometrium/data/processed/heca.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/runs/geneformer/embeddings"
OUT_DIR="${ROOT_DIR}/runs/geneformer_104m"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="endom_geneformer_104m"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="endom_geneformer_104m_smoke"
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
    --gp-exclude Trail \
    --input ${H5AD} \
    --ensembl-id-key ensembl_id \
    --split-embeddings-dir ${SPLIT_EMB_DIR} \
    --out-dir ${OUT_DIR} \
    --emb-layer -1 \
    --dtype ${DTYPE:-fp32} \
    --chunk-size 8192 \
    --forward-batch-size ${BATCH:-16} \
    --token-budget ${TOKEN_BUDGET:-4e8} \
    --splits ${SPLITS:-train test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
