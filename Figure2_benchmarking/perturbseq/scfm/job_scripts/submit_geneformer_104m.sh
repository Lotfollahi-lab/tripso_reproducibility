#!/bin/bash
# Generate native-tokenization Geneformer-104M GP cell embeddings for the Jiang perturb-seq
# dataset and write them out as HuggingFace datasets mirroring the tripso FM-baseline layout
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
# GPTokenizer (used by run_baseline.py -> gpEvalFMBaseline) keeps only gpdb-or-HVG tokens, so
# Geneformer would see a short subsequence with shifted ranks and positions; because
# Geneformer's per-gene embeddings are contextual, that is not a zero-shot Geneformer baseline.
#
# Zero-shot: for each gene program, averages Geneformer's per-gene contextual embeddings
# (2nd-to-last hidden layer, matching tripso's fm_layer_to_quant=-1) over the GP genes present
# in the cell's rank encoding -- AverageNonZero, since the rank encoding contains only
# expressed genes. The train/test split and all passthrough metadata are taken verbatim
# (joined on `idx` == Jiang obs_names) from the tripso geneformer run.
#
# Notes
#   * ENV is scfoundation_2026 (= tripso_env_2026 + anndata 0.11.4). tripso_env_2026 pairs
#     anndata 0.10.9 with scipy 1.15.3, which breaks every backed h5ad read ("'>=' not
#     supported between instances of 'int' and 'NoneType'"), and _jiang_stream.py streams the
#     input in backed mode. The script imports no tripso code, only reads tripso's bundled
#     dictionary pickles by path, so the overlay env is sufficient.
#   * The script does not import the geneformer package (it needs tdigest/loompy) -- it
#     re-implements the official Jan-2026 tokenizer's arithmetic for streaming and uses
#     tripso's bundled dictionaries, whose token dictionary is byte-identical to Geneformer's
#     token_dictionary_gc104M.pkl.
#   * Checkpoint Geneformer-V2-104M: 12 layers, 768-dim, input 4096, vocab 20,275.
#   * Jiang.h5ad: 623,237 x 23,083 raw counts, var_names are HGNC symbols but var['ensembl_id']
#     carries Ensembl IDs (Geneformer's native namespace); 17,469 var columns are in the model
#     vocabulary. obs['n_counts'] is present. gpdb genes in vocab: TNFa 192, TGFb 191.
#   * Native sequences are long (Jiang detected genes/cell: median 2,507, p95 4,858, p99
#     6,215). Batches are packed under --token-budget (max batch_size * seq_len^2) rather than
#     a fixed batch size, because attention memory is quadratic in sequence length. Lower
#     TOKEN_BUDGET if a smaller card OOMs. The writer streams each chunk straight to disk
#     (shared/scfm_wrappers/_jiang_stream.py), so peak host RAM is one chunk.
#
# Usage: bash job_scripts/submit_geneformer_104m.sh
#        SMOKE=1 bash job_scripts/submit_geneformer_104m.sh   # 256 cells/split, run first
#        SPLITS=test bash job_scripts/submit_geneformer_104m.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"   # = tripso_env_2026 + anndata 0.11.4

SCRIPT="${ROOT_DIR}/../../shared/scfm_wrappers/geneformer_gp_cell_embeddings.py"
MODEL_DIR="/nfs/team361/mm58/RENAMING/Geneformer/Geneformer-V2-104M"
GPDB="${ROOT_DIR}/gpdb_progeny_tnfa_tgfb.csv"
H5AD="tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad"
SPLIT_EMB_DIR="tripso_reproducibility/02.2_benchmark_gene_emb_ablation/runs/geneformer/seed_0/output_global/embeddings"
OUT_DIR="${ROOT_DIR}/runs/geneformer_104m"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="geneformer_104m"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="geneformer_104m_smoke"
    MEM="40G"
fi

# Queue/group are overridable (default `-q gpu -G team361`), e.g.
#   QUEUE=inference GROUP=s10396 bash job_scripts/submit_geneformer_104m.sh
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
    --splits ${SPLITS:-train test} \
    ${MAX_CELLS_FLAG}
"

echo "Submitted ${JOB_TAG} -> ${OUT_DIR}/embeddings/{train_set,test_set}"
