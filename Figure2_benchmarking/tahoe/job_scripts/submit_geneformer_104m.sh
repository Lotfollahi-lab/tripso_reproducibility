#!/bin/bash
# gpMean baseline: Geneformer-104M GP cell embeddings under Geneformer's NATIVE tokenization,
# for TAHOE. Test split only (runs/* here have no train_set).
#
# WHICH CHECKPOINT: this is the **Geneformer-104M** twin of the 95M extraction
#   (submit_geneformer_native.sh -> runs/geneformer_gp). It runs the SAME script over
#   the SAME native tokenization, changing only the weights:
#
#     Geneformer-V2-104M   12 layers, 768-dim, 12 heads, FFN 3072   <- this job
#     gf-12L-95M-i4096     12 layers, 512-dim,  8 heads, FFN 1024   <- runs/geneformer_gp
#
#   Both are V2: vocab_size 20,275 and max_position_embeddings 4096, i.e. the same token
#   dictionary and the same 4096-token window. So the rank-value encodings the two jobs feed
#   the model are BYTE-IDENTICAL and only the forward pass differs -- which is exactly what
#   makes the two bars a clean checkpoint comparison. (Corollary: the `length` column of this
#   run must equal runs/geneformer_gp's cell for cell; if it does not, something is wrong.)
#
#   768-d/12-head/3072-FFN is ~2.5-3x the 512-d model's FLOPs, and one attention matrix at
#   batch 16 x 4096 tokens goes 8.6 GB -> 12.9 GB (12 heads vs 8). If it OOMs on a 40 GB card,
#   lower it with BATCH=8 or TOKEN_BUDGET=2e8 (both are env overrides below).
#
# NATIVE TOKENIZATION
#   The `runs/geneformer` arm (submit_gpmean_geneformer.sh ->
#   baselines/gpmean/run_baseline.py -> tripso gpEvalFMBaseline) reads the tokenized dataset
#   built by 01_tokenize_tahoe.py with `use_gp_tokenizer=True`, which keeps ONLY the tokens
#   that are gpdb-or-HVG genes, so Geneformer sees a short subsequence with shifted ranks and
#   absolute positions and the rest of the transcriptome removed from attention. This job
#   (like runs/geneformer_gp) uses the full-transcriptome rank-value encoding instead.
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
# Usage: bash job_scripts/submit_geneformer_104m.sh
#        SMOKE=1 bash job_scripts/submit_geneformer_104m.sh   # 256 cells/split, run first
#        SPLITS="train test" bash job_scripts/submit_geneformer_104m.sh
#        QUEUE=inference GROUP=s10396 bash job_scripts/submit_geneformer_104m.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/scfoundation_2026/bin/activate"   # = tripso_env_2026 + anndata 0.11.4

SCRIPT="${ROOT_DIR}/../shared/scfm_wrappers/geneformer_gp_cell_embeddings.py"
MODEL_DIR="/nfs/team361/mm58/RENAMING/Geneformer/Geneformer-V2-104M"
GPDB="${ROOT_DIR}/gpdb_tahoe.csv"
H5AD="/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/tahoe_subset_moa147_dmso_10pct.h5ad"
SPLIT_EMB_DIR="${ROOT_DIR}/TAHOE_global_model/embeddings"
OUT_DIR="${ROOT_DIR}/runs/geneformer_104m"

MEM="120G"
MAX_CELLS_FLAG=""
JOB_TAG="tahoe_geneformer_104m"
if [ "${SMOKE:-0}" != "0" ]; then
    MAX_CELLS_FLAG="--max-cells-per-split 256"
    JOB_TAG="tahoe_geneformer_104m_smoke"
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
