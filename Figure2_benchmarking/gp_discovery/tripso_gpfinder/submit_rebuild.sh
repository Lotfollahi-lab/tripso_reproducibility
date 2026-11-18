#!/bin/bash
# Build the GP-discovery inputs, then tokenize both arms.
#
#   1. build_inputs.py   — genes_to_keep.csv + the two GPDBs per arm (fast, CPU)
#   2. tokenize_arm.py   — input_dataset + {arm}_gp_genes.h5ad per arm (slow, big RAM)
#
# The tokenize jobs are chained on the build job with -w "done(...)": if the
# pre-flight assertions in build_inputs.py fail, tokenization must not run.
# The two arms tokenize independently — different genes_to_keep, different output
# trees — so they go in parallel.
#
# These are CPU-only jobs and default to farm22's normal queue; the GPU training
# that follows runs on tiger22 via ../submit_gene_emb.sh. Override with e.g.
#   QUEUE=long GROUP=team292 bash submit_rebuild.sh
#
# Usage: bash submit_rebuild.sh [arm ...]      # default: tgfb tnfa

REBUILD_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${REBUILD_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

QUEUE="${QUEUE:-normal}"
GROUP="${GROUP:-team292}"

# A full NFS home makes `import scanpy` die on the compute nodes when numba tries
# to write its cache, so keep the cache on lustre.
NUMBA_CACHE="${REBUILD_DIR}/.numba_cache"
mkdir -p "${NUMBA_CACHE}"

if [[ $# -gt 0 ]]; then
    ARMS=("$@")
else
    ARMS=(tgfb tnfa)
fi

BUILD_JOB="gpf_rebuild_inputs"

bsub \
    -q "${QUEUE}" -G "${GROUP}" \
    -M 16G -R 'select[mem>16G] rusage[mem=16G]' -n 1 \
    -oo "${LOG_DIR}/build_inputs.out" \
    -eo "${LOG_DIR}/build_inputs.err" \
    -J "${BUILD_JOB}" \
    /bin/bash -c "
source ${ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${REBUILD_DIR}/build_inputs.py
"

echo "Submitted ${BUILD_JOB} (genes_to_keep + GPDBs, with pre-flight assertions)"

for ARM in "${ARMS[@]}"; do
    TOK_JOB="gpf_tokenize_${ARM}"

    bsub \
        -q "${QUEUE}" -G "${GROUP}" \
        -M 200G -R 'select[mem>200G] rusage[mem=200G]' -n 4 \
        -w "done(${BUILD_JOB})" \
        -oo "${LOG_DIR}/tokenize_${ARM}.out" \
        -eo "${LOG_DIR}/tokenize_${ARM}.err" \
        -J "${TOK_JOB}" \
        /bin/bash -c "
source ${ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${REBUILD_DIR}/tokenize_arm.py --arm ${ARM}
"

    echo "  → ${TOK_JOB} (after done(${BUILD_JOB})) → ${REBUILD_DIR}/inputs/${ARM}/data/processed/"
done

echo
echo "When both tokenize jobs finish, train one seed with:"
echo "  cd ${REBUILD_DIR}/.. && DIRECTIONS=tnfa:tgfb bash submit_gene_emb.sh geneformer 0"
