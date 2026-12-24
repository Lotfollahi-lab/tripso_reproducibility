#!/bin/bash
# CPU stages of the Perturb-seq panels for the Tripso run geneformer_h512_update_emb.
#
# Stages (each selectable by name; default is all of them):
#   build   S1  perturbseq/scib/build_scib_h5ad.py     -> scib/gp_emb_obsm_test_set.h5ad
#   table   S3  perturbseq/scib/make_scib_table.py     -> figures/scib_{label}_table.pdf
#   cell    C1  perturbseq/eval_cell_token.py          -> eval_cell/tripso/seed_*/...
#           C2  perturbseq/plot_f1_cell.py             -> figures/f1_cell.pdf
#   module  M1  perturbseq/plot_module_scores.py       -> figures/module_scores_*_grid_*.pdf
#
# The GPU stages live in submit_update_gpu.sh and are submitted separately. Rather than
# hardcoding job names -- an already-EXITed job of the same name satisfies done(NAME)
# instantly, so a dependent job would start early and fast-fail -- this script takes
# numeric job ids through the environment:
#
#   DEP_S2=<scib job id>            table  waits for the scIB run
#   DEP_G2="<id>,<id>,<id>"         cell   waits for the Global embedding exports
#
# With no dependency given each stage instead guards on its own inputs and skips with a
# message, so `build` and `module` can run before the GPU stages and `cell`/`table`
# after them.
#
# Usage: bash submit_update_cpu.sh [stage ...]
#   e.g. bash submit_update_cpu.sh build module        # everything that needs no GPU input
#        DEP_S2=1234567 bash submit_update_cpu.sh table
#        DRY_RUN=1 bash submit_update_cpu.sh

set -u

BASE="$(cd "$(dirname "$0")" && pwd)"
REPRO_ROOT="$(dirname "${BASE}")"
LOG="${BASE}/logs"
mkdir -p "${LOG}"

PERTURBSEQ="${BASE}/perturbseq"
ABLATION_RUNS="${REPRO_ROOT}/02.2_benchmark_gene_emb_ablation/runs/geneformer_h512_update_emb"

ENV_TRIPSO="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ENV_PLOT="/software/cellgen/team292/mm58/venvs/lightning2/bin/activate"

QUEUE="${QUEUE:-normal}"
GROUP="${GROUP:-team361}"
SEEDS="${SEEDS:-0 1 2}"
EMB_NAME="${EMB_NAME:-geneformer}"
# GPfinder tree for M1: REVISIONS_tripso_hparam (default) or REVISIONS_2blocks (GPfinder
# with n_blocks=2; plot_module_scores.py then tags its outputs _2blocks).
GPFINDER_REV="${GPFINDER_REV:-REVISIONS_tripso_hparam}"
if [[ "${GPFINDER_REV}" == "REVISIONS_tripso_hparam" ]]; then REV_TAG=""; else REV_TAG="_${GPFINDER_REV#REVISIONS_}"; fi
DRY_RUN="${DRY_RUN:-0}"

# A full NFS home kills `import scanpy` on the nodes when numba writes its cache.
NUMBA_CACHE="${LOG}/numba_cache"
mkdir -p "${NUMBA_CACHE}"

LAST_JOB_ID=""
submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        LAST_JOB_ID="DRYRUN$$"
        return 0
    fi
    local out
    out="$(bsub "$@" 2>&1)"
    echo "${out}"
    LAST_JOB_ID="$(sed -n 's/^Job <\([0-9]\+\)> is submitted.*/\1/p' <<<"${out}" | head -1)"
    if [[ -z "${LAST_JOB_ID}" ]]; then
        echo "  WARNING: could not parse a job id from bsub output -- dependent jobs skipped" >&2
        return 1
    fi
}

# "1234,5678" -> -w 'done(1234)&&done(5678)'
dep_expr() {
    local ids="$1" out="" id
    for id in ${ids//,/ }; do
        out="${out}${out:+&&}done(${id})"
    done
    echo "${out}"
}

STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(build table cell module)
wants() { local s; for s in "${STAGES[@]}"; do [[ "${s}" == "$1" ]] && return 0; done; return 1; }

S1_ID=""

# ======================================================================================
# S1 -- build the scIB object (reads output_base; needs no GPU stage)
# ======================================================================================
if wants build; then
echo "=== S1: build scIB object ==="
READY=1
for SEED in ${SEEDS}; do
    if [[ ! -d "${ABLATION_RUNS}/seed_${SEED}/output_base/embeddings/test_set" ]]; then
        echo "  missing: ${ABLATION_RUNS}/seed_${SEED}/output_base/embeddings/test_set" >&2
        READY=0
    fi
done
if [[ "${READY}" == 0 ]]; then
    echo "SKIP build: Base embeddings incomplete" >&2
else
    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        -M 100G -R 'select[mem>100G] rusage[mem=100G]' -n 4 \
        -o "${LOG}/scib_build_%J.out" -e "${LOG}/scib_build_%J.err" -J scib_build \
        /bin/bash -c "
source ${ENV_PLOT}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/scib/build_scib_h5ad.py --seeds ${SEEDS}
"
    S1_ID="${LAST_JOB_ID}"
    echo "submitted scib_build as job ${S1_ID}"
    echo "  next: DEP_S1=${S1_ID} bash ${BASE}/submit_update_gpu.sh scib"
fi
fi

# ======================================================================================
# S3 -- draw the scIB tables (after the scIB run, which is a GPU job)
# ======================================================================================
if wants table; then
echo
echo "=== S3: scIB tables ==="
HAVE_CSV=1
for L in target_pathway cell_type; do
    [[ -f "${PERTURBSEQ}/scib/scib_results_${L}.csv" ]] || HAVE_CSV=0
done
if [[ "${HAVE_CSV}" == 0 && -z "${DEP_S2:-}" ]]; then
    echo "SKIP table: scib_results_*.csv not found." >&2
    echo "  Run the scIB job first (submit_update_gpu.sh scib), or pass DEP_S2=<job id>." >&2
else
    DEP=()
    [[ -n "${DEP_S2:-}" ]] && DEP=(-w "$(dep_expr "${DEP_S2}")")
    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        -M 16G -R 'select[mem>16G] rusage[mem=16G]' -n 1 \
        ${DEP[@]+"${DEP[@]}"} \
        -o "${LOG}/scib_table_%J.out" -e "${LOG}/scib_table_%J.err" -J scib_table \
        /bin/bash -c "
source ${ENV_PLOT}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/scib/make_scib_table.py
"
    echo "submitted scib_table as job ${LAST_JOB_ID}"
fi
fi

# ======================================================================================
# C1 / C2 -- cell-token eval and the f1_cell panel (needs the Global exports)
# ======================================================================================
if wants cell; then
echo
echo "=== C1/C2: cell-token eval + f1_cell panel ==="
READY=1
for SEED in ${SEEDS}; do
    if [[ ! -d "${ABLATION_RUNS}/seed_${SEED}/output_global/embeddings/test_set" ]]; then
        echo "  missing: ${ABLATION_RUNS}/seed_${SEED}/output_global/embeddings/test_set" >&2
        READY=0
    fi
done
if [[ "${READY}" == 0 && -z "${DEP_G2:-}" ]]; then
    echo "SKIP cell: Global embeddings not exported." >&2
    echo "  Run submit_update_gpu.sh global first, or pass DEP_G2=\"<id>,<id>,<id>\"." >&2
else
    DEP=()
    [[ -n "${DEP_G2:-}" ]] && DEP=(-w "$(dep_expr "${DEP_G2}")")
    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
        ${DEP[@]+"${DEP[@]}"} \
        -o "${LOG}/eval_cell_token_%J.out" -e "${LOG}/eval_cell_token_%J.err" -J eval_cell_token \
        /bin/bash -c "
source ${ENV_TRIPSO}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/eval_cell_token.py --seeds ${SEEDS}
"
    C1_ID="${LAST_JOB_ID}"
    echo "submitted eval_cell_token as job ${C1_ID}"

    if [[ -n "${C1_ID}" ]]; then
        submit \
            -q "${QUEUE}" -G "${GROUP}" \
            -M 16G -R 'select[mem>16G] rusage[mem=16G]' -n 1 \
            -w "done(${C1_ID})" \
            -o "${LOG}/plot_f1_cell_%J.out" -e "${LOG}/plot_f1_cell_%J.err" -J plot_f1_cell \
            /bin/bash -c "
source ${ENV_PLOT}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/plot_f1_cell.py --seeds ${SEEDS}
"
        echo "submitted plot_f1_cell as job ${LAST_JOB_ID}, after done(${C1_ID})"
    fi
fi
fi

# ======================================================================================
# M1 -- GPfinder module-score violins (independent of everything above)
# ======================================================================================
if wants module; then
echo
echo "=== M1: GPfinder module scores (${EMB_NAME}, ${GPFINDER_REV}) ==="
GPF="${REPRO_ROOT}/05_gpfinder/${GPFINDER_REV}/gene_emb/${EMB_NAME}"
READY=1
for GP in tgfb tnfa; do
    F="${GPF}/${GP}/output_gpfinder_0/attention_simple/gpdb_clusters_corr.csv"
    if [[ ! -f "${F}" ]]; then
        echo "  missing: ${F}" >&2
        READY=0
    fi
done
if [[ "${READY}" == 0 ]]; then
    echo "SKIP module: cluster tables not found" >&2
else
    # 19 GB h5ad, scored over 623k cells -- this is the memory-hungry job of the set.
    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        -M 200G -R 'select[mem>200G] rusage[mem=200G]' -n 4 \
        -o "${LOG}/module_scores_${EMB_NAME}${REV_TAG}_%J.out" \
        -e "${LOG}/module_scores_${EMB_NAME}${REV_TAG}_%J.err" \
        -J "module_scores_${EMB_NAME}${REV_TAG}" \
        /bin/bash -c "
source ${ENV_PLOT}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/plot_module_scores.py --emb_name ${EMB_NAME} --gpfinder_rev ${GPFINDER_REV}
"
    echo "submitted module_scores_${EMB_NAME}${REV_TAG} as job ${LAST_JOB_ID}"
fi
fi
