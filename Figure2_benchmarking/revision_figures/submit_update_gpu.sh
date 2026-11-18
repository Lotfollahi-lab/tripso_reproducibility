#!/bin/bash
# GPU stages of the Perturb-seq panels for the Tripso run geneformer_h512_update_emb.
#
# Three stages:
#   G1 x3  Global-stage training for runs/geneformer_h512_update_emb. The run's Base stage
#          has no cell_token in its exports -- and cell_token is what the cell-level F1
#          panel classifies from.
#   G2 x3  Export the Global embeddings (generate_embeddings.py --model_stage global).
#          Chained on G1 by numeric job id.
#   S2     scIB benchmark. GPU because scib-metrics is jax-based.
#
# The queue / group / -gpu specs below are the ones the other scripts in this repo use.
# They are all overridable, because they are cluster-specific:
#
#   QUEUE_TRAIN=... QUEUE_INFER=... GROUP=... GPU_TRAIN=... GPU_INFER=... \
#       bash submit_update_gpu.sh
#
# Useful flags:
#   DRY_RUN=1   print the bsub lines instead of submitting
#   CPU_ONLY=1  send S2 to the CPU queue with no -gpu (jax falls back to CPU, just slower)
#   SEEDS="0"   restrict G1/G2 to a subset of seeds
#
# Usage: bash submit_update_gpu.sh [stage ...]      # default: all of them
#   e.g. bash submit_update_gpu.sh global           # G1 + G2 only
#        bash submit_update_gpu.sh scib             # S2 only
#        DRY_RUN=1 bash submit_update_gpu.sh
#
# The Base stage of this run is submitted by
# 02.2_benchmark_gene_emb_ablation/job_scripts/submit_freeze_grid.sh.

set -u

BASE="$(cd "$(dirname "$0")" && pwd)"
REPRO_ROOT="$(dirname "${BASE}")"
LOG="${BASE}/logs"
mkdir -p "${LOG}"

ABLATION="${REPRO_ROOT}/02.2_benchmark_gene_emb_ablation"
PERTURBSEQ="${BASE}/perturbseq"
RUN_NAME="geneformer_h512_update_emb"

ENV_TRIPSO="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ENV_SCIB="/software/cellgen/team292/mm58/venvs/scib_metrics/bin/activate"

# --- Cluster-specific knobs (override from the environment) --------------------------
QUEUE_TRAIN="${QUEUE_TRAIN:-training-parallel}"
QUEUE_INFER="${QUEUE_INFER:-inference}"
QUEUE_CPU="${QUEUE_CPU:-normal}"
GROUP="${GROUP:-s10396}"
GROUP_CPU="${GROUP_CPU:-team361}"
# Do not pin gmodel=... here: it never schedules on the shared gpu queues. Size by gmem.
GPU_TRAIN="${GPU_TRAIN:-mode=exclusive_process:num=2}"
GPU_INFER="${GPU_INFER:-mode=exclusive_process:num=1}"
GPU_SCIB="${GPU_SCIB:-mode=shared:num=1:gmem=40000}"
CUDA_MODULE="${CUDA_MODULE:-cuda-12.1.1}"

SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-0}"
CPU_ONLY="${CPU_ONLY:-0}"

TRAIN_MEM=60G
EMBED_MEM=60G
SCIB_MEM=80G

# A full NFS home makes a *completed* tripso run exit 1 (wandb cannot write its cache),
# which would break the -w chain; and it kills `import scanpy` when numba caches.
WANDB_CACHE="${LOG}/wandb_cache"
NUMBA_CACHE="${LOG}/numba_cache"
mkdir -p "${WANDB_CACHE}" "${NUMBA_CACHE}"

# Submits and sets LAST_JOB_ID to the numeric id bsub reports. Dependencies use that id,
# never the job NAME: a failed earlier batch leaves EXITed jobs with the same names, and
# "ended(NAME)" against an already-finished job is satisfied instantly, so the dependent
# job would start early and fast-fail on a missing checkpoint.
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

STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(global scib)
wants() { local s; for s in "${STAGES[@]}"; do [[ "${s}" == "$1" ]] && return 0; done; return 1; }

G2_IDS=()

# ======================================================================================
# G1 / G2 -- Global stage for runs/geneformer_h512_update_emb
# ======================================================================================
if wants global; then
echo "=== Global stage | run=${RUN_NAME} | seeds ${SEEDS} ==="
for SEED in ${SEEDS}; do
    OUT_GLOBAL="${ABLATION}/runs/${RUN_NAME}/seed_${SEED}/output_global"
    OUT_BASE="${ABLATION}/runs/${RUN_NAME}/seed_${SEED}/output_base"

    if [[ ! -f "${OUT_BASE}/checkpoints/last.ckpt" ]]; then
        echo "SKIP seed ${SEED}: Base checkpoint missing (${OUT_BASE}/checkpoints/last.ckpt)" >&2
        continue
    fi

    HAVE_CKPT=0; [[ -f "${OUT_GLOBAL}/checkpoints/last.ckpt" ]] && HAVE_CKPT=1
    HAVE_EMB=0
    [[ -d "${OUT_GLOBAL}/embeddings/train_set" && -d "${OUT_GLOBAL}/embeddings/test_set" ]] && HAVE_EMB=1

    if [[ "${HAVE_CKPT}" == 1 && "${HAVE_EMB}" == 1 ]]; then
        echo "seed ${SEED}: complete (ckpt + embeddings) -- skipping"
        continue
    fi

    TRAIN_JOB="tripso_global_s${SEED}"
    EMBED_JOB="tripso_global_emb_s${SEED}"
    TRAIN_ID=""

    # 1. Global training. tripso has no real resume (resume_training is a warm restart
    #    that restarts max_epochs from 0), so an interrupted run must be redone.
    if [[ "${HAVE_CKPT}" == 0 ]]; then
        submit \
            -q "${QUEUE_TRAIN}" -G "${GROUP}" \
            -gpu "${GPU_TRAIN}" \
            -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}] rusage[mem=${TRAIN_MEM}]" -n 4 \
            -o "${LOG}/${TRAIN_JOB}_%J.out" \
            -e "${LOG}/${TRAIN_JOB}_%J.err" \
            -J "${TRAIN_JOB}" \
            /bin/bash -c "
source ${ENV_TRIPSO} && module load ${CUDA_MODULE}
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
echo \"=== ${RUN_NAME} seed ${SEED} | Global training | start \$(date +%FT%T) ===\"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${ABLATION}/train.py \
    --emb_name geneformer --seed ${SEED} --model_type Global \
    --tripso_latent_size original --freeze_gene_emb false
"
        TRAIN_ID="${LAST_JOB_ID}"
        echo "seed ${SEED}: submitted ${TRAIN_JOB} as job ${TRAIN_ID}"
    else
        echo "seed ${SEED}: Global last.ckpt present -- training skipped"
    fi

    # 2. Embedding export. --model_stage global is required: without it
    #    generate_embeddings.py derives 'base' from --tripso_latent_size original and
    #    would re-export the Base embeddings, which carry no cell_token.
    if [[ "${HAVE_EMB}" == 0 ]]; then
        DEP=()
        DEP_NOTE=""
        if [[ "${HAVE_CKPT}" == 0 ]]; then
            if [[ -z "${TRAIN_ID}" ]]; then
                echo "seed ${SEED}: no training job id -- NOT submitting ${EMBED_JOB}" >&2
                continue
            fi
            DEP=(-w "ended(${TRAIN_ID})")
            DEP_NOTE=", after ended(${TRAIN_ID})"
        fi

        submit \
            -q "${QUEUE_INFER}" -G "${GROUP}" \
            -gpu "${GPU_INFER}" \
            -M "${EMBED_MEM}" -R "select[mem>${EMBED_MEM}] rusage[mem=${EMBED_MEM}]" -n 2 \
            ${DEP[@]+"${DEP[@]}"} \
            -o "${LOG}/${EMBED_JOB}_%J.out" \
            -e "${LOG}/${EMBED_JOB}_%J.err" \
            -J "${EMBED_JOB}" \
            /bin/bash -c "
source ${ENV_TRIPSO} && module load ${CUDA_MODULE}
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
python ${ABLATION}/generate_embeddings.py \
    --emb_name geneformer --seed ${SEED} \
    --tripso_latent_size original --freeze_gene_emb false --model_stage global
"
        G2_IDS+=("${LAST_JOB_ID}")
        echo "seed ${SEED}: submitted ${EMBED_JOB} as job ${LAST_JOB_ID}${DEP_NOTE} -> ${OUT_GLOBAL}/embeddings/"
    else
        echo "seed ${SEED}: Global embeddings present -- export skipped"
    fi
done
fi

# ======================================================================================
# S2 -- scIB benchmark (needs S1 from submit_update_cpu.sh)
# ======================================================================================
if wants scib; then
echo
echo "=== scIB ==="
SCIB_IN="${PERTURBSEQ}/scib/gp_emb_obsm_test_set.h5ad"
if [[ ! -f "${SCIB_IN}" && -z "${DEP_S1:-}" ]]; then
    echo "SKIP scib: ${SCIB_IN} not found." >&2
    echo "  Run S1 first (bash submit_update_cpu.sh build), or pass DEP_S1=<job id> to chain on it." >&2
else
    DEP=()
    [[ -n "${DEP_S1:-}" ]] && DEP=(-w "done(${DEP_S1})")

    if [[ "${CPU_ONLY}" == 1 ]]; then
        submit \
            -q "${QUEUE_CPU}" -G "${GROUP_CPU}" \
            -M "${SCIB_MEM}" -R "select[mem>${SCIB_MEM}] rusage[mem=${SCIB_MEM}]" -n 8 \
            ${DEP[@]+"${DEP[@]}"} \
            -o "${LOG}/scib_run_%J.out" -e "${LOG}/scib_run_%J.err" -J scib_run \
            /bin/bash -c "
source ${ENV_SCIB}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/scib/run_scib.py
"
    else
        submit \
            -q "${QUEUE_INFER}" -G "${GROUP}" \
            -gpu "${GPU_SCIB}" \
            -M "${SCIB_MEM}" -R "select[mem>${SCIB_MEM}] rusage[mem=${SCIB_MEM}]" -n 8 \
            ${DEP[@]+"${DEP[@]}"} \
            -o "${LOG}/scib_run_%J.out" -e "${LOG}/scib_run_%J.err" -J scib_run \
            /bin/bash -c "
source ${ENV_SCIB} && module load ${CUDA_MODULE}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
python ${PERTURBSEQ}/scib/run_scib.py
"
    fi
    echo "submitted scib_run as job ${LAST_JOB_ID}"
    echo
    echo "Next: draw the tables with"
    echo "  DEP_S2=${LAST_JOB_ID} bash ${BASE}/submit_update_cpu.sh table"
fi
fi

if [[ ${#G2_IDS[@]} -gt 0 ]]; then
    echo
    echo "Next: once the embedding exports finish, run the cell-token eval with"
    echo "  DEP_G2=\"$(IFS=,; echo "${G2_IDS[*]}")\" bash ${BASE}/submit_update_cpu.sh cell"
fi
