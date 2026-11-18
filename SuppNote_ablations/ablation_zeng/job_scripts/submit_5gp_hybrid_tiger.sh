#!/bin/bash
# GPU stages of the 5gp_hybrid arm on the tiger cluster (-G s10396), chained
# with -w ended() WITHIN tiger:
#
#   train (training-parallel, 2 GPU) per seed  scripts/02_train.py --run 5gp_hybrid --model_type Base
#   embed (inference, 1 GPU) per seed          scripts/03_eval_embeddings.py
#   cosim (inference, 1 GPU) per seed          scripts/14_gene_cosim_hybrid.py (all cells)
#
# 2 GPU x batch 256 = the 512 effective batch of the 1-GPU farm22 design (and
# of '5gp', 4 x 128).
#
# The CPU stages (gpdb, tokenize, probe, plots) live on farm22 in
# submit_5gp_hybrid.sh. LSF cannot chain across the two clusters, so:
#   1. gpdb + tokenize must have FINISHED on farm22 before running this (checked below).
#   2. After every job here has finished, run on farm22:
#        STAGES="probe plots" bash job_scripts/submit_5gp_hybrid.sh
#
# ended() (not done()) so a failed stage fast-fails its dependants; each stage
# checks its inputs on disk and ends with an "end <timestamp>" sentinel.
# No single quotes inside the bsub bodies (LSF wraps them in single quotes).
#
# Env knobs:
#   SEEDS="0 1 2"
#   STAGES="train embed cosim"
#   BATCH_SIZE=256        per-GPU train batch (use 64 on an OOM resubmit, TAG=_bs64)
#   TAG=                  suffix for log names
#   DRY_RUN=1             print bsub commands, submit nothing
#
# Usage (from a tiger head node):
#   bash job_scripts/submit_5gp_hybrid_tiger.sh

set -euo pipefail

ROOT_DIR=tripso_reproducibility/10_ablation_zeng
SCRIPTS_DIR=${ROOT_DIR}/scripts
LOG_DIR=${ROOT_DIR}/logs/5gp_hybrid
RUN=5gp_hybrid

SEEDS=${SEEDS:-"0 1 2"}
STAGES=${STAGES:-"train embed cosim"}
BATCH_SIZE=${BATCH_SIZE:-256}
TAG=${TAG:-}
DRY_RUN=${DRY_RUN:-0}

ENV=/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
CACHE=/lustre/scratch126/cellgen/lotfollahi/mm58
PRELUDE="export NUMBA_CACHE_DIR=${CACHE}/.numba_cache WANDB_CACHE_DIR=${CACHE}/.wandb_cache WANDB_DATA_DIR=${CACHE}/.wandb_data && mkdir -p ${CACHE}/.wandb_cache ${CACHE}/.wandb_data && source ${ENV} && cd ${ROOT_DIR} && echo start \$(date +%FT%T) \$(hostname) && module load cuda-12.1.1 && nvidia-smi --query-gpu=name,memory.total --format=csv"
END="echo end \$(date +%FT%T)"
NCCL="NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0"

TRAIN_OPTS=(-q training-parallel -G s10396 -gpu "mode=exclusive_process:num=2")
INFER_OPTS=(-q inference -G s10396 -gpu "mode=exclusive_process:num=1")

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

if has_stage train; then
    for f in ${ROOT_DIR}/gpdb_5gp_hybrid.csv ${ROOT_DIR}/data/processed/input_dataset/5gp_hybrid/state.json; do
        [[ -f "${f}" ]] || { echo "ERROR: ${f} missing - wait for the farm22 gpdb/tokenize jobs" >&2; exit 1; }
    done
fi
if [[ "${DRY_RUN}" != 1 ]]; then
    bqueues training-parallel >/dev/null 2>&1 && bqueues inference >/dev/null 2>&1 || {
        echo "ERROR: queues training-parallel/inference not visible - run this from a tiger head node" >&2
        exit 1
    }
fi
mkdir -p "${LOG_DIR}"

# submit NAME DEP_EXPR BODY BSUB_OPTS... ; echoes the job id (or a fake one on dry run)
submit() {
    local name=$1 dep=$2 body=$3; shift 3
    local dep_opt=()
    [[ -n "${dep}" ]] && dep_opt=(-w "${dep}")
    local cmd=(bsub "$@" "${dep_opt[@]}" -J "${name}"
               -o "${LOG_DIR}/${name}${TAG}.out" -e "${LOG_DIR}/${name}${TAG}.err"
               /bin/bash -c "${body}")
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '%q ' "${cmd[@]}" >&2; echo >&2
        echo "DRY$RANDOM"
    else
        "${cmd[@]}" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
    fi
}

for SEED in ${SEEDS}; do
    TRAIN_ID=""
    CKPT=${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base/checkpoints/last.ckpt

    if has_stage train; then
        TRAIN_ID=$(submit "5gp_hybrid_train_s${SEED}" "" \
            "${PRELUDE} && ${NCCL} python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base --batch_size ${BATCH_SIZE} && ${END}" \
            "${TRAIN_OPTS[@]}" -n 8 -M 60G -R "select[mem>60G] rusage[mem=60G]")
        echo "train  s${SEED}: ${TRAIN_ID}"
    fi

    dep=""; [[ -n "${TRAIN_ID}" ]] && dep="ended(${TRAIN_ID})"
    if has_stage embed; then
        EMBED_ID=$(submit "5gp_hybrid_embed_s${SEED}" "${dep}" \
            "${PRELUDE} && test -f ${CKPT} && python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED} && ${END}" \
            "${INFER_OPTS[@]}" -n 4 -M 60G -R "select[mem>60G] rusage[mem=60G]")
        echo "embed  s${SEED}: ${EMBED_ID}"
    fi
    if has_stage cosim; then
        COSIM_ID=$(submit "5gp_hybrid_cosim_s${SEED}" "${dep}" \
            "${PRELUDE} && test -f ${CKPT} && python ${SCRIPTS_DIR}/14_gene_cosim_hybrid.py --seed ${SEED} && ${END}" \
            "${INFER_OPTS[@]}" -n 4 -M 80G -R "select[mem>80G] rusage[mem=80G]")
        echo "cosim  s${SEED}: ${COSIM_ID}"
    fi
done

echo "When all of the above have finished, on farm22: STAGES=\"probe plots\" bash job_scripts/submit_5gp_hybrid.sh"
