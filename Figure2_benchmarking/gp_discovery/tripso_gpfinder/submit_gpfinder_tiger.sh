#!/bin/bash
# submit_gpfinder.sh for the tiger22 LSF cluster (-G s10396), laid out like
# submit_gene_emb.sh: two jobs per run.
#   1. train — 00_run_gpfinder_2blocks.py, 2 GPUs x --batch_size 128 (256 cells per
#              step), -q training-parallel. Job gpf2b_*.
#   2. eval  — 01_run_eval_gene_emb.py, 1 GPU, -q inference, chained with
#              -w "ended(<train id>)", not done(): a completed run can still exit 1 at
#              wandb teardown, and 01_ refuses a checkpoint that is missing, partial or
#              1-block, so a real failure costs seconds. Job gpf2beval_*.
# Outputs and logs (logs/gpfinder/) are the same as submit_gpfinder.sh, so a run is
# complete or partial the same way whichever cluster trained it.
#
# Run from a tiger22 head node: farm22 hosts cannot see these queues ("No such queue").
# Before submitting, bkill (from farm22) any gpf2b_* job still pending there for the same
# runs. This script cannot see them; if both copies run, the second one to start
# moves the first's output aside as "partial" while it is still training.
#
# No host is excluded here (farm-gpu0203 is a farm22 host). Lab reservation for
# training (A100 80GB, training-normal):
#   TRAIN_QUEUE=training-normal RESERVATION=lotfollahi-training-normal bash submit_gpfinder_tiger.sh
#
# Usage: bash submit_gpfinder_tiger.sh [emb_name] [SEED ...]
#   DIRECTIONS="tnfa:tgfb" bash submit_gpfinder_tiger.sh geneformer 0   # smoke test
#   bash submit_gpfinder_tiger.sh                                       # geneformer, trainable, seeds 0 1 2
#   FREEZE_EMB=true bash submit_gpfinder_tiger.sh geneformer            # frozen arm instead
#   EVAL_ONLY=1 DIRECTIONS="tgfb:tnfa" bash submit_gpfinder_tiger.sh geneformer 0
#                                                                       # eval job only, no wait
#
# submit_eval.sh afterwards goes to -q normal on farm22: run it from a farm22 host.
#
# DIRECTIONS entries are "gp_known:gp_of_interest".

ROOT_DIR="tripso_reproducibility/05_gpfinder/REVISIONS_2blocks"
LOG_DIR="${ROOT_DIR}/logs/gpfinder"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb artifact staging off the NFS home and do not upload checkpoints; see
# submit_gpfinder.sh. With 2 GPUs the upload stalls rank 0 while rank 1 waits in a
# collective until the NCCL watchdog kills the job.
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

DIRECTIONS="${DIRECTIONS:-tgfb:tnfa tnfa:tgfb}"

GROUP="${GROUP:-s10396}"
TRAIN_QUEUE="${TRAIN_QUEUE:-training-parallel}"
EVAL_QUEUE="${EVAL_QUEUE:-inference}"
# Advance reservation for the training job (bsub -U); empty = none.
RESERVATION="${RESERVATION:-}"
EVAL_ONLY="${EVAL_ONLY:-0}"

N_TRAIN_GPUS=2
BATCH_SIZE=128

RSV_ARGS=()
if [[ -n "${RESERVATION}" ]]; then RSV_ARGS=(-U "${RESERVATION}"); fi

N_FAILED=0

# The figures use geneformer_trainable, so finetuned embeddings are the default here.
# Must match how the Base being reused was trained.
FREEZE_EMB="${FREEZE_EMB:-false}"
case "${FREEZE_EMB}" in
    true|false) ;;
    *) echo "ERROR: FREEZE_EMB must be true or false, got '${FREEZE_EMB}'" >&2; exit 1 ;;
esac
# Must match emb_run_name() in stage_utils.py.
if [[ "${FREEZE_EMB}" == "true" ]]; then ARM_SUFFIX=""; else ARM_SUFFIX="_trainable"; fi

EMB="${1:-geneformer}"
shift
if [[ $# -gt 0 ]]; then
    SEEDS=("$@")
else
    SEEDS=(0 1 2)
fi

# state_learned is 2048-d: four times the model width, so more headroom.
if [[ "${EMB}" == "state_learned" ]]; then
    MEM=120G
else
    MEM=60G
fi

ARM="${EMB}${ARM_SUFFIX}"

for DIR_PAIR in ${DIRECTIONS}; do
    GP_KNOWN="${DIR_PAIR%%:*}"
    GP_OF_INTEREST="${DIR_PAIR##*:}"

    for SEED in "${SEEDS[@]}"; do
        ARGS="--emb_name ${EMB} --freeze_emb ${FREEZE_EMB} --gp_known ${GP_KNOWN} --gp_of_interest ${GP_OF_INTEREST} --root_dir ${ROOT_DIR} --seed ${SEED}"
        TRAIN_JOB="gpf2b_${ARM}_${GP_OF_INTEREST}_s${SEED}"
        EVAL_JOB="gpf2beval_${ARM}_${GP_OF_INTEREST}_s${SEED}"

        # 1. GPFinder training — 2 GPUs.
        DEP_ARGS=()
        if [[ "${EVAL_ONLY}" != "1" ]]; then
            TRAIN_OUT=$(bsub \
                -q "${TRAIN_QUEUE}" -G "${GROUP}" "${RSV_ARGS[@]}" \
                -gpu "mode=exclusive_process:num=${N_TRAIN_GPUS}" \
                -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
                -o "${LOG_DIR}/${TRAIN_JOB}_%J.out" \
                -e "${LOG_DIR}/${TRAIN_JOB}_%J.err" \
                -J "${TRAIN_JOB}" \
                /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
export TRIPSO_WANDB_LOG_MODEL=0
cd ${ROOT_DIR}
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${ROOT_DIR}/00_run_gpfinder_2blocks.py ${ARGS} --batch_size ${BATCH_SIZE}
")
            TRAIN_ID=$(echo "${TRAIN_OUT}" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
            if [[ -z "${TRAIN_ID}" ]]; then
                echo "FAILED to submit ${TRAIN_JOB}: ${TRAIN_OUT}" >&2
                N_FAILED=$((N_FAILED + 1))
                continue
            fi
            DEP_ARGS=(-w "ended(${TRAIN_ID})")
        fi

        # 2. Attention + gene-cosim eval — 1 GPU, after training ends.
        EVAL_OUT=$(bsub \
            -q "${EVAL_QUEUE}" -G "${GROUP}" \
            -gpu "mode=exclusive_process:num=1" \
            -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
            "${DEP_ARGS[@]}" \
            -o "${LOG_DIR}/${EVAL_JOB}_%J.out" \
            -e "${LOG_DIR}/${EVAL_JOB}_%J.err" \
            -J "${EVAL_JOB}" \
            /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
cd ${ROOT_DIR}
python ${ROOT_DIR}/01_run_eval_gene_emb.py ${ARGS}
")
        EVAL_ID=$(echo "${EVAL_OUT}" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
        if [[ -z "${EVAL_ID}" ]]; then
            echo "FAILED to submit ${EVAL_JOB}: ${EVAL_OUT}" >&2
            N_FAILED=$((N_FAILED + 1))
            continue
        fi

        if [[ "${EVAL_ONLY}" == "1" ]]; then
            echo "Submitted: ${ARM} | known=${GP_KNOWN} discover=${GP_OF_INTEREST} | seed ${SEED} — eval only ${EVAL_ID} (1 GPU, ${EVAL_QUEUE})"
        else
            echo "Submitted: ${ARM} | known=${GP_KNOWN} discover=${GP_OF_INTEREST} | seed ${SEED} — train ${TRAIN_ID} (${N_TRAIN_GPUS} GPU x ${BATCH_SIZE}, ${TRAIN_QUEUE}) -> eval ${EVAL_ID} (1 GPU, ${EVAL_QUEUE}, after ended)"
        fi
    done
done

echo
if [[ ${N_FAILED} -gt 0 ]]; then
    echo "ERROR: ${N_FAILED} bsub call(s) failed, see above." >&2
    exit 1
fi
echo "When these jobs finish, from a farm22 host: bash ${ROOT_DIR}/submit_eval.sh"
