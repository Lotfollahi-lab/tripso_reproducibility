#!/bin/bash
# GPFinder trained on the existing Base models, with n_blocks=2 and use_flash=True
# (see 00_run_gpfinder_2blocks.py).
#
# The jobs of submit_gene_emb.sh, minus the Base stage. GPFinder starts
# from the epoch-19 Base that prepare_base_epoch19.sh stages under
# gene_emb/{arm}/{gp}/output_base_epoch19_{seed}/ (run it first); 00_ refuses to train
# from anything else.
#
# Default grid: the geneformer_trainable arm, 2 directions x 3 seeds = 6 jobs. Each job
# trains and then evaluates, on 1 GPU:
#   1. train — 00_run_gpfinder_2blocks.py with --batch_size 256, i.e. 256 cells per
#              step (and the same steps per epoch) as 2 GPUs x 128.
#              N_TRAIN_GPUS=2 runs 2 x 128 instead (the tnfa seed 0 and 1 runs
#              were trained that way).
#   2. eval  — 01_run_eval_gene_emb.py, straight after, whatever training returned:
#              a completed run can still exit 1 at wandb teardown, and 01_ itself
#              refuses a checkpoint that is missing, partial or 1-block. The job's
#              exit code is the eval's.
#
# Queue: -q gpu -G team361 (farm22, H100 80GB), the same cluster as submit_eval.sh.
# gmem=40G keeps the jobs off the V100s; do not pin gmodel. Override with
# QUEUE= / GROUP= / GPU_SPEC=, or use submit_gpfinder_tiger.sh for the s10396 LSF
# cluster (2-GPU training + separate eval job).
#
# Outputs -> gene_emb/{arm}/{gp_of_interest}/output_gpfinder_{seed}/ under this
# directory. Job names are gpf2b_* (train + eval) / gpf2beval_* (EVAL_ONLY=1).
#
# A run that dies part-way can simply be resubmitted with the same arguments:
# 00_ moves a partial GPFinder aside and retrains it from scratch, and skips a
# complete one.
#
# farm-gpu0203 is excluded by default (jobs there failed with "CUDA error: an illegal
# instruction was encountered"). EXCLUDE_HOSTS="" lifts it; list several hosts
# space-separated.
#
# Usage: bash submit_gpfinder.sh [emb_name] [SEED ...]
#   bash submit_gpfinder.sh                                   # geneformer, trainable, seeds 0 1 2
#   DIRECTIONS="tnfa:tgfb" bash submit_gpfinder.sh geneformer 0   # smoke test
#   FREEZE_EMB=true bash submit_gpfinder.sh geneformer        # frozen arm instead
#   EVAL_ONLY=1 DIRECTIONS="tgfb:tnfa" bash submit_gpfinder.sh geneformer 0
#                                                             # re-run eval of a trained model
#
# DIRECTIONS entries are "gp_known:gp_of_interest".

ROOT_DIR="tripso_reproducibility/05_gpfinder/REVISIONS_2blocks"
LOG_DIR="${ROOT_DIR}/logs/gpfinder"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb artifact staging off the NFS home (a full home makes a COMPLETED run
# exit 1), and do not upload model checkpoints: the upload stalls rank 0 while rank 1
# waits in a collective until the NCCL watchdog kills the job. Metrics still stream.
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

DIRECTIONS="${DIRECTIONS:-tgfb:tnfa tnfa:tgfb}"

QUEUE="${QUEUE:-gpu}"
GROUP="${GROUP:-team361}"
GPU_SPEC="${GPU_SPEC:-mode=exclusive_process:gmem=40G}"
EXCLUDE_HOSTS="${EXCLUDE_HOSTS-farm-gpu0203}"
EVAL_ONLY="${EVAL_ONLY:-0}"

# 256 cells per optimiser step in total, whether 1 x 256 or 2 x 128.
N_TRAIN_GPUS="${N_TRAIN_GPUS:-1}"
BATCH_SIZE=$((256 / N_TRAIN_GPUS))

HOST_SEL=""
for H in ${EXCLUDE_HOSTS}; do
    HOST_SEL="${HOST_SEL} && hname!='${H}'"
done

# bsub prints its own error but still exits non-zero; say so instead of "Submitted".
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
        EVAL_CMD="python ${ROOT_DIR}/01_run_eval_gene_emb.py ${ARGS}"

        if [[ "${EVAL_ONLY}" == "1" ]]; then
            JOB="gpf2beval_${ARM}_${GP_OF_INTEREST}_s${SEED}"
            N_GPUS=1
            STEPS="${EVAL_CMD}"
            WHAT="eval only (1 GPU)"
        else
            JOB="gpf2b_${ARM}_${GP_OF_INTEREST}_s${SEED}"
            N_GPUS="${N_TRAIN_GPUS}"
            STEPS="NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${ROOT_DIR}/00_run_gpfinder_2blocks.py ${ARGS} --batch_size ${BATCH_SIZE}
echo === training exit \$? ===
${EVAL_CMD}"
            WHAT="train (${N_TRAIN_GPUS} GPU x ${BATCH_SIZE}) -> eval, one job"
        fi

        bsub \
            -q "${QUEUE}" -G "${GROUP}" \
            -gpu "${GPU_SPEC}:num=${N_GPUS}" \
            -M "${MEM}" -R "select[mem>${MEM}${HOST_SEL}] rusage[mem=${MEM}]" -n 4 \
            -o "${LOG_DIR}/${JOB}_%J.out" \
            -e "${LOG_DIR}/${JOB}_%J.err" \
            -J "${JOB}" \
            /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
export TRIPSO_WANDB_LOG_MODEL=0
cd ${ROOT_DIR}
${STEPS}
"
        if [[ $? -ne 0 ]]; then
            echo "FAILED to submit ${JOB}" >&2
            N_FAILED=$((N_FAILED + 1))
            continue
        fi

        echo "Submitted: ${ARM} | known=${GP_KNOWN} discover=${GP_OF_INTEREST} | seed ${SEED} — ${WHAT}"
    done
done

echo
if [[ ${N_FAILED} -gt 0 ]]; then
    echo "ERROR: ${N_FAILED} bsub call(s) failed, see above." >&2
    exit 1
fi
echo "When these jobs finish: bash ${ROOT_DIR}/submit_eval.sh"
