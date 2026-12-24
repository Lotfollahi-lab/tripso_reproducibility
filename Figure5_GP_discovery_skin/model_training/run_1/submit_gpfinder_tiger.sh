#!/bin/bash
# Skin GP discovery (GPFinder) training and attention export on the tiger22 LSF
# cluster (-G s10396). Run from a tiger22 head node: farm22 hosts cannot see these
# queues ("No such queue").
#
# Usage:
#   bash submit_gpfinder_tiger.sh smoke   # 1 small inference job: checks the lightning2 venv and package import on a GPU node
#   bash submit_gpfinder_tiger.sh         # train (2 GPUs) -> eval train/val/test (1 GPU each)
#   EVAL_ONLY=1 bash submit_gpfinder_tiger.sh   # eval jobs only, no dependency
#   # the same evals on farm22 -q gpu (from a farm22 host; gmem=40G keeps them off V100s, no flash there):
#   EVAL_ONLY=1 GROUP=team361 EVAL_QUEUE=gpu EVAL_GPU="mode=exclusive_process:num=1:gmem=40G" TAG=farm22 bash submit_gpfinder_tiger.sh
#   Both may be pending at once: 01_run_eval_attention.py claims each split on lustre, and a
#   duplicate that starts later exits 0 without running.
#
# Jobs:
#   1. skin_gpf    00_run_gpfinder.py on -q training-parallel, 2 GPUs x batch 8 x accumulate 8
#                  (128 cells per optimizer step), then
#                  check_ckpt_blocks.py; only if it passes is output_gpfinder/CHECKS_PASSED written.
#                  The check runs whatever 00_ exits with: under WANDB_MODE=offline, tripso
#                  exits 1 after trainer.fit (wandb.Api lookup of the unsynced run, only used for
#                  training_metrics.csv), so the check itself verifies last.ckpt is the final epoch.
#   2. skin_eval_* 01_run_eval_attention.py per split on -q inference, chained with
#                  -w "ended(<train>)"; each refuses to start without CHECKS_PASSED.
#
# Lab reservation for training (A100 80GB, training-normal):
#   TRAIN_QUEUE=training-normal RESERVATION=lotfollahi-training-normal bash submit_gpfinder_tiger.sh

set -euo pipefail

ROOT_DIR="tripso_reproducibility/05_gpfinder/skin/run_1_fixed"
LOG_DIR="${ROOT_DIR}/logs/gpfinder"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/lightning2/bin/activate"
OUT_DIR="${ROOT_DIR}/output_gpfinder"
MARKER="${OUT_DIR}/CHECKS_PASSED"

# wandb offline: tripso uses WandbLogger(log_model=True), and on 2 GPUs a checkpoint
# upload stalls rank 0 until the NCCL watchdog kills the job. Caches off the NFS home.
CACHE="${ROOT_DIR}/.cache"
mkdir -p "${CACHE}/wandb" "${CACHE}/numba"
ENV_EXPORTS="export WANDB_MODE=offline WANDB_CACHE_DIR=${CACHE}/wandb WANDB_DATA_DIR=${CACHE}/wandb WANDB_ARTIFACT_DIR=${CACHE}/wandb NUMBA_CACHE_DIR=${CACHE}/numba"

GROUP="${GROUP:-s10396}"
TRAIN_QUEUE="${TRAIN_QUEUE:-training-parallel}"
EVAL_QUEUE="${EVAL_QUEUE:-inference}"
RESERVATION="${RESERVATION:-}"
EVAL_ONLY="${EVAL_ONLY:-0}"
EVAL_GPU="${EVAL_GPU:-mode=exclusive_process:num=1}"
TAG="${TAG:-tiger}"  # in eval job/log names, to tell clusters apart
RSV_ARGS=()
if [[ -n "${RESERVATION}" ]]; then RSV_ARGS=(-U "${RESERVATION}"); fi

job_id() { echo "$1" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'; }

if [[ "${1:-}" == "smoke" ]]; then
    OUT=$(bsub -q "${EVAL_QUEUE}" -G "${GROUP}" -gpu "mode=exclusive_process:num=1" \
        -M 16G -R "select[mem>16G] rusage[mem=16G]" -n 2 \
        -o "${LOG_DIR}/smoke_%J.out" -e "${LOG_DIR}/smoke_%J.err" -J skin_smoke \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
${ENV_EXPORTS}
cd ${ROOT_DIR}
python -c \"import gplearner, torch; print(gplearner.__file__, torch.cuda.is_available(), torch.cuda.get_device_name(0))\"
")
    echo "smoke $(job_id "${OUT}")  -> ${LOG_DIR}/smoke_<id>.out should show /nfs/team361/mm58/gplearner/gplearner/__init__.py"
    exit 0
fi

DEP_ARGS=()
if [[ "${EVAL_ONLY}" != "1" ]]; then
    if [[ -e "${OUT_DIR}/checkpoints" ]]; then
        echo "ERROR: ${OUT_DIR}/checkpoints exists; move it aside before retraining" >&2
        exit 1
    fi
    TRAIN_LOG="${LOG_DIR}/train_python.log"
    OUT=$(bsub -q "${TRAIN_QUEUE}" -G "${GROUP}" "${RSV_ARGS[@]}" \
        -gpu "mode=exclusive_process:num=2" \
        -M 100G -R "select[mem>100G] rusage[mem=100G]" -n 8 \
        -o "${LOG_DIR}/skin_gpf_%J.out" -e "${LOG_DIR}/skin_gpf_%J.err" -J skin_gpf \
        /bin/bash -c "
set -o pipefail
source ${ENV} && module load cuda-12.1.1
${ENV_EXPORTS}
cd ${ROOT_DIR}
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python 00_run_gpfinder.py --batch_size 8 --accumulate_grad_batches 8 2>&1 | tee ${TRAIN_LOG}
python check_ckpt_blocks.py --log ${TRAIN_LOG} 2>&1 | tee ${LOG_DIR}/check_ckpt_blocks.log && touch ${MARKER}
")
    TRAIN_ID=$(job_id "${OUT}")
    if [[ -z "${TRAIN_ID}" ]]; then echo "FAILED to submit training: ${OUT}" >&2; exit 1; fi
    echo "train ${TRAIN_ID} (2 GPU, ${TRAIN_QUEUE})"
    DEP_ARGS=(-w "ended(${TRAIN_ID})")
fi

for SPLIT in train val test; do
    if [[ "${SPLIT}" == "train" ]]; then MEM=150G; else MEM=60G; fi
    OUT=$(bsub -q "${EVAL_QUEUE}" -G "${GROUP}" -gpu "${EVAL_GPU}" \
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
        "${DEP_ARGS[@]}" \
        -o "${LOG_DIR}/skin_eval_${SPLIT}_${TAG}_%J.out" -e "${LOG_DIR}/skin_eval_${SPLIT}_${TAG}_%J.err" \
        -J "skin_eval_${SPLIT}_${TAG}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
${ENV_EXPORTS}
cd ${ROOT_DIR}
test -f ${MARKER} || { echo ${MARKER} missing: training or check_ckpt_blocks failed >&2; exit 1; }
python 01_run_eval_attention.py --split ${SPLIT}
")
    EVAL_ID=$(job_id "${OUT}")
    if [[ -z "${EVAL_ID}" ]]; then echo "FAILED to submit eval ${SPLIT}: ${OUT}" >&2; exit 1; fi
    echo "eval ${SPLIT} ${EVAL_ID} (1 GPU, ${EVAL_QUEUE}, ${MEM})"
done

echo
echo "When the evals finish, from a farm22 host:"
echo "  bash ${ROOT_DIR}/submit_derive_cpu.sh new   (SEED/K_EXCLUSIVE/CORR as pinned in step 2)"
