#!/bin/bash
# Train the Tripso Lite base model for the 1/5/20-GP runs (seed 0 each).
# Submits 3 GPU jobs: (1) all five single-GP runs chained sequentially in one
# job, (2) lite_5gp, (3) lite_20gp. LSF settings mirror the baseline
# submit_train_lite.sh.
# Usage: bash scripts_lite/job_scripts/submit_train_lite_gpcount.sh

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/train_lite"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

SEED=0

# Submit one GPU job that trains all the given runs sequentially (chained &&).
submit_job() {
    local JOB_NAME=$1
    shift
    local RUNS=("$@")

    local CMD="${ACTIVATE}"
    for RUN in "${RUNS[@]}"; do
        CMD="${CMD} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train_lite.py --run ${RUN} --seed ${SEED}"
    done

    bsub \
        -q training-parallel \
        -G s10396 \
        -gpu 'mode=exclusive_process:num=2' \
        -M 40G \
        -R 'select[mem>40G] rusage[mem=40G]' \
        -m 'farm-gpu0304' \
        -n 4 \
        -o "${LOG_DIR}/${JOB_NAME}_seed${SEED}_base.out" \
        -e "${LOG_DIR}/${JOB_NAME}_seed${SEED}_base.err" \
        -J "${JOB_NAME}_s${SEED}" \
        "${CMD}"

    echo "Submitted: ${JOB_NAME} (runs: ${RUNS[*]}) seed=${SEED}"
}

# Job 1: all five single-GP runs chained in one job.
submit_job lite_1gp \
    lite_1gp_TAL1 lite_1gp_HOXA9 lite_1gp_MEIS1 lite_1gp_GATA1 lite_1gp_IKZF1

# Job 2 and 3: 5-GP and 20-GP runs, one job each.
submit_job lite_5gp  lite_5gp
submit_job lite_20gp lite_20gp
