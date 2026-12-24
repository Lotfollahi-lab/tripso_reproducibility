#!/bin/bash
# Train the 3 cell-holdout runs (seed 0 each) in ONE job, sequentially.
# Base only — the Global stage is not needed for these runs (eval/probing use
# the Base model). 2 GPUs, 40 GB RAM. Requires submit_make_holdout.sh to have
# built the filtered datasets first.
# Usage: bash job_scripts/submit_train_holdout.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

SEED=0
RUNS=(no_granja2019 no_mep) # no_hca_bm 

# Chain every run's Base stage into a single command so they run sequentially
# within one job.
CMD="${ACTIVATE}"
for RUN in "${RUNS[@]}"; do
    CMD="${CMD} && \
        NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base"
done

bsub \
    -q training-parallel \
    -G s10396 \
    -gpu 'mode=exclusive_process:num=2' \
    -M 40G \
    -R 'select[mem>40G] rusage[mem=40G]' \
    -m 'farm-gpu0304' \
    -n 4 \
    -o "${LOG_DIR}/holdout_all_seed${SEED}_base_global.out" \
    -e "${LOG_DIR}/holdout_all_seed${SEED}_base_global.err" \
    -J "holdout_train_s${SEED}" \
    "${CMD}"

echo "Submitted: holdout runs (${RUNS[*]}) seed=${SEED} in one sequential job"
