#!/bin/bash
# Linear probing for the Lite base model: seeds 0-2 x the 5 evaluation GPs.
# CPU only, 40 GB RAM per job (mirrors job_scripts/submit_linear_probing.sh).
# Usage: bash scripts_lite/job_scripts/submit_linear_probing_lite.sh

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/linear_probing_lite"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

SEEDS=(0 1 2)
GPS=(GP_TAL1 GP_HOXA9 GP_MEIS1 GP_GATA1 GP_IKZF1)

for SEED in "${SEEDS[@]}"; do
    # Chain all GPs sequentially in a single job
    CMD="${ACTIVATE}"
    for GP in "${GPS[@]}"; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/05_linear_probing_lite.py --run lite --seed ${SEED} --gp ${GP}"
    done

    bsub \
        -q normal -G team361 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/lite_seed${SEED}.out" \
        -e "${LOG_DIR}/lite_seed${SEED}.err" \
        -J "lp_lite_s${SEED}" \
        "${CMD}"
    echo "Submitted: lp_lite seed=${SEED} (GPs: ${GPS[*]})"
done
