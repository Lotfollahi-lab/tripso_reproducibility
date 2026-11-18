#!/bin/bash
# Linear probing for the Lite 1/5/20-GP runs (seed 0 each).
# For 1gp runs only the matching GP is available; 5gp/20gp probe all 5 eval GPs.
# CPU only, 40 GB RAM per job (mirrors submit_linear_probing_lite.sh).
# Usage: bash scripts_lite/job_scripts/submit_linear_probing_lite_gpcount.sh

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts_lite"
LOG_DIR="${ROOT_DIR}/logs/linear_probing_lite"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

# Format: "run:seed:GP1,GP2,..."  (only GPs present in that run's embeddings)
JOBS=(
    "lite_1gp_TAL1:0:GP_TAL1"
    "lite_1gp_HOXA9:0:GP_HOXA9"
    "lite_1gp_MEIS1:0:GP_MEIS1"
    "lite_1gp_GATA1:0:GP_GATA1"
    "lite_1gp_IKZF1:0:GP_IKZF1"
    "lite_5gp:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "lite_20gp:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
)

for ENTRY in "${JOBS[@]}"; do
    RUN=$(echo "${ENTRY}" | cut -d: -f1)
    SEED=$(echo "${ENTRY}" | cut -d: -f2)
    GPS_STR=$(echo "${ENTRY}" | cut -d: -f3)

    # Chain all GPs sequentially in a single job
    CMD="${ACTIVATE}"
    IFS=',' read -ra GPS <<< "${GPS_STR}"
    for GP in "${GPS[@]}"; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/05_linear_probing_lite.py --run ${RUN} --seed ${SEED} --gp ${GP}"
    done

    bsub \
        -q normal -G team361 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/${RUN}_seed${SEED}.out" \
        -e "${LOG_DIR}/${RUN}_seed${SEED}.err" \
        -J "lp_${RUN}_s${SEED}" \
        "${CMD}"
    echo "Submitted: lp ${RUN} seed=${SEED} (GPs: ${GPS_STR})"
done
