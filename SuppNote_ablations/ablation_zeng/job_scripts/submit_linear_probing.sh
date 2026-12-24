#!/bin/bash
# Submit linear probing jobs: all (run, seed, gp) combinations.
# CPU only, 40 GB RAM per job.
# Usage: bash job_scripts/submit_linear_probing.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/linear_probing"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

# All runs with their seeds and which GPs are available
# Format: "run:seed:GP1,GP2,..."
# For 1gp runs, only the matching GP is available
JOBS=(
    "main:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "main:1:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "main:2:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_hvg:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_freeze:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_freeze:1:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_freeze:2:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_warmup:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "1gp_TAL1:0:GP_TAL1"
    "1gp_HOXA9:0:GP_HOXA9"
    "1gp_MEIS1:0:GP_MEIS1"
    "1gp_GATA1:0:GP_GATA1"
    "1gp_IKZF1:0:GP_IKZF1"
    "5gp:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "20gp:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "30gp:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_gata2_irf1:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_gata2_irf1:1:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_gata2_irf1:2:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_irf2:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_irf1:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
    "no_gata2:0:GP_TAL1,GP_HOXA9,GP_MEIS1,GP_GATA1,GP_IKZF1"
)

for ENTRY in "${JOBS[@]}"; do
    RUN=$(echo "${ENTRY}" | cut -d: -f1)
    SEED=$(echo "${ENTRY}" | cut -d: -f2)
    GPS_STR=$(echo "${ENTRY}" | cut -d: -f3)

    JOB_NAME="lp_${RUN}_s${SEED}"

    # Build one command that runs all GPs sequentially in a single job
    CMD="${ACTIVATE}"
    IFS=',' read -ra GPS <<< "${GPS_STR}"
    for GP in "${GPS[@]}"; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/05_linear_probing.py --run ${RUN} --seed ${SEED} --gp ${GP}"
    done

    bsub \
        -q normal -G team361 \
        -n 4 \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' \
        -o "${LOG_DIR}/${RUN}_seed${SEED}.out" \
        -e "${LOG_DIR}/${RUN}_seed${SEED}.err" \
        -J "${JOB_NAME}" \
        "${CMD}"
    echo "Submitted: ${JOB_NAME} (GPs: ${GPS_STR})"
done
