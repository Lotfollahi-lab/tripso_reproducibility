#!/bin/bash
# Submit tokenization jobs for all 14 variants.
# Each variant runs in its own LSF job (1 CPU, 100 GB).
# Usage: bash job_scripts/submit_tokenize.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/tokenize"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

VARIANTS=(
    main
    no_hvg
    no_gata2_irf1
    no_irf2
    no_irf1
    no_gata2
    1gp_TAL1
    1gp_HOXA9
    1gp_MEIS1
    1gp_GATA1
    1gp_IKZF1
    5gp
    20gp
    30gp
)

for VARIANT in "${VARIANTS[@]}"; do
    bsub \
        -q normal \
        -G team361 \
        -n 1 \
        -M 100G \
        -R 'select[mem>100G] rusage[mem=100G]' \
        -o "${LOG_DIR}/tokenize_${VARIANT}.out" \
        -e "${LOG_DIR}/tokenize_${VARIANT}.err" \
        -J "tokenize_${VARIANT}" \
        "source ${ENV} && module load cuda-12.1.1 && python ${SCRIPTS_DIR}/01_tokenize.py --variant ${VARIANT}"
    echo "Submitted: tokenize_${VARIANT}"
done
