#!/bin/bash
# Data prep (counts + ensembl_id + symbol reindex + HVG) then tokenization.
# Usage: bash job_scripts/submit_prepare_and_tokenize.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/prepare"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q long -G team361 -n 4 \
    -M 600G -R 'select[mem>600G] rusage[mem=600G]' \
    -o "${LOG_DIR}/%J_prepare.out" \
    -e "${LOG_DIR}/%J_prepare.err" \
    -J zhu_prepare \
    "source ${ENV} && python ${SCRIPTS_DIR}/01_prepare_data.py && python ${SCRIPTS_DIR}/02_tokenize.py"

echo "Submitted: zhu_prepare"
