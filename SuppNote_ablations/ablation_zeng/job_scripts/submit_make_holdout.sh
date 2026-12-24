#!/bin/bash
# Build the 3 cell-holdout tokenized datasets (+ aligned adata) from 'main'.
# CPU only (loads the full adata into memory to subset it).
# Usage: bash job_scripts/submit_make_holdout.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/make_holdout"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV}"

for VARIANT in no_hca_bm no_granja2019 no_mep; do
    bsub \
        -q normal -G team361 \
        -n 1 \
        -M 100G -R 'select[mem>100G] rusage[mem=100G]' \
        -o "${LOG_DIR}/${VARIANT}.out" \
        -e "${LOG_DIR}/${VARIANT}.err" \
        -J "mkholdout_${VARIANT}" \
        "${ACTIVATE} && python ${SCRIPTS_DIR}/08_make_holdout_dataset.py --variant ${VARIANT}"
    echo "Submitted: make_holdout ${VARIANT}"
done
