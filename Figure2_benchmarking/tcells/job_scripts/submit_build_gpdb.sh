#!/bin/bash
# Build gpdb_zhu_tcells.csv from Cytopus (7 GP columns).
# Lightweight; runs in spectra_env (which has cytopus).
# Usage: bash job_scripts/submit_build_gpdb.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/build_gpdb"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate"

bsub \
    -q normal -G team292 -n 1 \
    -M 8G -R 'select[mem>8G] rusage[mem=8G]' \
    -o "${LOG_DIR}/%J_build_gpdb.out" \
    -e "${LOG_DIR}/%J_build_gpdb.err" \
    -J zhu_build_gpdb \
    "source ${ENV} && cd ${ROOT_DIR} && python 00_build_gpdb.py"

echo "Submitted: zhu_build_gpdb"
