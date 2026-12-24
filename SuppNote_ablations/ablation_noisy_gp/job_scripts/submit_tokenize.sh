#!/bin/bash
# Tokenize the Zeng dataset for the noisy-GP ablation (single variant).
# Prerequisites: run scripts/00_make_gpdb.py first, and ensure
#   data/processed/zeng.h5ad exists (symlink from 10_ablation_zeng).
# Usage: bash job_scripts/submit_tokenize.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/tokenize"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q normal \
    -G team361 \
    -n 1 \
    -M 100G \
    -R 'select[mem>100G] rusage[mem=100G]' \
    -o "${LOG_DIR}/tokenize_noisy_gp.out" \
    -e "${LOG_DIR}/tokenize_noisy_gp.err" \
    -J "tokenize_noisy_gp" \
    "source ${ENV} && module load cuda-12.1.1 && python ${SCRIPTS_DIR}/01_tokenize.py"

echo "Submitted: tokenize_noisy_gp"
