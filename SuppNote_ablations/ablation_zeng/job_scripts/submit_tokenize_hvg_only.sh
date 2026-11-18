#!/bin/bash
# Tokenize the HVG-only ablation variant (vocab = 2375 HVG genes; all 38 GPs
# still defined via the gpdb). CPU job, 100 GB, mirrors submit_tokenize.sh.
#
# Usage: bash job_scripts/submit_tokenize_hvg_only.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/tokenize"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q normal -G team361 -n 1 \
    -M 100G -R 'select[mem>100G] rusage[mem=100G]' \
    -o "${LOG_DIR}/tokenize_hvg_only.out" \
    -e "${LOG_DIR}/tokenize_hvg_only.err" \
    -J tokenize_hvg_only \
    "source ${ENV} && module load cuda-12.1.1 && python ${SCRIPTS_DIR}/01_tokenize.py --variant hvg_only"

echo "Submitted: tokenize_hvg_only"
