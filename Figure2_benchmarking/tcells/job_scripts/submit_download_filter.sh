#!/bin/bash
# Download + filter the 8 cell-level h5ads (4 donors x {Rest, Stim8hr}; Stim48hr excluded
# to save space), deleting each raw file after filtering so peak disk stays low. LSF job
# array (one task per file), then an on-disk concat job.
#
#   bash job_scripts/submit_download_filter.sh
#
# Concurrency is capped (%N) so peak disk ~= N raw files (~170 GB each). Resume-safe:
# re-running skips files whose filtered part already exists.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/download_filter"
mkdir -p "${LOG_DIR}" "${ROOT_DIR}/data/filtered_parts"

TASK="${ROOT_DIR}/job_scripts/_dl_filter_task.sh"
ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

MAX_CONCURRENT="${MAX_CONCURRENT:-3}"   # peak disk ~= 3 x 170 GB

# One task per file (8 files), capped at MAX_CONCURRENT running at once.
# 600G: backed subsetting transiently loads ~the full raw matrix (up to ~161 GB) plus the
# filtered subset; 300G OOM'd on the larger stimulated files.
bsub \
    -q normal -G team292 -n 4 \
    -M 600G -R 'select[mem>600G] rusage[mem=600G]' \
    -J "zhu_dl[1-8]%${MAX_CONCURRENT}" \
    -o "${LOG_DIR}/%J_%I.out" \
    -e "${LOG_DIR}/%J_%I.err" \
    "bash ${TASK} \$LSB_JOBINDEX"
echo "Submitted array: zhu_dl[1-8]%${MAX_CONCURRENT}"

# Concatenate all filtered parts once the whole array is done.
bsub \
    -q normal -G team292 -n 4 \
    -M 500G -R 'select[mem>500G] rusage[mem=500G]' \
    -w "done(zhu_dl)" \
    -J "zhu_concat" \
    -o "${LOG_DIR}/%J_concat.out" \
    -e "${LOG_DIR}/%J_concat.err" \
    "source ${ENV} && cd ${ROOT_DIR} && python 00_preprocessing.py --concat-only"
echo "Submitted: zhu_concat (waits for zhu_dl)"
