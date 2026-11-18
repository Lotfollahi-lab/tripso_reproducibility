#!/bin/bash
# One array task: download ONE raw h5ad, filter it, delete the raw to reclaim space.
# Called by submit_download_filter.sh as:  bash _dl_filter_task.sh $LSB_JOBINDEX
# Resume-safe: if the filtered part already exists, skips the download.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate

# Stim48hr is intentionally excluded (save space): only Rest + Stim8hr, 4 donors = 8 files.
BUCKET="s3://genome-scale-tcell-perturb-seq/marson2025_data"
STEMS=(D1_Rest D1_Stim8hr \
       D2_Rest D2_Stim8hr \
       D3_Rest D3_Stim8hr \
       D4_Rest D4_Stim8hr)

IDX="$1"
STEM="${STEMS[$((IDX-1))]}"
RAW="data/${STEM}.assigned_guide.h5ad"
PART="data/filtered_parts/${STEM}.filtered.h5ad"

mkdir -p data/filtered_parts

if [ -f "$PART" ]; then
    echo "[$STEM] filtered part already exists -> skip"
    rm -f "$RAW" 2>/dev/null || true
    exit 0
fi

# Skip the download if the raw is already present AND complete (size matches S3). This
# makes re-filtering (e.g. after an OOM) cheap — no re-download of the 145-161 GB files.
KEY="marson2025_data/${STEM}.assigned_guide.h5ad"
EXPECTED=$(aws s3api head-object --no-sign-request \
    --bucket genome-scale-tcell-perturb-seq --key "$KEY" \
    --query ContentLength --output text 2>/dev/null || echo "")
if [ -s "$RAW" ] && [ -n "$EXPECTED" ] && [ "$(stat -c%s "$RAW")" = "$EXPECTED" ]; then
    echo "[$STEM] raw already downloaded & complete ($(du -h "$RAW" | cut -f1)) -> skip download"
else
    echo "[$STEM] downloading $(date) ..."
    aws s3 cp --no-sign-request "${BUCKET}/${STEM}.assigned_guide.h5ad" "$RAW"
    echo "[$STEM] downloaded: $(du -h "$RAW" | cut -f1)"
fi

echo "[$STEM] filtering $(date) ..."
python 00_preprocessing.py --file "$RAW"

if [ -s "$PART" ]; then
    echo "[$STEM] filtered OK ($(du -h "$PART" | cut -f1)) -> deleting raw"
    rm -f "$RAW"
    echo "[$STEM] done $(date)"
else
    echo "[$STEM] ERROR: filtered part missing/empty; keeping raw for debugging" >&2
    exit 1
fi
