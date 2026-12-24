#!/bin/bash
# gpMean baseline: Geneformer gene-embedding average per GP, for Zhu T-cells.
# Produces runs/geneformer/embeddings/test_set/ — this is BOTH the Geneformer method
# AND the test-only split source (idx + metadata) the scGPT/STATE/Tahoe extractors join on.
# Usage: bash job_scripts/submit_gpmean_geneformer.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/%J_geneformer.out" \
    -e "${LOG_DIR}/%J_geneformer.err" \
    -J zhu_gpmean_geneformer \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${ROOT_DIR}/baselines/gpmean/run_baseline.py --model_name geneformer --batch_size 128
"

echo "Submitted: zhu_gpmean_geneformer -> runs/geneformer/embeddings/test_set/"
