#!/bin/bash
# DE-quality-filter the existing 8 filtered parts (non-targeting controls + perturbations
# passing the DE-stats filter) and concat them in memory into a single small file:
#   data/zhu_tcells_filtered_de.h5ad   (~2.9M cells, ~100 GB)
#
# Reads each part in backed mode and only loads the kept rows, so the full 19.1M-cell
# matrix is never materialised. Peak memory ~200 GB (kept subsets ~100 GB, transiently
# doubled by the in-memory concat) -> request a generous node.
#
#   bash job_scripts/submit_filter_de.sh
#
# After this succeeds and you've spot-checked the output, the full 664 GB
# data/zhu_tcells_filtered.h5ad can be deleted.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/filter_de"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

bsub \
    -q long -G team292 -n 4 \
    -M 350G -R 'select[mem>350G] rusage[mem=350G]' \
    -J "zhu_filter_de" \
    -o "${LOG_DIR}/%J.out" \
    -e "${LOG_DIR}/%J.err" \
    "source ${ENV} && cd ${ROOT_DIR} && python 00_preprocessing.py --filter-de"
echo "Submitted: zhu_filter_de"
