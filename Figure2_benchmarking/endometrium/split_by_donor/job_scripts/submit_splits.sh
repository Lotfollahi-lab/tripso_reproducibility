#!/bin/bash
# STEP 1 of 3 -- CPU cluster (farm22). Build the held-out-donor split.
#
# The GPU and CPU LSF queues are on different clusters, so this pipeline is three scripts
# with manual handoffs rather than one chain:
#     1. submit_splits.sh   (CPU)  -> splits/donor_holdout.npz
#     2. submit_gpu.sh      (GPU)  -> train + embed
#     3. submit_eval.sh     (CPU)  -> check + eval + plot
#
# Usage
#   bash job_scripts/submit_splits.sh
#   FORCE=1 bash job_scripts/submit_splits.sh    # rebuild even if the split exists
#   DRY_RUN=1 bash job_scripts/submit_splits.sh

set -euo pipefail
source "$(dirname "$0")/_common.sh"

require_queue normal

if [ -f "${SPLIT}" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "Split already present: ${SPLIT}"
    echo "Nothing to do. Re-run with FORCE=1 to rebuild it."
    echo
    echo "Next: run job_scripts/submit_gpu.sh from a GPU-cluster login node."
    exit 0
fi

submit "dsplit_make" \
    -q normal -G team361 -M 30G -R "select[mem>30G] rusage[mem=30G]" -n 2 \
    -oo "${LOG_DIR}/make_splits.out" -eo "${LOG_DIR}/make_splits.err" \
    -- "${COMMON_ENV}
python ${ROOT_DIR}/make_splits.py
" > /dev/null

echo
echo "Submitted. When it finishes, check ${LOG_DIR}/make_splits.out and"
echo "splits/donor_holdout_assignment.csv -- confirm the sizes are near 80/10/10 and that"
echo "every study appears in both train and test."
echo "Then run job_scripts/submit_gpu.sh from a GPU-cluster login node."
