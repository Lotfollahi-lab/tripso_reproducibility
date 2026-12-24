#!/bin/bash
# STEP 3 of 3 -- CPU cluster (farm22). Verify the split survived, score both arms, plot.
#
# Runs after submit_gpu.sh has finished. It cannot be chained to those jobs with -w because
# the GPU queues are on a different LSF cluster, so this script checks for the embeddings on
# disk instead and refuses to start if they are missing.
#
# check_split.py runs first and exits non-zero if the generated embeddings do not match the
# split file, so a mis-wired --split_indices fails here rather than producing
# plausible-looking but leaky metrics.
#
# Usage
#   bash job_scripts/submit_eval.sh
#   SEEDS="0" bash job_scripts/submit_eval.sh
#   STAGE=plot bash job_scripts/submit_eval.sh     # eval | plot | dist | all (default)
#   DRY_RUN=1 bash job_scripts/submit_eval.sh

set -euo pipefail
source "$(dirname "$0")/_common.sh"

STAGE="${STAGE:-all}"

require_queue normal

run_stage() { [ "${STAGE}" = "all" ] || [ "${STAGE}" = "$1" ]; }

EVAL_JOB=""

if run_stage eval; then
    MISSING=""
    for SEED in ${SEEDS}; do
        for SET in train test; do
            P="${RUN_ROOT}/seed_${SEED}/output_base/embeddings/${SET}_set"
            [ -d "${P}" ] || MISSING="${MISSING}
       ${P}"
        done
    done
    [ -z "${MISSING}" ] || die "embeddings missing:${MISSING}
       Run job_scripts/submit_gpu.sh on the GPU cluster and wait for it to finish."

    EVAL_JOB=$(submit "dsplit_eval" \
        -q normal -G team361 -M 100G -R "select[mem>100G] rusage[mem=100G]" -n 4 \
        -oo "${LOG_DIR}/eval.out" -eo "${LOG_DIR}/eval.err" \
        -- "${COMMON_ENV}
python ${ROOT_DIR}/check_split.py --seeds ${SEEDS}
python ${ROOT_DIR}/eval_split.py --seeds ${SEEDS}
")
fi

PLOT_JOB=""

if run_stage plot; then
    PLOT_JOB=$(submit "dsplit_plot" \
        -q normal -G team361 -M 20G -R "select[mem>20G] rusage[mem=20G]" -n 2 \
        $(dep "${EVAL_JOB}") \
        -oo "${LOG_DIR}/plot.out" -eo "${LOG_DIR}/plot.err" \
        -- "${COMMON_ENV}
python ${ROOT_DIR}/plot_split_vs_random.py
")
fi

# Class-balance heatmap. Separate from the plot stage because it re-reads the embedding
# datasets rather than the metric CSVs, so it needs more memory and can only run where the
# arrow files are visible. Chained after plot so figures/summary_long.csv exists for its
# cross-check of scored-vs-present classes.
if run_stage dist; then
    submit "dsplit_dist" \
        -q normal -G team361 -M 50G -R "select[mem>50G] rusage[mem=50G]" -n 2 \
        $(dep "${PLOT_JOB}") \
        -oo "${LOG_DIR}/dist.out" -eo "${LOG_DIR}/dist.err" \
        -- "${COMMON_ENV}
python ${ROOT_DIR}/plot_class_distribution.py --seeds ${SEEDS}
" > /dev/null
fi

echo
echo "Submitted. Outputs:"
echo "  metrics   ${ROOT_DIR}/evaluation_metrics/{random_split,donor_split}/seed_N/"
echo "  figures   ${ROOT_DIR}/figures/"
