#!/bin/bash
# Score the endometrium WNT probe with preCiliated counted as Ciliated (eval.ct_broad_labels),
# and redraw every figure that reads it. CPU cluster (farm22, queue normal). LR head only.
#
#   A fixcil_lp      eval_tripso_arms (Tripso_GF_train s0-2) + eval_baselines_splits (Expimap, Spectra)
#   B fixcil_dsplit  check_split + eval_split (random_split, donor_split, s0-2)
#   C fixcil_lpplot  plot_gp_f1_summary                                     after A
#   D fixcil_dsplot  plot_split_vs_random, plot_class_distribution,
#                    plot_donor_holdout (${REV}/split_by_donor)             after B
#   E fixcil_umap    umap_wnt
#
# Every output goes to a *_fixciliated directory, so existing outputs are not overwritten.
#
# Usage
#   bash job_scripts/submit_fixciliated.sh
#   DRY_RUN=1 bash job_scripts/submit_fixciliated.sh
#   STAGES="C D" bash job_scripts/submit_fixciliated.sh     # a subset, no dependencies

set -euo pipefail

# Hardcoded: bsub < script / relocated copies put $0 in /tmp.
REPRO=tripso_reproducibility
ROOT=${REPRO}/02.2_benchmark_scFM_endom
DSPLIT=${ROOT}/split_by_donor
REV=${REPRO}/02_benchmarking_revision_figures/endometrium
LOG=${ROOT}/logs/fixciliated
SUFFIX=_fixciliated
ENV=/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
SEEDS="0 1 2"
DRY_RUN="${DRY_RUN:-0}"
STAGES="${STAGES:-A B C D E}"

mkdir -p "${LOG}"

if [ "${DRY_RUN}" != "1" ] && ! bqueues normal >/dev/null 2>&1; then
    echo "ERROR: queue normal not visible from $(hostname); submit from a farm22 login node." >&2
    exit 1
fi

# No single quotes anywhere in a body: bsub wraps it in /bin/bash -c.
COMMON_ENV="
set -euo pipefail
source ${ENV}
export NUMBA_CACHE_DIR=${ROOT}/.numba_cache
export MPLCONFIGDIR=${ROOT}/.mpl_cache
export WANDB_CACHE_DIR=${ROOT}/.wandb_cache
export WANDB_DATA_DIR=${ROOT}/.wandb_cache
echo started at \$(date +%FT%T) on \$(hostname)
"

want() { [[ " ${STAGES} " == *" $1 "* ]]; }

# submit <name> <mem_GB> <cores> <dep-jobid-or-empty> <body>; echoes the job id.
submit() {
    local name=$1 mem=$2 cores=$3 dep=$4 body=$5
    local depargs=()
    [ -n "${dep}" ] && depargs=(-w "done(${dep})")
    local mb=$((mem * 1000))
    if [ "${DRY_RUN}" = "1" ]; then
        echo "=== bsub -J ${name} -q normal -G team361 -n ${cores} -M ${mb} ${depargs[*]}" >&2
        echo "${body}" >&2
        echo "999${RANDOM}"
        return
    fi
    bsub -J "${name}" -q normal -G team361 -n "${cores}" -M "${mb}" \
         -R "select[mem>${mb}] rusage[mem=${mb}] span[hosts=1]" "${depargs[@]}" \
         -oo "${LOG}/${name}.out" -eo "${LOG}/${name}.err" \
         /bin/bash -c "${body}" | sed -n "s/^Job <\([0-9]*\)>.*/\1/p"
}

A="" B=""

if want A; then
    A=$(submit fixcil_lp 32 4 "" "${COMMON_ENV}
cd ${ROOT}
python eval_tripso_arms.py --arms Tripso_GF_train --seeds ${SEEDS} --lr-only --out-suffix ${SUFFIX}
python eval_baselines_splits.py --seeds ${SEEDS} --out-suffix ${SUFFIX}
echo finished at \$(date +%FT%T)
")
    echo "A fixcil_lp      ${A}"
fi

if want B; then
    B=$(submit fixcil_dsplit 32 4 "" "${COMMON_ENV}
cd ${DSPLIT}
python check_split.py --seeds ${SEEDS}
python eval_split.py --seeds ${SEEDS} --lr-only --out-suffix ${SUFFIX}
echo finished at \$(date +%FT%T)
")
    echo "B fixcil_dsplit  ${B}"
fi

if want C; then
    C=$(submit fixcil_lpplot 8 1 "${A}" "${COMMON_ENV}
cd ${REV}
python plot_gp_f1_summary.py --suffix ${SUFFIX}
echo finished at \$(date +%FT%T)
")
    echo "C fixcil_lpplot  ${C}"
fi

if want D; then
    D=$(submit fixcil_dsplot 50 2 "${B}" "${COMMON_ENV}
cd ${DSPLIT}
python plot_split_vs_random.py --suffix ${SUFFIX}
python plot_class_distribution.py --seeds ${SEEDS} --suffix ${SUFFIX}
cd ${REV}/split_by_donor
python plot_donor_holdout.py --suffix ${SUFFIX}
echo finished at \$(date +%FT%T)
")
    echo "D fixcil_dsplot  ${D}"
fi

if want E; then
    E=$(submit fixcil_umap 32 4 "" "${COMMON_ENV}
cd ${REV}
python umap_wnt.py --suffix ${SUFFIX}
echo finished at \$(date +%FT%T)
")
    echo "E fixcil_umap    ${E}"
fi

echo "logs: ${LOG}/"
