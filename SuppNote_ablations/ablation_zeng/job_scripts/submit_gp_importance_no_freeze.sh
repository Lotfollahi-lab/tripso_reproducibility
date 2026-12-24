#!/bin/bash
# GP importance (ablation) for no_freeze, then the GP-attribution analysis vs main.
# Everything is on cluster farm22 (-q gpu and -q normal, both -G team361), so the
# analysis chains on the GPU jobs with -w done().
#
#   6 GPU jobs  mode {mask: 04_gp_importance.py, rand: 04.1_gp_importance_with_random.py}
#               x seed {0,1,2}, one job each (rand took ~1 h/seed for main)
#   2 CPU jobs  scripts/nofreeze_analysis/gp_attribution.py, ATTR_MAP=broad and strict (-w done(all 6))
#
# main's importance (evaluations/gp_importance/main/) is reused, not recomputed.
# farm-gpu0203 is excluded: it has written NaN outputs without erroring.
#
# Usage:
#   bash job_scripts/submit_gp_importance_no_freeze.sh
#   ANALYSIS_ONLY=1 bash job_scripts/submit_gp_importance_no_freeze.sh
#   DRY_RUN=1 bash job_scripts/submit_gp_importance_no_freeze.sh
set -euo pipefail

ROOT_DIR=tripso_reproducibility/10_ablation_zeng
LOG_DIR="${ROOT_DIR}/logs/gp_importance_no_freeze"
mkdir -p "${LOG_DIR}"

ANALYSIS_ONLY="${ANALYSIS_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
SEEDS="${SEEDS:-0 1 2}"
RUN=no_freeze

ENV="export NUMBA_CACHE_DIR=/lustre/scratch126/cellgen/lotfollahi/mm58/.numba_cache; export MPLCONFIGDIR=${LOG_DIR}/mpl_cache; export WANDB_MODE=disabled; source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate; cd ${ROOT_DIR}; set -e"
GPU_OPTS=(-q gpu -G team361 -gpu "mode=exclusive_process:num=1:gmem=40G"
          -M 40G -R "select[mem>40G && hname!='farm-gpu0203'] rusage[mem=40G]" -n 2)
CPU_OPTS=(-q normal -G team361 -M 60G -R "select[mem>60G] rusage[mem=60G]" -n 4)

if [[ "${DRY_RUN}" != 1 ]]; then
    bqueues gpu >/dev/null 2>&1 && bqueues normal >/dev/null 2>&1 || {
        echo "ERROR: queues gpu/normal not visible - run from a farm22 head node" >&2; exit 1; }
fi

submit() {
    local name=$1 dep=$2 body=$3; shift 3
    local dep_opt=()
    [[ -n "${dep}" ]] && dep_opt=(-w "${dep}")
    local cmd=(bsub "$@" "${dep_opt[@]}" -J "${name}"
               -o "${LOG_DIR}/%J_${name}.out" -e "${LOG_DIR}/%J_${name}.err"
               /bin/bash -c "${body}")
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '%q ' "${cmd[@]}" >&2; echo >&2; echo "DRY${RANDOM}"
    else
        "${cmd[@]}" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
    fi
}

DEPS=()
if [[ "${ANALYSIS_ONLY}" != 1 ]]; then
    for MODE in mask rand; do
        [[ "${MODE}" == mask ]] && SCRIPT=04_gp_importance.py || SCRIPT=04.1_gp_importance_with_random.py
        for S in ${SEEDS}; do
            J=$(submit "gpimp_${RUN}_${MODE}_s${S}" "" \
                "${ENV}; module load cuda-12.1.1; python -u scripts/${SCRIPT} --run ${RUN} --seed ${S}" \
                "${GPU_OPTS[@]}")
            echo "gp importance ${RUN} ${MODE} seed ${S} -> ${J}"
            DEPS+=("done(${J})")
        done
    done
fi

DEP=""
if (( ${#DEPS[@]} )); then
    DEP=$(printf '%s && ' "${DEPS[@]}"); DEP="${DEP% && }"
fi
for MAP in broad strict; do
    J=$(submit "gp_attribution_${MAP}" "${DEP}" "${ENV}; ATTR_MAP=${MAP} python -u scripts/nofreeze_analysis/gp_attribution.py" "${CPU_OPTS[@]}")
    echo "analysis (${MAP} driver map) -> ${J}  (waits on: ${DEP:-nothing})"
done
