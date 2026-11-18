#!/bin/bash
# Gene-importance vs. differential-expression pipeline (Zeng, main run).
#
# For each scenario:
#   1) GPU job  -> 09_gene_importance_cosim.py  (tripso env; seeds 0-2 sequential)
#   2) CPU job  -> 10_pseudobulk_deg.py          (spectra_env: decoupler + pydeseq2)
#   3) CPU job  -> plots/plot_importance_vs_deg.py (tripso env), depends on 1+2 for
#                  ALL scenarios (it reads every scenario's outputs and makes the
#                  combined panel).
#
# Usage: bash job_scripts/submit_gene_importance_vs_deg.sh

set -euo pipefail

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/gene_importance_vs_deg"
mkdir -p "${LOG_DIR}"

TRIPSO_ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
DEG_ENV="/software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate"

TRIPSO_ACTIVATE="source ${TRIPSO_ENV} && module load cuda-12.1.1"
DEG_ACTIVATE="source ${DEG_ENV}"

SCENARIOS=(hoxa9_hsc_vs_myeloid gata1_early_vs_late_ery irf1_cdc_vs_pdc)

# Collect job names the plot must wait for.
DEP_NAMES=()

# ── 1) GPU cosim jobs (one per scenario; seeds 0-2 sequential) ───────────────
for SC in "${SCENARIOS[@]}"; do
    JOB="gimp_cosim_${SC}"
    CMD="${TRIPSO_ACTIVATE}"
    for SEED in 0 1 2; do
        CMD="${CMD} && python ${SCRIPTS_DIR}/09_gene_importance_cosim.py --scenario ${SC} --seed ${SEED}"
    done
    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 2 \
        -o "${LOG_DIR}/cosim_${SC}.out" \
        -e "${LOG_DIR}/cosim_${SC}.err" \
        -J "${JOB}" \
        "${CMD}"
    echo "Submitted cosim (GPU): ${SC} (seeds 0-2 sequential)"
    DEP_NAMES+=("${JOB}")
done

# # ── 2) CPU pseudobulk DEG jobs (one per scenario; spectra_env) ───────────────
# for SC in "${SCENARIOS[@]}"; do
#     JOB="gimp_deg_${SC}"
#     CMD="${DEG_ACTIVATE} && python ${SCRIPTS_DIR}/10_pseudobulk_deg.py --scenario ${SC}"
#     bsub \
#         -q normal -G team361 \
#         -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
#         -o "${LOG_DIR}/deg_${SC}.out" \
#         -e "${LOG_DIR}/deg_${SC}.err" \
#         -J "${JOB}" \
#         "${CMD}"
#     echo "Submitted DEG (CPU): ${SC}"
#     DEP_NAMES+=("${JOB}")
# done

# # ── 3) Plot job, dependent on every cosim + DEG job above ────────────────────
# DEP=$(printf 'done(%s) && ' "${DEP_NAMES[@]}")
# DEP="${DEP% && }"
# PLOT_CMD="${TRIPSO_ACTIVATE} && python ${SCRIPTS_DIR}/plots/plot_importance_vs_deg.py"
# bsub \
#     -q normal -G team361 \
#     -M 30G -R 'select[mem>30G] rusage[mem=30G]' -n 2 \
#     -w "${DEP}" \
#     -o "${LOG_DIR}/plot.out" \
#     -e "${LOG_DIR}/plot.err" \
#     -J "gimp_plot" \
#     "${PLOT_CMD}"
# echo "Submitted plot (CPU), waiting on: ${DEP}"
