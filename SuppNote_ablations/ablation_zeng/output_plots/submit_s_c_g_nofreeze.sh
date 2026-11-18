#!/bin/bash
#BSUB -q normal
#BSUB -G team361
#BSUB -o tripso_reproducibility/10_ablation_zeng/output_plots/logs/%J_s_c_g.out
#BSUB -e tripso_reproducibility/10_ablation_zeng/output_plots/logs/%J_s_c_g.err
#BSUB -M 60G
#BSUB -R 'select[mem>60G] rusage[mem=60G]'
#BSUB -n 4
#
# (s) GP-importance entropy + eta^2, main vs no_freeze
# (c) including c_f1_main_vs_nofreeze.pdf
# (g) including the compact g2/g3 panels
# Submit: bsub < output_plots/submit_s_c_g_nofreeze.sh

set -euo pipefail
ROOT_DIR=tripso_reproducibility/10_ablation_zeng
export NUMBA_CACHE_DIR="${ROOT_DIR}/.cache/numba"
export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"
mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}"
source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate

cd "${ROOT_DIR}/output_plots"
echo "=== (s) entropy / eta2 ==="; python plot_s_gp_importance_entropy_eta2.py
echo "=== (c) ===";                python plot_c_comparison_tripso_lite.py
echo "=== (g) ===";                python plot_g_gp_importance_random.py
echo "Done"
