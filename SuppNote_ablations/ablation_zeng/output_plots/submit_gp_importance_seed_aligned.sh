#!/bin/bash
#BSUB -q normal
#BSUB -G team361
#BSUB -o tripso_reproducibility/10_ablation_zeng/output_plots/logs/%J_gpimp_aligned.out
#BSUB -e tripso_reproducibility/10_ablation_zeng/output_plots/logs/%J_gpimp_aligned.err
#BSUB -M 60G
#BSUB -R 'select[mem>60G] rusage[mem=60G]'
#BSUB -n 4
#
# Draw the GP-importance similarity panels (g, g2, g3, g-corr, n) with the
# seed-aligned average (cells aligned on obs['idx'] across seeds), after a
# seed-alignment sanity check. Existing PDFs are first copied to _pre_seed_align_2609/.
# Submit: bsub < output_plots/submit_gp_importance_seed_aligned.sh

set -euo pipefail
ROOT_DIR=tripso_reproducibility/10_ablation_zeng
export NUMBA_CACHE_DIR="${ROOT_DIR}/.cache/numba"
export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"
mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}"
source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate

cd "${ROOT_DIR}/output_plots"
BK=_pre_seed_align_2609
mkdir -p "${BK}"
for f in g_importance_random_vs_vanilla_corr.pdf g_gp_importance_overlap_random_erythroid.pdf \
         g2_gp_importance_overlap_random_erythroid_differential.pdf \
         g3_gp_importance_overlap_random_dc_differential.pdf n_gp_importance_vs_size.pdf; do
    [ -e "${BK}/${f}" ] || cp -p "${f}" "${BK}/${f}"
done

echo "=== sanity check ==="; python "${ROOT_DIR}/sanity_checks/check_seed_alignment_gp_importance.py"
echo "=== (g) ===";         python plot_g_gp_importance_random.py
echo "=== (n) ===";         python plot_n_gp_importance_vs_size.py
echo "Done"
