#!/bin/bash
#BSUB -q normal
#BSUB -G team361            # groupname for billing
#BSUB -o %J_pubfigs.out     # output file
#BSUB -e %J_pubfigs.err     # error file
#BSUB -M 60G                # RAM (PHATE on the erythroid subset is the heavy step)
#BSUB -R 'select[mem>60G] rusage[mem=60G]'
#BSUB -n 4                  # number of cores
#
# Generate the Zeng ablation figures (a–h).
# All scripts save editable PDFs (pdf.fonttype=42) into this directory.
#
# Run on a compute node (do NOT run on the login node):
#     bsub < output_plots/submit_plots.sh
# or interactively from output_plots/ after activating the env below.

set -e
source ~/.bashrc
module load cuda-12.1.1

# tripso venv provides scanpy/anndata/datasets + tripso (needed by d, g, h).
source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate

cd "$(dirname "$0")"

echo "=== (a) effect of HVG ===";              python plot_a_effect_of_hvg.py
echo "=== (b) effect of #GPs ===";             python plot_b_effect_of_num_gps.py
echo "=== (c) comparison vs tripso-lite ===";  python plot_c_comparison_tripso_lite.py
echo "=== (d) importance vs DEG ===";          python plot_d_importance_vs_deg.py
echo "=== (e) noise ablation (Pro-B) ===";     python plot_e_noise_ablation_proB.py
echo "=== (f) reconstruction vs #GPs ===";     python plot_f_reconstruction_vs_num_gps.py
echo "=== (g) GP importance (random) ===";     python plot_g_gp_importance_random.py
echo "=== (h) holdout PHATE ===";              python plot_h_holdout_phate.py
echo "=== (i) GP corr: main vs lite ===";      python plot_i_gp_corr_lite.py
echo "=== (j) warmup collapse ===";            python plot_j_warmup_collapse.py
echo "=== (k) gene-emb F1 (38 GP) ===";        python plot_k_gene_emb_f1.py
echo "=== (l) combined-GP importance ===";     python plot_l_combined_gp_importance.py
echo "=== (o) gene-emb full dim, 5 GP ===";    python plot_o_gene_emb_5gp_f1.py
echo "=== (m) combined-GP importance vs DEG ==="; python plot_m_combined_importance_vs_deg.py
echo "=== (n) GP importance vs GP size ===";      python plot_n_gp_importance_vs_size.py
echo "=== (q) hybrid GP F1 ===";                  python plot_q_hybrid_f1.py
echo "=== (r) hybrid GP gene importance ===";     python plot_r_hybrid_gene_importance.py
echo "=== (s) GP-importance entropy / eta2 ===";   python plot_s_gp_importance_entropy_eta2.py

echo "All publication figures written to $(pwd)"
