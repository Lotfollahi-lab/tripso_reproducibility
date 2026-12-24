Fig. 4F: Sinkhorn divergence between cell populations and adult BM (29-50y) LT-HSC in GP space
(original folder 04.6_HSC_revisions/hsc_sinkhorn_divergence).
* Divergences: calculate_sinkhorn_divergence_bidir_reported.py, 50 bootstraps x 750 cells, cost arms
  none / mean / shared_mean (submit_list_conditions.sh, submit_divergence_array.sh, submit_eps_sweep.sh,
  then submit_compile*.sh).
* Final panel (plots/single_shared_mean_eps_0.005.pdf; PI3K and Hypoxia):
     python plot_three_modes.py --single_arm shared_mean --single_epsilon 5e-3
  i.e. the cost matrix scaled by the mean in vivo-in vitro cost, shared across the three Sinkhorn terms,
  epsilon 5e-3.
