Fig. 4B/C: GP importance vs differentiation (zero-vector ablation) - run_glm.py,
plot_gp_importance_vs_differentiation{,_in_vitro}.ipynb.

Fig. 4D: unbalanced OT between in vivo and in vitro erythroid cells in GATA1 GP space
(OT/, original folder 04.6_HSC_revisions/erythroid_OT; scaled_sinkhorn.py adds cost scaling).
Two configurations:
1) Cluster centroids, unscaled cost (converges without scaling):
     python run_mapping_viz.py --epsilon 1e-3 --output_dir viz_by_cell_type_epsilon_1e-3_n500_unscaled \
         --threshold 1e-9 --load_train True --num_cells 500 --scale_cost None      (OT/submit_unscaled_repro.sh)
2) 1000 cells per class, cost matrix scaled by its mean, epsilon 1e-2, tau 0.9:
     python run_mapping_cells.py --epsilon 1e-2 --tau 0.9 --output_dir cells_epsilon_1e-2_tau_0.9_n1000 \
         --load_train True --num_cells 1000 --scale_cost mean                       (OT/submit_cells_tau.sh)
