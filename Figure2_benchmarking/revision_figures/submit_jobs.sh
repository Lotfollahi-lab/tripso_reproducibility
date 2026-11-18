BASE=tripso_reproducibility/02_benchmarking_revision_figures
LOG=$BASE/logs
ENV_UMAP=/software/cellgen/team292/mm58/venvs/lightning2/bin/activate
ENV_EMD=/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate
mkdir -p "$LOG"

# # 1-3. Perturb-seq TGFb UMAP, one job per seed
# for s in 0 1 2; do
#   bsub -q normal -G team361 -M 64G -R 'select[mem>64G] rusage[mem=64G]' -n 4 \
#     -o $LOG/umap_tgfb_seed${s}.out -e $LOG/umap_tgfb_seed${s}.err -J umap_tgfb_${s} \
#     /bin/bash -c "source $ENV_UMAP; python $BASE/perturbseq/umap_tgfb.py --seed ${s}"
# done

# 4-6. EMD distribution metrics, one job per Tripso freeze-grid model in EMD_MODELS.
# The scFM baselines (scgpt, state, tahoe_from_tuto, scfoundation and the Geneformer
# baselines) are computed separately with the same --model_name command, and
# tripso_gf_train is reused from an existing tripso_gf CSV (REUSE_SOURCES in
# distribution_metrics.py).
EMD_MODELS="tripso_gf_frozen tripso_t_frozen tripso_t_train tripso_s_frozen tripso_s_train"
DEP=""
for m in $EMD_MODELS; do
  bsub -q normal -G team361 -M 150G -R 'select[mem>150G] rusage[mem=150G]' -n 4 \
    -o $LOG/dist_metrics_${m}.out -e $LOG/dist_metrics_${m}.err -J dist_metrics_${m} \
    /bin/bash -c "source $ENV_EMD; python $BASE/perturbseq/emd/distribution_metrics.py --model_name ${m}"
  DEP="${DEP}&&done(dist_metrics_${m})"
done
DEP="${DEP#&&}"

# 7. Combine the per-model CSVs, then the two figures (scatter + ranked Spearman bars).
bsub -q normal -G team361 -M 16G -R 'select[mem>16G] rusage[mem=16G]' -n 1 \
  -w "$DEP" \
  -o $LOG/emd_plots.out -e $LOG/emd_plots.err -J emd_plots \
  /bin/bash -c "source $ENV_EMD; export NUMBA_CACHE_DIR=$BASE/logs/numba_cache; cd $BASE/perturbseq/emd; python distribution_metrics.py --plot && python plot_emd_vs_mixscale.py && python plot_emd_mixscale_spearman.py"

# # 8. Endometrium WNT UMAP (seed 0)
# bsub -q normal -G team361 -M 64G -R 'select[mem>64G] rusage[mem=64G]' -n 4 \
#   -o $LOG/umap_wnt.out -e $LOG/umap_wnt.err -J umap_wnt \
#   /bin/bash -c "source $ENV_UMAP; python $BASE/endometrium/umap_wnt.py"