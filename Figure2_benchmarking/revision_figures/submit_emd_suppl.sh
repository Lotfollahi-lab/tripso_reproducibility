#!/bin/bash
# EMD for the three suppl-only Tripso arms + the tripso-only suppl figure.
#
# Produces perturbseq/figures/emd_mixscale_spearman_gpmean_suppl.{pdf,png}: the EMD
# counterpart of perturbseq/scgraph/figures/suppl_meanGP_Corr-Weighted-Fixed.pdf, over the
# same nine Tripso arms (the six freeze-grid arms, computed by submit_jobs.sh, plus the two
# random-init controls and the gpMean ablation computed here).
#
# The three arms are registered in perturbseq/emd/distribution_metrics.py as SUPPL_RUNS and
# are deliberately outside MODEL_ORDER, so this chain does not change the main
# emd_mixscale_spearman{,_gpmean,_gpmean_featured} figures -- see the comment on SUPPL_RUNS
# and the docstring of plot_emd_mixscale_spearman.py. The combined
# distribution_metrics_nt_vs_perturbed.csv does gain these rows (that is where the plot
# reads them from); emd_mixscale_spearman{,_gpmean}.csv stay restricted to MODEL_ORDER.
#
# Job 0 validates the registry on a node before the expensive jobs start: a typo in a run dir
# would otherwise only surface after a 150G job has loaded its embeddings.
#
# Cost: 3 CPU jobs at 150G, ~30-75 min each (tripso_random_train has 2 seeds rather than 3,
# so it is the cheapest).

BASE=tripso_reproducibility/02_benchmarking_revision_figures
LOG=$BASE/logs
ENV_EMD=/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate
mkdir -p "$LOG"

# 0. Registry check: import both modules, resolve the suppl arms' embedding paths and assert
#    the main figures' model set excludes them. Cheap, and it fails fast.
bsub -q normal -G team361 -M 8G -R "select[mem>8G] rusage[mem=8G]" -n 1 \
  -o $LOG/emd_suppl_check.out -e $LOG/emd_suppl_check.err -J emd_suppl_check \
  /bin/bash -c "source $ENV_EMD; cd $BASE/perturbseq/emd; python check_suppl_registry.py"

# 1-3. One job per suppl arm.
SUPPL_MODELS="tripso_random_frozen tripso_random_train tripso_gf_frozen_mean"
DEP=""
for m in $SUPPL_MODELS; do
  bsub -q normal -G team361 -M 150G -R "select[mem>150G] rusage[mem=150G]" -n 4 \
    -w "done(emd_suppl_check)" \
    -o $LOG/dist_metrics_${m}.out -e $LOG/dist_metrics_${m}.err -J dist_metrics_${m} \
    /bin/bash -c "source $ENV_EMD; python $BASE/perturbseq/emd/distribution_metrics.py --model_name ${m}"
  DEP="${DEP}&&done(dist_metrics_${m})"
done
DEP="${DEP#&&}"

# 4. Recombine the per-model CSVs, then the Spearman figures (which also emit the
#    tripso-only suppl figure). NUMBA_CACHE_DIR is pinned to lustre: a full NFS home breaks
#    scanpy imports on the nodes.
bsub -q normal -G team361 -M 16G -R "select[mem>16G] rusage[mem=16G]" -n 1 \
  -w "$DEP" \
  -o $LOG/emd_suppl_plots.out -e $LOG/emd_suppl_plots.err -J emd_suppl_plots \
  /bin/bash -c "source $ENV_EMD; export NUMBA_CACHE_DIR=$BASE/logs/numba_cache; cd $BASE/perturbseq/emd; python distribution_metrics.py --plot && python plot_emd_mixscale_spearman.py"
