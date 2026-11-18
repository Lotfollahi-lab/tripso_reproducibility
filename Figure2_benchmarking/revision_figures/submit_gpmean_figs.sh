#!/bin/bash
# Redraw every scGraph and EMD figure from the existing result CSVs.
#
#   * The gpMean ablation is drawn as a HOLLOW bar outlined in the Tripso navy -- same
#     model as the solid navy bars with the per-GP transformer replaced by a masked mean.
#     See bar_style() in plot_scgraph_bars.py and _bar_style() in
#     perturbseq/emd/plot_emd_mixscale_spearman.py.
#   * It appears in suppl figures only. The mains are one Tripso arm + the scFM baselines
#     (both Geneformer flavours, Geneformer-95M and Geneformer-104M), on every dataset and
#     in both benchmarks.
#   * gpMean is scored on jiang and endom only (no output_base_gpmean head on tahoe or zhu),
#     so only those two datasets have a hollow bar to draw.
#   * Diagnostic sheet: perturbseq/figures/emd_mixscale_spearman_gpmean_all.{pdf,png} -- all
#     nine Tripso arms AND the six scFM baselines in one ranked panel, for sanity-checking
#     where the controls land relative to the baselines. Not a figure panel.
#
# NOTHING IS RECOMPUTED. Both jobs only re-read existing result CSVs and redraw:
#   scGraph  <- scgraph_null_results_{dataset}_{gp}.csv
#   EMD      <- distribution_metrics_nt_vs_perturbed.csv (already carries the gpMean rows)
# So no embeddings are loaded and no GPU is needed -- these are minutes, not hours.
#
# THE JIANG TOGGLE IS NOT SET HERE. plot_scgraph_bars.py --dataset jiang reads whichever null
# run DATASETS["jiang"]["results_dir"] names (the UNFILTERED one by default) and overwrites
# the perturbseq figures in place; see the DATASETS["jiang"] comment before changing that.
#
# Usage: bash submit_gpmean_figs.sh

BASE=tripso_reproducibility/02_benchmarking_revision_figures
LOG=$BASE/logs
ENV_PLOT=/software/cellgen/team292/mm58/venvs/lightning2/bin/activate
ENV_EMD=/software/cellgen/team292/mm58/venvs/tahoe_2026/bin/activate
mkdir -p "$LOG"

# 1. scGraph: all four datasets (main + suppl, per-GP + meanGP), then the two hand-named
#    combined figures that sit next to their F1 panels.
bsub -q normal -G team361 -M 8G -R "select[mem>8G] rusage[mem=8G]" -n 1 \
  -o $LOG/scgraph_figs_gpmean.out -e $LOG/scgraph_figs_gpmean.err -J scgraph_figs_gpmean \
  /bin/bash -c "source $ENV_PLOT; cd $BASE; python plot_scgraph_bars.py && python endometrium/plot_scgraph_tgfb_wnt.py && python tahoe_100m/plot_scgraph_mapk_upr.py"

# 2. EMD: the four Spearman figures plus the all-arms sheet. NUMBA_CACHE_DIR is pinned to
#    lustre because a full NFS home breaks scanpy imports on the nodes.
bsub -q normal -G team361 -M 16G -R "select[mem>16G] rusage[mem=16G]" -n 1 \
  -o $LOG/emd_figs_gpmean.out -e $LOG/emd_figs_gpmean.err -J emd_figs_gpmean \
  /bin/bash -c "source $ENV_EMD; export NUMBA_CACHE_DIR=$BASE/logs/numba_cache; cd $BASE/perturbseq/emd; python plot_emd_mixscale_spearman.py"
