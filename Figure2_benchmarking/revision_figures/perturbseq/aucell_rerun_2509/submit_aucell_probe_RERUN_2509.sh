#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J aucell_probe_2509
#BSUB -o tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509/%J_aucell_probe.out
#BSUB -e tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509/%J_aucell_probe.err
#BSUB -M 40G
#BSUB -R "select[mem>40G] rusage[mem=40G]"
#BSUB -n 1

# split + probe the three AUCell seeds; needs submit_aucell_seeds_RERUN_2509.sh

DIR=tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/aucell_rerun_2509
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
export NUMBA_CACHE_DIR=$DIR/.numba_cache
export MPLCONFIGDIR=$DIR/.mpl_cache
mkdir -p $NUMBA_CACHE_DIR $MPLCONFIGDIR
cd $DIR

set -e
python aucell_seeds_RERUN_2509.py
echo "Finished aucell_probe_2509"
