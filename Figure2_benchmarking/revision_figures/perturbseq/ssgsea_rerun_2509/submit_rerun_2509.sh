#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J rerun_2509
#BSUB -o tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/ssgsea_rerun_2509/%J_rerun_2509.out
#BSUB -e tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/ssgsea_rerun_2509/%J_rerun_2509.err
#BSUB -M 8G
#BSUB -R "select[mem>8G] rusage[mem=8G]"
#BSUB -n 1

# CPU-only: ssGSEA metacell 80/10/10 probe, GF-trainable gene recovery incl. top-15,
# Suppl Table t1. All outputs *_RERUN_2509*.

DIR=tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/ssgsea_rerun_2509
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
export NUMBA_CACHE_DIR=$DIR/.numba_cache
export MPLCONFIGDIR=$DIR/.mpl_cache
mkdir -p $NUMBA_CACHE_DIR $MPLCONFIGDIR
cd $DIR

set -e
echo "=== [1/3] ssGSEA metacell split + probe"
python rescore_ssgsea_metacell_split.py
echo "=== [2/3] gene recovery top-15"
python gene_recovery_top15_RERUN_2509.py
echo "=== [3/3] Suppl Table t1"
python suppl_table_t1_RERUN_2509.py
echo "Finished rerun_2509"
