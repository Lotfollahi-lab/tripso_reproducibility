#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J sg_seeds_2509
#BSUB -o tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/score_genes_rerun_2509/%J_sg_seeds.out
#BSUB -e tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/score_genes_rerun_2509/%J_sg_seeds.err
#BSUB -M 150G
#BSUB -R "select[mem>150G] rusage[mem=150G]"
#BSUB -n 4

# score_genes baseline at random_state 0/1/2 on the run_1 split, probed per seed.

DIR=tripso_reproducibility/02_benchmarking_revision_figures/perturbseq/score_genes_rerun_2509
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
export NUMBA_CACHE_DIR=$DIR/.numba_cache
export MPLCONFIGDIR=$DIR/.mpl_cache
mkdir -p $NUMBA_CACHE_DIR $MPLCONFIGDIR
cd $DIR

set -e
python score_genes_seeds_RERUN_2509.py
echo "Finished sg_seeds_2509"
