#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -J scgraph_equiv_2509
#BSUB -o tripso_reproducibility/02_benchmarking_revision_figures/scgraph_upstream_check_2509/%J_check.out
#BSUB -e tripso_reproducibility/02_benchmarking_revision_figures/scgraph_upstream_check_2509/%J_check.err
#BSUB -M 4G
#BSUB -R "select[mem>4G] rusage[mem=4G]"
#BSUB -n 1

# Local scGraph cores vs upstream Islander scGraph on synthetic data (state_2026 = env of the benchmark runs).
DIR=tripso_reproducibility/02_benchmarking_revision_figures/scgraph_upstream_check_2509
source /software/cellgen/team292/mm58/venvs/state_2026/bin/activate
export NUMBA_CACHE_DIR=$DIR/.numba_cache
mkdir -p $NUMBA_CACHE_DIR
cd $DIR
python check_equivalence.py
