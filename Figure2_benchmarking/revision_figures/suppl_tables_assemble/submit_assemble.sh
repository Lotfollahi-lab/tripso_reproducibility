#!/bin/bash
# Build supplementary_tables.xlsx (one tab per supplementary table) on a compute node.
# singlecellatlas has pandas + openpyxl + anndata (T6 reads the Tahoe h5ad var, backed).
# Light CSV I/O plus one backed h5ad open; 8G is ample.
#
#     bash submit_assemble.sh

BASE=tripso_reproducibility/02_benchmarking_revision_figures
DIR=$BASE/suppl_tables_assemble
PY=/software/cellgen/team361/mm58/envs/singlecellatlas/bin/python
LOG=$DIR/logs
mkdir -p "$LOG"

bsub -q normal -G team361 -M 8G -R "select[mem>8G] rusage[mem=8G]" -n 1 \
  -o $LOG/assemble.out -e $LOG/assemble.err -J suppl_tables_assemble \
  /bin/bash -c "export MPLBACKEND=Agg; export NUMBA_CACHE_DIR=$BASE/logs/numba_cache; cd $DIR; $PY assemble_suppl_tables.py"
