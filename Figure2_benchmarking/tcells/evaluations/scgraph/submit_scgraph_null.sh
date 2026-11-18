#!/bin/bash
# Random-reference-null scGraph as an LSF dependency chain (one job per (GP, dataset)):
#     means-prep  ->  per-GP array [1-n_gp]  ->  summary
# The means-prep computes+caches the full-dataset gene means once, so each GP array element
# just loads the cache instead of re-reading the (large) expression h5ad. The array uses
# LSB_JOBINDEX to pick its GP; the summary collapses all per-GP CSVs into the two rankings.
#
# Usage:
#   bash submit_scgraph_null.sh <run.py> <n_gp> <mem_G> <dataset> [n_random=50] [extra_flags] [out_dir]
# out_dir redirects the results/dist/summary CSVs (the gene-mean cache stays
# here and is reused), so a variant run never overwrites an existing one.
set -euo pipefail
RUN="$1"; NGP="$2"; MEM="$3"; DS="$4"; NRAND="${5:-50}"; EXTRA="${6:-}"
OUTDIR="${7:-}"
OUT=""; [ -n "$OUTDIR" ] && { mkdir -p "$OUTDIR"; OUT="--out-dir $OUTDIR"; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"; mkdir -p logs
VENV=/software/cellgen/team292/mm58/venvs/state_2026/bin/activate
G=team292
# numba (via scanpy) needs a writable cache dir; the default ~/.cache/numba dies with
# "no locator available" whenever the NFS home is full, so pin it to lustre.
NUMBA=/lustre/scratch126/cellgen/lotfollahi/mm58/.numba_cache
mkdir -p "$NUMBA"
ENV="export NUMBA_CACHE_DIR=$NUMBA; source $VENV;"
sub(){ bsub "$@" | grep -oE 'Job <[0-9]+>' | grep -oE '[0-9]+'; }

MJ=$(sub -q normal -G $G -M ${MEM}G -R "select[mem>${MEM}G] rusage[mem=${MEM}G]" -n 2 \
  -J null_${DS}_means -o logs/%J_means.out -e logs/%J_means.err \
  /bin/bash -c "$ENV python -u $RUN --means-only")
echo "[$DS] means      -> $MJ"

AJ=$(sub -q normal -G $G -M ${MEM}G -R "select[mem>${MEM}G] rusage[mem=${MEM}G]" -n 4 \
  -w "done($MJ)" -J "null_${DS}[1-$NGP]" -o logs/%J_%I.out -e logs/%J_%I.err \
  /bin/bash -c "$ENV python -u $RUN --n-random $NRAND $EXTRA $OUT")
echo "[$DS] GP array    -> $AJ [1-$NGP]"

SJ=$(sub -q normal -G $G -M 20G -R "select[mem>20G] rusage[mem=20G]" \
  -w "done($AJ)" -J null_${DS}_summary -o logs/%J_summary.out -e logs/%J_summary.err \
  /bin/bash -c "$ENV python -u $RUN --summary-only $OUT")
echo "[$DS] summary     -> $SJ"
