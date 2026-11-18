#!/bin/bash
# Render the held-out-donor figure. CPU cluster (farm22, queue `normal`).
#
# Reads only CSVs written by 02.2_benchmark_scFM_endom/split_by_donor -- no datasets, no
# embeddings -- so this is a seconds-long job; it goes through bsub anyway rather than
# running on a login node.
#
# Usage: bash submit_plot.sh [extra args passed to plot_donor_holdout.py]
#   e.g. bash submit_plot.sh --no-value-labels
#        DRY_RUN=1 bash submit_plot.sh

set -u

BASE="$(cd "$(dirname "$0")" && pwd)"
LOG="${BASE}/logs"
mkdir -p "${LOG}" "${BASE}/figures"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
SRC="$(cd "${BASE}/../../.." && pwd)/02.2_benchmark_scFM_endom/split_by_donor"
DRY_RUN="${DRY_RUN:-0}"

if ! bqueues normal >/dev/null 2>&1; then
    echo "ERROR: queue 'normal' is not visible from $(hostname) -- submit from a farm22" >&2
    echo "       login node (the GPU queues are on a different LSF cluster)." >&2
    exit 1
fi

for f in "${SRC}/figures/class_distribution.csv" \
         "${SRC}/evaluation_metrics/donor_split/seed_0/logistic_regression/ct_broad_id_from_WNT.csv"; do
    [ -f "${f}" ] || { echo "ERROR: missing input ${f}" >&2; exit 1; }
done

# NUMBA_CACHE_DIR is pinned to lustre because a full NFS home breaks `import scanpy` on the
# compute nodes; matplotlib's cache is pinned for the same reason.
# No single quotes anywhere in the body -- bsub's /bin/bash -c wrapper cannot take them.
BODY="
source ${ENV}
export NUMBA_CACHE_DIR=${BASE}/.numba_cache
export MPLCONFIGDIR=${BASE}/.mpl_cache
cd ${BASE}
echo started at \$(date +%FT%T)
python plot_donor_holdout.py $*
echo finished at \$(date +%FT%T)
"

if [ "${DRY_RUN}" = "1" ]; then
    echo "bsub -J endom_donor_plot -q normal -n 1 -M 4000"
    echo "${BODY}"
    exit 0
fi

bsub -J endom_donor_plot -q normal -n 1 -M 4000 \
     -R "select[mem>4000] rusage[mem=4000]" \
     -o "${LOG}/plot.out" -e "${LOG}/plot.err" \
     /bin/bash -c "${BODY}"
