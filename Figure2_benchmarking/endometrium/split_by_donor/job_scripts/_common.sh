# Shared helpers for the split_by_donor job scripts. Sourced, not executed.
#
# The GPU queues (training-parallel, inference) and the CPU queue (normal) live on
# DIFFERENT LSF clusters, so a job id from one is meaningless to the other and `-w
# ended(<id>)` cannot span them. That is why the pipeline is three scripts rather than
# one: each submits a chain that stays inside a single cluster, and the handoffs between
# them are manual. require_queue below turns "submitted from the wrong login node" into
# an immediate, explicit error instead of a job that pends forever.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../split_by_donor
PARENT_DIR="$(cd "${ROOT_DIR}/.." && pwd)"                    # .../02.2_benchmark_scFM_endom
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

SPLIT="${ROOT_DIR}/splits/donor_holdout.npz"
RUN_ROOT="${ROOT_DIR}/runs/geneformer_donor_holdout"

SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-0}"

# NUMBA_CACHE_DIR is pinned to lustre because a full NFS home makes `import scanpy` fail on
# the compute nodes; WANDB_* likewise, because a full home makes a completed training run
# exit 1 and break a done()-based dependency chain.
COMMON_ENV="
source ${ENV}
export NUMBA_CACHE_DIR=${PARENT_DIR}/.numba_cache
export WANDB_CACHE_DIR=${PARENT_DIR}/.wandb_cache
export WANDB_DATA_DIR=${PARENT_DIR}/.wandb_cache
"

die() { echo "ERROR: $*" >&2; exit 1; }

require_queue() {
    if ! bqueues "$1" >/dev/null 2>&1; then
        die "queue '$1' is not available from $(hostname) (LSF cluster '$(lsid 2>/dev/null | sed -n 's/^My cluster name is //p')').
       The GPU and CPU queues are on separate clusters. Submit this script from a login
       node that can see '$1' -- run 'bqueues $1' to check before retrying."
    fi
}

# submit <job-name> <bsub-args...> -- <body>
# Echoes the numeric job id on stdout so callers can chain with -w; everything else goes
# to stderr, because callers capture stdout into job-id variables.
submit() {
    local name="$1"; shift
    local args=() body=""
    while [ "$1" != "--" ]; do args+=("$1"); shift; done
    shift; body="$1"

    if [ "${DRY_RUN}" = "1" ]; then
        {
            echo "=== ${name}"
            echo "bsub -J ${name} ${args[*]}"
            echo "${body}"
            echo
        } >&2
        echo "999999"   # placeholder id so the rest of the chain still prints
        return
    fi
    bsub -J "${name}" "${args[@]}" /bin/bash -c "${body}" \
        | tee /dev/stderr | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
}

# dep <job-id> -> the -w argument, or nothing.
# ended() rather than done(): a finished tripso run can still exit non-zero while flushing
# its wandb cache, which would strand every downstream job.
dep() { [ -n "$1" ] && echo "-w ended($1)" || true; }
