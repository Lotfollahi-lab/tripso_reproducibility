#!/usr/bin/env bash
#
# Seeded linear probing of the MAPK / G2M_checkpoint / UPR GP representations across
# the two tripso gene-embedding arms, EXPIMAP and SPECTRA, seeds 0/1/2.
# Runs eval_linear_layer_seeds.py, one job per method.
#
# PREREQUISITES (checked on disk, not chained — see below)
# --------------------------------------------------------
#   1. val_set embeddings for both trainable tripso arms, all seeds (tiger22):
#        SPLITS=val STAGE=embed FREEZE=false SEEDS="0 1 2" \
#            bash job_scripts/submit_freeze_grid.sh geneformer state_learned
#   2. EXPIMAP val latents, all seeds (farm22):
#        bash job_scripts/submit_expimap_extract.sh
#   SPECTRA needs nothing — its latent covers all cells and is split by idx at eval time.
#
# The tiger22 queues (-q inference/-q training-parallel, -G s10396) and the farm22
# queues (-q gpu, -G team361) are separate LSF clusters, so `-w ended(<id>)` cannot chain
# step 2 to step 1. Run `python eval_linear_layer_seeds.py --list-models` first — it
# prints, in seconds and without touching the data, which (method, seed) entries are
# ready and which are still missing inputs.
#
# QUEUE defaults to tiger22's inference queue but the probe is a single nn.Linear and
# runs fine on farm22's -q gpu -G team361; `bsub -q inference` is rejected outright on a
# farm22 login node, so switch when submitting from there.
#
# Usage:
#   python eval_linear_layer_seeds.py --list-models
#   bash job_scripts/submit_linear_probing_seeds.sh
#   METHODS="Tripso_S" SEEDS="0" MAX_EPOCHS=3 bash job_scripts/submit_linear_probing_seeds.sh
#   QUEUE=gpu GROUP=team361 GPU_SPEC='mode=shared:num=1:gmem=20G' \
#       bash job_scripts/submit_linear_probing_seeds.sh
#
# Env knobs: METHODS SEEDS GPS MAX_EPOCHS QUEUE GROUP GPU_SPEC DRY_RUN=0/1 FORCE=0/1

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/linear_probing_seeds"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# $HOME is chronically near-full; numba's scanpy JIT cache and wandb's staging both land
# there by default and kill the job. Keep them on lustre.
NUMBA_CACHE="${ROOT_DIR}/.numba_cache"
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${NUMBA_CACHE}" "${WANDB_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
METHODS="${METHODS:-Tripso_GF Tripso_S expimap spectra}"
SEEDS="${SEEDS:-0 1 2}"
GPS="${GPS:-MAPK G2M_checkpoint UPR}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"

QUEUE="${QUEUE:-inference}"
GROUP="${GROUP:-s10396}"
GPU_SPEC="${GPU_SPEC:-mode=shared:num=1:gmem=40G}"

echo "methods=${METHODS}  seeds=${SEEDS}  gps=${GPS}  max_epochs=${MAX_EPOCHS}"
echo "queue=${QUEUE} -G ${GROUP}  dry_run=${DRY_RUN}"

FORCE_FLAG=""
[[ "${FORCE}" == 1 ]] && FORCE_FLAG="--force"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

for METHOD in ${METHODS}; do
    # Tripso_S is 2048-d over 17 GPs, and dataset_to_xy pulls every non-GP column into
    # pandas before the probe sees it, so the wide arm needs the larger ask.
    # SPECTRA reads a 2.7 GB latent over all 3.77M cells before subsetting.
    case "${METHOD}" in
        Tripso_S) MEM=200G ;;
        spectra)  MEM=150G ;;
        *)        MEM=100G ;;
    esac

    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        -gpu "${GPU_SPEC}" \
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
        -W 12:00 \
        -o "${LOG_DIR}/%J_probe_${METHOD}.out" \
        -e "${LOG_DIR}/%J_probe_${METHOD}.err" \
        -J "tahoe_probe_${METHOD}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export NUMBA_CACHE_DIR=${NUMBA_CACHE} WANDB_CACHE_DIR=${WANDB_CACHE} WANDB_DATA_DIR=${WANDB_CACHE}
echo \"=== linear probing ${METHOD} seeds ${SEEDS} | start \$(date +%FT%T) ===\"
python ${ROOT_DIR}/eval_linear_layer_seeds.py \
    --methods ${METHOD} --seeds ${SEEDS} --gp_names ${GPS} \
    --max-epochs ${MAX_EPOCHS} ${FORCE_FLAG}
echo \"=== linear probing ${METHOD} | done \$(date +%FT%T) ===\"
"
    echo "${METHOD}: submitted (-M ${MEM}) -> ${ROOT_DIR}/evaluation_metrics_linear/linear_probing_seeds/"
done
