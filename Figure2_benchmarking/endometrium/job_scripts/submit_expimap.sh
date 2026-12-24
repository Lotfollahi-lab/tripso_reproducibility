#!/usr/bin/env bash
#
# Train EXPIMAP on the endometrium atlas over TRIPSO's data split (split seed 0), one job
# per seed.
#
# EXPIMAP has to be trained on tripso's train split: scoring latents fitted on a different
# split against tripso's idx would leak test cells into training. See run_expimap.py's
# docstring.
#
# WHICH GPU
# ---------
# gmodel=TeslaV100_SXM2_32GB: scarches-py310 ships torch 2.0.1, whose kernels stop at sm_86,
# so an H100/H200 card crashes at runtime. Do NOT drop the pin, and do NOT swap it for an
# A100 pin -- gmodel=NVIDIAA100_SXM4_80GB never schedules on -q gpu here.
#
# This queue (-q gpu, -G team361) lives on the farm22 cluster, NOT tiger22.
#
# MEMORY
# ------
# 100G. The 1.6 GB h5ad is read into memory whole and then sliced into a 250k-cell train and
# a 31k-cell test AnnData, so peak is roughly three copies of the annotated matrix.
#
# Seeds run as independent jobs: each writes only its own expimap_seed<N>/ and its own .gmt,
# so there is nothing to serialise.
#
# Usage:
#   bash job_scripts/submit_expimap.sh                # seeds 0 1 2
#   bash job_scripts/submit_expimap.sh 0              # one seed
#   DRY_RUN=1 bash job_scripts/submit_expimap.sh
#   FORCE=1 bash job_scripts/submit_expimap.sh        # retrain over existing latents
#
# Env knobs: DRY_RUN=0/1  FORCE=0/1

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/expimap"
mkdir -p "${LOG_DIR}"

CONDA_ENV="/software/cellgen/team292/mm58/envs/scarches-py310"
# A full NFS home kills `import scanpy` on the nodes when numba writes its cache.
NUMBA_CACHE="${ROOT_DIR}/.numba_cache"
mkdir -p "${NUMBA_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi
echo "seeds=${SEEDS[*]}  force=${FORCE}  dry_run=${DRY_RUN}"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

for SEED in "${SEEDS[@]}"; do
    OUT_DIR="${ROOT_DIR}/expimap_seed${SEED}"

    if [[ "${FORCE}" != 1 && -f "${OUT_DIR}/test_latent.h5ad" ]]; then
        echo "expimap seed ${SEED}: ${OUT_DIR}/test_latent.h5ad exists -- skipping"
        continue
    fi

    FORCE_FLAG=""
    [[ "${FORCE}" == 1 ]] && FORCE_FLAG="--force"

    # No single quotes inside the job body: LSF mangles them in a `bsub /bin/bash -c` body.
    submit \
        -q gpu -G team361 \
        -gpu "mode=shared:num=1:gmem=20G:gmodel=TeslaV100_SXM2_32GB" \
        -M 100G -R "select[mem>100G] rusage[mem=100G]" -n 4 \
        -o "${LOG_DIR}/%J_expimap_s${SEED}.out" \
        -e "${LOG_DIR}/%J_expimap_s${SEED}.err" \
        -J "endom_expimap_s${SEED}" \
        /bin/bash -c "
module load cuda-12.1.1
module load cellgen/conda
conda activate ${CONDA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== expimap seed ${SEED} | start \$(date +%FT%T) ===\"
python ${ROOT_DIR}/run_expimap.py --seed ${SEED} ${FORCE_FLAG} || exit 1
echo \"=== expimap seed ${SEED} | done \$(date +%FT%T) ===\"
"
    echo "expimap seed ${SEED}: submitted (1x V100 32GB) -> ${OUT_DIR}/"
done

echo
echo "When the latents land, probe them with:"
echo "  python ${ROOT_DIR}/eval_baselines_splits.py --method expimap"
