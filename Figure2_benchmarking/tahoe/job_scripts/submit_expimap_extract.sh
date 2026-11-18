#!/usr/bin/env bash
#
# Extract EXPIMAP val latents (and, for the integrity check, a regenerated test latent)
# from the already-trained per-seed models under expimap/{,seed_N}/model/.
#
# run_expimap.py only writes train_latent.h5ad / test_latent.h5ad. The linear probing
# evaluation (eval_linear_layer_seeds.py) trains its probe on the val cells of the same
# canonical partition, so val latents have to exist for every seed. No retraining:
# expimap/extract_latent.py loads the saved model and derives the val cells as the
# train/test complement.
#
# CHECKPOINT-INTEGRITY CHECK
# --------------------------
# WITH_TEST names the seeds that also regenerate the test latent, to a NEW file
# (test_latent_regen.h5ad — extract_latent.py refuses to overwrite test_latent.h5ad).
# The script then reports per-GP Pearson r / max|delta| against the stored latent,
# confirming the saved weights reload correctly. Default: seed 0 only.
#
# WHICH GPU
# ---------
# gmodel=TeslaV100_SXM2_32GB, as in submit_baseline_seeds.sh: scarches-py310 ships
# torch 2.0.1, whose kernels stop at sm_86, so H100/H200 cards crash. Do not drop the pin.
#
# This queue (-q gpu, -G team361) lives on the farm22 cluster, NOT tiger22.
#
# Usage:
#   bash job_scripts/submit_expimap_extract.sh              # seeds 0 1 2
#   DRY_RUN=1 bash job_scripts/submit_expimap_extract.sh
#   WITH_TEST="0 1" bash job_scripts/submit_expimap_extract.sh
#   FORCE=1 bash job_scripts/submit_expimap_extract.sh 2
#
# Env knobs: DRY_RUN=0/1  FORCE=0/1  WITH_TEST="0"

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/baselines"
mkdir -p "${LOG_DIR}"

CONDA_ENV="/software/cellgen/team292/mm58/envs/scarches-py310"
NUMBA_CACHE="${ROOT_DIR}/.numba_cache"
mkdir -p "${NUMBA_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
WITH_TEST="${WITH_TEST:-0}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

echo "seeds=${SEEDS[*]}  with_test=${WITH_TEST}  force=${FORCE}  dry_run=${DRY_RUN}"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

for SEED in "${SEEDS[@]}"; do
    # Seed 0 lives flat, matching run_expimap.py's --out_dir default.
    if [[ "${SEED}" == 0 ]]; then
        OUT_DIR="${ROOT_DIR}/expimap"
    else
        OUT_DIR="${ROOT_DIR}/expimap/seed_${SEED}"
    fi

    if [[ ! -d "${OUT_DIR}/model" ]]; then
        echo "expimap seed ${SEED}: no trained model at ${OUT_DIR}/model — skipping" >&2
        continue
    fi

    SPLITS="val"
    for S in ${WITH_TEST}; do [[ "${S}" == "${SEED}" ]] && SPLITS="val test"; done

    # Skip only when there is nothing left to make. The test regeneration writes
    # test_latent_regen.h5ad, so an existing test_latent.h5ad never counts as done.
    if [[ "${FORCE}" != 1 && -f "${OUT_DIR}/val_latent.h5ad" ]]; then
        if [[ "${SPLITS}" == "val" || -f "${OUT_DIR}/test_latent_regen.h5ad" ]]; then
            echo "expimap seed ${SEED}: latents for '${SPLITS}' present — skipping"
            continue
        fi
    fi

    FORCE_FLAG=""
    [[ "${FORCE}" == 1 ]] && FORCE_FLAG="--force"

    submit \
        -q gpu -G team361 \
        -gpu 'mode=shared:num=1:gmem=20G:gmodel=TeslaV100_SXM2_32GB' \
        -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
        -o "${LOG_DIR}/%J_expimap_extract_s${SEED}.out" \
        -e "${LOG_DIR}/%J_expimap_extract_s${SEED}.err" \
        -J "tahoe_expimap_extract_s${SEED}" \
        /bin/bash -c "
module load cuda-12.1.1
module load cellgen/conda
conda activate ${CONDA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== expimap extract seed ${SEED} (${SPLITS}) | start \$(date +%FT%T) ===\"
python ${ROOT_DIR}/expimap/extract_latent.py --seed ${SEED} --splits ${SPLITS} ${FORCE_FLAG} || exit 1
echo \"=== expimap extract seed ${SEED} | done \$(date +%FT%T) ===\"
"
    echo "expimap seed ${SEED}: submitted extract '${SPLITS}' (1x V100 32GB) -> ${OUT_DIR}/"
done
