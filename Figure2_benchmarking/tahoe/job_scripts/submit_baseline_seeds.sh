#!/bin/bash
# Extra seeds for the two TAHOE gene-program baselines, EXPIMAP and SPECTRA.
#
# Seed 0 lives in expimap/ and spectra/ themselves; it is never submitted by this script.
# Every other seed gets its own directory:
#
#   expimap/seed_<N>/{model/,train_latent.h5ad,test_latent.h5ad,qc_plots/}
#   spectra/seed_<N>/{spectra_model_compact,adata_spectra.h5ad,spectra_latent.h5ad,qc_plots/}
#
# WHAT THE SEED CHANGES
# ---------------------
# Only model initialisation / training RNG. The train/test split is NOT re-drawn: both
# methods use the fixed TAHOE_global_model/embeddings train_set/test_set (expimap
# directly, spectra at evaluation time by idx), so seeds are directly comparable with each
# other and with the tripso runs.
#
# est_spectra() has no seed argument, so run_spectra.py seeds random/numpy/torch globally
# before calling it.
#
# COST (per seed)
# ---------------
#   expimap  ~11 h wall, 17 GB peak, 1x A100
#   spectra  ~6.4 d wall, 243 GB peak, CPU only (1000 epochs) -> -q basement
# Each SPECTRA seed writes ~14 GB (adata_spectra.h5ad 11.6 GB + latent 2.7 GB).
#
# WHICH GPU (gmodel=TeslaV100_SXM2_32GB; the pin is required)
# ------------------------------------------------------------
# scarches-py310 ships torch 2.0.1, whose kernels cover sm_37..sm_86 — Ampere and older.
# Without a pin the job can land on an H100 (sm_90) and die with "CUDA error: no kernel
# image is available for execution on the device". gmodel=NVIDIAA100_SXM4_80GB does not
# schedule (no queue lists that host). gmodel=TeslaV100_SXM2_32GB (sm_70) works.
#
# gmem=40G would exclude the 32 GB V100s, so this asks for 20G — still far above the
# job's GPU footprint. A V100 is slower than the A100 timing above; -q gpu allows 7 days.
#
# Usage: bash job_scripts/submit_baseline_seeds.sh [SEED ...]      # default: 1 2
#   e.g. METHODS=expimap bash job_scripts/submit_baseline_seeds.sh
#        DRY_RUN=1 bash job_scripts/submit_baseline_seeds.sh 1 2 3
#
# Env knobs: METHODS="expimap spectra"  DRY_RUN=0/1
#
# Afterwards, extract EXPIMAP val latents (submit_expimap_extract.sh) and score the seeds
# with eval_linear_layer_seeds.py.

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

CONDA_ENV="/software/cellgen/team292/mm58/envs/scarches-py310"          # expimap (scarches)
SPECTRA_ENV="/software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate"

# import scanpy JIT-compiles on the node and numba caches into $HOME by default; a full NFS
# home then kills the job on import. Keep the cache on lustre.
NUMBA_CACHE="${ROOT_DIR}/.numba_cache"
mkdir -p "${NUMBA_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
METHODS="${METHODS:-expimap spectra}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(1 2); fi

echo "methods=${METHODS}  seeds=${SEEDS[*]}  dry_run=${DRY_RUN}"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

for SEED in "${SEEDS[@]}"; do
    if [[ "${SEED}" == 0 ]]; then
        echo "seed 0 is the existing run in expimap/ and spectra/ — skipping"
        continue
    fi

    for METHOD in ${METHODS}; do
        OUT_DIR="${ROOT_DIR}/${METHOD}/seed_${SEED}"
        mkdir -p "${OUT_DIR}"

        case "${METHOD}" in
        expimap)
            if [[ -f "${OUT_DIR}/test_latent.h5ad" ]]; then
                echo "expimap seed ${SEED}: test_latent.h5ad present — skipping"
                continue
            fi
            submit \
                -q gpu -G team361 \
                -gpu 'mode=shared:num=1:gmem=20G:gmodel=TeslaV100_SXM2_32GB' \
                -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
                -o "${OUT_DIR}/%J_expimap.out" \
                -e "${OUT_DIR}/%J_expimap.err" \
                -J "tahoe_expimap_s${SEED}" \
                /bin/bash -c "
module load cuda-12.1.1
module load cellgen/conda
conda activate ${CONDA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== expimap seed ${SEED} | start \$(date +%FT%T) ===\"
cd ${ROOT_DIR}/expimap
python run_expimap.py --seed ${SEED} || exit 1
python output_qc.py --run_seed ${SEED}
echo \"=== expimap seed ${SEED} | done \$(date +%FT%T) ===\"
"
            echo "expimap seed ${SEED}: submitted (1x V100 32GB) -> ${OUT_DIR}/"
            ;;

        spectra)
            if [[ -f "${OUT_DIR}/spectra_latent.h5ad" ]]; then
                echo "spectra seed ${SEED}: spectra_latent.h5ad present — skipping"
                continue
            fi
            # -q basement: a fit takes ~6.4 days, past every shorter queue's limit.
            submit \
                -q basement -G team361 \
                -M 300G -R 'select[mem>300G] rusage[mem=300G]' -n 4 \
                -o "${OUT_DIR}/%J_spectra.out" \
                -e "${OUT_DIR}/%J_spectra.err" \
                -J "tahoe_spectra_s${SEED}" \
                /bin/bash -c "
module load cuda-12.1.1
source ${SPECTRA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== spectra seed ${SEED} | start \$(date +%FT%T) ===\"
cd ${ROOT_DIR}/spectra
python run_spectra.py --seed ${SEED} || exit 1
python output_qc.py --run_seed ${SEED}
echo \"=== spectra seed ${SEED} | done \$(date +%FT%T) ===\"
"
            echo "spectra seed ${SEED}: submitted (CPU, -q basement, ~6.5 d) -> ${OUT_DIR}/"
            ;;

        *)
            echo "unknown method '${METHOD}' (expimap | spectra)" >&2; exit 1 ;;
        esac
    done
done
