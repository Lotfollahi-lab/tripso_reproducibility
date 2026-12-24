#!/bin/bash
# expiMap + SPECTRA GP baselines on the Zhu T-cell data, 3 seeds each.
#
# Every seed gets its own directory, matching this pipeline's runs/{run}/seed_{N}/
# convention:
#
#   baselines/expimap/seed_<N>/{model/,train_latent.h5ad,test_latent.h5ad,qc_plots/}
#   baselines/spectra/seed_<N>/{spectra_model_compact,adata_spectra.h5ad,
#                               spectra_latent.h5ad,qc_plots/}
#
# WHAT THE SEED CHANGES
# ---------------------
# Model init / training RNG only. expiMap reads the CANONICAL tripso split (the seed-0
# `main` run's embeddings, joined on `idx`), so every seed trains and is scored on the same
# cells as tripso and the scFM gpMean baselines. SPECTRA is fitted on all cells and the
# split is applied at evaluation time, as in the Tahoe study. est_spectra() has no
# seed argument, so run_spectra.py seeds random/numpy/torch globally.
#
# COST / SIZING
# -------------
# Reference: the equivalent Tahoe jobs (3.77M cells x 5,394 genes) took expimap ~11 h wall,
# 17 GB peak, 1x A100, and spectra ~6.4 d wall, 243 GB peak, CPU only (1000 epochs). This
# dataset is 2.90M x 2,067 and SPECTRA fits 8 global factors instead of 17 GPs x 50 cell
# lines, so both should come in under these.
# SPECTRA densifies X (est_spectra: np.array(X.todense())) — 2.90M x 2,067 float32 = 24 GB,
# and the Tahoe peak was ~3x its dense matrix, hence -M 200G. Each SPECTRA seed also writes
# ~7 GB (adata_spectra.h5ad + latent).
# -q basement (30 d limit) is used for SPECTRA because -q normal caps at 12 h and -q long
# at 48 h; -q gpu allows 7 d, which covers expiMap comfortably.
#
# WHICH GPU (-m "dgx-c11-01 dgx-c11-02", and why it has to be named)
# -----------------------------------------------------------------
# scarches-py310 ships torch 2.0.1, whose kernels cover sm_37..sm_86 — Ampere and older —
# so the GPU has to be chosen deliberately:
#
#   gmodel=NVIDIAA100_SXM4_80GB  -> does not schedule (no queue lists that host).
#   no GPU constraint  -> can land on an H100 (sm_90) and die with
#     "CUDA error: no kernel image is available for execution on the device".
#   gmodel=TeslaV100_SXM2_32GB  -> matches dgx-c11-01 only, because dgx-c11-02's cards are
#     TeslaV100_SXM2_16GB. Both hosts are sm_70 and both are fine for a model this small,
#     so pinning the 32 GB string throws away half the usable pool.
#
# Hence an explicit host list: dgx-c11-01 + dgx-c11-02 (gpu_basement/, 8 V100s each,
# sm_70), the available V100 pool. Override with GPU_HOSTS.
#
# -M 30G: the dense training matrix is 2.32M x 122 float32 = 1.1 GB. A larger memory ask
# (80G) can leave the job pending ("Affinity resource requirement cannot be met") on these
# hosts. gmem=10G fits the 16 GB cards too.
#
# Usage: bash job_scripts/submit_baseline_seeds.sh [SEED ...]      # default: 0 1 2
#   e.g. METHODS=expimap bash job_scripts/submit_baseline_seeds.sh
#        DRY_RUN=1 bash job_scripts/submit_baseline_seeds.sh
#        bash job_scripts/submit_baseline_seeds.sh 1 2
#
# Env knobs: METHODS="expimap spectra"  DRY_RUN=0/1  EPOCHS=<spectra num_epochs>  GPU_HOSTS

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BASE_DIR="${ROOT_DIR}/baselines"
LOG_DIR="${ROOT_DIR}/logs/baselines"
mkdir -p "${LOG_DIR}"

CONDA_ENV="/software/cellgen/team292/mm58/envs/scarches-py310"           # expiMap (scArches)
SPECTRA_ENV="/software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate"

# import scanpy JIT-compiles on the node and numba caches into $HOME by default; a full NFS
# home then kills the job on import. Keep the cache on lustre.
NUMBA_CACHE="${ROOT_DIR}/logs/numba_cache"
mkdir -p "${NUMBA_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
METHODS="${METHODS:-expimap spectra}"
EPOCHS="${EPOCHS:-1000}"
# sm_70 V100 hosts — see the "WHICH GPU" note above before changing this.
GPU_HOSTS="${GPU_HOSTS:-dgx-c11-01 dgx-c11-02}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

echo "methods=${METHODS}  seeds=${SEEDS[*]}  dry_run=${DRY_RUN}"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

for SEED in "${SEEDS[@]}"; do
    for METHOD in ${METHODS}; do
        OUT_DIR="${BASE_DIR}/${METHOD}/seed_${SEED}"
        mkdir -p "${OUT_DIR}"

        case "${METHOD}" in
        expimap)
            if [[ -f "${OUT_DIR}/test_latent.h5ad" ]]; then
                echo "expimap seed ${SEED}: test_latent.h5ad present — skipping"
                continue
            fi
            submit \
                -q gpu -G team361 \
                -m "${GPU_HOSTS}" \
                -gpu 'mode=shared:num=1:gmem=10G' \
                -M 30G -R 'select[mem>30G] rusage[mem=30G]' -n 2 \
                -o "${LOG_DIR}/%J_expimap_s${SEED}.out" \
                -e "${LOG_DIR}/%J_expimap_s${SEED}.err" \
                -J "zhu_expimap_s${SEED}" \
                /bin/bash -c "
module load cuda-12.1.1
module load cellgen/conda
conda activate ${CONDA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== expimap seed ${SEED} | start \$(date +%FT%T) ===\"
cd ${BASE_DIR}/expimap
python run_expimap.py --seed ${SEED} || exit 1
python ${BASE_DIR}/qc_gp_latent.py --method expimap --seed ${SEED}
echo \"=== expimap seed ${SEED} | done \$(date +%FT%T) ===\"
"
            echo "expimap seed ${SEED}: submitted (1x V100, ${GPU_HOSTS}) -> ${OUT_DIR}/"
            ;;

        spectra)
            if [[ -f "${OUT_DIR}/spectra_latent.h5ad" ]]; then
                echo "spectra seed ${SEED}: spectra_latent.h5ad present — skipping"
                continue
            fi
            submit \
                -q basement -G team361 \
                -M 200G -R 'select[mem>200G] rusage[mem=200G]' -n 4 \
                -o "${LOG_DIR}/%J_spectra_s${SEED}.out" \
                -e "${LOG_DIR}/%J_spectra_s${SEED}.err" \
                -J "zhu_spectra_s${SEED}" \
                /bin/bash -c "
source ${SPECTRA_ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}
echo \"=== spectra seed ${SEED} | start \$(date +%FT%T) ===\"
cd ${BASE_DIR}/spectra
python run_spectra.py --seed ${SEED} --num_epochs ${EPOCHS} || exit 1
python ${BASE_DIR}/qc_gp_latent.py --method spectra --seed ${SEED}
echo \"=== spectra seed ${SEED} | done \$(date +%FT%T) ===\"
"
            echo "spectra seed ${SEED}: submitted (CPU, -q basement) -> ${OUT_DIR}/"
            ;;

        *)
            echo "unknown method '${METHOD}' (expimap | spectra)" >&2; exit 1 ;;
        esac
    done
done
