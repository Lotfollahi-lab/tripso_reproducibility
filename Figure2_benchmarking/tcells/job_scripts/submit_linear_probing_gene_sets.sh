#!/usr/bin/env bash
#
# Linear probing of T_tcr-activation over the CURATED PAPER GENE SETS, across tripso (both
# gene-embedding arms), expiMap and SPECTRA, seeds 0/1/2. Runs scripts/09_linear_probing.py.
#
# Everything lands under
#   evaluations/linear_probing/gene_sets/<set>/<balance>/
# separate from the default-whitelist results (47-gene biorxiv whitelist, tasks
# condition + perturbation_binary).
#
# GENE SETS (built by gene_sets/build_gene_sets.py; see gene_sets/README.md)
# --------------------------------------------------------------------------
#   tcr_paper_all     43 genes  the paper's curated TCR-activation regulator list
#                               (55 curated, 12 have no cells — see EXCLUDED_GENES.txt)
#   tcr_paper_top10   10 genes  strongest by n_total_de_genes at Stim8hr
#   tcr_paper_top5     5 genes
#
# BALANCE ARMS
# ------------
#   full        every NTC control cell. Comparable with the default-whitelist results, but
#               at tcr_paper_top5 that is ~145 perturbed cells against 30,288 NTC (0.48%),
#               so F1 of the minority class is noise-dominated.
#   balanced    NTC downsampled to a shared cached subset (gene_sets/subsample_idx/), so
#               every method and seed is scored on identical cells. Binary is 1:1;
#               multiclass caps NTC at the median per-gene count.
#
# TASKS: perturbation_binary + perturbation_multiclass. NOT `condition` — that task uses
# NTC cells only, so it is gene-list-independent and would just reproduce the
# default-whitelist numbers three times over.
#
# PREREQUISITES (checked on disk, not chained)
# --------------------------------------------
#   1. gene sets built:   python gene_sets/build_gene_sets.py
#   2. val_set embeddings for both tripso arms, all seeds:
#        SPLITS=val STAGE=embed bash job_scripts/submit_seed_grid.sh 1 2
#   3. expiMap val latents, all seeds:
#        bash job_scripts/submit_expimap_extract.sh
#   SPECTRA needs nothing — its latent covers all cells and is split in the probe.
#
# One job per (gene set, balance, model) so a slow arm does not hold up the rest:
# 3 sets x 2 balances x 4 models = 24 jobs, each looping seeds and tasks internally.
#
# Usage:
#   bash job_scripts/submit_linear_probing_gene_sets.sh                  # all 24
#   DRY_RUN=1 bash job_scripts/submit_linear_probing_gene_sets.sh
#   GENE_SETS="tcr_paper_top5" BALANCES="balanced" MODELS="tripso" \
#     SEEDS="0" MAX_EPOCHS=3 bash job_scripts/submit_linear_probing_gene_sets.sh
#
# Env knobs: GENE_SETS BALANCES MODELS SEEDS TASKS MAX_EPOCHS SKLEARN DRY_RUN FORCE
#            QUEUE GROUP GPU_SPEC GPU_HOSTS

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/linear_probing_gene_sets"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# $HOME is chronically near-full; numba's JIT cache for `import scanpy`, matplotlib's font
# cache and wandb's staging all land there by default and kill the job. Keep them on lustre.
NUMBA_CACHE="${ROOT_DIR}/logs/numba_cache"
WANDB_CACHE="${ROOT_DIR}/logs/wandb_cache"
MPL_CACHE="${ROOT_DIR}/logs/mpl_cache"
mkdir -p "${NUMBA_CACHE}" "${WANDB_CACHE}" "${MPL_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
SKLEARN="${SKLEARN:-1}"
GENE_SETS="${GENE_SETS:-tcr_paper_all tcr_paper_top10 tcr_paper_top5}"
BALANCES="${BALANCES:-full balanced}"
MODELS="${MODELS:-tripso tripso_state_learned expimap spectra}"
SEEDS="${SEEDS:-0 1 2}"
TASKS="${TASKS:-perturbation_binary perturbation_multiclass}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"

# The probe is a single nn.Linear, so it is not fussy about the card. Defaults target the
# tiger22 inference queue (where the tripso embeddings are produced), but it runs just as
# well on farm22's -q gpu -G team361 — useful from a farm22 login node, where
# `bsub -q inference` is rejected outright.
QUEUE="${QUEUE:-inference}"
GROUP="${GROUP:-s10396}"
GPU_SPEC="${GPU_SPEC:-mode=shared:num=1:gmem=40G}"
GPU_HOSTS="${GPU_HOSTS:-}"

if [[ ! -f "${ROOT_DIR}/gene_sets/tcr_paper_top5.csv" ]]; then
    echo "ERROR: gene sets not built. Run:" >&2
    echo "    python ${ROOT_DIR}/gene_sets/build_gene_sets.py" >&2
    exit 1
fi

echo "gene_sets=${GENE_SETS}"
echo "balances=${BALANCES}  models=${MODELS}  seeds=${SEEDS}"
echo "tasks=${TASKS}  max_epochs=${MAX_EPOCHS}  sklearn=${SKLEARN}"
echo "queue=${QUEUE} -G ${GROUP}  dry_run=${DRY_RUN}  force=${FORCE}"

HOST_ARG=()
[[ -n "${GPU_HOSTS}" ]] && HOST_ARG=(-m "${GPU_HOSTS}")

FORCE_FLAG=""
[[ "${FORCE}" == 1 ]] && FORCE_FLAG="--force"
SKLEARN_FLAG=""
[[ "${SKLEARN}" == 1 ]] && SKLEARN_FLAG="--sklearn"

submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        return 0
    fi
    bsub "$@"
}

N=0
for GENE_SET in ${GENE_SETS}; do
for BALANCE in ${BALANCES}; do
for MODEL in ${MODELS}; do
    # state_learned is 2048-d; the rest are 512-d or 1-d. dataset_to_xy pulls every non-GP
    # column into pandas, so the wide arm needs the larger ask.
    if [[ "${MODEL}" == "tripso_state_learned" ]]; then
        MEM=150G
    else
        MEM=100G
    fi

    JOB="zhu_probe_${GENE_SET#tcr_paper_}_${BALANCE}_${MODEL}"
    submit \
        -q "${QUEUE}" -G "${GROUP}" \
        ${HOST_ARG[@]+"${HOST_ARG[@]}"} \
        -gpu "${GPU_SPEC}" \
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
        -W 12:00 \
        -o "${LOG_DIR}/%J_${JOB}.out" \
        -e "${LOG_DIR}/%J_${JOB}.err" \
        -J "${JOB}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export NUMBA_CACHE_DIR=${NUMBA_CACHE} WANDB_CACHE_DIR=${WANDB_CACHE} WANDB_DATA_DIR=${WANDB_CACHE}
export MPLCONFIGDIR=${MPL_CACHE}
echo \"=== probe ${GENE_SET} / ${BALANCE} / ${MODEL} seeds ${SEEDS} | start \$(date +%FT%T) ===\"
python ${SCRIPTS_DIR}/09_linear_probing.py \
    --gene-set ${GENE_SET} --balance ${BALANCE} \
    --models ${MODEL} --seeds ${SEEDS} --tasks ${TASKS} \
    --max-epochs ${MAX_EPOCHS} ${SKLEARN_FLAG} ${FORCE_FLAG}
echo \"=== probe ${GENE_SET} / ${BALANCE} / ${MODEL} | done \$(date +%FT%T) ===\"
"
    N=$((N + 1))
done
done
done

echo ""
echo "${N} job(s) -> ${ROOT_DIR}/evaluations/linear_probing/gene_sets/"
echo "logs       -> ${LOG_DIR}/"
