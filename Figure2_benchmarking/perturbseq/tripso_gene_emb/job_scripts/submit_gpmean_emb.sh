#!/bin/bash
# Nonlinearity ablation: mean-pooled GP embeddings from an ALREADY TRAINED Tripso
# checkpoint. No training happens here.
#
# What this produces
# ------------------
#   runs/{EMB}_h{hidden}/seed_{S}/output_base_gpmean/embeddings/{train,test}_set
#
# Same checkpoint as the output_base/ embeddings, same trained gene encoder, but each
# per-GP transformer is replaced by a masked mean over the GP's gene embeddings
# (tripso's gpMeanEval / TripsoMeanWrapper). This is the tripso analogue of the
# summary-statistic GP representation used by TraCSED (Maulding et al. 2025), and it
# measures how much the per-GP transformer's nonlinearity contributes.
#
# Why no retraining is needed
# ---------------------------
# GeneWrapper.forward returns gene_emb as .clone().detach() (tripso Models/gp_model.py),
# so the GP-level loss never back-propagates into the gene encoder. The gene embeddings
# pooled here are therefore bit-identical to the ones the trained per-GP transformer sees
# -- the aggregator is the only difference between this arm and Tripso_GF_frozen. Both are
# 512-d, because full-dim Base has gp_latent_size == hidden_size so the per-GP encoder's
# dim_red does not exist.
#
# Reads the checkpoint from output_base/checkpoints/last.ckpt and writes to
# output_base_gpmean/, so the output_base/ embeddings are never touched. Scored by
# scfm/evaluation_metrics/scgraph/run_scgraph_jiang.py as
# "Tripso_GF_frozen_mean" -> ("geneformer_h512", "output_base_gpmean").
#
# Cost: mean pooling is cheaper than the transformer it replaces, so <= the ~1 h / seed
# the normal geneformer embedding job takes. One 1-GPU job per seed.
#
# Already-complete seeds are skipped, so re-running is safe and is the cheapest way to see
# what is left. Use DRY_RUN=1 to look first.
#
# Usage: bash job_scripts/submit_gpmean_emb.sh [SEED ...]
#   e.g. bash job_scripts/submit_gpmean_emb.sh              # seeds 0 1 2
#        bash job_scripts/submit_gpmean_emb.sh 1 2
#        DRY_RUN=1 bash job_scripts/submit_gpmean_emb.sh
#        EMB=tahoe_70m bash job_scripts/submit_gpmean_emb.sh 0

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb's artifact staging off the NFS home: a full $HOME makes Lightning's teardown
# raise after a successful run, which shows up as a spurious exit 1.
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

DRY_RUN="${DRY_RUN:-0}"
EMBED_QUEUE="${EMBED_QUEUE:-inference}"
EMB="${EMB:-geneformer}"           # the nonlinearity ablation uses geneformer only
MEM="${MEM:-40G}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

# Full-dim Base run dirs are {emb}_h{hidden_size} (train.py / generate_embeddings.py
# get_run_name with tripso_latent_size=original). hidden_size is the native embedding dim.
case "${EMB}" in
    geneformer)    RUN_NAME="geneformer_h512"      ;;
    tahoe_70m)     RUN_NAME="tahoe_70m_h512"       ;;
    state_learned) RUN_NAME="state_learned_h2048"  ;;
    *) echo "Unknown or unsupported embedding '${EMB}'" >&2; exit 1 ;;
esac

echo "emb=${EMB}  run_name=${RUN_NAME}  seeds=${SEEDS[*]}  dry_run=${DRY_RUN}"

out_base()   { echo "${ROOT_DIR}/runs/${RUN_NAME}/seed_$1/output_base"; }
out_gpmean() { echo "${ROOT_DIR}/runs/${RUN_NAME}/seed_$1/output_base_gpmean"; }

# ── Which seeds still need embedding ─────────────────────────────────────────

TODO=()
for SEED in "${SEEDS[@]}"; do
    CKPT="$(out_base "${SEED}")/checkpoints/last.ckpt"
    GPMEAN="$(out_gpmean "${SEED}")/embeddings"

    HAVE_CKPT=0; [[ -f "${CKPT}" ]] && HAVE_CKPT=1
    HAVE_EMB=0
    [[ -d "${GPMEAN}/train_set" && -d "${GPMEAN}/test_set" ]] && HAVE_EMB=1

    if [[ "${HAVE_CKPT}" == 0 ]]; then
        echo "  seed ${SEED}: NO CHECKPOINT at ${CKPT} — skipping (train it first)" >&2
        continue
    fi
    [[ "${HAVE_EMB}" == 0 ]] && TODO+=("${SEED}")
    echo "  seed ${SEED}: ckpt=yes  gpmean_embeddings=$([[ ${HAVE_EMB} == 1 ]] && echo yes || echo no)"
done

if [[ ${#TODO[@]} -eq 0 ]]; then
    echo "nothing to do — ${RUN_NAME} gpmean embeddings are complete for seeds ${SEEDS[*]}"
    exit 0
fi

# ── Submit: 1 GPU per seed ───────────────────────────────────────────────────

for SEED in "${TODO[@]}"; do
    JOB="tripso_gpmean_embed_${RUN_NAME}_s${SEED}"
    CMD=(bsub
        -q "${EMBED_QUEUE}" -G s10396
        -gpu 'mode=exclusive_process:num=1'
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4
        -o "${LOG_DIR}/${JOB}_%J.out"
        -e "${LOG_DIR}/${JOB}_%J.err"
        -J "${JOB}"
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
echo \"=== ${RUN_NAME} seed ${SEED} | gpmean embeddings | start \$(date +%FT%T) ===\"
python ${ROOT_DIR}/generate_embeddings.py --emb_name ${EMB} --seed ${SEED} \
    --tripso_latent_size original --gp_aggregation mean
")

    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run]'; printf ' %q' "${CMD[@]}"; printf '\n'
    else
        "${CMD[@]}"
        echo "submitted ${JOB} (1 GPU, -q ${EMBED_QUEUE}) → $(out_gpmean "${SEED}")/embeddings/"
    fi
done
