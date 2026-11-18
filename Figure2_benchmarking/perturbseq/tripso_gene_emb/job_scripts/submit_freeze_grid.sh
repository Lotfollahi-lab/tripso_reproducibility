#!/bin/bash
# Fill in the (gene embedding) x (frozen / trainable word embeddings) x (seed) grid
# for the perturbseq ablation, full-dim Base only (gp_latent_size = hidden_size,
# i.e. --tripso_latent_size original).
#
#   FREEZE=true   → runs/{EMB}_h{hidden}/seed_{S}/output_base/
#   FREEZE=false  → runs/{EMB}_h{hidden}_update_emb/seed_{S}/output_base/
#
# One job per (config, seed) on 2 GPUs, each chained to its own 1-GPU embedding job.
#
# The chain uses -w "ended(...)" rather than "done(...)" on purpose. tripso sets
# WandbLogger(log_model=True), so when $HOME is full the artifact upload in
# Lightning's teardown hook raises AFTER trainer.fit has returned: the checkpoints
# are complete but the job still exits 1 ("OSError: [Errno 28] No space left on
# device" writing ~/.cache/wandb/artifacts), and a done() dependency would strand the
# embedding job in PEND forever. WANDB_CACHE_DIR / WANDB_DATA_DIR below move that
# staging onto lustre; ended() means it cannot stall the chain either way. If
# training genuinely failed, the embedding stage exits immediately --
# generate_embeddings.py raises on the missing checkpoint.
#
# Already-complete work is skipped (last.ckpt present → no training job;
# embeddings/{train,test}_set present → no embedding job), so re-running this is
# safe and is the cheapest way to see what is left. Use DRY_RUN=1 to look first.
#
# Reference resource usage (2 GPUs):
#   geneformer     h512  train 7854 s / 5.2 GB   embed 2852 s / 5.5 GB
#   state_learned  h2048 train 8231 s / 8.4 GB   embed 3908 s / 20.7 GB
#
# Usage: bash job_scripts/submit_freeze_grid.sh EMB FREEZE [SEED ...]
#   e.g. bash job_scripts/submit_freeze_grid.sh state_learned true          # seeds 0 1 2
#        bash job_scripts/submit_freeze_grid.sh state_learned false 1 2
#        STAGE=embed bash job_scripts/submit_freeze_grid.sh state_learned false 1 2
#        DRY_RUN=1 bash job_scripts/submit_freeze_grid.sh geneformer false

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb's artifact staging off the NFS home (see header).
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

STAGE="${STAGE:-all}"        # all | train | embed
DRY_RUN="${DRY_RUN:-0}"

EMB="${1:?usage: submit_freeze_grid.sh EMB FREEZE [SEED ...]}"
FREEZE="${2:?usage: submit_freeze_grid.sh EMB FREEZE [SEED ...]}"
shift 2
if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

case "${FREEZE}" in
    true|True|TRUE)   FREEZE=true  ;;
    false|False|FALSE) FREEZE=false ;;
    *) echo "FREEZE must be true or false, got '${FREEZE}'" >&2; exit 1 ;;
esac

# hidden_size per embedding — must match train.py's get_hidden_size, i.e. the width of
# gene_embeddings/tripso/{EMB}.pt (only `geneformer` is hardcoded there, at 512, because it
# resolves to tripso's bundled gf-12L-95M-i4096 table rather than a file; every other arm,
# geneformer_104m included, has its width read off shape[1] of its .pt). It drives the
# run directory name, so a wrong value here silently mis-targets the skip checks.
# `random` reads a pre-drawn table per seed, gene_embeddings/tripso/random_s{SEED}.pt:
# run `python scripts/make_random_gene_emb.py` first, or train.py raises. It has to be a
# file rather than tripso's in-model random init because freeze_word_embeddings is only
# honoured on the pretrained branch of GeneWrapper (gp_model.py:185-214).
# `geneformer_104m` needs `bash job_scripts/submit_extract_geneformer_104m.sh` first; 60G
# is the conservative step between the 512-d arms (40G) and the 2048-d ones (120G).
case "${EMB}" in
    geneformer|scgpt|random|tahoe_70m) HIDDEN=512  ; TRAIN_MEM=40G  ; EMBED_MEM=40G  ;;
    geneformer_104m)                   HIDDEN=768  ; TRAIN_MEM=60G  ; EMBED_MEM=60G  ;;
    state_learned|tahoe_1b)            HIDDEN=2048 ; TRAIN_MEM=120G ; EMBED_MEM=60G  ;;
    state_raw)                         HIDDEN=5120 ; TRAIN_MEM=120G ; EMBED_MEM=120G ;;
    *) echo "Unknown embedding '${EMB}'" >&2; exit 1 ;;
esac

RUN_NAME="${EMB}_h${HIDDEN}"
[[ "${FREEZE}" == false ]] && RUN_NAME="${RUN_NAME}_update_emb"

TAG="${RUN_NAME}"

echo "run_name=${RUN_NAME}  seeds=${SEEDS[*]}  stage=${STAGE}  dry_run=${DRY_RUN}"

# Submits and sets LAST_JOB_ID to the numeric id bsub reports. Dependencies use that
# id, never the job NAME: a failed earlier batch leaves EXITed jobs with the same
# names, and "ended(NAME)" against an already-finished job is satisfied instantly, so
# the embedding job would start before its training job and fast-fail on the missing
# checkpoint. Numeric ids are unambiguous.
LAST_JOB_ID=""
submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'
        LAST_JOB_ID="DRYRUN$$"
        return 0
    fi
    local out
    out="$(bsub "$@" 2>&1)"
    echo "${out}"
    LAST_JOB_ID="$(sed -n 's/^Job <\([0-9]\+\)> is submitted.*/\1/p' <<<"${out}" | head -1)"
    if [[ -z "${LAST_JOB_ID}" ]]; then
        echo "  WARNING: could not parse a job id from bsub output — dependent jobs will be skipped" >&2
        return 1
    fi
}

for SEED in "${SEEDS[@]}"; do
    OUT_BASE="${ROOT_DIR}/runs/${RUN_NAME}/seed_${SEED}/output_base"
    TRAIN_JOB="${TAG}_s${SEED}"
    EMBED_JOB="${TAG}_emb_s${SEED}"

    HAVE_CKPT=0; [[ -f "${OUT_BASE}/checkpoints/last.ckpt" ]] && HAVE_CKPT=1
    HAVE_EMB=0
    [[ -d "${OUT_BASE}/embeddings/train_set" && -d "${OUT_BASE}/embeddings/test_set" ]] && HAVE_EMB=1

    DO_TRAIN=0; DO_EMBED=0
    [[ "${STAGE}" != embed && "${HAVE_CKPT}" == 0 ]] && DO_TRAIN=1
    [[ "${STAGE}" != train && "${HAVE_EMB}"  == 0 ]] && DO_EMBED=1

    if [[ "${DO_TRAIN}" == 0 && "${DO_EMBED}" == 0 ]]; then
        echo "seed ${SEED}: complete (ckpt + embeddings) — skipping"
        continue
    fi

    # 1. Base training — 2 GPUs.
    if [[ "${DO_TRAIN}" == 1 ]]; then
        submit \
            -q training-parallel -G s10396 \
            -gpu "mode=exclusive_process:num=2" \
            -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}] rusage[mem=${TRAIN_MEM}]" -n 4 \
            -o "${LOG_DIR}/${TRAIN_JOB}_%J.out" \
            -e "${LOG_DIR}/${TRAIN_JOB}_%J.err" \
            -J "${TRAIN_JOB}" \
            /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
echo \"=== ${RUN_NAME} seed ${SEED} | Base training | start \$(date +%FT%T) ===\"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${ROOT_DIR}/train.py \
    --emb_name ${EMB} --seed ${SEED} --model_type Base \
    --tripso_latent_size original --freeze_gene_emb ${FREEZE}
"
        TRAIN_ID="${LAST_JOB_ID}"
        echo "seed ${SEED}: submitted ${TRAIN_JOB} (2 GPU) as job ${TRAIN_ID}"
    else
        TRAIN_ID=""
        echo "seed ${SEED}: last.ckpt present — training skipped"
    fi

    # 2. Embedding generation — 1 GPU, after the training job ends (see header).
    if [[ "${DO_EMBED}" == 1 ]]; then
        DEP=()
        DEP_NOTE=""
        if [[ "${DO_TRAIN}" == 1 ]]; then
            if [[ -z "${TRAIN_ID}" ]]; then
                echo "seed ${SEED}: no training job id — NOT submitting ${EMBED_JOB}; rerun once training is done" >&2
                continue
            fi
            DEP=(-w "ended(${TRAIN_ID})")
            DEP_NOTE=", after ended(${TRAIN_ID})"
        fi

        submit \
            -q inference -G s10396 \
            -gpu 'mode=exclusive_process:num=1' \
            -M "${EMBED_MEM}" -R "select[mem>${EMBED_MEM}] rusage[mem=${EMBED_MEM}]" -n 2 \
            ${DEP[@]+"${DEP[@]}"} \
            -o "${LOG_DIR}/${EMBED_JOB}_%J.out" \
            -e "${LOG_DIR}/${EMBED_JOB}_%J.err" \
            -J "${EMBED_JOB}" \
            /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
python ${ROOT_DIR}/generate_embeddings.py \
    --emb_name ${EMB} --seed ${SEED} \
    --tripso_latent_size original --freeze_gene_emb ${FREEZE}
"
        echo "seed ${SEED}: submitted ${EMBED_JOB} (1 GPU${DEP_NOTE}) → ${OUT_BASE}/embeddings/"
    else
        echo "seed ${SEED}: embeddings present — embedding skipped"
    fi
done
