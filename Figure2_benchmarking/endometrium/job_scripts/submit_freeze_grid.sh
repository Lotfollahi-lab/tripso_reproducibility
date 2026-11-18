#!/bin/bash
# Fill in the (gene embedding) x (frozen / trainable word embeddings) x (seed) grid
# for the endometrium Tripso benchmark (Base only, full-dim, gp_latent_size = hidden_size).
#
#   FREEZE=true   → runs_tripso/{EMB}/seed_{S}/output_base/
#   FREEZE=false  → runs_tripso/{EMB}_update_emb/seed_{S}/output_base/
#
# Job shape
# ---------
#   geneformer     one job per seed, 2 GPUs
#   state_learned  ONE job for all requested seeds, run sequentially, 4 GPUs
#
# state_learned needs 4 GPUs (batch_size 32/device — see BATCH_SIZE in
# train_tripso.py, which must stay in step with the GPU count because DDP makes the
# batch size per device). Seeds share one allocation rather than getting a job each,
# which keeps only one 4-GPU job of this kind in flight at a time.
#
# NCCL_NVLS_ENABLE=0 (in train_cmd below) is required for the 4-GPU job. NVLS is NCCL's
# NVLink-SHARP multicast path; NCCL only attempts it from 4 ranks up, and the CUDA
# multicast call it needs fails on these nodes (cudaDriverVersion 12040): every rank dies
# before training starts with "ncclUnhandledCudaError / Cuda failure 1 'invalid argument'"
# (with NCCL_DEBUG=INFO: "transport/nvls.cc:157 NCCL WARN Cuda failure 1 'invalid
# argument'"). 2-rank jobs never attempt NVLS. Ring/tree over SHM is already connected
# before the NVLS step, so disabling NVLS costs only that optimisation, not correctness.
# EXCLUDE_HOSTS is available as a mechanism but defaults to empty.
#
# At ~3.5 h/seed, three state_learned seeds in one job is ~10.5 h of training.
# Check that against the training-parallel run limit before submitting all three;
# splitting into two submissions (e.g. seeds 0, then 1 2) is the safe fallback.
#
# Embedding jobs are one per seed on 1 GPU, chained with -w "ended(...)" rather than
# "done(...)". tripso sets WandbLogger(log_model=True), so when $HOME is full the
# artifact upload in Lightning's teardown hook raises AFTER trainer.fit has returned:
# the checkpoints are complete but the job still exits 1 ("OSError: [Errno 28] No
# space left on device"), and a done() dependency would strand the embedding job in
# PEND forever. WANDB_CACHE_DIR / WANDB_DATA_DIR below move that staging onto lustre;
# ended() means it cannot stall the chain either way. If training genuinely failed the
# embedding stage exits immediately — train_tripso.py raises on the missing checkpoint.
#
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is exported for every training job.
# Without it a run can die mid-training with "torch.OutOfMemoryError" while tens of GiB
# are "reserved by PyTorch but unallocated" -- allocator fragmentation, not a real
# capacity limit. expandable_segments stops that fragmentation from turning into a hard
# failure, and it is a no-op when memory is not tight.
#
# CAUTION when re-running a seed that died mid-training: the skip check below is
# `last.ckpt` present, and an OOM-killed run leaves a last.ckpt holding PARTIALLY
# trained weights. Submitting on top of that skips training and embeds the half-trained
# model. Move the seed's output_base aside first, e.g.
#   mv runs_tripso/random_update_emb/seed_0/output_base \
#      runs_tripso/random_update_emb/seed_0/output_base_partial
# Cross-check training completeness with output_base/training_metrics.csv (a finished
# 20-epoch run has 501 lines and reaches epoch 19); its absence means training died.
#
# Already-complete work is skipped (last.ckpt present → seed dropped from the
# training job; embeddings/{train,test,val}_set present → no embedding job), so
# re-running this is safe and is the cheapest way to see what is left.
# Use DRY_RUN=1 to look first.
#
# Reference resource usage:
#   geneformer     2 GPU, bs 128  train ~6900 s / 5.3 GB   embed ~1 h / <40 GB
#   state_learned  4 GPU, bs  32  train 12684 s / 36 GB    embed 7.3 h / 55 GB
# If the inference queue's run limit is too short for the state_learned embedding job,
# resubmit with
#   EMBED_QUEUE=training-parallel bash job_scripts/submit_freeze_grid.sh state_learned false
#
# Usage: bash job_scripts/submit_freeze_grid.sh EMB FREEZE [SEED ...]
#   e.g. bash job_scripts/submit_freeze_grid.sh geneformer false          # seeds 0 1 2
#        bash job_scripts/submit_freeze_grid.sh state_learned true 1 2
#        STAGE=embed bash job_scripts/submit_freeze_grid.sh geneformer true 1 2
#        DRY_RUN=1 bash job_scripts/submit_freeze_grid.sh state_learned false

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb's artifact staging off the NFS home (see header).
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

STAGE="${STAGE:-all}"                     # all | train | embed
DRY_RUN="${DRY_RUN:-0}"
EMBED_QUEUE="${EMBED_QUEUE:-inference}"

# Space-separated hosts to keep training off. Empty by default; set it if a specific node
# misbehaves.
EXCLUDE_HOSTS="${EXCLUDE_HOSTS-}"
HOST_FILTER=""
for h in ${EXCLUDE_HOSTS}; do HOST_FILTER+=" && hname!='${h}'"; done

EMB="${1:?usage: submit_freeze_grid.sh EMB FREEZE [SEED ...]}"
FREEZE="${2:?usage: submit_freeze_grid.sh EMB FREEZE [SEED ...]}"
shift 2
if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

case "${FREEZE}" in
    true|True|TRUE)    FREEZE=true  ;;
    false|False|FALSE) FREEZE=false ;;
    *) echo "FREEZE must be true or false, got '${FREEZE}'" >&2; exit 1 ;;
esac

# Per-embedding resources — must match BATCH_SIZE in train_tripso.py.
# `random` (512-d, same shape as geneformer) reads a pre-drawn table per seed from
# ../02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso/random_s{SEED}.pt; generate them
# with perturbseq/tripso_gene_emb/scripts/make_random_gene_emb.py first, or train_tripso.py raises.
# It has to be a file rather than tripso's in-model random init because
# freeze_word_embeddings is only honoured on the pretrained branch (gp_model.py:185-214).
case "${EMB}" in
    state_learned) NUM_GPU=4 ; TRAIN_MEM=80G  ; EMBED_MEM=100G ;;
    state_raw)     NUM_GPU=4 ; TRAIN_MEM=120G ; EMBED_MEM=120G ;;
    geneformer|tahoe_70m|random) NUM_GPU=2 ; TRAIN_MEM=50G ; EMBED_MEM=40G ;;
    *) echo "Unknown embedding '${EMB}'" >&2; exit 1 ;;
esac

RUN_NAME="${EMB}"
[[ "${FREEZE}" == false ]] && RUN_NAME="${RUN_NAME}_update_emb"

echo "run_name=${RUN_NAME}  seeds=${SEEDS[*]}  stage=${STAGE}  gpus=${NUM_GPU}  dry_run=${DRY_RUN}"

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

out_base() { echo "${ROOT_DIR}/runs_tripso/${RUN_NAME}/seed_$1/output_base"; }

# ── Which seeds still need training / embedding ───────────────────────────────

TRAIN_SEEDS=()
EMBED_SEEDS=()
for SEED in "${SEEDS[@]}"; do
    OUT_BASE="$(out_base "${SEED}")"
    HAVE_CKPT=0; [[ -f "${OUT_BASE}/checkpoints/last.ckpt" ]] && HAVE_CKPT=1
    HAVE_EMB=0
    if [[ -d "${OUT_BASE}/embeddings/train_set" && -d "${OUT_BASE}/embeddings/test_set" \
          && -d "${OUT_BASE}/embeddings/val_set" ]]; then HAVE_EMB=1; fi

    [[ "${STAGE}" != embed && "${HAVE_CKPT}" == 0 ]] && TRAIN_SEEDS+=("${SEED}")
    [[ "${STAGE}" != train && "${HAVE_EMB}"  == 0 ]] && EMBED_SEEDS+=("${SEED}")

    echo "  seed ${SEED}: ckpt=$([[ ${HAVE_CKPT} == 1 ]] && echo yes || echo no)  embeddings=$([[ ${HAVE_EMB} == 1 ]] && echo yes || echo no)"
done

if [[ ${#TRAIN_SEEDS[@]} -eq 0 && ${#EMBED_SEEDS[@]} -eq 0 ]]; then
    echo "nothing to do — ${RUN_NAME} is complete for seeds ${SEEDS[*]}"
    exit 0
fi

train_cmd() {   # $1 = seed
    # NCCL_NVLS_ENABLE=0 is required for the 4-GPU runs — see the NVLS note in the header.
    # It is set unconditionally: at 2 ranks NCCL never attempts NVLS, so it is a no-op there.
    echo "NCCL_DEBUG=INFO NCCL_NVLS_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
python ${ROOT_DIR}/train_tripso.py --emb_name ${EMB} --seed $1 --stage base \
--freeze_gene_emb ${FREEZE}"
}

# ── 1. Training ───────────────────────────────────────────────────────────────
# state_learned: all seeds sequentially in ONE 4-GPU job (see header).
# everything else: one 2-GPU job per seed.

declare -A TRAIN_JOB_FOR   # seed -> numeric id of the training job its embed job waits on

if [[ ${#TRAIN_SEEDS[@]} -gt 0 ]]; then
    if [[ "${EMB}" == state_learned || "${EMB}" == state_raw ]]; then
        SEED_TAG="s$(IFS=; echo "${TRAIN_SEEDS[*]}")"
        JOB="tripso_endom_train_${RUN_NAME}_${SEED_TAG}"

        # A failing seed does not stop the ones after it; the job's exit status is
        # the last non-zero seed's, and NCCL_DEBUG=INFO keeps the NCCL init detail
        # in the log.
        BODY="source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
status=0
"
        for SEED in "${TRAIN_SEEDS[@]}"; do
            BODY+="echo \"=== ${RUN_NAME} seed ${SEED} | Base training | start \$(date +%FT%T) ===\"
$(train_cmd "${SEED}")
rc=\$?
echo \"=== ${RUN_NAME} seed ${SEED} | exit \${rc} | end \$(date +%FT%T) ===\"
if [[ \${rc} -ne 0 ]]; then status=\${rc}; fi
"
        done
        BODY+="exit \${status}"

        submit \
            -q training-parallel -G s10396 \
            -gpu "mode=exclusive_process:num=${NUM_GPU}" \
            -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}${HOST_FILTER}] rusage[mem=${TRAIN_MEM}]" -n 4 \
            -o "${LOG_DIR}/${JOB}_%J.out" \
            -e "${LOG_DIR}/${JOB}_%J.err" \
            -J "${JOB}" \
            /bin/bash -c "${BODY}"

        # Every seed in this job shares its id as the dependency.
        for SEED in "${TRAIN_SEEDS[@]}"; do TRAIN_JOB_FOR[${SEED}]="${LAST_JOB_ID}"; done
        echo "submitted ${JOB} (${NUM_GPU} GPU, seeds ${TRAIN_SEEDS[*]} sequentially) as job ${LAST_JOB_ID}"
    else
        for SEED in "${TRAIN_SEEDS[@]}"; do
            JOB="tripso_endom_train_${RUN_NAME}_s${SEED}"
            submit \
                -q training-parallel -G s10396 \
                -gpu "mode=exclusive_process:num=${NUM_GPU}" \
                -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}${HOST_FILTER}] rusage[mem=${TRAIN_MEM}]" -n 4 \
                -o "${LOG_DIR}/${JOB}_%J.out" \
                -e "${LOG_DIR}/${JOB}_%J.err" \
                -J "${JOB}" \
                /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo \"=== ${RUN_NAME} seed ${SEED} | Base training | start \$(date +%FT%T) ===\"
$(train_cmd "${SEED}")
"
            TRAIN_JOB_FOR[${SEED}]="${LAST_JOB_ID}"
            echo "submitted ${JOB} (${NUM_GPU} GPU, seed ${SEED}) as job ${LAST_JOB_ID}"
        done
    fi
fi

# ── 2. Embedding generation — 1 GPU per seed ──────────────────────────────────

for SEED in ${EMBED_SEEDS[@]+"${EMBED_SEEDS[@]}"}; do
    JOB="tripso_endom_embed_${RUN_NAME}_s${SEED}"
    DEP=()
    DEP_NOTE=""
    if [[ " ${TRAIN_SEEDS[*]-} " == *" ${SEED} "* ]]; then
        if [[ -z "${TRAIN_JOB_FOR[${SEED}]:-}" ]]; then
            echo "seed ${SEED}: no training job id — NOT submitting ${JOB}; rerun once training is done" >&2
            continue
        fi
        DEP=(-w "ended(${TRAIN_JOB_FOR[${SEED}]})")
        DEP_NOTE=", after ended(${TRAIN_JOB_FOR[${SEED}]})"
    fi

    submit \
        -q "${EMBED_QUEUE}" -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M "${EMBED_MEM}" -R "select[mem>${EMBED_MEM}] rusage[mem=${EMBED_MEM}]" -n 4 \
        ${DEP[@]+"${DEP[@]}"} \
        -o "${LOG_DIR}/${JOB}_%J.out" \
        -e "${LOG_DIR}/${JOB}_%J.err" \
        -J "${JOB}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
python ${ROOT_DIR}/train_tripso.py --emb_name ${EMB} --seed ${SEED} --stage embed \
    --freeze_gene_emb ${FREEZE}
"
    echo "submitted ${JOB} (1 GPU, -q ${EMBED_QUEUE}${DEP_NOTE}) → $(out_base "${SEED}")/embeddings/"
done
