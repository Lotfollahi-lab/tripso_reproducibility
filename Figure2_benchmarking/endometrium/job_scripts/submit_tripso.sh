#!/bin/bash
# Train Tripso (Base only, full-dim) on the endometrium data and generate GP
# embeddings, for the initialisations used as Tripso_GF / Tripso_State in
# evaluation_metrics/. Base only, no Global.
#
# Per embedding:
#   1. train  — ONE job that trains the requested seeds sequentially
#               (-q training-parallel -G s10396)
#   2. embed  — one embedding job per seed on 1 GPU, chained on the training job
#
# Seeds are trained sequentially inside a single job rather than as one job per seed,
# so only one 4-GPU allocation of this kind is in flight at a time. The 4-GPU
# (state_learned) training job may also need NCCL_NVLS_ENABLE=0, which this script does
# not set; see the NVLS note in submit_freeze_grid.sh.
#
# The chain uses -w "ended(...)" rather than "done(...)" on purpose. tripso sets
# WandbLogger(log_model=True), so when $HOME is full the wandb artifact upload in
# Lightning's teardown hook raises AFTER trainer.fit has returned: training is
# complete and the checkpoints are intact, but the job still exits 1 and a
# done() dependency would strand the embedding job in PEND forever. WANDB_CACHE_DIR
# and WANDB_DATA_DIR below move that staging off NFS home; ended() means it can't
# stall the chain either way. If training genuinely failed, the embedding stage exits
# immediately — train_tripso.py raises when output_base/checkpoints/last.ckpt is
# missing.
#
# Resources are per-embedding so that all seeds use the same configuration:
#   geneformer     2 GPUs, batch_size 128  (6880 s, 5.3 GB peak)
#   tahoe_70m      2 GPUs, batch_size 128  (6729 s, 5.3 GB peak)
#   state_learned  4 GPUs, batch_size  32  (12684 s, 36 GB peak)
# With DDP the batch size is per device, so the GPU count here must stay in step
# with BATCH_SIZE in train_tripso.py.
#
# Because seeds share one job, the training job needs the SUM of the per-seed
# runtimes: state_learned is ~3.5 h/seed, so two seeds is ~7 h. Check that against
# the training-parallel run limit before submitting more than two at once.
#
# Note: a state_learned embedding job takes ~7.3 h (55 GB peak). If the inference
# queue's run limit is too short for that, resubmit with
#   EMBED_QUEUE=training-parallel bash job_scripts/submit_tripso.sh state_learned
#
# Usage: bash job_scripts/submit_tripso.sh [emb_name] [SEED ...]
#   e.g. bash job_scripts/submit_tripso.sh                       # state_learned + geneformer, seeds 1 2
#        bash job_scripts/submit_tripso.sh geneformer            # geneformer, seeds 1 2
#        bash job_scripts/submit_tripso.sh state_learned 1       # state_learned, seed 1 only

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# Keep wandb's artifact staging off the NFS home (see header).
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

EMBED_QUEUE="${EMBED_QUEUE:-inference}"

ALL_EMB=(state_learned geneformer)

if [[ -n "$1" ]]; then
    EMBS=("$1")
    shift
else
    EMBS=("${ALL_EMB[@]}")
fi

if [[ $# -gt 0 ]]; then
    SEEDS=("$@")
else
    SEEDS=(1 2)
fi

# s1, or s12 for seeds 1 and 2 — used in the shared training job's name and logs.
SEED_TAG="s$(IFS=; echo "${SEEDS[*]}")"

for EMB in "${EMBS[@]}"; do

    # Per-embedding resources, identical for every seed (see header).
    case "${EMB}" in
        state_learned)
            NUM_GPU=4;  TRAIN_MEM=80G;  EMBED_MEM=100G ;;
        state_raw)
            NUM_GPU=4;  TRAIN_MEM=120G; EMBED_MEM=120G ;;
        *)
            NUM_GPU=2;  TRAIN_MEM=50G;  EMBED_MEM=40G  ;;
    esac

    TRAIN_JOB="tripso_endom_train_${EMB}_${SEED_TAG}"

    # 1. Base training — all requested seeds, one after another in one allocation.
    #    A failing seed does not stop the ones after it; the job's exit status is
    #    the last non-zero seed's, and NCCL_DEBUG=INFO keeps the NCCL init detail
    #    in the log.
    bsub \
        -q training-parallel -G s10396 \
        -gpu "mode=exclusive_process:num=${NUM_GPU}" \
        -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}] rusage[mem=${TRAIN_MEM}]" -n 4 \
        -o "${LOG_DIR}/${TRAIN_JOB}_%J.out" \
        -e "${LOG_DIR}/${TRAIN_JOB}_%J.err" \
        -J "${TRAIN_JOB}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}

status=0
for SEED in ${SEEDS[*]}; do
    echo \"=== ${EMB} seed \${SEED} | Base training | start \$(date +%FT%T) ===\"
    NCCL_DEBUG=INFO NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
        python ${ROOT_DIR}/train_tripso.py --emb_name ${EMB} --seed \${SEED} --stage base
    rc=\$?
    echo \"=== ${EMB} seed \${SEED} | exit \${rc} | end \$(date +%FT%T) ===\"
    if [[ \${rc} -ne 0 ]]; then status=\${rc}; fi
done
exit \${status}
"

    echo "Submitted: ${EMB} train seeds ${SEEDS[*]} sequentially in ${TRAIN_JOB} (${NUM_GPU} GPU)"

    # 2. Embedding generation — 1 GPU per seed, once the shared training job ends.
    for SEED in "${SEEDS[@]}"; do
        EMBED_JOB="tripso_endom_embed_${EMB}_s${SEED}"

        bsub \
            -q "${EMBED_QUEUE}" -G s10396 \
            -gpu 'mode=exclusive_process:num=1' \
            -M "${EMBED_MEM}" -R "select[mem>${EMBED_MEM}] rusage[mem=${EMBED_MEM}]" -n 4 \
            -w "ended(${TRAIN_JOB})" \
            -o "${LOG_DIR}/${EMBED_JOB}_%J.out" \
            -e "${LOG_DIR}/${EMBED_JOB}_%J.err" \
            -J "${EMBED_JOB}" \
            /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}

python ${ROOT_DIR}/train_tripso.py --emb_name ${EMB} --seed ${SEED} --stage embed
"

        echo "  → embed seed ${SEED} (1 GPU, -q ${EMBED_QUEUE}, after ended(${TRAIN_JOB})) → ${ROOT_DIR}/runs_tripso/${EMB}/seed_${SEED}/"
    done
done
