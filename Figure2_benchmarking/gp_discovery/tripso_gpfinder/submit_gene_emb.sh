#!/bin/bash
# GP discovery with different gene-embedding initialisations.
#
# Base -> GPFinder -> attention / gene-cosim eval, on tripso, with the gene embedding
# table initialised from either Geneformer (hidden_size 512) or state_learned
# (hidden_size 2048), gp_latent_size following hidden_size. Embeddings stay frozen by
# default; FREEZE_EMB=false finetunes them instead.
#
# Grid: 2 arms x 2 directions x 3 seeds = 12 training jobs, each with its own
# chained eval job:
#   1. train — 00_run_gpfinder_gene_emb.py, 2 GPUs (-q training-parallel -G s10396)
#   2. eval  — 01_run_eval_gene_emb.py, 1 GPU (-q inference -G s10396), chained with
#              -w "ended(...)" NOT "done(...)": a training job can exit 1 from a
#              transient DataLoader/CUDA-init crash or at wandb teardown after a
#              completed run, and under done() its eval job would stay in PEND forever.
#              01_ exits immediately if the GPFinder checkpoint is missing, so a
#              genuine failure costs seconds.
#
# Outputs → gene_emb/{arm}/{gp_of_interest}/output_{base,gpfinder}_{seed}/ under this
# directory, where {arm} is {emb_name} with FREEZE_EMB=true (the default) and
# {emb_name}_trainable with FREEZE_EMB=false, so frozen and trainable runs never
# touch each other's outputs.
#
# The scripts read their inputs from rebuild/inputs/{arm}/ via --data_root. Run
# submit_rebuild.sh first; without it the training jobs fail immediately on a
# missing genes_to_keep.csv.
#
# Usage: bash submit_gene_emb.sh [emb_name] [SEED ...]
#   bash submit_gene_emb.sh                        # both arms, both directions, seeds 0 1 2
#   bash submit_gene_emb.sh geneformer 0           # smoke test: one arm, one seed
#   DIRECTIONS="tgfb:tnfa" bash submit_gene_emb.sh # restrict to one direction
#   FREEZE_EMB=false bash submit_gene_emb.sh       # finetune the gene embeddings
#
# DIRECTIONS entries are "gp_known:gp_of_interest".

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gene_emb"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# tripso sets WandbLogger(log_model=True), which stages checkpoints into
# $HOME/.cache/wandb at teardown. On a full home that raises AFTER trainer.fit
# returns, so a COMPLETED run exits 1. Keep the staging on lustre.
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

# ...and do not UPLOAD those checkpoints (metrics still stream to wandb as normal).
# This script trains Base and GPFinder in ONE 2-GPU job, so rank 0 sits in that
# upload while rank 1 is already in the next stage's first collective; a slow upload
# lets rank 1's NCCL watchdog fire (1800 s) and kill the job. Trainable embeddings make
# this more likely: the gene table is fp32 with optimizer state instead of a frozen
# fp16 buffer, so last.ckpt roughly doubles in size.
# Read by configure_logger() in tripso/Train/training.py; set inside each job body
# below rather than here, so it travels with the job and not with the submitting env.

ALL_EMB=(geneformer state_learned)
DIRECTIONS="${DIRECTIONS:-tgfb:tnfa tnfa:tgfb}"

# Frozen gene embeddings (tripso's default) unless asked otherwise. The flag is part of
# the output path, not just the config, so a trainable submission cannot overwrite or
# "already complete"-skip a frozen run.
FREEZE_EMB="${FREEZE_EMB:-true}"
case "${FREEZE_EMB}" in
    true|false) ;;
    *) echo "ERROR: FREEZE_EMB must be true or false, got '${FREEZE_EMB}'" >&2; exit 1 ;;
esac
# Must match emb_run_name() in stage_utils.py.
if [[ "${FREEZE_EMB}" == "true" ]]; then ARM_SUFFIX=""; else ARM_SUFFIX="_trainable"; fi

if [[ -n "$1" ]]; then
    EMBS=("$1")
    shift
else
    EMBS=("${ALL_EMB[@]}")
fi

if [[ $# -gt 0 ]]; then
    SEEDS=("$@")
else
    SEEDS=(0 1 2)
fi

for EMB in "${EMBS[@]}"; do

    # state_learned is 2048-d: four times the model width, so more headroom.
    if [[ "${EMB}" == "state_learned" ]]; then
        TRAIN_MEM=120G; EVAL_MEM=120G
    else
        TRAIN_MEM=60G;  EVAL_MEM=60G
    fi

    for DIR_PAIR in ${DIRECTIONS}; do
        GP_KNOWN="${DIR_PAIR%%:*}"
        GP_OF_INTEREST="${DIR_PAIR##*:}"

        for SEED in "${SEEDS[@]}"; do
            # Job names carry the arm, so a trainable run never collides with (or gets
            # chained behind) its frozen twin.
            ARM="${EMB}${ARM_SUFFIX}"
            TRAIN_JOB="gpf_${ARM}_${GP_OF_INTEREST}_s${SEED}"
            EVAL_JOB="gpfeval_${ARM}_${GP_OF_INTEREST}_s${SEED}"

            # 1. Base + GPFinder training — 2 GPUs.
            bsub \
                -q training-parallel -G s10396 \
                -gpu 'mode=exclusive_process:num=2' \
                -M "${TRAIN_MEM}" -R "select[mem>${TRAIN_MEM}] rusage[mem=${TRAIN_MEM}]" -n 4 \
                -o "${LOG_DIR}/${TRAIN_JOB}_%J.out" \
                -e "${LOG_DIR}/${TRAIN_JOB}_%J.err" \
                -J "${TRAIN_JOB}" \
                /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
export TRIPSO_WANDB_LOG_MODEL=0
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 python ${ROOT_DIR}/00_run_gpfinder_gene_emb.py --emb_name ${EMB} --freeze_emb ${FREEZE_EMB} --gp_known ${GP_KNOWN} --gp_of_interest ${GP_OF_INTEREST} --root_dir ${ROOT_DIR} --seed ${SEED}
"

            # 2. Attention + gene-cosim eval — 1 GPU, after training completes.
            bsub \
                -q inference -G s10396 \
                -gpu 'mode=exclusive_process:num=1' \
                -M "${EVAL_MEM}" -R "select[mem>${EVAL_MEM}] rusage[mem=${EVAL_MEM}]" -n 4 \
                -w "ended(${TRAIN_JOB})" \
                -o "${LOG_DIR}/${EVAL_JOB}_%J.out" \
                -e "${LOG_DIR}/${EVAL_JOB}_%J.err" \
                -J "${EVAL_JOB}" \
                /bin/bash -c "
source ${ENV} && module load cuda-12.1.1

export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
python ${ROOT_DIR}/01_run_eval_gene_emb.py --emb_name ${EMB} --freeze_emb ${FREEZE_EMB} --gp_known ${GP_KNOWN} --gp_of_interest ${GP_OF_INTEREST} --root_dir ${ROOT_DIR} --seed ${SEED}
"

            echo "Submitted: ${ARM} (freeze_emb=${FREEZE_EMB}) | known=${GP_KNOWN} discover=${GP_OF_INTEREST} | seed ${SEED} — train (2 GPU) → eval (1 GPU, after ended)"
        done
    done
done
