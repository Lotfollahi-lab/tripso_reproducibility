#!/bin/bash
# Nonlinearity ablation: mean-pooled GP embeddings from the ALREADY TRAINED 'main'
# Base checkpoint. NO TRAINING HAPPENS HERE.
#
# What this produces
# ------------------
#   runs/main/seed_{S}/output_base_gpmean/embeddings/{train,val,test}_set
#   evaluations/linear_probing/main_gpmean/seed_{S}/{GP}/metrics.json
#
# Same checkpoint and same trained gene encoder as runs/main, but each per-GP
# transformer is replaced by a masked mean over that GP's genes (tripso's
# gpMeanEval / TripsoMeanWrapper). A fresh forward pass through the trained gene
# encoder gives the per-gene output embeddings; the mean over each GP's genes
# replaces the <GP> token. It answers "how much does the per-GP transformer's
# nonlinearity actually buy?" -- the tripso analogue of the summary-statistic GP
# representation in TraCSED (Maulding et al. 2025).
#
# Why no retraining is needed
# ---------------------------
# GeneWrapper.forward returns gene_emb as .clone().detach() (tripso
# Models/gp_model.py), so the GP-level loss never back-propagates into the gene
# encoder. The gene embeddings pooled here are bit-identical to the ones the
# trained per-GP transformer sees -- the aggregator is the only difference. This
# holds for 'main' because it uses fm_encoder_pkg='from_scratch', i.e. GeneWrapper.
#
# Caveat
# ------
# 'main' is a Global run, so its bar in c_f1_vs_lite.pdf is cls(Global) while
# this arm is mean(BASE). The gap therefore mixes "no per-GP transformer" with
# "no Global stage". A clean cls-vs-mean pair would need cls(Base) embeddings for
# main, which are not generated here (see plot_c_comparison_tripso_lite.py).
#
# 38 GPs, 3 seeds, 256-d (dim_red lives in the gene encoder, so the pooled
# vectors are already gp_latent_size-wide -- same width as the <GP> token).
#
# Usage:
#   bash job_scripts/submit_gpmean_main.sh            # seeds 0 1 2
#   bash job_scripts/submit_gpmean_main.sh 1 2
#   DRY_RUN=1 bash job_scripts/submit_gpmean_main.sh
#
# Re-runnable: a seed whose output_base_gpmean/embeddings/test_set exists skips
# the embedding step; probing is cheap and always re-run.

set -u

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
QUEUE="${QUEUE:-gpu}"
GROUP="${GROUP:-team361}"
RUN=main
GPS="GP_TAL1 GP_HOXA9 GP_MEIS1 GP_GATA1 GP_IKZF1"
MEM="${MEM:-60G}"
GMEM="${GMEM:-40000}"

# A full NFS home breaks `import scanpy` on compute nodes and makes a COMPLETED
# tripso run exit 1 during wandb teardown, so both caches are pinned to lustre.
NUMBA_CACHE="/lustre/scratch126/cellgen/lotfollahi/mm58/.numba_cache"
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${NUMBA_CACHE}" "${WANDB_CACHE}"

if [ $# -gt 0 ]; then SEEDS="$*"; else SEEDS="0 1 2"; fi

for SEED in ${SEEDS}; do
    BASE_DIR="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base"
    CKPT="${BASE_DIR}/checkpoints/last.ckpt"
    if [ ! -f "${CKPT}" ]; then
        echo "  seed ${SEED}: NO BASE CHECKPOINT at ${CKPT} -- skipping" >&2
        continue
    fi

    # NOTE: no single quotes anywhere in the /bin/bash -c body -- bsub mangles them.
    CMD="export NUMBA_CACHE_DIR=${NUMBA_CACHE}"
    CMD="${CMD}; export WANDB_CACHE_DIR=${WANDB_CACHE}; export WANDB_DATA_DIR=${WANDB_CACHE}"
    CMD="${CMD}; source ${ENV} && module load cuda-12.1.1"
    CMD="${CMD}; set -e"
    CMD="${CMD}; echo === ${RUN} gpmean seed ${SEED} start \$(date +%FT%T) ==="
    CMD="${CMD}; if [ -d ${BASE_DIR}_gpmean/embeddings/test_set ]; then echo skip embed: test_set exists;"
    CMD="${CMD} else python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED} --gp_aggregation mean --stage base; fi"
    for GP in ${GPS}; do
        CMD="${CMD}; python ${SCRIPTS_DIR}/05_linear_probing.py --run ${RUN} --seed ${SEED} --gp ${GP} --gp_aggregation mean --stage base"
    done
    CMD="${CMD}; echo === ${RUN} gpmean seed ${SEED} done \$(date +%FT%T) ==="

    if [ -n "${DRY_RUN:-}" ]; then
        echo "--- ${RUN} seed ${SEED} (q=${QUEUE} gmem=${GMEM} mem=${MEM})"
        echo "${CMD}"
        continue
    fi

    bsub \
        -q "${QUEUE}" -G "${GROUP}" \
        -gpu "mode=shared:num=1:gmem=${GMEM}" \
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
        -o "${LOG_DIR}/${RUN}_gpmean_s${SEED}.out" \
        -e "${LOG_DIR}/${RUN}_gpmean_s${SEED}.err" \
        -J "gpmean_${RUN}_s${SEED}" \
        /bin/bash -c "${CMD}"

    echo "Submitted gpmean_${RUN}_s${SEED} (${QUEUE}, 1 GPU) -> ${BASE_DIR}_gpmean/embeddings/"
done
