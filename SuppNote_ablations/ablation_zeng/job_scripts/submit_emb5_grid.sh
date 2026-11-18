#!/bin/bash
# Full-dim gene-embedding grid on 5 GPs, Base only, seed 0.
#
#   {Geneformer 512, Tahoe-x1 70M 512, STATE-learned 2048} x {frozen, trainable}
#
# One job per config, each running all three stages back to back:
#   02_train.py (Base) -> 03_eval_embeddings.py -> 05_linear_probing.py x 5 GPs
# so a finished job leaves a fully evaluated arm behind. Reference arm is
# 'runs/5gp' (trained and embedded separately), which this script never touches.
#
# -q gpu and 1 GPU: the login node this is submitted from only sees `gpu`,
# `gpu-basement` and `normal` -- `training-parallel` and `inference` belong to a
# different cluster. One GPU also means no NCCL, which sidesteps the 4-GPU nvls
# crash. The 5-GP vocab is 2595 genes with 5 GP tokens, so a single card is ample.
#
# Usage:
#   bash job_scripts/submit_emb5_grid.sh              # all 6 arms
#   bash job_scripts/submit_emb5_grid.sh emb5_tahoe_70m_h512 ...   # named subset
#   DRY_RUN=1 bash job_scripts/submit_emb5_grid.sh    # print, do not submit
#
# Re-runnable: an arm whose last.ckpt exists skips training, and one whose
# embeddings/test_set exists skips embedding generation.

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/emb5"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
QUEUE="${QUEUE:-gpu}"
GROUP="${GROUP:-team361}"
SEED=0
GPS="GP_TAL1 GP_HOXA9 GP_MEIS1 GP_GATA1 GP_IKZF1"

# A full NFS home breaks `import scanpy` on compute nodes ("no locator available")
# and makes a COMPLETED tripso run exit 1 during wandb artifact upload, so both
# caches are pinned to lustre.
NUMBA_CACHE="/lustre/scratch126/cellgen/lotfollahi/mm58/.numba_cache"
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${NUMBA_CACHE}" "${WANDB_CACHE}"

DEFAULT_RUNS="emb5_geneformer_h512 emb5_geneformer_h512_update_emb \
emb5_tahoe_70m_h512 emb5_tahoe_70m_h512_update_emb \
emb5_state_learned_h2048 emb5_state_learned_h2048_update_emb"
RUNS="${*:-${DEFAULT_RUNS}}"

for RUN in ${RUNS}; do
    # Per-arm sizing. gmem is the GPU-memory reservation; NEVER ask for 80000 --
    # the H100s report MTOTAL 79.6G, so gmem=80000 matches no host and the job
    # pends forever. Host mem is generous for the 2048-d table because a trainable
    # one is kept in fp32 (gp_model.py only casts a FROZEN table to half), i.e.
    # 20275x2048 fp32 params plus Adam moments.
    case "${RUN}" in
        *_state_learned_h2048*) GMEM=70000 ; MEM=80G ; HIDDEN=2048 ;;
        *_h512*)                GMEM=40000 ; MEM=40G ; HIDDEN=512  ;;
        *) echo "Unknown arm '${RUN}' -- add a case entry" >&2 ; exit 1 ;;
    esac

    RUN_DIR="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base"

    # Build the per-stage command with skip guards. NOTE: no single quotes may
    # appear anywhere in the /bin/bash -c body -- bsub mangles them.
    CMD="export NUMBA_CACHE_DIR=${NUMBA_CACHE}"
    CMD="${CMD}; export WANDB_CACHE_DIR=${WANDB_CACHE}; export WANDB_DATA_DIR=${WANDB_CACHE}"
    CMD="${CMD}; source ${ENV} && module load cuda-12.1.1"
    CMD="${CMD}; set -e"
    CMD="${CMD}; echo === ${RUN} hidden=${HIDDEN} start \$(date +%FT%T) ==="
    CMD="${CMD}; if [ -f ${RUN_DIR}/checkpoints/last.ckpt ]; then echo skip train: last.ckpt exists;"
    CMD="${CMD} else python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base; fi"
    CMD="${CMD}; if [ -d ${RUN_DIR}/embeddings/test_set ]; then echo skip embed: test_set exists;"
    CMD="${CMD} else python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED}; fi"
    for GP in ${GPS}; do
        CMD="${CMD}; python ${SCRIPTS_DIR}/05_linear_probing.py --run ${RUN} --seed ${SEED} --gp ${GP}"
    done
    CMD="${CMD}; echo === ${RUN} done \$(date +%FT%T) ==="

    if [ -n "${DRY_RUN}" ]; then
        echo "--- ${RUN} (q=${QUEUE} gmem=${GMEM} mem=${MEM})"
        echo "${CMD}"
        continue
    fi

    bsub \
        -q "${QUEUE}" -G "${GROUP}" \
        -gpu "mode=shared:num=1:gmem=${GMEM}" \
        -M "${MEM}" -R "select[mem>${MEM}] rusage[mem=${MEM}]" -n 4 \
        -o "${LOG_DIR}/${RUN}.out" \
        -e "${LOG_DIR}/${RUN}.err" \
        -J "${RUN}" \
        /bin/bash -c "${CMD}"

    echo "Submitted ${RUN} (${QUEUE}, 1 GPU, gmem=${GMEM}, mem=${MEM})"
done
