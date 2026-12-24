#!/bin/bash
# Hybrid-GP arm: 5 eval GPs + GP_GATA1_RUNX1_IKZF1 (run 5gp_hybrid, Base only,
# seeds 0-2, 1 GPU at batch 512). All stages run on farm22, so they chain with
# -w ended():
#
#   gpdb     (normal, CPU)          scripts/00c_make_gpdb_5gp_hybrid.py
#   tokenize (normal, CPU)          scripts/01_tokenize.py --variant 5gp_hybrid
#   train    (gpu, 1 GPU) per seed  scripts/02_train.py --run 5gp_hybrid --model_type Base
#   embed    (gpu, 1 GPU) per seed  scripts/03_eval_embeddings.py
#   cosim    (gpu, 1 GPU) per seed  scripts/14_gene_cosim_hybrid.py  (all cells)
#   probe    (normal, CPU) per seed scripts/05_linear_probing.py x 6 GPs
#   plots    (normal, CPU)          scripts/plots/plot_{f1_hybrid,gene_importance_hybrid}.py
#
# ended() (not done()) so a failed stage fast-fails its dependants instead of
# leaving them PEND forever; each stage checks its inputs on disk. Every job
# body ends with an "end <timestamp>" sentinel: DONE alone is not proof it ran.
# No single quotes inside the bsub bodies (LSF wraps them in single quotes).
#
# gmem=70G keeps jobs on H100/A100 80G cards (V100s lack bf16/flash attention;
# 80G would exclude the H100s, whose MTOTAL is 79.6G).
#
# Env knobs:
#   SEEDS="0 1 2"                    seeds to run
#   STAGES="gpdb tokenize train embed cosim probe plots"
#   BATCH_SIZE=                      override train batch size (default 512 via config)
#   TAG=                             suffix for log names, e.g. _bs128
#   DRY_RUN=1                        print bsub commands, submit nothing
#
# Usage (from a farm22 head node):
#   bash job_scripts/submit_5gp_hybrid.sh
#   SEEDS=1 STAGES="train embed cosim probe" BATCH_SIZE=128 TAG=_bs128 bash job_scripts/submit_5gp_hybrid.sh

set -euo pipefail

ROOT_DIR=tripso_reproducibility/10_ablation_zeng
SCRIPTS_DIR=${ROOT_DIR}/scripts
LOG_DIR=${ROOT_DIR}/logs/5gp_hybrid
RUN=5gp_hybrid
PROBE_GPS="GP_GATA1 GP_TAL1 GP_HOXA9 GP_MEIS1 GP_IKZF1 GP_GATA1_RUNX1_IKZF1"

SEEDS=${SEEDS:-"0 1 2"}
STAGES=${STAGES:-"gpdb tokenize train embed cosim probe plots"}
BATCH_SIZE=${BATCH_SIZE:-}
TAG=${TAG:-}
DRY_RUN=${DRY_RUN:-0}

ENV=/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
CACHE=/lustre/scratch126/cellgen/lotfollahi/mm58
PRELUDE="export NUMBA_CACHE_DIR=${CACHE}/.numba_cache WANDB_CACHE_DIR=${CACHE}/.wandb_cache WANDB_DATA_DIR=${CACHE}/.wandb_data && mkdir -p ${CACHE}/.wandb_cache ${CACHE}/.wandb_data && source ${ENV} && cd ${ROOT_DIR} && echo start \$(date +%FT%T) \$(hostname)"
CUDA="module load cuda-12.1.1 && nvidia-smi --query-gpu=name,memory.total --format=csv"
END="echo end \$(date +%FT%T)"
TOK_DIR=${ROOT_DIR}/data/processed/input_dataset/5gp_hybrid

GPU_OPTS=(-q gpu -G team361 -gpu "mode=exclusive_process:num=1:gmem=70G")
CPU_OPTS=(-q normal -G team361)

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

if [[ "${DRY_RUN}" != 1 ]]; then
    bqueues gpu >/dev/null 2>&1 && bqueues normal >/dev/null 2>&1 || {
        echo "ERROR: queues gpu/normal not visible - run this from a farm22 head node" >&2
        exit 1
    }
fi
mkdir -p "${LOG_DIR}"

# submit NAME DEP_EXPR BODY BSUB_OPTS... ; echoes the job id (or a fake one on dry run)
submit() {
    local name=$1 dep=$2 body=$3; shift 3
    local dep_opt=()
    [[ -n "${dep}" ]] && dep_opt=(-w "${dep}")
    local cmd=(bsub "$@" "${dep_opt[@]}" -J "${name}"
               -o "${LOG_DIR}/${name}${TAG}.out" -e "${LOG_DIR}/${name}${TAG}.err"
               /bin/bash -c "${body}")
    if [[ "${DRY_RUN}" == 1 ]]; then
        printf '%q ' "${cmd[@]}" >&2; echo >&2
        echo "DRY$RANDOM"
    else
        "${cmd[@]}" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p'
    fi
}

GPDB_ID=""
if has_stage gpdb; then
    GPDB_ID=$(submit 5gp_hybrid_gpdb "" \
        "${PRELUDE} && python ${SCRIPTS_DIR}/00c_make_gpdb_5gp_hybrid.py && ${END}" \
        "${CPU_OPTS[@]}" -n 1 -M 4G -R "select[mem>4G] rusage[mem=4G]")
    echo "gpdb     : ${GPDB_ID}"
fi

TOK_ID=""
if has_stage tokenize; then
    TOK_ID=$(submit 5gp_hybrid_tokenize "" \
        "${PRELUDE} && module load cuda-12.1.1 && python ${SCRIPTS_DIR}/01_tokenize.py --variant 5gp_hybrid && ${END}" \
        "${CPU_OPTS[@]}" -n 1 -M 100G -R "select[mem>100G] rusage[mem=100G]")
    echo "tokenize : ${TOK_ID}"
fi

PROBE_DEPS=(); COSIM_DEPS=()
for SEED in ${SEEDS}; do
    TRAIN_ID=""; EMBED_ID=""
    BS_ARG=""
    [[ -n "${BATCH_SIZE}" ]] && BS_ARG="--batch_size ${BATCH_SIZE}"
    CKPT=${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base/checkpoints/last.ckpt

    if has_stage train; then
        deps=()
        [[ -n "${GPDB_ID}" ]] && deps+=("ended(${GPDB_ID})")
        [[ -n "${TOK_ID}" ]] && deps+=("ended(${TOK_ID})")
        dep=""; (( ${#deps[@]} )) && { dep=$(IFS=@; echo "${deps[*]}"); dep=${dep//@/ && }; }
        TRAIN_ID=$(submit "5gp_hybrid_train_s${SEED}" "${dep}" \
            "${PRELUDE} && ${CUDA} && test -f ${ROOT_DIR}/gpdb_5gp_hybrid.csv && test -f ${TOK_DIR}/state.json && NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base ${BS_ARG} && ${END}" \
            "${GPU_OPTS[@]}" -n 8 -M 60G -R "select[mem>60G] rusage[mem=60G]")
        echo "train  s${SEED}: ${TRAIN_ID}"
    fi

    if has_stage embed; then
        dep=""; [[ -n "${TRAIN_ID}" ]] && dep="ended(${TRAIN_ID})"
        EMBED_ID=$(submit "5gp_hybrid_embed_s${SEED}" "${dep}" \
            "${PRELUDE} && ${CUDA} && test -f ${CKPT} && python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED} && ${END}" \
            "${GPU_OPTS[@]}" -n 4 -M 60G -R "select[mem>60G] rusage[mem=60G]")
        echo "embed  s${SEED}: ${EMBED_ID}"
    fi

    if has_stage cosim; then
        dep=""; [[ -n "${TRAIN_ID}" ]] && dep="ended(${TRAIN_ID})"
        COSIM_ID=$(submit "5gp_hybrid_cosim_s${SEED}" "${dep}" \
            "${PRELUDE} && ${CUDA} && test -f ${CKPT} && python ${SCRIPTS_DIR}/14_gene_cosim_hybrid.py --seed ${SEED} && ${END}" \
            "${GPU_OPTS[@]}" -n 4 -M 80G -R "select[mem>80G] rusage[mem=80G]")
        COSIM_DEPS+=("ended(${COSIM_ID})")
        echo "cosim  s${SEED}: ${COSIM_ID}"
    fi

    if has_stage probe; then
        dep=""; [[ -n "${EMBED_ID}" ]] && dep="ended(${EMBED_ID})"
        body="${PRELUDE} && test -d ${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base/embeddings/test_set"
        for GP in ${PROBE_GPS}; do
            body="${body} && python ${SCRIPTS_DIR}/05_linear_probing.py --run ${RUN} --seed ${SEED} --gp ${GP}"
        done
        PROBE_ID=$(submit "5gp_hybrid_probe_s${SEED}" "${dep}" "${body} && ${END}" \
            "${CPU_OPTS[@]}" -n 4 -M 40G -R "select[mem>40G] rusage[mem=40G]")
        PROBE_DEPS+=("ended(${PROBE_ID})")
        echo "probe  s${SEED}: ${PROBE_ID}"
    fi
done

if has_stage plots; then
    deps=("${PROBE_DEPS[@]}" "${COSIM_DEPS[@]}")
    dep=""; (( ${#deps[@]} )) && { dep=$(IFS=@; echo "${deps[*]}"); dep=${dep//@/ && }; }
    PLOTS_ID=$(submit 5gp_hybrid_plots "${dep}" \
        "${PRELUDE} && python ${SCRIPTS_DIR}/plots/plot_f1_hybrid.py && python ${SCRIPTS_DIR}/plots/plot_gene_importance_hybrid.py && ${END}" \
        "${CPU_OPTS[@]}" -n 2 -M 48G -R "select[mem>48G] rusage[mem=48G]")
    echo "plots    : ${PLOTS_ID}"
fi
