#!/bin/bash
# Regenerate the GP embeddings of already-trained runs (seeds 1 and 2 by default) so they
# are computed over the same train/val/test partition the model was trained on.
#
# Data split
# ----------
# tripso resolves data_seed to `seed` when data_seed is None (Train/training.py:268), and the
# split itself is a seeded random_split (Datamodules/datamodule.py:351). train.py pins the
# training split with data_seed=0 and generate_embeddings.py passes seed=DATA_SEED, so every
# model seed shares data split seed 0. Seed 0 needs no regeneration. Checkpoints are not
# touched -- this is embedding regeneration only.
#
# The existing embeddings/ directory is removed before each regeneration. datasets 3.0.1
# save_to_disk() only does makedirs(exist_ok=True) and writes; it does not clean the
# destination, so a stale shard or cache-*.arrow from a previous write could survive
# alongside the new state.json.
#
# Concurrency
# -----------
# Each task is a 1-GPU inference job. Tasks are dealt round-robin into MAX_GPUS lanes; each
# lane is ONE bsub that runs its tasks sequentially. So everything is submitted at once and
# at most MAX_GPUS of it runs at a time. Lane memory is the max over that lane's tasks.
#
# NOTE: the cap is per invocation. Running this and the endometrium script together uses up
# to 2 x MAX_GPUS; lower MAX_GPUS on one of them if that matters.
#
# Usage: bash job_scripts/submit_fix_emb_generation_seed.sh
#   MAX_GPUS=6            lanes / concurrent GPUs (default 6)
#   SEEDS="1 2"           seeds to regenerate (default "1 2")
#   SKIP="a b"            task keys to leave out, matched against the run name
#   DRY_RUN=1             print the plan and the bsubs, submit nothing
#   LIST=1                print the task plan and exit

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/fix_emb_seed"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${WANDB_CACHE}"

MAX_GPUS="${MAX_GPUS:-6}"
SEEDS="${SEEDS:-1 2}"
SKIP="${SKIP:-}"
DRY_RUN="${DRY_RUN:-0}"
LIST="${LIST:-0}"

# Every run that has embeddings on disk, as: emb_name|latent|freeze|mem
#   latent=original -> full-dim Base, run dir {emb}_h{hidden}[_update_emb], output_base
#   latent=reduce   -> Global,        run dir {emb}[_update_emb],           output_global
# mem is the LSF -M for the lane (max over the lane's tasks wins). Peaks observed:
# 512-d full-dim embed 5.5 GB, 2048-d full-dim 20.7 GB; the Global runs are 256-d but
# state_raw's model is 5120-d wide, so it gets more headroom.
TASKS=(
    "state_learned|original|false|60G"
    "state_learned|original|true|60G"
    "state_raw|reduce|true|80G"
    "tahoe_1b|reduce|true|60G"
    "state_learned|reduce|true|60G"
    "geneformer|original|false|40G"
    "geneformer|original|true|40G"
    "tahoe_70m|original|false|40G"
    "tahoe_70m|original|true|40G"
    "geneformer|reduce|true|40G"
    "random|reduce|true|40G"
    "scgpt|reduce|true|40G"
    "tahoe_70m|reduce|true|40G"
)

hidden_for() {
    case "$1" in
        geneformer|scgpt|random|tahoe_70m) echo 512 ;;
        state_learned|tahoe_1b)            echo 2048 ;;
        state_raw)                         echo 5120 ;;
        *) echo "unknown embedding '$1'" >&2; exit 1 ;;
    esac
}

run_name_for() {   # emb latent freeze
    local emb="$1" latent="$2" frz="$3" base
    if [[ "${latent}" == original ]]; then base="${emb}_h$(hidden_for "${emb}")"; else base="${emb}"; fi
    [[ "${frz}" == false ]] && base="${base}_update_emb"
    echo "${base}"
}

stage_for() { [[ "$1" == original ]] && echo base || echo global; }

mem_to_int() { echo "${1%G}"; }

# ── Build the task list: (run, seed) pairs that exist and need regenerating ────

PLAN=()      # "run_name|emb|latent|freeze|seed|mem"
for t in "${TASKS[@]}"; do
    IFS='|' read -r EMB LATENT FRZ MEM <<<"${t}"
    RUN="$(run_name_for "${EMB}" "${LATENT}" "${FRZ}")"
    STAGE="$(stage_for "${LATENT}")"

    skip=0
    for s in ${SKIP}; do [[ "${RUN}" == *"${s}"* ]] && skip=1; done
    if [[ ${skip} == 1 ]]; then echo "skip (SKIP): ${RUN}"; continue; fi

    for SEED in ${SEEDS}; do
        OUT="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_${STAGE}"
        if [[ ! -f "${OUT}/checkpoints/last.ckpt" ]]; then
            echo "skip (no checkpoint): ${RUN}/seed_${SEED}/output_${STAGE}"
            continue
        fi
        if [[ ! -d "${OUT}/embeddings" ]]; then
            echo "skip (no embeddings to fix): ${RUN}/seed_${SEED}/output_${STAGE}"
            continue
        fi
        PLAN+=("${RUN}|${EMB}|${LATENT}|${FRZ}|${SEED}|${MEM}")
    done
done

N=${#PLAN[@]}
if [[ ${N} -eq 0 ]]; then echo "nothing to regenerate"; exit 0; fi

NLANES=$(( N < MAX_GPUS ? N : MAX_GPUS ))
echo
echo "${N} embedding set(s) to regenerate across ${NLANES} lane(s) (<= ${NLANES} GPUs at once)"
echo

# ── Deal tasks round-robin into lanes; track each lane's max memory ────────────

declare -A LANE_TASKS LANE_MEM
i=0
for entry in "${PLAN[@]}"; do
    L=$(( i % NLANES ))
    LANE_TASKS[$L]="${LANE_TASKS[$L]:-}${entry}"$'\n'
    # Lane memory is the max over its tasks. An unset lane reads as 0G, so the first task
    # always sets it.
    M=$(mem_to_int "${entry##*|}")
    CUR=$(mem_to_int "${LANE_MEM[$L]:-0G}")
    (( M > CUR )) && LANE_MEM[$L]="${M}G"
    i=$(( i + 1 ))
done

for (( L=0; L<NLANES; L++ )); do
    echo "lane ${L} (-M ${LANE_MEM[$L]}):"
    while IFS='|' read -r RUN EMB LATENT FRZ SEED MEM; do
        [[ -z "${RUN}" ]] && continue
        echo "    ${RUN}/seed_${SEED}  (--tripso_latent_size ${LATENT} --freeze_gene_emb ${FRZ})"
    done <<<"${LANE_TASKS[$L]}"
done
echo

[[ "${LIST}" == 1 ]] && exit 0

# ── Submit one job per lane ───────────────────────────────────────────────────

for (( L=0; L<NLANES; L++ )); do
    JOB="fix_emb_seed_lane${L}"
    BODY="source ${ENV} && module load cuda-12.1.1
export WANDB_CACHE_DIR=${WANDB_CACHE}
export WANDB_DATA_DIR=${WANDB_CACHE}
status=0
"
    while IFS='|' read -r RUN EMB LATENT FRZ SEED MEM; do
        [[ -z "${RUN}" ]] && continue
        STAGE="$(stage_for "${LATENT}")"
        EMB_DIR="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_${STAGE}/embeddings"
        BODY+="echo \"=== ${RUN}/seed_${SEED} | regenerate embeddings | start \$(date +%FT%T) ===\"
echo \"    removing stale ${EMB_DIR}\"
rm -rf ${EMB_DIR}
python ${ROOT_DIR}/generate_embeddings.py --emb_name ${EMB} --seed ${SEED} \
    --tripso_latent_size ${LATENT} --freeze_gene_emb ${FRZ}
rc=\$?
echo \"=== ${RUN}/seed_${SEED} | exit \${rc} | end \$(date +%FT%T) ===\"
if [[ \${rc} -ne 0 ]]; then status=\${rc}; fi
"
    done <<<"${LANE_TASKS[$L]}"
    BODY+="exit \${status}"

    if [[ "${DRY_RUN}" == 1 ]]; then
        echo "[dry-run] lane ${L}: bsub -q inference -gpu num=1 -M ${LANE_MEM[$L]} -J ${JOB}"
        continue
    fi

    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M "${LANE_MEM[$L]}" \
        -R "select[mem>${LANE_MEM[$L]}] rusage[mem=${LANE_MEM[$L]}]" -n 2 \
        -o "${LOG_DIR}/${JOB}_%J.out" \
        -e "${LOG_DIR}/${JOB}_%J.err" \
        -J "${JOB}" \
        /bin/bash -c "${BODY}"
done
