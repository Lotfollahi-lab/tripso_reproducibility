#!/bin/bash
# Regenerate the GP embeddings of already-trained runs (seeds 1 and 2 by default) so they
# are computed over the same train/val/test partition the model was trained on.
#
# Data split
# ----------
# tripso resolves data_seed to `seed` when data_seed is None (Train/training.py:268), and the
# split itself is a seeded random_split (Datamodules/datamodule.py:351). train_tripso.py pins
# the training split with data_seed=0 and passes seed=DATA_SEED to gpEval for --stage embed,
# so every model seed shares data split seed 0. Seed 0 needs no regeneration. Checkpoints are
# not touched -- this is embedding regeneration only.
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
# NOTE: the cap is per invocation. Running this and the perturbseq script together uses up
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

# Every run that could have embeddings on disk, as: emb_name|freeze|mem
# There is no latent axis here -- train_tripso.py is always full-dim Base (gp_latent_size =
# hidden_size), writing runs_tripso/{emb}[_update_emb]/seed_N/output_base/.
# mem is the LSF -M for the lane (max over the lane's tasks wins). Observed embed peaks:
# geneformer (512-d) well under 40 GB; state_learned (2048-d) 55 GB, so 100G.
# Entries whose seed 1/2 embeddings do not exist are reported and skipped.
TASKS=(
    "state_learned|false|100G"
    "state_learned|true|100G"
    "state_raw|true|120G"
    "geneformer|false|40G"
    "geneformer|true|40G"
    "tahoe_70m|false|40G"
    "tahoe_70m|true|40G"
)

run_name_for() {   # emb freeze -- must match train_tripso.py's get_run_name
    local base="$1"
    [[ "$2" == false ]] && base="${base}_update_emb"
    echo "${base}"
}

mem_to_int() { echo "${1%G}"; }

# ── Build the task list: (run, seed) pairs that exist and need regenerating ────

PLAN=()      # "run_name|emb|freeze|seed|mem"
for t in "${TASKS[@]}"; do
    IFS='|' read -r EMB FRZ MEM <<<"${t}"
    RUN="$(run_name_for "${EMB}" "${FRZ}")"

    skip=0
    for s in ${SKIP}; do [[ "${RUN}" == *"${s}"* ]] && skip=1; done
    if [[ ${skip} == 1 ]]; then echo "skip (SKIP): ${RUN}"; continue; fi

    for SEED in ${SEEDS}; do
        OUT="${ROOT_DIR}/runs_tripso/${RUN}/seed_${SEED}/output_base"
        if [[ ! -f "${OUT}/checkpoints/last.ckpt" ]]; then
            echo "skip (no checkpoint): ${RUN}/seed_${SEED}"
            continue
        fi
        if [[ ! -d "${OUT}/embeddings" ]]; then
            echo "skip (no embeddings to fix): ${RUN}/seed_${SEED}"
            continue
        fi
        PLAN+=("${RUN}|${EMB}|${FRZ}|${SEED}|${MEM}")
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
    while IFS='|' read -r RUN EMB FRZ SEED MEM; do
        [[ -z "${RUN}" ]] && continue
        echo "    ${RUN}/seed_${SEED}  (--freeze_gene_emb ${FRZ})"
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
    while IFS='|' read -r RUN EMB FRZ SEED MEM; do
        [[ -z "${RUN}" ]] && continue
        EMB_DIR="${ROOT_DIR}/runs_tripso/${RUN}/seed_${SEED}/output_base/embeddings"
        BODY+="echo \"=== ${RUN}/seed_${SEED} | regenerate embeddings | start \$(date +%FT%T) ===\"
echo \"    removing stale ${EMB_DIR}\"
rm -rf ${EMB_DIR}
python ${ROOT_DIR}/train_tripso.py --emb_name ${EMB} --seed ${SEED} --stage embed \
    --freeze_gene_emb ${FRZ}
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
