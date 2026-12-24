#!/bin/bash
# Seed grid (0/1/2) for the two Tripso gene-embedding arms on the Zhu T-cell data.
#
#   geneformer     runs/main/seed_<N>/output_base            scripts/03_train.py
#                  gf-12L-95M-i4096, hidden 512, gp_latent 512, batch 128
#   state_learned  runs_gene_emb/state_learned/seed_<N>/...  scripts/03b_train_gene_emb.py
#                  state_learned.pt, hidden 2048, gp_latent 2048, batch 64
#
# Defaults to seeds 1 and 2 (seed 0 of both arms is trained and embedded on all three
# splits separately). Finished work is skipped, so re-running is safe.
#
# WHAT THE SEED CHANGES — model init / training RNG ONLY
# -----------------------------------------------------
# `data_seed=0` is hardcoded in both training scripts, and both embedding stages build
# gpEval with `seed=0` (DATA_SEED) rather than the model seed. gpEval hands its single
# `seed` straight to txDataModule, where it is the generator for the train/val/test
# `random_split` — so passing the model seed would embed a different partition than
# the model trained on, and each seed's test set would overlap the others only ~10%.
# With both pinned, all three seeds share the seed-0 canonical split, which is also the
# split the scFM gpMean baselines and expiMap are scored on.
#
# BASE ONLY, TEST SPLIT ONLY
# --------------------------
# `runs/main/seed_0` has no output_global — every evaluation reads output_base/embeddings —
# so seeds 1/2 stop after Base, matching seed 0 and the (Base-only by design)
# state_learned arm.
# Only `test_set` is embedded by default: the evaluations that run across seeds
# (evaluations/scgraph/) are test-only. That also keeps state_learned to ~18 G/seed instead
# of ~178 G. SPLITS=val adds the val_set used by scripts/09_linear_probing.py.
#
# ENVIRONMENT
# -----------
# WANDB_* and NUMBA_CACHE_DIR are redirected onto lustre: a full $HOME makes a finished run
# exit 1 in the wandb teardown ("No space left on device" on ~/.cache/wandb), and numba's
# JIT cache for `import scanpy` lands in $HOME by default.
#
# COST (measured on seed 0, tiger22)
# ----------------------------------
#   geneformer     Base 8.9 h (1 GPU, peak 3.9 G) | embed 3 splits 2.3 h, peak 42 G
#   state_learned  Base 23.7 h (1 H200, peak 9.6 G) | embed 3 splits 9.8 h, peak 158 G
# The embed jobs below are test-only, i.e. ~1/8 of the cells, but the memory requests are
# kept at the 3-split values (the peak is dominated by the HF dataset writer, not the split).
#
# Usage:
#   bash job_scripts/submit_seed_grid.sh                 # both arms, seeds 1 2
#   bash job_scripts/submit_seed_grid.sh 1               # both arms, seed 1
#   ARMS=state_learned bash job_scripts/submit_seed_grid.sh 1 2
#   STAGE=embed bash job_scripts/submit_seed_grid.sh 1   # embeddings only (ckpt must exist)
#   DRY_RUN=1 bash job_scripts/submit_seed_grid.sh       # print the bsub lines, submit nothing
#
# Env knobs: ARMS="geneformer state_learned"  STAGE=all|base|embed  SPLITS="test"
#            DRY_RUN=0/1  FORCE=0/1 (ignore the skip-if-done checks)
#
# Submit from a tiger22 head node — the GPU queues do not exist on farm22.

set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/seed_grid"
WANDB_CACHE="${ROOT_DIR}/logs/wandb_cache"
NUMBA_CACHE="${ROOT_DIR}/logs/numba_cache"
mkdir -p "${LOG_DIR}" "${WANDB_CACHE}" "${NUMBA_CACHE}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
ACTIVATE="source ${ENV} && module load cuda-12.1.1"

# Keep the wandb artifact cache and numba's JIT cache off the (full) NFS home.
CACHE_ENV="export WANDB_CACHE_DIR=${WANDB_CACHE} \
    WANDB_ARTIFACT_DIR=${WANDB_CACHE} \
    WANDB_DATA_DIR=${WANDB_CACHE} \
    NUMBA_CACHE_DIR=${NUMBA_CACHE}"

ARMS="${ARMS:-geneformer state_learned}"
STAGE="${STAGE:-all}"       # all | base | embed
SPLITS="${SPLITS:-test}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

if [[ $# -gt 0 ]]; then SEEDS=("$@"); else SEEDS=(1 2); fi

echo "arms=${ARMS}  seeds=${SEEDS[*]}  stage=${STAGE}  splits=${SPLITS}  dry_run=${DRY_RUN}"

# bsub wrapper: echoes the command under DRY_RUN, otherwise submits and prints the numeric
# job id on stdout (everything else goes to stderr so the caller can capture just the id).
submit() {
    if [[ "${DRY_RUN}" == 1 ]]; then
        { printf '  [dry-run] bsub'; printf ' %q' "$@"; printf '\n'; } >&2
        echo "DRYRUN"
        return 0
    fi
    local out
    out="$(bsub "$@" 2>&1)"
    echo "${out}" >&2
    # "Job <123456> is submitted to queue <training-parallel>."
    sed -n 's/^Job <\([0-9]\{1,\}\)>.*/\1/p' <<<"${out}"
}

for ARM in ${ARMS}; do
    case "${ARM}" in
    geneformer)
        BASE_DIR_TMPL="${ROOT_DIR}/runs/main/seed_SEED/output_base" ;;
    state_learned)
        BASE_DIR_TMPL="${ROOT_DIR}/runs_gene_emb/state_learned/seed_SEED/output_base" ;;
    *)
        echo "unknown arm '${ARM}' (geneformer | state_learned)" >&2; exit 1 ;;
    esac

    for SEED in "${SEEDS[@]}"; do
        OUT_DIR="${BASE_DIR_TMPL/SEED/${SEED}}"
        CKPT="${OUT_DIR}/checkpoints/last.ckpt"
        TRAIN_JOB="zhu_${ARM}_base_s${SEED}"
        EMBED_JOB="zhu_${ARM}_embed_s${SEED}"
        TRAIN_ID=""

        # ── 1. Base training ────────────────────────────────────────────────
        if [[ "${STAGE}" == "all" || "${STAGE}" == "base" ]]; then
            if [[ "${FORCE}" != 1 && -f "${CKPT}" ]]; then
                echo "${ARM} seed ${SEED}: last.ckpt present — skipping training"
            else
                [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${OUT_DIR}"
                if [[ "${ARM}" == "geneformer" ]]; then
                    # Seed 0's exact resource spec (unpinned GPU, -M 60G, -n 4).
                    TRAIN_ID="$(submit \
                        -q training-parallel -G s10396 \
                        -gpu 'mode=exclusive_process:num=1' \
                        -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
                        -o "${LOG_DIR}/%J_${ARM}_s${SEED}_base.out" \
                        -e "${LOG_DIR}/%J_${ARM}_s${SEED}_base.err" \
                        -J "${TRAIN_JOB}" \
                        /bin/bash -c "
${ACTIVATE}
${CACHE_ENV}
echo \"=== ${ARM} base seed ${SEED} | start \$(date +%FT%T) ===\"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
python ${SCRIPTS_DIR}/03_train.py --run main --seed ${SEED} --model_type Base
")"
                else
                    # state_learned is 2048-d: 70G card, -M 120G, -n 12, -W 72:00.
                    # No gmodel pin — naming an H200 pends indefinitely while the H200
                    # hosts are held by an advance reservation.
                    #
                    # gmem is 70G, NOT 80G. `gmem=80G` means 81920 MiB, and LSF reports an
                    # H100 80GB HBM3 as MTOTAL 79.6G = 81559 MiB (`bhosts -gpu -l`), so an
                    # 80G ask silently excludes every H100 and A100-80G on tiger22 and can
                    # only ever be satisfied by an H200 (the job then pends with no eligible
                    # host).
                    #
                    # 80G is not a measured requirement: seed 0's 9.6 G in the LSF summary is
                    # host RAM and no GPU-memory figure was recorded. 70G is chosen to admit
                    # the H100 80GB / A100 80G cards while still excluding the 44 G L40S nodes.
                    TRAIN_ID="$(submit \
                        -q training-parallel -G s10396 \
                        -gpu 'num=1:gmem=70G:mode=exclusive_process' \
                        -M 120G -R 'span[hosts=1] select[mem>120G] rusage[mem=120G]' -n 12 \
                        -W 72:00 \
                        -o "${LOG_DIR}/%J_${ARM}_s${SEED}_base.out" \
                        -e "${LOG_DIR}/%J_${ARM}_s${SEED}_base.err" \
                        -J "${TRAIN_JOB}" \
                        /bin/bash -c "
${ACTIVATE}
${CACHE_ENV}
echo \"=== ${ARM} base seed ${SEED} | start \$(date +%FT%T) ===\"
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
python ${SCRIPTS_DIR}/03b_train_gene_emb.py --emb_name state_learned --seed ${SEED} --stage base
")"
                fi
                if [[ -n "${TRAIN_ID}" ]]; then
                    echo "${ARM} seed ${SEED}: submitted ${TRAIN_JOB} (${TRAIN_ID}) -> ${OUT_DIR}/"
                else
                    echo "${ARM} seed ${SEED}: FAILED to submit ${TRAIN_JOB}" >&2
                    continue
                fi
            fi
        fi

        # ── 2. Embedding generation (splits from ${SPLITS}) ─────────────────
        if [[ "${STAGE}" == "all" || "${STAGE}" == "embed" ]]; then
            # Split-aware: every split named in SPLITS must already be on disk before we
            # skip. Checking test_set alone would make `SPLITS=val` a no-op on every run that
            # already has its test embeddings.
            HAVE_EMB=1
            for SPLIT in ${SPLITS}; do
                [[ -d "${OUT_DIR}/embeddings/${SPLIT}_set" ]] || HAVE_EMB=0
            done
            if [[ "${FORCE}" != 1 && "${HAVE_EMB}" == 1 ]]; then
                echo "${ARM} seed ${SEED}: embeddings for '${SPLITS}' present — skipping embed"
                continue
            fi

            # Depend on ENDED, not DONE: a run that finishes all epochs can still exit 1 in
            # the wandb teardown, and done() would then never fire. If training genuinely
            # failed the embed job fails fast on the missing checkpoint. The dependency is on the NUMERIC id,
            # never the job name — resubmitting leaves EXITed jobs with identical names and
            # ended(NAME) would resolve to one of those and fire immediately.
            DEP=()
            if [[ -n "${TRAIN_ID}" && "${TRAIN_ID}" != "DRYRUN" ]]; then
                DEP=(-w "ended(${TRAIN_ID})")
            fi

            if [[ "${ARM}" == "geneformer" ]]; then
                EMBED_ID="$(submit \
                    -q inference -G s10396 \
                    -gpu 'mode=shared:num=1:gmem=40000' \
                    -M 80G -R 'select[mem>80G] rusage[mem=80G]' -n 4 \
                    -W 24:00 \
                    ${DEP[@]+"${DEP[@]}"} \
                    -o "${LOG_DIR}/%J_${ARM}_s${SEED}_embed.out" \
                    -e "${LOG_DIR}/%J_${ARM}_s${SEED}_embed.err" \
                    -J "${EMBED_JOB}" \
                    /bin/bash -c "
${ACTIVATE}
${CACHE_ENV}
echo \"=== ${ARM} embed seed ${SEED} | start \$(date +%FT%T) ===\"
python ${SCRIPTS_DIR}/04_eval_embeddings.py --run main --seed ${SEED} --splits ${SPLITS}
")"
            else
                EMBED_ID="$(submit \
                    -q inference -G s10396 \
                    -gpu 'mode=shared:num=1:gmem=40000' \
                    -M 200G -R 'select[mem>200G] rusage[mem=200G]' -n 4 \
                    -W 24:00 \
                    ${DEP[@]+"${DEP[@]}"} \
                    -o "${LOG_DIR}/%J_${ARM}_s${SEED}_embed.out" \
                    -e "${LOG_DIR}/%J_${ARM}_s${SEED}_embed.err" \
                    -J "${EMBED_JOB}" \
                    /bin/bash -c "
${ACTIVATE}
${CACHE_ENV}
echo \"=== ${ARM} embed seed ${SEED} | start \$(date +%FT%T) ===\"
python ${SCRIPTS_DIR}/03b_train_gene_emb.py --emb_name state_learned --seed ${SEED} --stage embed --splits ${SPLITS}
")"
            fi

            if [[ -n "${EMBED_ID}" ]]; then
                echo "${ARM} seed ${SEED}: submitted ${EMBED_JOB} (${EMBED_ID})${TRAIN_ID:+ after ${TRAIN_ID}}"
            else
                echo "${ARM} seed ${SEED}: FAILED to submit ${EMBED_JOB}" >&2
            fi
        fi
    done
done
