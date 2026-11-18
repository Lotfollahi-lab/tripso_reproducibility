#!/usr/bin/env bash
# Warmup ablation -> downstream linear-probing F1 (exploratory).
#
# Complements the training-loss figure (plot_j), whose y-axis changes definition
# at the warmup boundary. Five arms, seed 0, all on the 5gp tokenization:
#
#   5gp_2gpu        20 ep  warmup 10  2 GPU  Base           stage B (embed)
#   5gp_nowarmup20  20 ep  warmup  0  2 GPU  Base           stage A (train + embed)
#   5gp_warmup75    60 ep  warmup 10  2 GPU  Base           stage B (embed)
#   5gp_nowarmup75  75 ep  warmup  0  2 GPU  Base           stage B (embed)
#   5gp             20 ep  warmup 10  4 GPU  Base+Global    existing Global embeddings
#
# Arms 1/3/4 are trained by submit_train_2gpu_sweep.sh and
# submit_train_warmup_ablation.sh. Arms 1-4 are the matched 2x2 (epochs x warmup)
# at effective batch 256. Arm 5 is the '5gp' default and differs in two ways at
# once -- a reference, not a comparison.
#
# GPU CLUSTER: set with CLUSTER=farm22 (default) or CLUSTER=tiger.
#   tiger  (-q training-parallel / inference, -G s10396) is where arms 1/3/4 were
#          trained, so it matches on cluster as well as device count -- but
#          training-parallel is frequently saturated. Submit from a tiger login
#          node; those queues do not exist on farm22.
#   farm22 (-q gpu, -G team361) reaches 8x A100 + 16x H100. All sm80+, so bf16 +
#          FlashAttention are fine. gmem=40000 is REQUIRED: -q gpu also routes to
#          gpu_basement, which holds 32 GB V100s (sm70) that would crash the job.
# Stages C and D are CPU-only and run anywhere (-q normal -G team361).
#
# There is NO bsub dependency chain -- the stages may span clusters, and a
# COMPLETED tripso run can exit 1 during wandb upload, which would make
# `-w done()` unsafe anyway. Every stage is guarded and idempotent instead, so
# just re-run a stage until it reports "skip".
#
# Usage (stage by stage):
#   bash job_scripts/submit_warmup_downstream_f1.sh A     # train + embed 5gp_nowarmup20 (2 GPU)
#   bash job_scripts/submit_warmup_downstream_f1.sh B     # embeddings for arms 1,3,4 (1 GPU each)
#   bash job_scripts/submit_warmup_downstream_f1.sh C     # probe, 5 arms x 5 GPs (CPU)
#   bash job_scripts/submit_warmup_downstream_f1.sh C 5gp # just the reference arm -> self-check
#   bash job_scripts/submit_warmup_downstream_f1.sh D     # self-check + collect + plot (CPU)
#
#   CLUSTER=tiger bash job_scripts/submit_warmup_downstream_f1.sh A   # on a tiger login node
#   DRY_RUN=1     bash job_scripts/submit_warmup_downstream_f1.sh A   # print, do not submit

set -euo pipefail

ROOT_DIR="tripso_reproducibility/10_ablation_zeng"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/warmup_f1"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# A full NFS home breaks `import scanpy` on compute nodes and makes a COMPLETED
# tripso run exit 1 during wandb upload, so both caches are pinned to lustre.
NUMBA_CACHE="/lustre/scratch126/cellgen/lotfollahi/mm58/.numba_cache"
WANDB_CACHE="${ROOT_DIR}/.wandb_cache"
mkdir -p "${NUMBA_CACHE}" "${WANDB_CACHE}"

# ── GPU cluster profile (stages A and B) ──────────────────────────────────────
# CLUSTER=farm22 (default) or CLUSTER=tiger. Tiger is where arms 1/3/4 were
# trained, so it is the better match on paper -- but training-parallel is often
# saturated, and farm22 reaches 8x A100 + 16x H100, all of which are sm80+ and
# so fine for bf16 + FlashAttention.
CLUSTER="${CLUSTER:-farm22}"
case "${CLUSTER}" in
    farm22)
        QUEUE_TRAIN="${QUEUE_TRAIN:-gpu}"
        QUEUE_INFER="${QUEUE_INFER:-gpu}"
        GROUP_GPU="${GROUP_GPU:-team361}"
        # gmem is load-bearing on farm22: -q gpu also routes to gpu_basement,
        # which holds 32 GB Tesla V100s (sm70) that cannot run bf16 or flash
        # attention. gmem=40000 never matches them, so it is the de-facto
        # Ampere/Hopper selector. NEVER ask for 80000 -- H100 reports MTOTAL
        # 79.6 G, so it would never match either.
        GPU_TRAIN="mode=exclusive_process:num=2:gmem=40000"
        GPU_INFER="mode=shared:num=1:gmem=40000"
        ;;
    tiger)
        QUEUE_TRAIN="${QUEUE_TRAIN:-training-parallel}"
        QUEUE_INFER="${QUEUE_INFER:-inference}"
        GROUP_GPU="${GROUP_GPU:-s10396}"
        # Same resource shape as submit_train_warmup_ablation.sh uses for the
        # 75-epoch arms; no gmem selector is needed there.
        GPU_TRAIN="mode=exclusive_process:num=2"
        GPU_INFER="mode=exclusive_process:num=1"
        ;;
    *)
        echo "unknown CLUSTER=${CLUSTER} (expected farm22 or tiger)" >&2
        exit 1
        ;;
esac

QUEUE_CPU="${QUEUE_CPU:-normal}"
GROUP_CPU="${GROUP_CPU:-team361}"

SEED=0
GPS="GP_TAL1 GP_HOXA9 GP_MEIS1 GP_GATA1 GP_IKZF1"

NEW_RUN="5gp_nowarmup20"
EMBED_RUNS="5gp_2gpu 5gp_warmup75 5gp_nowarmup75"
PROBE_RUNS="5gp_2gpu 5gp_nowarmup20 5gp_warmup75 5gp_nowarmup75 5gp"

DRY_RUN="${DRY_RUN:-0}"

submit() {
    if [ "${DRY_RUN}" = "1" ]; then
        echo "--- DRY RUN ---"
        printf '%q ' bsub "$@"
        echo
        return 0
    fi
    bsub "$@"
}

# Shared prologue. No single-quote characters anywhere in a job body -- they break
# the `bsub /bin/bash -c` quoting.
gpu_prologue() {
    local P="export NUMBA_CACHE_DIR=${NUMBA_CACHE}"
    P="${P}; export WANDB_CACHE_DIR=${WANDB_CACHE}; export WANDB_DATA_DIR=${WANDB_CACHE}"
    P="${P}; source ${ENV} && module load cuda-12.1.1"
    P="${P}; set -e"
    P="${P}; echo host=\$(hostname) start=\$(date +%FT%T)"
    P="${P}; nvidia-smi --query-gpu=name,memory.total --format=csv"
    echo "${P}"
}

cpu_prologue() {
    # Threads pinned to 1: the 05_linear_probing.py job for '5gp' was effectively
    # single-threaded, so this removes BLAS thread count as a drift source against
    # the reference numbers.
    local P="export OMP_NUM_THREADS=1; export OPENBLAS_NUM_THREADS=1"
    P="${P}; export MKL_NUM_THREADS=1; export NUMEXPR_NUM_THREADS=1"
    P="${P}; export NUMBA_CACHE_DIR=${NUMBA_CACHE}"
    P="${P}; source ${ENV}"
    P="${P}; set -e"
    P="${P}; echo host=\$(hostname) start=\$(date +%FT%T)"
    echo "${P}"
}

# ── Stage A: train + embed the new arm, 2 GPU, TIGER ────────────────────────────
stage_a() {
    local RUN="${NEW_RUN}"
    local RUN_DIR="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base"

    # 2 GPUs, not 1: tripso batch_size=128 is PER DEVICE under DDP, so the device
    # count is part of the recipe. Arms 1/3/4 all ran at 2 GPU / effective batch
    # 256; training this arm on 1 GPU would silently halve it.
    local CMD
    CMD="$(gpu_prologue)"
    CMD="${CMD}; echo === ${RUN} train ==="
    # Guard on training_metrics.csv, NOT last.ckpt. tripso's ModelCheckpoint uses
    # save_last=True with every_n_train_steps=500, so last.ckpt appears EARLY IN
    # TRAINING and is not a completion marker -- a second stage-A job would skip
    # training and then embed a half-trained model. training_metrics.csv is only
    # written after trainer.fit() returns (tripso Train/training.py), so it does
    # mark completion.
    # NOTE: do not run stage A on two clusters at once -- the guard makes the
    # second job a no-op only once the first has FINISHED, not while it runs.
    CMD="${CMD}; if [ -f ${RUN_DIR}/training_metrics.csv ]; then echo skip train: training_metrics.csv exists;"
    # NCCL_NVLS_ENABLE=0 in addition to the P2P/IB disables: 4-GPU tripso can die
    # inside nvls.cc on this hardware, and the NVLink-SHARP path is
    # available on the farm22 H100s too.
    CMD="${CMD} else NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 python ${SCRIPTS_DIR}/02_train.py --run ${RUN} --seed ${SEED} --model_type Base; fi"
    CMD="${CMD}; echo === ${RUN} embed ==="
    CMD="${CMD}; if [ -f ${RUN_DIR}/embeddings/test_set/state.json ]; then echo skip embed: test_set exists;"
    CMD="${CMD} else python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED}; fi"
    CMD="${CMD}; echo done=\$(date +%FT%T)"

    submit \
        -q "${QUEUE_TRAIN}" -G "${GROUP_GPU}" \
        -gpu "${GPU_TRAIN}" \
        -M 40G -R "select[mem>40G] rusage[mem=40G] span[hosts=1]" -n 4 \
        -o "${LOG_DIR}/A_train_${RUN}.out" \
        -e "${LOG_DIR}/A_train_${RUN}.err" \
        -J "wuf1_train_${RUN}" \
        /bin/bash -c "${CMD}"
    echo "Stage A submitted: ${RUN} train+embed (${CLUSTER}, ${QUEUE_TRAIN}, ${GPU_TRAIN})"
}

# ── Stage B: embeddings for the three existing Base arms, 1 GPU each, TIGER ─────
stage_b() {
    for RUN in ${EMBED_RUNS}; do
        # Refuse the reference arm: 03_eval_embeddings.py would resolve it to
        # output_global and save_to_disk would OVERWRITE the '5gp' Global embeddings
        # that figures a/b/c depend on.
        if [ "${RUN}" = "5gp" ]; then
            echo "refusing 5gp: would overwrite the reference 5gp Global embeddings" >&2
            exit 1
        fi

        local RUN_DIR="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/output_base"
        local CMD
        CMD="$(gpu_prologue)"
        CMD="${CMD}; echo === ${RUN} embed ==="
        # Guard on state.json, not the directory: a killed save_to_disk leaves a
        # partially written dir behind that a -d test would happily accept.
        CMD="${CMD}; if [ -f ${RUN_DIR}/embeddings/test_set/state.json ]; then echo skip embed: test_set exists;"
        CMD="${CMD} else python ${SCRIPTS_DIR}/03_eval_embeddings.py --run ${RUN} --seed ${SEED}; fi"
        CMD="${CMD}; echo done=\$(date +%FT%T)"

        submit \
            -q "${QUEUE_INFER}" -G "${GROUP_GPU}" \
            -gpu "${GPU_INFER}" \
            -M 40G -R "select[mem>40G] rusage[mem=40G]" -n 4 \
            -o "${LOG_DIR}/B_embed_${RUN}.out" \
            -e "${LOG_DIR}/B_embed_${RUN}.err" \
            -J "wuf1_embed_${RUN}" \
            /bin/bash -c "${CMD}"
        echo "Stage B submitted: ${RUN} embed (${CLUSTER}, ${QUEUE_INFER}, ${GPU_INFER})"
    done
}

# ── Stage C: probe, one CPU job per arm ────────────────────────────────────────
# The reference arm 5gp needs no GPU stage at all (its Global embeddings are
# already on disk), so `stage C 5gp` can run immediately and gives the
# self-check verdict before any new embeddings exist.
stage_c() {
    local RUNS="${1:-${PROBE_RUNS}}"
    for RUN in ${RUNS}; do
        local MODEL_SUB="output_base"
        [ "${RUN}" = "5gp" ] && MODEL_SUB="output_global"
        local EMB="${ROOT_DIR}/runs/${RUN}/seed_${SEED}/${MODEL_SUB}/embeddings"

        local CMD
        CMD="$(cpu_prologue)"
        # Fail loudly rather than probing a half-written dataset.
        CMD="${CMD}; if [ ! -f ${EMB}/test_set/state.json ]; then echo missing embeddings: ${EMB} >&2; exit 1; fi"
        CMD="${CMD}; echo === probe ${RUN} ==="
        for GP in ${GPS}; do
            CMD="${CMD}; python ${SCRIPTS_DIR}/probe_warmup_arms.py --run ${RUN} --seed ${SEED} --gp ${GP}"
        done
        CMD="${CMD}; echo done=\$(date +%FT%T)"

        submit \
            -q "${QUEUE_CPU}" -G "${GROUP_CPU}" \
            -M 40G -R "select[mem>40G] rusage[mem=40G]" -n 4 \
            -o "${LOG_DIR}/C_probe_${RUN}.out" \
            -e "${LOG_DIR}/C_probe_${RUN}.err" \
            -J "wuf1_probe_${RUN}" \
            /bin/bash -c "${CMD}"
        echo "Stage C submitted: ${RUN} probe x5 GPs (${QUEUE_CPU}, CPU)"
    done
}

# ── Stage D: self-check, collect, plot ────────────────────────────────────────
stage_d() {
    local CMD
    CMD="$(cpu_prologue)"
    # check_probe_vs_published exits non-zero on FAIL and `set -e` is on, so no
    # figure is produced whose reference bar cannot be vouched for.
    CMD="${CMD}; python ${SCRIPTS_DIR}/check_probe_vs_published.py"
    CMD="${CMD}; python ${SCRIPTS_DIR}/probe_warmup_arms.py --collect"
    CMD="${CMD}; python ${SCRIPTS_DIR}/plots/plot_warmup_downstream_f1.py"
    CMD="${CMD}; echo done=\$(date +%FT%T)"

    submit \
        -q "${QUEUE_CPU}" -G "${GROUP_CPU}" \
        -M 16G -R "select[mem>16G] rusage[mem=16G]" -n 1 \
        -o "${LOG_DIR}/D_plot.out" \
        -e "${LOG_DIR}/D_plot.err" \
        -J "wuf1_plot" \
        /bin/bash -c "${CMD}"
    echo "Stage D submitted: self-check + collect + plot (${QUEUE_CPU}, CPU)"
}

STAGE="${1:-}"
case "${STAGE}" in
    A|a) stage_a ;;
    B|b) stage_b ;;
    C|c) shift || true; stage_c "${1:-}" ;;
    D|d) stage_d ;;
    *)
        echo "usage: $0 {A|B|C|D} [runs for C]        (CLUSTER=${CLUSTER})" >&2
        echo "  A  train + embed ${NEW_RUN}   (${QUEUE_TRAIN}, ${GPU_TRAIN})" >&2
        echo "  B  embed arms 1/3/4             (${QUEUE_INFER}, ${GPU_INFER})" >&2
        echo "  C  probe 5 arms x 5 GPs         (${QUEUE_CPU}, CPU)" >&2
        echo "  D  self-check + collect + plot  (${QUEUE_CPU}, CPU)" >&2
        echo "  set CLUSTER=tiger to use training-parallel/inference instead" >&2
        exit 1
        ;;
esac
