#!/bin/bash
# STEP 2 of 3 -- GPU cluster. Train Tripso GF-512 on the held-out-donor split, then embed.
#
# Must be submitted from a login node that can see the training-parallel and inference
# queues; those are on a different LSF cluster from the CPU `normal` queue, so this script
# cannot depend on (or be depended on by) the CPU stages. It chains train -> embed within
# the GPU cluster, which is safe because both live there.
#
# The GF-512 config is the same as ../job_scripts/submit_tripso.sh, plus --split_indices
# and --run_dir (both off by default in train_tripso.py).
#
# Usage
#   bash job_scripts/submit_gpu.sh
#   SEEDS="0" bash job_scripts/submit_gpu.sh
#   STAGE=embed bash job_scripts/submit_gpu.sh     # train | embed | all (default)
#   DRY_RUN=1 bash job_scripts/submit_gpu.sh
#
# Measured cost (2 GPUs, geneformer, batch_size 128):
#   train  22844 s for all three seeds (~1 h 42 min each), 5.4 GB peak
#   embed  3609-4510 s per seed on 1 GPU (train+test+val over 313,527 cells)
# Close to the random arm's 111 min/seed, as expected from a near size-matched split.

set -euo pipefail
source "$(dirname "$0")/_common.sh"

STAGE="${STAGE:-all}"
EMBED_QUEUE="${EMBED_QUEUE:-inference}"

require_queue training-parallel
require_queue "${EMBED_QUEUE}"

[ -f "${SPLIT}" ] || die "split file not found: ${SPLIT}
       Run job_scripts/submit_splits.sh on the CPU cluster (farm22) first."

run_stage() { [ "${STAGE}" = "all" ] || [ "${STAGE}" = "$1" ]; }

TRAIN_JOB=""

# -- Train -------------------------------------------------------------------
if run_stage train; then
    BODY="${COMMON_ENV}
module load cuda-12.1.1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"
    for SEED in ${SEEDS}; do
        BODY="${BODY}
echo === geneformer donor_holdout seed ${SEED} Base, \$(date +%FT%T) ===
python ${PARENT_DIR}/train_tripso.py \
    --emb_name geneformer --seed ${SEED} --stage base --freeze_gene_emb true \
    --split_indices ${SPLIT} \
    --run_dir ${RUN_ROOT}/seed_${SEED}
"
    done
    TRAIN_JOB=$(submit "dsplit_train" \
        -q training-parallel -G s10396 \
        -gpu "mode=exclusive_process:num=2" \
        -M 50G -R "select[mem>50G] rusage[mem=50G]" -n 4 \
        -oo "${LOG_DIR}/train.out" -eo "${LOG_DIR}/train.err" \
        -- "${BODY}")
fi

# -- Embed -------------------------------------------------------------------
if run_stage embed; then
    for SEED in ${SEEDS}; do
        submit "dsplit_embed_${SEED}" \
            -q "${EMBED_QUEUE}" -G s10396 -gpu "num=1" \
            -M 60G -R "select[mem>60G] rusage[mem=60G]" -n 2 \
            $(dep "${TRAIN_JOB}") \
            -oo "${LOG_DIR}/embed_seed_${SEED}.out" -eo "${LOG_DIR}/embed_seed_${SEED}.err" \
            -- "${COMMON_ENV}
module load cuda-12.1.1
python ${PARENT_DIR}/train_tripso.py \
    --emb_name geneformer --seed ${SEED} --stage embed --freeze_gene_emb true \
    --split_indices ${SPLIT} \
    --run_dir ${RUN_ROOT}/seed_${SEED}
" > /dev/null
    done
fi

echo
echo "Submitted to the GPU cluster. Outputs: ${RUN_ROOT}/seed_{${SEEDS// /,}}/output_base/"
echo
echo "When every embed job has finished, confirm each run reached epoch 19:"
echo "  wc -l ${RUN_ROOT}/seed_*/output_base/training_metrics.csv"
echo "Then run job_scripts/submit_eval.sh from the CPU cluster (farm22)."
