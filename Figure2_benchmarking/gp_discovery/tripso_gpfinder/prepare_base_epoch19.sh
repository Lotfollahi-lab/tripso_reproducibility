#!/bin/bash
# Stage the FINAL (epoch 19) Base checkpoint for each run, so GPFinder starts from it.
#
# tripso's find_latest_file, which run_training_from_select_gps uses to pick the Base,
# only matches dated *_gp_transformer_pert_Base*.ckpt files, never last.ckpt. The only
# dated file in each Base run's output_base_{seed}/checkpoints/ (SRC_ROOT, written by
# submit_gene_emb.sh) is the ModelCheckpoint top-1 by train/loss_step (saved every 500
# steps), which is from epoch 8 or 9 of 20. last.ckpt is the epoch-19 model.
#
# This copies each last.ckpt to
#     gene_emb/{arm}/{gp}/output_base_epoch19_{seed}/checkpoints/epoch19_gp_transformer_pert_Base_final.ckpt
# under ROOT_DIR: one file per folder, named to match find_latest_file's pattern. The
# source Base folders are only read. 00_run_gpfinder_2blocks.py points GPFinder at these
# folders and checks the copied file is epoch 19 before training.
#
# Usage: bash prepare_base_epoch19.sh            # geneformer_trainable, tgfb + tnfa, seeds 0 1 2
#        ARM=geneformer SEEDS="0" bash prepare_base_epoch19.sh

set -euo pipefail

ROOT_DIR="tripso_reproducibility/05_gpfinder/REVISIONS_2blocks"
SRC_ROOT="tripso_reproducibility/05_gpfinder/REVISIONS_tripso_hparam"
# Must match BASE_CKPT_NAME in 00_run_gpfinder_2blocks.py.
CKPT_NAME="epoch19_gp_transformer_pert_Base_final.ckpt"

ARM="${ARM:-geneformer_trainable}"
GPS="${GPS:-tgfb tnfa}"
SEEDS="${SEEDS:-0 1 2}"

for GP in ${GPS}; do
    for SEED in ${SEEDS}; do
        SRC="${SRC_ROOT}/gene_emb/${ARM}/${GP}/output_base_${SEED}/checkpoints/last.ckpt"
        DEST_DIR="${ROOT_DIR}/gene_emb/${ARM}/${GP}/output_base_epoch19_${SEED}/checkpoints"
        DEST="${DEST_DIR}/${CKPT_NAME}"

        if [[ ! -f "${SRC}" ]]; then
            echo "ERROR: missing ${SRC}" >&2
            exit 1
        fi
        mkdir -p "${DEST_DIR}"
        if [[ -f "${DEST}" ]] && cmp -s "${SRC}" "${DEST}"; then
            echo "ok (already staged) ${ARM}/${GP}/output_base_epoch19_${SEED}"
            continue
        fi
        cp "${SRC}" "${DEST}"
        cmp -s "${SRC}" "${DEST}" || { echo "ERROR: copy differs from ${SRC}" >&2; exit 1; }
        echo "staged ${ARM}/${GP}/output_base_epoch19_${SEED}  <- ${SRC#${SRC_ROOT}/}"
    done
done
