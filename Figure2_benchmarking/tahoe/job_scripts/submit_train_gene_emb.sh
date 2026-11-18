#!/bin/bash
# Gene-embedding ablation of the TAHOE run: train the Base model with alternative
# gene embeddings and trainable word embeddings (freeze_word_embeddings=False).
# One job per embedding; resources match preprocessing/02_train_tahoe.bsub (1x 80 GB-class
# GPU, 120G). Batch size is set per embedding inside train_tripso_with_gene_emb.py
# (geneformer 128, state_learned 64 — its embeddings are 2048-d).
#
# Trains the TRAINABLE arm (--freeze_gene_emb false, passed explicitly because the CLI
# default is true) and seed 0 (no --seed is passed, so output goes to
# runs_gene_emb/{run}/seed_0/output_{stage}/). submit_freeze_grid.sh covers both arms and
# all seeds.
#
# Usage: bash job_scripts/submit_train_gene_emb.sh
#        EMBS="state_learned" STAGE=both bash job_scripts/submit_train_gene_emb.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train_gene_emb"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

STAGE="${STAGE:-base}"
LATENT="${LATENT:-original}"

for EMB in ${EMBS:-geneformer state_learned}; do
    # No gmodel pin, and gmem is 70G not 80G. `gmodel=NVIDIAH200` pends indefinitely while
    # the H200 hosts are held by an advance reservation, and `gmem=80G` = 81920 MiB exceeds
    # the 79.6G / 81559 MiB that LSF reports for an H100 80GB HBM3, so it excludes every non-H200 card. See submit_freeze_grid.sh.
    bsub \
        -q training-parallel -G s10396 \
        -gpu 'num=1:gmem=70G:mode=exclusive_process' \
        -M 120G -R 'span[hosts=1] select[mem>120G] rusage[mem=120G]' -n 12 \
        -W 72:00 \
        -o "${LOG_DIR}/%J_${EMB}_${STAGE}.out" \
        -e "${LOG_DIR}/%J_${EMB}_${STAGE}.err" \
        -J "tahoe_train_${EMB}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${ROOT_DIR}/train_tripso_with_gene_emb.py \
    --emb_name ${EMB} \
    --stage ${STAGE} \
    --tripso_latent_size ${LATENT} \
    --freeze_gene_emb false \
"
    echo "Submitted: tahoe_train_${EMB} (stage=${STAGE}, latent=${LATENT})"
done

echo "Outputs → ${ROOT_DIR}/runs_gene_emb/{emb}_h{dim}_update_emb/seed_0/output_${STAGE}/"
