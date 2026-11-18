#!/bin/bash
# Extract GP embeddings from the gene-embedding ablation runs under runs_gene_emb/
# (GPU required). Run after submit_train_gene_emb.sh has finished.
#
# Defaults to the Base model, which is all the ablation trains. Targets the TRAINABLE arm
# (--freeze_gene_emb false, passed explicitly because the CLI default is true) and seed 0
# (no --seed is passed, so it reads runs_gene_emb/{run}/seed_0/output_{stage}/).
# submit_freeze_grid.sh (STAGE=embed) covers both arms and all seeds.
#
# Usage: bash job_scripts/submit_generate_embeddings_gene_emb.sh
#        EMBS="state_learned" STAGE=global bash job_scripts/submit_generate_embeddings_gene_emb.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/train_gene_emb"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

STAGE="${STAGE:-base}"
LATENT="${LATENT:-original}"

# geneformer
for EMB in ${EMBS:-state_learned}; do
    bsub \
        -q inference -G s10396 \
        -gpu 'mode=exclusive_process:num=1' \
        -M 250G -R 'select[mem>250G] rusage[mem=250G]' -n 4 \
        -o "${LOG_DIR}/%J_${EMB}_${STAGE}_emb.out" \
        -e "${LOG_DIR}/%J_${EMB}_${STAGE}_emb.err" \
        -J "tahoe_emb_${EMB}" \
        /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${ROOT_DIR}/generate_embeddings_tahoe.py \
    --emb_name ${EMB} \
    --stage ${STAGE} \
    --tripso_latent_size ${LATENT} \ \
    --freeze_gene_emb false \
    --splits ${SPLITS:-test} 
"
    echo "Submitted: tahoe_emb_${EMB} (stage=${STAGE}, latent=${LATENT})"
done

echo "Outputs → ${ROOT_DIR}/runs_gene_emb/{emb}_h{dim}_update_emb/seed_0/output_${STAGE}/embeddings/"

# train is not in the default SPLITS: generating it runs out of memory for state_learned