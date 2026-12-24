#!/bin/bash
# HVG-only ablation, eval step 2: linear probing (05) on the 5 eval GPs.
# Normal queue, CPU. Requires submit_eval_hvg_only_embeddings.sh to have finished
# (embeddings under runs/hvg_only/seed_0/output_base/embeddings/).
#
# Usage: bash job_scripts/submit_eval_hvg_only_probing.sh

ROOT_DIR="$(dirname "$(cd "$(dirname "$0")" && pwd)")"
SCRIPTS_DIR="${ROOT_DIR}/scripts"
LOG_DIR="${ROOT_DIR}/logs/hvg_only_eval"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"
GPS="GP_TAL1 GP_HOXA9 GP_MEIS1 GP_GATA1 GP_IKZF1"

CMD="source ${ENV}"
for GP in ${GPS}; do
    CMD="${CMD} && python ${SCRIPTS_DIR}/05_linear_probing.py --run hvg_only --seed 0 --gp ${GP}"
done

bsub \
    -q normal -G team361 \
    -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
    -o "${LOG_DIR}/probe.out" \
    -e "${LOG_DIR}/probe.err" \
    -J hvg_only_probe \
    "${CMD}"

echo "Submitted: hvg_only_probe (normal, CPU, 5 GPs)"
