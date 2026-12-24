#!/bin/bash
# gpMean baseline: Geneformer gene-embedding average per GP, for TAHOE.
# Split comes from tripso's txDataModule with seed=0 -> identical to the TAHOE
# global run (TAHOE_global_model/embeddings) and to the scGPT/STATE/Tahoe gpMean runs.
# Usage: bash job_scripts/submit_gpmean_geneformer.sh
#        SPLITS="train test" bash job_scripts/submit_gpmean_geneformer.sh

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs/gpmean"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

# The tripso save path accumulates the split's embeddings in an in-memory HF Dataset
# before writing (unlike the streaming custom extractors), so size the job off the
# TAHOE test split: ~380k cells x 17 GPs x 512 dims x 4 B ~= 13 GB, plus metadata and
# the arrow write. 120 GB matches the other gpMean submits here and leaves headroom.
MEM="120G"

# Optional host exclusion, for when LSF keeps dispatching to a node that kills jobs at
# startup (TERM_EXTERNAL_SIGNAL within a second, no output file written):
#   EXCLUDE_HOSTS="farm-gpu0406 farm-gpu0407" bash job_scripts/submit_gpmean_geneformer.sh
SELECT="mem>${MEM}"
for h in ${EXCLUDE_HOSTS:-}; do
    SELECT="${SELECT} && hname!='${h}'"
done

bsub \
    -q inference -G s10396 \
    -gpu 'mode=shared:num=1:gmem=40000' \
    -M "${MEM}" -R "select[${SELECT}] rusage[mem=${MEM}]" -n 4 \
    -o "${LOG_DIR}/%J_tahoe_geneformer.out" \
    -e "${LOG_DIR}/%J_tahoe_geneformer.err" \
    -J tahoe_geneformer \
    /bin/bash -c "
source ${ENV} && module load cuda-12.1.1
python ${ROOT_DIR}/baselines/gpmean/run_baseline.py \
    --model_name geneformer \
    --batch_size 128 \
    --splits ${SPLITS:-test}
"

echo "Submitted: tahoe_geneformer -> runs/geneformer/embeddings/"
