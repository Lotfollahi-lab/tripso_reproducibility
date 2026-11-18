#!/bin/bash
# Weighted-F1 genetic-perturbation evaluation -- one CPU job per (model, replicate).
#
# Fits balanced logistic regression on the gene task (top-K genes + NT) for both the
# unbalanced and balanced arms and writes the full classification report.
#
# Granularity is per replicate because the cost is dominated by materialising the Tripso
# GP embeddings: one (replicate, GP) load is ~30 min, so a single Tripso job would run
# ~3.5 h serially. 9 jobs finish in roughly one. The jobs share the balanced arm's
# subsample cache, which eval_gene_f1.py writes atomically for exactly that reason.
#
# Usage: bash job_scripts/submit_gene_f1.sh            # all 3 models x 3 replicates
#        bash job_scripts/submit_gene_f1.sh Tripso     # one model, all its replicates

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(Tripso Expimap Spectra)
fi

for MODEL in "${MODELS[@]}"; do
    if [ "${MODEL}" = "Tripso" ]; then
        REPS=(seed_0 seed_1 seed_2)
    else
        REPS=(run_1 run_2 run_3)
    fi

    for REP in "${REPS[@]}"; do
        # Tripso materialises 498k x 512 floats per GP; the smoke test peaked at 11 GB.
        # The Spectra latent holds all 623k cells but only 9 columns. 60G covers both,
        # matching submit_eval.sh.
        bsub \
            -q normal -G team361 \
            -M 60G -R 'select[mem>60G] rusage[mem=60G]' -n 4 \
            -o "${LOG_DIR}/gene_f1_${MODEL}_${REP}.out" \
            -e "${LOG_DIR}/gene_f1_${MODEL}_${REP}.err" \
            -J "gene_f1_${MODEL}_${REP}" \
            /bin/bash -c "
source ${ENV}
# NB: no apostrophes anywhere in this body -- they close the outer bsub quoting, and the
# job then silently runs nothing while LSF still reports Successfully completed.
# A full NFS home breaks scanpy imports on compute nodes, so pin the numba cache here.
export NUMBA_CACHE_DIR=${ROOT_DIR}/.numba_cache
mkdir -p \${NUMBA_CACHE_DIR}
echo start \$(date +%FT%T)
python ${ROOT_DIR}/eval_gene_f1.py --models ${MODEL} --reps ${REP}
echo end \$(date +%FT%T)
"
        echo "Submitted: ${MODEL}/${REP}"
    done
done

echo "All jobs submitted -> ${ROOT_DIR}/results/"
echo "When they finish:  python ${ROOT_DIR}/plot_gene_f1.py"
