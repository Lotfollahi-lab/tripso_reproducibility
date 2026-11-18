#!/bin/bash
# Downstream evaluation of the 2-block GPFinder runs — clustering, gene ranking and
# module-score AUC (steps 02-04), run once per (embedding arm, gp_of_interest).
#
# The step scripts take --root_dir and build root_dir/{gp_of_interest}/output_gpfinder_{seed},
# so pointing --root_dir at gene_emb/{arm} makes them operate on that arm with
# no other change. Outputs land beside each run in output_gpfinder_{seed}/attention_simple/
# and gene_cosim/.
#
# An "arm" here is a gene_emb/ subdirectory: {emb_name} for the frozen-embedding runs
# and {emb_name}_trainable for the ones trained with --freeze_emb false. Nothing below
# needs to know which is which — the arm is just a directory name — and arms that have
# not been trained are skipped with a message rather than failing.
#
# Steps, in dependency order (04 reads the cluster CSVs that 02 writes):
#   02_run_clustering.py      -> attention_simple/gpdb_clusters_{ranked,corr}.csv, module scores
#   03_rank_genes.py          -> attention_simple/genes_ranked_by_attention.csv   (feeds step 05)
#   rank_genes_by_cosim.py    -> gene_cosim/ranked_genes_by_cosim_*.csv
#   04_calc_module_score_auc.py -> attention_simple/module_score_auc_*_vs_spectra.csv
#
# The ground-truth pathway genes are read from benchmark_repeat/pathways_extended.csv
# and the Spectra results from spectra_repeat/ (see the scripts).
#
# These are CPU jobs in the lightning2 env (the step scripts import gplearner, the
# earlier name of the tripso package), one per (arm, gp_of_interest) so they run in
# parallel; seeds loop inside.
#
# Run by hand once the gpf2beval_* jobs are done: they run on the inference
# cluster, so these normal-queue jobs cannot -w chain on them.
#
# Usage: bash submit_eval.sh [arm ...]             # default: geneformer_trainable
#   e.g. bash submit_eval.sh geneformer           # frozen arm, if it was trained
#        SEEDS="0" bash submit_eval.sh             # smoke test on one seed

ROOT_DIR="tripso_reproducibility/05_gpfinder/REVISIONS_2blocks"
LOG_DIR="${ROOT_DIR}/logs/eval"
mkdir -p "${LOG_DIR}"

ENV="/software/cellgen/team292/mm58/venvs/lightning2/bin/activate"

QUEUE="${QUEUE:-normal}"
GROUP="${GROUP:-team361}"
SEEDS="${SEEDS:-0 1 2}"
GPS="${GPS:-tnfa tgfb}"

# A full NFS home makes `import scanpy` die on the nodes when numba writes its cache.
NUMBA_CACHE="${ROOT_DIR}/.numba_cache"
mkdir -p "${NUMBA_CACHE}"

if [[ $# -gt 0 ]]; then
    EMBS=("$@")
else
    EMBS=(geneformer_trainable)
fi

for EMB in "${EMBS[@]}"; do
    EMB_ROOT="${ROOT_DIR}/gene_emb/${EMB}"
    if [[ ! -d "${EMB_ROOT}" ]]; then
        echo "SKIP ${EMB}: ${EMB_ROOT} does not exist" >&2
        continue
    fi

    for GP in ${GPS}; do
        JOB="gpf2bev_${EMB}_${GP}"

        # Every step below reads the eval outputs (attention/ and, for
        # rank_genes_by_cosim, HVG_gene_embeddings/). A seed whose eval job has not
        # finished would just fail four times in a row, so filter to the seeds that
        # are actually ready and say which were dropped — silent partial coverage is
        # worse than a short run.
        READY_SEEDS=""
        for SEED in ${SEEDS}; do
            RD="${EMB_ROOT}/${GP}/output_gpfinder_${SEED}"
            N_ATT=$(ls "${RD}/attention"/*.h5ad 2>/dev/null | wc -l)
            N_COS=$(ls "${RD}/HVG_gene_embeddings"/*.h5ad 2>/dev/null | wc -l)
            if [[ "${N_ATT}" -eq 3 && "${N_COS}" -eq 3 ]]; then
                READY_SEEDS="${READY_SEEDS}${READY_SEEDS:+ }${SEED}"
            else
                echo "  skip ${EMB}/${GP}/s${SEED}: eval outputs incomplete" \
                     "(attention ${N_ATT}/3, cosim ${N_COS}/3)" >&2
            fi
        done
        if [[ -z "${READY_SEEDS}" ]]; then
            echo "SKIP ${EMB}/${GP}: no seed has complete eval outputs yet" >&2
            continue
        fi

        bsub \
            -q "${QUEUE}" -G "${GROUP}" \
            -M 40G -R 'select[mem>40G] rusage[mem=40G]' -n 4 \
            -oo "${LOG_DIR}/${JOB}.out" \
            -eo "${LOG_DIR}/${JOB}.err" \
            -J "${JOB}" \
            /bin/bash -c "
source ${ENV}
export NUMBA_CACHE_DIR=${NUMBA_CACHE}

status=0
for SEED in ${READY_SEEDS}; do
    echo \"=== ${EMB} | ${GP} | seed \${SEED} | start \$(date +%FT%T) ===\"

    python ${ROOT_DIR}/02_run_clustering.py --gp_of_interest ${GP} --root_dir ${EMB_ROOT} --seed \${SEED}       || status=1
    python ${ROOT_DIR}/03_rank_genes.py     --gp_of_interest ${GP} --root_dir ${EMB_ROOT} --seed \${SEED}       || status=1
    python ${ROOT_DIR}/rank_genes_by_cosim.py --gp_of_interest ${GP} --root_dir ${EMB_ROOT} --seed \${SEED}     || status=1
    python ${ROOT_DIR}/04_calc_module_score_auc.py --gp_of_interest ${GP} --root_dir ${EMB_ROOT} --seed \${SEED} --stratify_by cell_type || status=1

    echo \"=== ${EMB} | ${GP} | seed \${SEED} | done \$(date +%FT%T) ===\"
done
exit \${status}
"

        echo "Submitted ${JOB}: seeds ${READY_SEEDS} -> ${EMB_ROOT}/${GP}/output_gpfinder_*/"
    done
done

echo
echo "This covers steps 02-04 only. The figures are rendered from"
echo "02_benchmarking_revision_figures with GPFINDER_REV=REVISIONS_2blocks; see README.md."
