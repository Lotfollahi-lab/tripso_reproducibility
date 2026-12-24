#!/bin/bash
# Random-reference-null scGraph for T_tcr-activation over the CURATED PAPER GENE SETS.
#
# A thin loop over submit_scgraph_null.sh, one dependency chain per gene set, each writing
# into its own gene_sets/<set>/ directory, so the default run's CSVs are never
# overwritten. run_scgraph_null_zhu.py refuses --gene-set without --out-dir, so a
# clobber is not possible even by hand.
#
# GENE SETS (built by ../../gene_sets/build_gene_sets.py)
#   tcr_paper_all     43 genes -> 44 label classes
#   tcr_paper_top10   10 genes -> 11 label classes
#   tcr_paper_top5     5 genes ->  6 label classes
#
# NOTE ON top5: six label classes means Corr-Weighted is a correlation over six points, and
# ZAP70 sits near the thres_celltype=10 floor per batch. Treat that column as exploratory
# and check `n_labels` plus any "Skipped cell type" lines in the logs before interpreting it.
# run_scgraph_null_zhu.py prints a reconciliation and fails loudly if a requested gene
# produced no label class.
#
# n_random defaults to 100, matching the default-whitelist run in results_nrand100/; only
# compare runs with the same n_random.
#
# Only T_tcr-activation is scored, so each chain is a 1-element array: --gp beats
# LSB_JOBINDEX, so n_gp=1 with the GP passed in the extra-flags slot.
#
# The gene-mean cache (gene_expr_mean_zhu.csv) stays in this directory and is reused by
# every chain, so the means job is effectively a no-op read.
#
# Usage:
#   bash submit_scgraph_null_gene_sets.sh                       # all three sets
#   GENE_SETS="tcr_paper_top5" bash submit_scgraph_null_gene_sets.sh
#   NRAND=50 MEM=120 bash submit_scgraph_null_gene_sets.sh
#   DRY_RUN=1 bash submit_scgraph_null_gene_sets.sh
#
# Env knobs: GENE_SETS  NRAND  MEM  SEEDS  DRY_RUN

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

GENE_SETS="${GENE_SETS:-tcr_paper_all tcr_paper_top10 tcr_paper_top5}"
NRAND="${NRAND:-100}"
MEM="${MEM:-80}"
SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-0}"
GP="T_tcr-activation"

if [ ! -f "${HERE}/../../gene_sets/tcr_paper_top5.csv" ]; then
    echo "ERROR: gene sets not built. Run:" >&2
    echo "    python ${HERE}/../../gene_sets/build_gene_sets.py" >&2
    exit 1
fi

echo "gene_sets=${GENE_SETS}  n_random=${NRAND}  mem=${MEM}G  tripso seeds=${SEEDS}"
echo ""

for GS in ${GENE_SETS}; do
    OUTDIR="${HERE}/gene_sets/${GS}"
    EXTRA="--gp ${GP} --gene-set ${GS} --tripso-seeds ${SEEDS}"
    echo "=== ${GS} -> ${OUTDIR}"
    if [ "${DRY_RUN}" = 1 ]; then
        echo "  [dry-run] bash submit_scgraph_null.sh run_scgraph_null_zhu.py 1 ${MEM} zhu ${NRAND} \"${EXTRA}\" \"${OUTDIR}\""
        continue
    fi
    mkdir -p "${OUTDIR}"
    bash submit_scgraph_null.sh run_scgraph_null_zhu.py 1 "${MEM}" zhu "${NRAND}" \
        "${EXTRA}" "${OUTDIR}"
    echo ""
done

echo "Plot each with:"
echo "  python plot_scgraph_null.py --csv gene_sets/<set>/scgraph_null_results_zhu_${GP}.csv --delta-scope gp"
echo "(--delta-scope dataset resolves the summary against this directory, not the variant one.)"
