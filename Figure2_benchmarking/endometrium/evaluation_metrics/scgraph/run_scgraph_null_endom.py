"""Random-reference null for the endometrium scGraph benchmark.

Wraps the primary ``run_scgraph_endom.py`` (same subset / labels=celltype / batch /
preprocessing / n_comps) and scores each model's FIXED embedding graph against the true GP
reference and N expression-matched random references. Comparison keys (WNT, WNT_lineage,
TGFb) score a GP embedding over a cell subset; the null keeps those unchanged and only
randomises the reference gene set. Tripso seeds are scored independently; the cross-GP
summary averages them. One consensus is rebuilt per random gene set.

The atlas .X is already log1p, so gene-mean bins use it as-is (``log_norm=False``), matching
the primary run's ``log_transform=False``.

Modes: ``--means-only`` (prep), default (score --gp / LSB_JOBINDEX / all), ``--summary-only``.
"""

import argparse
import os
import sys

import run_scgraph_endom as base
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_null_core import (
    PRIMARY,
    build_summary,
    full_dataset_gene_means,
    score_gp,
    write_gp_outputs,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "endom"
MEANS_CACHE = os.path.join(HERE, f"gene_expr_mean_{DATASET}.csv")


def get_means(subsample=None, seed=0):
    # endometriumAtlasV2 var_names are gene symbols; .X already log1p -> no re-normalisation.
    return full_dataset_gene_means(
        base.EXPR_H5AD, gene_symbol_col=None, log_norm=False,
        subsample=subsample, cache_path=MEANS_CACHE, seed=seed)


def _adata(key, models):
    r = base.build(key, models)             # returns (adata, seed_groups)
    return r[0] if isinstance(r, tuple) else r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=base.KEYS, metavar="KEY")
    ap.add_argument("--models", nargs="+", default=list(base.MODEL_PATHS),
                    choices=list(base.MODEL_PATHS))
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--n-bins", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subsample-means", type=int, default=None)
    ap.add_argument("--means-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    # Results land beside this script by default; point --out-dir elsewhere to run a
    # variant (e.g. the fixed-weight diagnostic) without overwriting an existing run.
    ap.add_argument("--out-dir", default=HERE,
                    help="Directory for the results/dist/summary CSVs (default: here).")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.summary_only:
        build_summary(args.out_dir, DATASET, PRIMARY)
        return
    if args.means_only:
        get_means(args.subsample_means, args.seed)
        return

    if args.gp:
        keys = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        keys = [base.KEYS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        keys = base.KEYS

    gene_means = get_means(args.subsample_means, args.seed)

    for key in keys:
        gp_col = base.COMPARISONS[key]["gp"]
        print("=" * 72)
        print(f"=== endom scGraph NULL | {key} (GP {gp_col}) | "
              f"{args.n_random} matched-random refs ===")
        print("=" * 72)
        adata = _adata(key, args.models)
        true_genes = base.load_gp_genes(gp_col)
        summary, null_scores, obsm_list = score_gp(
            adata, true_genes,
            batch_key=base.BATCH_KEY, label_key=base.LABEL_KEY, log_transform=False,
            gene_means=gene_means, n_random=args.n_random, n_bins=args.n_bins,
            seed=args.seed, gp_label=key)
        write_gp_outputs(args.out_dir, DATASET, key, summary, null_scores, obsm_list)
        print(f"\n=== {key}: {PRIMARY} true / mean_null / delta / percentile ===")
        print(summary[summary.metric == PRIMARY]
              .sort_values("delta", ascending=False)
              .set_index("obsm")[["true", "mean_null", "delta", "percentile"]]
              .round(4).to_string())

    print("\nFinished scgraph null (endom)")


if __name__ == "__main__":
    sys.exit(main())
