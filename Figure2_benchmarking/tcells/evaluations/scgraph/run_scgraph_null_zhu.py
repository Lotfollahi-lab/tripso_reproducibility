"""Random-reference null for the Zhu T-cell scGraph benchmark.

Wraps the primary ``run_scgraph_zhu.py`` (same subset / labels=perturbed_gene_name / batch /
preprocessing / n_comps) and scores each model's FIXED embedding graph against the true GP
reference and N expression-matched random references. Tripso seeds are scored independently;
the cross-GP summary averages them. One consensus is rebuilt per random gene set.

Every (Tripso arm, seed) selected by ``--tripso-seeds`` is registered as its own obsm key
(``Tripso__seed1``, ``Tripso_STATE__seed2``, ...) inside a SINGLE run per GP, so all seeds
land in one ``scgraph_null_results_zhu_<GP>.csv``. That is what the downstream plots
require: ``strip_seed`` collapses the suffix to one bar and the rows sharing a stripped
name become the seed dots. Running once per seed instead would write one CSV per seed, and
the plotters -- which open a single un-suffixed file -- would show n=1 forever.

The scFM baselines are seed-free (one embedding each) and are scored once, under their bare
labels, against the same cells.

``--gene-set`` swaps the perturbation whitelist for one of the curated sets in
``../../gene_sets/`` (the paper's TCR-activation regulator list, and its strongest 5 and 10).
It overwrites ``base.GENE_PROGRAMS[gp]`` before ``base.build()``, so the code path stays
literally the same one the default run takes -- the same monkeypatch-the-base-module
approach ``run_scgraph_null_all_tahoe_gp.py`` uses. Only which perturbations become label
classes changes; the reference graph still comes from the gpdb column, untouched. Pair it
with ``--out-dir`` so a variant never overwrites an existing run.

``--batch-key donor_condition`` swaps the scGraph batch from ``culture_condition`` (Rest /
Stim8hr, 2 batches) to ``{donor_id}_{culture_condition}`` (D1..D4 x Rest/Stim8hr, 8
batches), so the per-batch reference graphs no longer pool donors. The column is derived
after ``base.build()`` from the expression h5ad obs; embeddings, labels, reference genes
and the null are untouched. Like ``--gene-set``, it requires ``--out-dir``.

Modes: ``--means-only`` (prep), default (score --gp / LSB_JOBINDEX / all), ``--summary-only``.
"""

import argparse
import os
import sys

import numpy as np

import run_scgraph_zhu as base
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_null_core import (
    PRIMARY,
    build_summary,
    full_dataset_gene_means,
    score_gp,
    strip_seed,
    write_gp_outputs,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "zhu"
MEANS_CACHE = os.path.join(HERE, f"gene_expr_mean_{DATASET}.csv")

# The curated gene sets live with the study, not with the scGraph code.
GENE_SETS_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "gene_sets")
sys.path.insert(0, GENE_SETS_DIR)
from tcr_gene_sets import GENE_SET_NAMES, load_gene_set  # noqa: E402


def get_means(subsample=None, seed=0):
    return full_dataset_gene_means(
        base.EXPR_H5AD, gene_symbol_col=None, log_norm=True,
        subsample=subsample, cache_path=MEANS_CACHE, seed=seed)


def _adata(gp, models, paths):
    r = base.build(gp, models, paths)
    return r[0] if isinstance(r, tuple) else r


def apply_gene_set(gene_set, gp):
    """Point base.GENE_PROGRAMS[gp] at a curated set, and report the swap.

    base.load_model reads GENE_PROGRAMS from module globals at call time, so overwriting
    the entry here is enough -- run_scgraph_zhu.py itself needs no change and the default
    runs keep their whitelist.
    """
    genes = load_gene_set(gene_set)
    old = base.GENE_PROGRAMS.get(gp, [])
    base.GENE_PROGRAMS[gp] = list(genes)
    print(f"gene set {gene_set!r}: {len(genes)} perturbations replace the default "
          f"{len(old)} for GP {gp}")
    print(f"  {' '.join(genes)}")
    return genes


def check_gene_set(adata, genes, gene_set):
    """Confirm every requested perturbation actually became a label class.

    Nothing in the default pipeline validates the whitelist against the data: a gene that
    is absent from `perturbed_gene_name` simply contributes no cells and no class, so a
    typo or a filtered-out gene would silently shrink the graph.
    """
    labels = set(adata.obs[base.LABEL_KEY].astype(str))
    missing = [g for g in genes if g not in labels]
    extra = sorted(labels - set(genes) - {base.NTC_LABEL})
    counts = adata.obs[base.LABEL_KEY].astype(str).value_counts()
    print(f"\ngene-set reconciliation ({gene_set}):")
    print(f"  requested {len(genes)} perturbations, {len(labels)} label classes "
          f"(incl. {base.NTC_LABEL})")
    print(f"  cells per class: min={counts.min()} median={int(np.median(counts))} "
          f"max={counts.max()}")
    if extra:
        raise RuntimeError(f"unexpected label classes beyond the gene set: {extra}")
    if missing:
        raise RuntimeError(
            f"{len(missing)} gene(s) of set {gene_set!r} have no cells and so no label "
            f"class: {missing}. The sets are built from genes present in the processed "
            f"data, so this means the data or the set has changed -- rebuild with "
            f"gene_sets/build_gene_sets.py.")
    if len(labels) != len(genes) + 1:
        raise RuntimeError(
            f"expected {len(genes) + 1} label classes (gene set + {base.NTC_LABEL}), "
            f"got {len(labels)}")
    # scGraph correlates per-class distance columns, so a handful of classes makes the
    # metric thin. Warn rather than fail: top5 is deliberately small.
    if len(labels) < 8:
        print(f"  NOTE: only {len(labels)} label classes. Corr-Weighted is then a "
              f"correlation over {len(labels)} points -- treat as exploratory.")


# scGraph batch variants. culture_condition is the default.
BATCH_KEYS = ("culture_condition", "donor_condition")
N_DONOR_CONDITION = 8   # D1..D4 x Rest/Stim8hr


def add_donor_condition(adata):
    """Add obs['donor_condition'] = '{donor_id}_{culture_condition}' and report it."""
    for col in ("donor_id", "culture_condition"):
        if col not in adata.obs:
            raise RuntimeError(f"obs has no {col!r} column; cannot build donor_condition "
                               f"(obs columns: {list(adata.obs.columns)})")
    adata.obs["donor_condition"] = (adata.obs["donor_id"].astype(str) + "_"
                                    + adata.obs["culture_condition"].astype(str))
    counts = adata.obs["donor_condition"].value_counts().sort_index()
    print(f"donor_condition: {counts.size} batches")
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    if counts.size != N_DONOR_CONDITION:
        print(f"  WARNING: expected {N_DONOR_CONDITION} donor_condition levels, "
              f"got {counts.size}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=base.GPS)
    # Bare arm/baseline names; each Tripso arm expands to one key per registered seed.
    ap.add_argument("--models", nargs="+", default=list(base.MODEL_NAMES),
                    choices=list(base.MODEL_NAMES))
    ap.add_argument("--tripso-seeds", nargs="+", type=int, default=list(base.DEFAULT_SEEDS),
                    help="Tripso model seeds to register, each as its own obsm key "
                         "(default: %(default)s). Seeds with no embeddings on disk are "
                         "skipped with a message.")
    ap.add_argument("--no-require-all-arms", action="store_true",
                    help="Register a seed even if only one of the two Tripso arms has "
                         "embeddings for it. Off by default so the arms never end up "
                         "averaged over different seed sets.")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-bins", type=int, default=25)
    # The RNG seed for the matched-random reference sets -- NOT a Tripso model seed
    # (that is --tripso-seeds). Kept fixed across seeds so every arm is scored against
    # the same null.
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subsample-means", type=int, default=None)
    ap.add_argument("--means-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    # Results land beside this script by default; point --out-dir elsewhere to run a
    # variant (e.g. the fixed-weight diagnostic) without overwriting an existing run.
    ap.add_argument("--out-dir", default=HERE,
                    help="Directory for the results/dist/summary CSVs (default: here).")
    # The curated sets are TCR-activation specific, so this only makes sense with a
    # single --gp; enforced below.
    ap.add_argument("--gene-set", default=None, choices=list(GENE_SET_NAMES),
                    help="Replace the default perturbation whitelist with a curated set "
                         "from gene_sets/. Use with --out-dir so the variant lands "
                         "beside, not on top of, the default run.")
    ap.add_argument("--batch-key", default=BATCH_KEYS[0], choices=BATCH_KEYS,
                    help="scGraph batch: culture_condition (default, 2 batches) or "
                         "donor_condition = {donor_id}_{culture_condition} (8 batches). "
                         "Non-default values require --out-dir.")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.batch_key != BATCH_KEYS[0] and args.out_dir == HERE:
        raise SystemExit(
            f"--batch-key {args.batch_key} without --out-dir would overwrite the default "
            f"run's CSVs in {HERE}. Point --out-dir at a variant directory.")

    if args.gene_set and args.out_dir == HERE:
        raise SystemExit(
            f"--gene-set {args.gene_set} without --out-dir would overwrite the default "
            f"run's CSVs in {HERE}. Point --out-dir at a variant directory.")

    if args.summary_only:
        build_summary(args.out_dir, DATASET, PRIMARY)
        return
    if args.means_only:
        get_means(args.subsample_means, args.seed)
        return

    if args.gp:
        gps = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        gps = [base.GPS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        gps = base.GPS

    gene_means = get_means(args.subsample_means, args.seed)

    # One registry for the whole run: arm -> one obsm key per seed that exists on disk.
    paths = base.model_paths_multiseed(
        args.tripso_seeds, require_all_arms=not args.no_require_all_arms)
    # --models is given in bare arm names; keep every registered key whose arm was asked
    # for, so `--models Tripso` still means "Tripso, all its seeds".
    wanted = set(args.models)
    models = [k for k in paths if strip_seed(k) in wanted]
    if not models:
        raise RuntimeError(f"--models {args.models} matched no registered embedding "
                           f"(registered: {list(paths)})")

    if args.gene_set and len(gps) > 1:
        raise SystemExit(
            f"--gene-set is TCR-activation specific; pass a single --gp (got {gps}).")

    for gp in gps:
        print("=" * 72)
        print(f"=== Zhu scGraph NULL | GP={gp} | {args.n_random} matched-random refs | "
              f"batch={args.batch_key} ===")
        if args.gene_set:
            print(f"=== gene set: {args.gene_set} -> {args.out_dir} ===")
        print("=" * 72)
        genes = apply_gene_set(args.gene_set, gp) if args.gene_set else None
        adata = _adata(gp, models, paths)
        if genes is not None:
            check_gene_set(adata, genes, args.gene_set)
        if args.batch_key == "donor_condition":
            add_donor_condition(adata)
        # Unchanged by --gene-set: the reference graph is the GP's gpdb member genes,
        # which is a separate concept from which perturbations are scored.
        true_genes = base.load_gp_genes(gp)
        summary, null_scores, obsm_list = score_gp(
            adata, true_genes,
            batch_key=args.batch_key, label_key=base.LABEL_KEY, log_transform=True,
            gene_means=gene_means, n_random=args.n_random, n_bins=args.n_bins,
            seed=args.seed, gp_label=gp)
        write_gp_outputs(args.out_dir, DATASET, gp, summary, null_scores, obsm_list)
        print(f"\n=== {gp}: {PRIMARY} true / mean_null / delta / percentile ===")
        print(summary[summary.metric == PRIMARY]
              .sort_values("delta", ascending=False)
              .set_index("obsm")[["true", "mean_null", "delta", "percentile"]]
              .round(4).to_string())

    print("\nFinished scgraph null (Zhu)")


if __name__ == "__main__":
    sys.exit(main())
