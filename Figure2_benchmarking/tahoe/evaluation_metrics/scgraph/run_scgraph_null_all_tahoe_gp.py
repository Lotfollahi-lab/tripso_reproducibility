"""Random-reference null scGraph over ALL 17 Tahoe GPs, with every drug that maps to each.

Imports ``run_scgraph_tahoe`` for the model registry, the AnnData builder and the gpdb
reader, and ``scgraph_null_core`` for the expression-matched null, and scores:

1. **All 17 GPs**. ``GPS_ALL`` below is every non-``None`` value of ``MOA_FINE_MAP``,
   which is exactly the 17 columns of ``../../gpdb_tahoe.csv`` (asserted at import).
2. **Every drug mapping to a GP**. ``run_scgraph_tahoe.GP_MOAS`` deliberately narrows
   G2M_checkpoint to CDK inhibitors and MAPK to MEK inhibitors, because that benchmark is
   scoped to those inhibitor classes. Here ``FULL_GP_MOAS`` is the straight inverse of
   ``MOA_FINE_MAP`` (the map in ``../../prepare_gpdb.ipynb``, identical to
   ``../../eval_linear_layer.py``'s ``GP_TO_MOAS``), so the per-GP cell subset is
   ``drug == 'DMSO_TF' | moa_fine in ALL MoAs mapping to that GP``.

Compared with the restricted 4-GP subsets of ``run_scgraph_tahoe.py``:

    GP                       restricted MoAs        full MoAs                       labels
    G2M_checkpoint           CDK                    CDK, Microtubule                 6 -> 13
    MAPK                     MEK                    MEK, Other MAPK, RAF             6 -> 20
    UPR                      Proteasome, ProtSyn    (same)                          10 -> 10
    epigenetic_modification  HDAC, DNMT             (same)                           9 ->  9

UPR and epigenetic_modification are unchanged by construction -- their restricted set is
already the whole inverse -- so they cross-check that this wrapper reproduces the
restricted null. MAPK and G2M_checkpoint are genuinely different runs and are NOT
comparable with the restricted results, which is why the results land in their own
directory (see ``DEFAULT_OUT`` below).

Label counts under the full map (from ``evaluation_metrics_linear/linear_probing/tahoe/*/
drug/summary.json``, DMSO_TF included): dna_repair 28, MAPK 20, response_to_prostaglandin
14, EGFR 13, G2M_checkpoint 13, UPR 10, epigenetic_modification 9, MTORC1_signaling 8,
JAK-STAT 7, PI3K 7, glucocorticoid_receptor_pathway 6, Androgen / KRAS / WNT /
glucose_metabolism_and_transport / retinoic_acid 5, Hedgehog 4. The tail GPs give a 4x4 or
5x5 class graph, so each scGraph column correlates over only 3-4 points: their deltas are
noisy and should not be read at the same confidence as the 13-28-label GPs. They are kept
rather than dropped because the null is the thing that makes a small GP interpretable --
a 4-label graph that still clears its own matched-random reference is informative, and one
that does not is exactly the read-out this script exists to produce.

Composition checking
--------------------
``run_scgraph_tahoe.check_spec`` hard-raises against a hand-verified 4-entry ``EXPECTED``
table, so it cannot run for 17 GPs. This module replaces it (``base.check_spec`` is patched
at import; ``base.build`` resolves the name at call time) with a soft version that derives
the composition instead of asserting it, prints it, and keeps only the two invariants that
hold for every GP: ``DMSO_TF`` must be present, and all 50 cell lines must appear -- the
control cells alone span every line, so a deficit there means the subset masks are wrong,
not that the GP is small. A GP with fewer than ``--min-drugs`` non-control drugs raises
``GPTooSmall``, which ``main`` catches and skips so one degenerate GP cannot abort a
17-element job array. The default (3) admits all 17 GPs of the current gpdb; it exists so
that a gpdb/MoA edit that strands a GP on one or two drugs is skipped loudly instead of
producing a graph with a single off-diagonal entry.

Everything else comes from ``run_scgraph_tahoe``: the same ``MODEL_PATHS`` discovery (every
run under ``../../runs_gene_emb/`` plus the five required baselines), the same completeness
gate, the same full-transcriptome expression file, and the same ``n_comps`` /
preprocessing. The full-dataset gene means are GP-independent and cached, so
``--means-only`` is a no-op once the cache is populated.

Output
------
Defaults to ``results_allgp/`` beside this script, with ``DATASET = "tahoe"`` so the
filenames stay in the repo-wide ``scgraph_null_{results,dist}_tahoe_<GP>.csv`` shape that
``plot_scgraph_null.py`` and the notebooks parse. The separate directory is load
bearing: written into the script directory these would sit next to the restricted MAPK /
G2M_checkpoint CSVs under the same names, and ``build_summary``'s
``scgraph_null_results_tahoe_*.csv`` glob would pool restricted and widened rows for the
same GP.

Modes (for the one-job-per-GP LSF layout):
    --means-only     compute + cache the full-dataset gene means, then exit (prep step)
    (default)        score the GP(s): --gp, or LSB_JOBINDEX in [1, 17], or all 17
    --summary-only   collapse all per-GP CSVs into the two model rankings
    --list-models    print the discovered registry and the GP/MoA table, then exit

Usage:
    python run_scgraph_null_all_tahoe_gp.py --list-models
    python run_scgraph_null_all_tahoe_gp.py --gp Hedgehog --n-random 100
    python run_scgraph_null_all_tahoe_gp.py --summary-only

    bash submit_scgraph_null.sh run_scgraph_null_all_tahoe_gp.py 17 100 tahoe_allgp 100 \
         "" "$PWD/results_allgp"
"""

import argparse
import os
import sys

import pandas as pd

import run_scgraph_tahoe as base           # primary runner: build(), config, load_gp_genes()
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_null_core import (
    PRIMARY,
    build_summary,
    full_dataset_gene_means,
    score_gp,
    write_gp_outputs,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "tahoe"
# Shared with run_scgraph_null_tahoe.py on purpose: the gene means are a property of the
# expression file, not of the GP set, so the two scripts must not disagree about the bins.
MEANS_CACHE = os.path.join(HERE, f"gene_expr_mean_{DATASET}.csv")
DEFAULT_OUT = os.path.join(HERE, "results_allgp")

# moa_fine label -> the GP it is relevant to (None = not mapped to any GP). Copied verbatim
# from ../../prepare_gpdb.ipynb; byte-identical to eval_linear_layer.py's MOA_FINE_MAP, so
# the linear-probe and scGraph benchmarks score the same drug sets per GP.
MOA_FINE_MAP = {
    "unclear": None,
    "Proteasome inhibitor": "UPR",
    "Adrenoceptor agonist": None,
    "DNA synthesis/repair inhibitor": "dna_repair",
    "Cyclooxygenase inhibitor": "response_to_prostaglandin",
    "Other MAPK inhibitor": "MAPK",
    "JAK/STAT inhibitor": "JAK-STAT",
    "HDAC inhibitor": "epigenetic_modification",
    "Multi-TK inhibitor": None,
    "Protein synthesis inhibitor": "UPR",
    "PI3K/AKT inhibitor": "PI3K",
    "DNA methyltransferase inhibitor": "epigenetic_modification",
    "Other TK inhibitor": None,
    "GSK3 inhibitor": "WNT",
    "MEK inhibitor": "MAPK",
    "RAS inhibitor": "KRAS",
    "CDK inhibitor": "G2M_checkpoint",
    "Retinoic receptor agonist": "retinoic_acid",
    "RAF inhibitor": "MAPK",
    "Androgen receptor antagonist": "Androgen",
    "MTOR inhibitor": "MTORC1_signaling",
    "Glucose transporter inhibitor": "glucose_metabolism_and_transport",
    "EGFR/ERBB inhibitor": "EGFR",
    "Microtubule inhibitor": "G2M_checkpoint",
    "Glucocorticoid receptor agonist": "glucocorticoid_receptor_pathway",
    "Sonic inhibitor": "Hedgehog",
}

# GP -> every moa_fine that maps to it. Straight inverse of MOA_FINE_MAP: this is the whole
# point of this script versus run_scgraph_tahoe.GP_MOAS, which restricts three of these.
FULL_GP_MOAS = {}
for _moa, _gp in MOA_FINE_MAP.items():
    if _gp is not None:
        FULL_GP_MOAS.setdefault(_gp, []).append(_moa)

# Frozen GP order -- LSB_JOBINDEX indexes THIS list, so it is written out rather than
# derived from gpdb_tahoe.csv's column order or from dict iteration. A reordering upstream
# would otherwise silently remap every array element to a different GP, and resubmitting one
# index would overwrite the wrong CSV. Treat as append-only. The assertion below is what
# keeps it honest: it must be exactly the set of MOA_FINE_MAP's GPs and of gpdb columns.
GPS_ALL = [
    "dna_repair",
    "response_to_prostaglandin",
    "EGFR",
    "MAPK",
    "G2M_checkpoint",
    "MTORC1_signaling",
    "PI3K",
    "JAK-STAT",
    "glucocorticoid_receptor_pathway",
    "retinoic_acid",
    "KRAS",
    "UPR",
    "Hedgehog",
    "WNT",
    "Androgen",
    "glucose_metabolism_and_transport",
    "epigenetic_modification",
]


class GPTooSmall(RuntimeError):
    """A GP whose subset has too few drugs for a meaningful class graph -- skipped, not fatal."""


def _validate_gp_set():
    """GPS_ALL == MOA_FINE_MAP's GPs == gpdb columns, or fail at import.

    Three independent sources have to agree for this benchmark to mean anything: the frozen
    array order, the MoA map that selects the cells, and the gpdb that supplies the reference
    genes. Checking it here costs one small CSV read and turns a silent mislabelling into an
    error before any job is submitted.
    """
    from_map = set(FULL_GP_MOAS)
    frozen = set(GPS_ALL)
    if frozen != from_map:
        raise RuntimeError(
            f"GPS_ALL disagrees with MOA_FINE_MAP: only in GPS_ALL {sorted(frozen - from_map)}, "
            f"only in the map {sorted(from_map - frozen)}. GPS_ALL is append-only and indexed "
            f"by LSB_JOBINDEX -- append, do not reorder."
        )
    if len(GPS_ALL) != len(set(GPS_ALL)):
        raise RuntimeError(f"GPS_ALL contains duplicates: {GPS_ALL}")
    gpdb_cols = set(pd.read_csv(base.GPDB_CSV, nrows=0).columns)
    missing = frozen - gpdb_cols
    if missing:
        raise RuntimeError(
            f"{sorted(missing)} have MoAs mapping to them but no column in {base.GPDB_CSV}, "
            f"so no reference gene set can be built for them."
        )
    extra = gpdb_cols - frozen
    if extra:
        print(f"  [warn] gpdb columns with no moa_fine mapping to them, not scored: "
              f"{sorted(extra)}")


_validate_gp_set()

# --- Widen the base runner ---------------------------------------------------------------
# base.build() reads GP_MOAS and calls check_spec by module-global name, so patching the
# module here changes what build() does without forking it -- the model loading, obs-name
# alignment, expression read and NaN handling stay literally the same code as the primary
# runner, which is the property that makes these numbers comparable. base.GPS is patched
# too so that anything reading it (and this script's own --gp choices) sees all 17.
base.GP_MOAS = FULL_GP_MOAS
base.GPS = GPS_ALL

_MIN_DRUGS = 3          # set from --min-drugs before build() runs; see check_spec_soft


def check_spec_soft(gp, adata):
    """Report the derived subset composition; enforce only what is true for every GP.

    Replaces base.check_spec, whose per-GP EXPECTED table covers 4 of the 17 GPs and raises
    a KeyError on the rest. There is no hand-verified count to check the other 13 against,
    so this derives and prints the composition instead. Two invariants survive:

      * DMSO_TF present -- it is the shared control class every GP's graph is anchored on;
        its absence means the drug / moa_fine columns are not the Tahoe test_set.
      * all 50 cell lines present -- the control cells alone span every line, so this is a
        property of the batch covariate and not of how small the GP is.

    Too few drugs raises GPTooSmall, which main() turns into a skip rather than an abort.
    """
    labels = set(adata.obs[base.LABEL_KEY].unique())
    n_drugs = len(labels - {base.CONTROL_DRUG})
    n_batches = adata.obs[base.BATCH_KEY].nunique()

    if base.CONTROL_DRUG not in labels:
        raise RuntimeError(
            f"GP {gp}: control {base.CONTROL_DRUG!r} absent from the subset -- the "
            f"drug/moa_fine columns do not look like the verified Tahoe test_set."
        )
    if n_batches != base.EXPECTED_N_BATCHES:
        raise RuntimeError(
            f"GP {gp}: {n_batches} {base.BATCH_KEY} batches, expected "
            f"{base.EXPECTED_N_BATCHES}. DMSO_TF alone spans every cell line, so a deficit "
            f"here is a broken subset, not a small GP."
        )
    print(f"  composition: {len(labels)} labels ({n_drugs} drugs + {base.CONTROL_DRUG}), "
          f"{n_batches} {base.BATCH_KEY} batches, {adata.n_obs} cells")
    print(f"  moa_fine kept: {FULL_GP_MOAS[gp]}")
    if n_drugs < _MIN_DRUGS:
        raise GPTooSmall(
            f"GP {gp}: only {n_drugs} non-control drugs (< --min-drugs {_MIN_DRUGS}); the "
            f"class graph would have too few off-diagonal entries to correlate. Skipping."
        )
    # Cross-check against the restricted benchmark where one exists: same GP, wider subset,
    # so the cell count must not go DOWN. A drop means the widened MoA list lost cells.
    if gp in base.EXPECTED and adata.n_obs < base.EXPECTED[gp]["n_cells"] * 0.99:
        print(f"  WARNING: {adata.n_obs} cells is below the restricted benchmark's "
              f"{base.EXPECTED[gp]['n_cells']} -- widening the MoA set should never shrink "
              f"the subset. Check FULL_GP_MOAS[{gp!r}].")


base.check_spec = check_spec_soft


def get_means(subsample=None, seed=0):
    return full_dataset_gene_means(
        base.EXPR_H5AD, gene_symbol_col=base.GENE_SYMBOL_COL, log_norm=True,
        subsample=subsample, cache_path=MEANS_CACHE, seed=seed)


def describe_gps():
    """Print the GP -> MoA table with its LSB_JOBINDEX, so an array element is checkable."""
    print(f"\nGPs scored ({len(GPS_ALL)}), LSB_JOBINDEX order:")
    for i, gp in enumerate(GPS_ALL, start=1):
        # Flag the GPs the restricted 4-GP benchmark also covers: for MAPK and
        # G2M_checkpoint this run is a genuinely different subset, for UPR and
        # epigenetic_modification the two maps agree and the numbers should match.
        note = " [also in the restricted 4-GP benchmark]" if gp in base.EXPECTED else ""
        print(f"  [{i:2d}] {gp:34s} {', '.join(FULL_GP_MOAS[gp])}{note}")


def main():
    global _MIN_DRUGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=GPS_ALL)
    ap.add_argument("--models", nargs="+", default=list(base.MODEL_PATHS),
                    choices=list(base.MODEL_PATHS))
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--n-bins", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subsample-means", type=int, default=None)
    ap.add_argument("--min-drugs", type=int, default=3,
                    help="Skip a GP whose subset has fewer than this many non-control "
                         "drugs (default 3, which admits all 17 GPs today).")
    ap.add_argument("--means-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--list-models", action="store_true",
                    help="Print the discovered model registry and the GP/MoA table, then "
                         "exit without reading any data.")
    # Defaults to results_allgp/ rather than the script directory: these CSVs share their
    # filenames with the restricted 4-GP run and would otherwise overwrite two of them and
    # be pooled with the rest by build_summary's glob.
    ap.add_argument("--out-dir", default=DEFAULT_OUT,
                    help=f"Directory for the results/dist/summary CSVs "
                         f"(default: {os.path.relpath(DEFAULT_OUT, HERE)}/).")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    _MIN_DRUGS = args.min_drugs

    if args.list_models:
        base.describe_gene_emb_registry()
        print(f"\nfull registry ({len(base.MODEL_PATHS)} entries):")
        for name, paths in base.MODEL_PATHS.items():
            ok = any(base.is_complete_split(p) for p in paths)
            print(f"  [{'ok  ' if ok else 'MISS'}] {name:36s} {paths[0]}")
        describe_gps()
        return

    os.makedirs(args.out_dir, exist_ok=True)

    if args.summary_only:
        build_summary(args.out_dir, DATASET, PRIMARY)
        return

    if args.means_only:
        get_means(args.subsample_means, args.seed)
        return

    base.check_complete(args.allow_missing)
    if args.gp:
        gps = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        gps = [GPS_ALL[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        gps = GPS_ALL

    gene_means = get_means(args.subsample_means, args.seed)

    skipped = []
    for gp in gps:
        print("=" * 72)
        print(f"=== Tahoe scGraph NULL (all GPs) | GP={gp} | "
              f"{args.n_random} matched-random refs ===")
        print(f"=== subset: drug == {base.CONTROL_DRUG} or moa_fine in "
              f"{FULL_GP_MOAS[gp]} ===")
        print("=" * 72)
        try:
            adata = base.build(gp, args.models)
        except GPTooSmall as e:
            print(f"[skip] {e}")
            skipped.append(gp)
            continue
        true_genes = base.load_gp_genes(gp)
        summary, null_scores, obsm_list = score_gp(
            adata, true_genes,
            batch_key=base.BATCH_KEY, label_key=base.LABEL_KEY, log_transform=True,
            gene_means=gene_means, n_random=args.n_random, n_bins=args.n_bins,
            seed=args.seed, gp_label=gp)
        write_gp_outputs(args.out_dir, DATASET, gp, summary, null_scores, obsm_list)
        print(f"\n=== {gp}: {PRIMARY} true / mean_null / delta / percentile ===")
        print(summary[summary.metric == PRIMARY]
              .sort_values("delta", ascending=False)
              .set_index("obsm")[["true", "mean_null", "delta", "percentile"]]
              .round(4).to_string())
        del adata

    if skipped:
        print(f"\nskipped {len(skipped)} GP(s) below --min-drugs {args.min_drugs}: {skipped}")
    print(f"\nFinished scgraph null (Tahoe, all GPs) -> {args.out_dir}")


if __name__ == "__main__":
    sys.exit(main())
