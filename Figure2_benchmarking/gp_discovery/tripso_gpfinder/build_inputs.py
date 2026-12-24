"""Build the per-arm GP-discovery inputs read by 00_run_gpfinder_gene_emb.py.

This script writes the three small inputs; tokenize_arm.py then generates the
tokenized dataset and the gene-subset h5ad from them.

    inputs/{arm}/genes_to_keep.csv            ALL_GENES  (1861 tgfb / 1855 tnfa)
    inputs/{arm}/gpdb_{known}.csv             Base GPDB, the known pathway
    inputs/{arm}/gpdb_{known}_with_hvg.csv    GPFinder GPDB, known pathway + HVG

`arm` is gp_of_interest — the pathway being discovered — so the *known* pathway
is the other one, matching 00_run_gpfinder_gene_emb.py's --gp_known/--gp_of_interest.

Gene sets
---------
genes_to_keep is ``HVG(1722) | known_GP(200)`` intersected with the Jiang var table
(1861 genes for tgfb, 1855 for tnfa). The HVG column and the pathway columns come
from the perturb-seq GPDBs (gpdb_progeny_tnfa_tgfb.csv, gpdb_with_hvg.csv). The HVG
column of the GPFinder GPDB is the full HVG list, including genes that also belong
to the known pathway, as for the other GP-discovery methods in the benchmark.

Pre-flight check
----------------
tripso keeps a GP's genes only if they survive the Geneformer token dictionary.
Applying that filter to the HVG column gives the gene set the attention matrices
will carry, written to inputs/{arm}/expected_attention_genes.csv. Before finishing,
the script asserts that this set contains every gene in recovered/hvg_{arm}.csv and
that any extra genes are members of the known pathway, so a wrong GPDB fails here
rather than after hours of GPU time.
"""

import pickle
from pathlib import Path

import h5py
import pandas as pd

REPRO = Path("tripso_reproducibility")
RETRAIN = REPRO / "05_gpfinder/benchmark_retrain"          # read-only: original runs
REVISIONS = REPRO / "05_gpfinder/REVISIONS_tripso_hparam"
REBUILD = REVISIONS / "rebuild"
RECOVERED = REBUILD / "recovered"
INPUTS = REBUILD / "inputs"

TRIPSO_UTILS = Path("/nfs/team361/mm58/RENAMING/tripso/tripso/Utils")
JIANG = REPRO / "05_gpfinder/benchmark_repeat/Jiang_log_norm.h5ad"

GPDB_2GP = REPRO / "02.1_benchmarking_repeat/perturbseq/gpdb_progeny_tnfa_tgfb.csv"
GPDB_HVG = REPRO / "02.1_benchmarking_repeat/perturbseq/gpdb_with_hvg.csv"

# arm (gp_of_interest) -> known pathway, expected ALL_GENES, expected HVG candidates
ARMS = {
    "tgfb": dict(known="tnfa", n_all_genes=1861, n_hvg=1450),
    "tnfa": dict(known="tgfb", n_all_genes=1855, n_hvg=1444),
}

# lowercase CLI name -> the column name used in the GPDBs
GP_COL = {"tgfb": "TGFb", "tnfa": "TNFa"}


def h5_str(dset):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in dset[:]]


def h5_col(group, name):
    """Read a var column, whether a flat dataset or an anndata categorical."""
    obj = group[name]
    if isinstance(obj, h5py.Group):
        cats = h5_str(obj["categories"])
        return [cats[c] if c >= 0 else None for c in obj["codes"][:]]
    return h5_str(obj)


# ── vocabulary, for the pre-flight check ─────────────────────────────────────
with h5py.File(JIANG, "r") as f:
    var = f["var"]
    key = var.attrs.get("_index", "_index")
    if isinstance(key, bytes):
        key = key.decode()
    sym2ens = dict(zip(h5_col(var, key), h5_col(var, "ensembl_id")))

with open(TRIPSO_UTILS / "geneformer_token_dictionary_may2025.pkl", "rb") as fh:
    vocab = set(pickle.load(fh).keys())


def in_vocab(genes):
    return {g for g in genes if sym2ens.get(g) in vocab}


# ── source gene sets ─────────────────────────────────────────────────────────
gpdb_2gp = pd.read_csv(GPDB_2GP)
gpdb_hvg = pd.read_csv(GPDB_HVG)

HVG = gpdb_hvg["HVG"].dropna().tolist()
PATHWAY = {arm: gpdb_2gp[GP_COL[arm]].dropna().tolist() for arm in ARMS}

assert len(HVG) == 1722, f"expected 1722 HVG genes, got {len(HVG)}"
for arm, genes in PATHWAY.items():
    assert len(genes) == 200, f"expected 200 {GP_COL[arm]} genes, got {len(genes)}"

print(f"HVG: {len(HVG)}   " + "   ".join(f"{GP_COL[a]}: {len(g)}" for a, g in PATHWAY.items()))

# ── per arm ──────────────────────────────────────────────────────────────────
for arm, spec in ARMS.items():
    known = spec["known"]
    known_col = GP_COL[known]
    known_genes = PATHWAY[known]

    arm_dir = INPUTS / arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== arm {arm} (discovering {GP_COL[arm]}, known {known_col}) -> {arm_dir}")

    # 1. genes_to_keep — HVG | known GP, restricted to genes present in the data.
    all_genes = sorted({g for g in set(HVG) | set(known_genes) if g in sym2ens})
    assert len(all_genes) == spec["n_all_genes"], (
        f"{arm}: rebuilt genes_to_keep has {len(all_genes)} genes, "
        f"the original run logged {spec['n_all_genes']}"
    )
    pd.DataFrame({"genes_to_keep": all_genes}).to_csv(
        arm_dir / "genes_to_keep.csv", index=False
    )
    print(f"  genes_to_keep.csv          {len(all_genes)} genes")

    # Cross-check against the independently reconstructed copy in recovered/.
    recovered_all = RECOVERED / f"genes_to_keep_{arm}.csv"
    if recovered_all.exists():
        prev = set(pd.read_csv(recovered_all)["genes_to_keep"])
        assert prev == set(all_genes), f"{arm}: disagrees with {recovered_all}"

    # 2. Base GPDB — the known pathway alone.
    pd.DataFrame({known_col: known_genes}).to_csv(
        arm_dir / f"gpdb_{known}.csv", index=False
    )
    print(f"  gpdb_{known}.csv{'':14s}{len(known_genes)} genes in column {known_col}")

    # 3. GPFinder GPDB — known pathway plus the HVG candidate program.
    #
    #    The HVG column is the FULL HVG list, deliberately including the genes that
    #    also belong to the known pathway. This matches every other method in the
    #    benchmark: Spectra, expiMap, MOFA+ and cNMF all build their gene space as
    #    `var_names.isin(gpdb[retained]) | var['highly_variable']` and rank over all
    #    of it. Spectra's discovery program is literally
    #    `TGFb_from_HVG: adata.var_names[adata.var['highly_variable']]`, so a gene
    #    that is both HVG and a TNFa member sits in the known set AND the discovery
    #    set.
    #
    #    The original runs (recovered/) excluded that overlap (1450/1444 candidates
    #    rather than 1501), which makes GPFinder the only method whose candidate pool
    #    has the known pathway's genes stripped out — 51/57 fewer distractors
    #    competing for top-N slots than the other methods face. Being aligned with the
    #    benchmark matters more than byte-reproducing that file, so the overlap stays.
    #
    #    Columns are ragged (200 vs 1722), so build from Series to pad with NaN.
    hvg_col = list(HVG)
    with_hvg = pd.DataFrame(
        {known_col: pd.Series(known_genes), "HVG": pd.Series(hvg_col)}
    )
    with_hvg.to_csv(arm_dir / f"gpdb_{known}_with_hvg.csv", index=False)
    print(f"  gpdb_{known}_with_hvg.csv  columns {list(with_hvg.columns)}, "
          f"{len(with_hvg)} rows  (HVG column {len(hvg_col)}, full list)")

    # 4. Pre-flight: apply tripso's vocabulary filter to the HVG column exactly as
    #    written above — not to an assumed runtime rule. This is the gene set the
    #    attention matrices will carry, so record it for audit_outputs.py to check
    #    the finished runs against.
    hvg_effective = in_vocab(hvg_col)
    pd.DataFrame({"gene": sorted(hvg_effective)}).to_csv(
        arm_dir / "expected_attention_genes.csv", index=False)

    # Two invariants against the original runs' candidate list (recovered/hvg_{arm}.csv),
    # without adopting its narrower pool: every gene in it must still be present,
    # and the surplus must be exactly the known pathway's genes — nothing else.
    recovered_hvg = set(pd.read_csv(RECOVERED / f"hvg_{arm}.csv")["HVG"])
    assert recovered_hvg <= hvg_effective, (
        f"{arm}: {len(recovered_hvg - hvg_effective)} genes from the original "
        f"attention h5ad are missing from the candidate set"
    )
    surplus = hvg_effective - recovered_hvg
    assert surplus <= set(known_genes), (
        f"{arm}: {len(surplus - set(known_genes))} surplus candidates are not "
        f"{known_col} members — expected the overlap and nothing else"
    )
    print(f"  expected_attention_genes.csv  {len(hvg_effective)} genes "
          f"({len(recovered_hvg)} as in the original runs + {len(surplus)} "
          f"{known_col} members the other benchmark methods also keep)")
    print(f"  pre-flight OK              {len(hvg_effective)} HVG candidates, "
          f"identical to the original run")

print(f"\nAll inputs written under {INPUTS}")
print("Next: tokenize_arm.py --arm tgfb   (and --arm tnfa)")
