"""scGraph benchmark on the Zhu CD4+ T-cell Perturb-seq dataset (CPU).

Follows ``perturbseq/scfm/evaluation_metrics/scgraph/run_scgraph_jiang.py``, but the
cell subset / label / batch are defined per the genetic-perturbation task below.

One run per gene programme (GP), over three GPs: T_tcr-activation, CD4-T_TH2_UP,
CD4-T_TH17_UP. For GP ``g``:

  * cells       : the perturbations listed in ``GENE_PROGRAMS[g]`` (curated whitelist)
                  PLUS the non-targeting controls (``perturbed_gene_name == 'NTC'``).
  * label_key   : ``perturbed_gene_name`` (the kept perturbations + NTC => the classes).
  * batch_key   : ``culture_condition`` (stimulation status: Rest / Stim8hr).
  * reference   : the GP's MEMBER genes from ``gpdb_zhu_tcells.csv`` (the same gene
                  features the GP embeddings were built from) -> the scGraph reference
                  graph. ``GENE_PROGRAMS`` selects *which perturbations to keep*, NOT the
                  reference gene features -- these are conceptually different.

Only the **test** split is used (the scFM baselines were embedded test-only). Expression
comes from ``data/processed/zhu_tcells.h5ad`` (raw counts, so ``log_transform=True``).

NB: there is deliberately no stimulation-status task here. That would use
``culture_condition`` (only 2 values: Rest / Stim8hr) as the label, and a 2-class graph
normalises to [[0,1],[1,0]] for every method, scoring a constant 1.0 (same reason the
Jiang script has no ``target_pathway`` variant).

``--seed`` selects which Tripso seed is scored. It moves the ``Tripso`` and
``Tripso_STATE`` paths onto ``seed_<N>`` and leaves every scFM baseline alone — those are
seed-free (one embedding each). All seeds are embedded from the seed-0 canonical split
(the training/embedding scripts pin ``data_seed=0`` and ``gpEval(seed=0)``), so the
per-seed runs score exactly the same cells and the numbers are directly comparable.

Usage:
    python run_scgraph_zhu.py --gp T_tcr-activation
    python run_scgraph_zhu.py                       # all 3 GPs, or LSB_JOBINDEX picks one
    python run_scgraph_zhu.py --gp CD4-T_TH2_UP --models Tripso Geneformer
    python run_scgraph_zhu.py --seed 1              # score the seed-1 Tripso runs

Output (``<suffix>`` is empty for seed 0, ``_seed<N>`` otherwise):
    scgraph_results_zhu_<GP><suffix>.csv     per-embedding Rank-PCA / Corr-PCA / Corr-Weighted
    scgraph_consensus_zhu_<GP><suffix>.csv   the expression-space consensus class graph
"""

import argparse
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from datasets import concatenate_datasets, load_from_disk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_core import scGraph

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(HERE)                 # .../11.2_zhu_tcells/evaluations
ZHU_ROOT = os.path.dirname(EVAL_DIR)             # .../11.2_zhu_tcells
RUNS = os.path.join(ZHU_ROOT, "runs")

# Full-transcriptome expression, raw counts -> the scGraph reference graph.
EXPR_H5AD = os.path.join(ZHU_ROOT, "data", "processed", "zhu_tcells.h5ad")

# GP -> member genes for the reference graph (one column per GP, gene symbols, NaN-padded).
GPDB_CSV = os.path.join(ZHU_ROOT, "gpdb_zhu_tcells.csv")

# Baselines are embedded test-only, so use the test split for every model.
SPLITS = ["test_set"]
GPS = ["T_tcr-activation", "CD4-T_TH2_UP", "CD4-T_TH17_UP"]  # also the embedding column names
BATCH_KEY = "culture_condition"      # stimulation status: Rest / Stim8hr
LABEL_KEY = "perturbed_gene_name"    # the perturbed gene (+ NTC control)
NTC_LABEL = "NTC"
OBS_COLS = ["idx", "perturbed_gene_name", "culture_condition"]

TRIPSO_SEED = 0   # default; overridden by --seed. Baselines are seed-free.

# --------------------------------------------------------------------------------------
# Curated perturbation whitelist per GP: which gene perturbations to KEEP in each
# benchmark (the NTC controls are always added). These are perturbations to select,
# NOT the reference gene features (those come from gpdb_zhu_tcells.csv).
# --------------------------------------------------------------------------------------
GENE_PROGRAMS = {
    "T_tcr-activation": [
        'CD3E', 'CD247', 'ZAP70', 'LAT', 'LCP2', 'PLCG1', 'VAV1', 'ITK', 'LCK',
        'CD28', 'CD2', 'PTPRC', 'CARMIL2', 'MALT1', 'BCL10', 'TLN1', 'ATXN7L3',
        'ORAI1', 'WAS', 'SLC3A2', 'TBX21', 'MAF', 'TMX1',
        'ATP2A2', 'ATP2A3',
        'ERCC1', 'ERCC4', 'CEP135', 'RNF8', 'RAD51B', 'FANCL', 'FIGNL1',
        'CAMSAP1', 'CALCOCO2', 'EML2', 'COG6', 'SNAP23', 'TMED9', 'MYO9A',
        'CYB5R4', 'UBIAD1', 'SLC7A6',
        'APPL2', 'LRP5',
        'ZNF790', 'ARID4B', 'KMT2E',
    ],
    "CD4-T_TH2_UP": [
        'IL4R', 'STAT6', 'GATA3', 'RARA',
        'FBXO32', 'TRAF3',
        'KDM1A', 'SMAGP', 'CDKAL1',
        'IFNGR1', 'IFNGR2', 'JAK2', 'IRF1', 'TBX21',
    ],
    "CD4-T_TH17_UP": [
        'BATF', 'IRF4', 'STAT3',
        'AEBP2', 'TET2',
        'TNFAIP3', 'TNIP2',
        'LRBA', 'ADGRG5',
        'FOXO1', 'IRF8', 'STAT5A',
    ],
}


def _run_paths(rel):
    """Embedding split paths for a run dir given relative to runs/."""
    return [os.path.join(RUNS, rel, "embeddings", split) for split in SPLITS]


# The two seed-dependent arms: arm label -> run dir relative to runs/, with the seed level
# left as a ``{seed}`` field. Everything else is seed-free (one embedding per model), so a
# baseline is scored against the same cells no matter which seeds are registered.
TRIPSO_ARMS = {
    "Tripso": os.path.join("main", "seed_{seed}", "output_base"),
    "Tripso_STATE": os.path.join("../runs_gene_emb/state_learned", "seed_{seed}",
                                 "output_base"),
}
BASELINE_RUNS = {
    "Geneformer": "geneformer",
    # Same checkpoint as "Geneformer", but over Geneformer's NATIVE full-transcriptome rank
    # encoding instead of tripso's GP-filtered one (baselines/gpmean/).
    "Geneformer_native": "geneformer_gp",
    # Second native checkpoint: Geneformer-V2-104M (12L, 768-d) over the SAME native
    # tokenization as Geneformer_native (gf-12L-95M-i4096, 12L, 512-d) -- both are V2, so
    # the rank encodings are identical and only the weights differ.
    "Geneformer_104M": "geneformer_104m",
    "scGPT": "scgpt_gp",
    "STATE": "state_gp",
    "Tahoe": "tahoe_from_tuto",
}

DEFAULT_SEEDS = (0, 1, 2)


def model_paths(seed=TRIPSO_SEED):
    """Display label -> embedding split paths, for ONE Tripso seed, under bare labels.

    Only the two Tripso arms depend on the seed; the scFM baselines have a single
    embedding each and are shared across seeds.

    This is the one-seed-per-run shape used by the primary runner, which writes its
    results to a ``_seed<N>``-suffixed FILE. The null engine wants every seed registered
    as its own obsm key inside a single run instead -- see model_paths_multiseed.
    """
    paths = {label: _run_paths(rel.format(seed=seed))
             for label, rel in TRIPSO_ARMS.items()}
    paths.update({label: _run_paths(rel) for label, rel in BASELINE_RUNS.items()})
    return paths


def _has_embeddings(paths):
    return any(os.path.isdir(p) for p in paths)


def available_seeds(seeds=DEFAULT_SEEDS, require_all_arms=True):
    """The subset of ``seeds`` whose test-split embeddings are actually on disk.

    With ``require_all_arms`` a seed counts only when BOTH Tripso arms have it, so the two
    arms are never averaged over different seed sets (which would make their bars answer
    slightly different questions). Missing seeds are reported, not fatal: a partially
    trained grid still scores the seeds it has.
    """
    keep = []
    for seed in seeds:
        present = {label: _has_embeddings(_run_paths(rel.format(seed=seed)))
                   for label, rel in TRIPSO_ARMS.items()}
        if all(present.values()):
            keep.append(seed)
            continue
        missing = [label for label, ok in present.items() if not ok]
        if require_all_arms or not any(present.values()):
            print(f"  [skip] seed {seed}: no test-split embeddings for "
                  f"{', '.join(missing)} -- not registered")
        else:
            keep.append(seed)
            print(f"  [warn] seed {seed}: {', '.join(missing)} missing; registering the "
                  f"arms that are present (--no-require-all-arms)")
    return keep


def model_paths_multiseed(seeds=DEFAULT_SEEDS, require_all_arms=True):
    """Display label -> paths, registering EVERY (Tripso arm, seed) as its own obsm key.

    Tripso keys carry the repo-wide ``__seed<N>`` suffix -- the convention the null
    pipeline already parses (``strip_seed`` in scgraph_null_core.py collapses it, and
    plot_scgraph_bars.py counts the rows sharing a stripped name to draw one dot per
    seed). The scFM baselines keep their bare labels.

    The point of registering the seeds together rather than running once per seed is that
    the plots read a SINGLE per-GP CSV: seeds split across files are invisible to them.
    Scoring them in one build also means the baselines, the cell intersection and the
    matched-random reference sets are computed once and shared, so the seeds are strictly
    comparable and the run costs far less than three separate ones.

    All seeds are embedded from the seed-0 canonical split (the training/embedding scripts
    pin ``data_seed=0`` and ``gpEval(seed=0)``), so only the model seed varies and every
    key below scores exactly the same cells.
    """
    seeds = available_seeds(seeds, require_all_arms=require_all_arms)
    if not seeds:
        raise RuntimeError(
            "No requested seed has test-split embeddings for the Tripso arms. "
            "Train/embed them first: bash job_scripts/submit_seed_grid.sh <seed>")
    paths = {}
    for seed in seeds:
        for label, rel in TRIPSO_ARMS.items():
            arm_paths = _run_paths(rel.format(seed=seed))
            if _has_embeddings(arm_paths):
                paths[f"{label}__seed{seed}"] = arm_paths
    paths.update({label: _run_paths(rel) for label, rel in BASELINE_RUNS.items()})
    print(f"registered {len(paths)} obsm keys over seeds {seeds}: {list(paths)}")
    return paths


# Seed-0 paths under bare labels, kept as a module attribute because plot_scgraph.py
# imports it. run_scgraph_null_zhu.py uses model_paths_multiseed() instead.
MODEL_PATHS = model_paths()
# Arm/baseline names WITHOUT any seed suffix -- the vocabulary of ``--models`` on both
# runners; the null runner expands each to its registered seeds.
MODEL_NAMES = list(TRIPSO_ARMS) + list(BASELINE_RUNS)


def seed_suffix(seed):
    """Output-filename suffix: empty at seed 0 (bare filenames), `_seed<N>` otherwise."""
    return "" if seed == 0 else f"_seed{seed}"


def load_gp_genes(gp):
    """GP member gene symbols from the gpdb CSV -> the scGraph reference graph features."""
    gpdb = pd.read_csv(GPDB_CSV)
    if gp not in gpdb.columns:
        raise RuntimeError(
            f"GP {gp!r} is not a column of {GPDB_CSV} (columns: {list(gpdb.columns)})"
        )
    genes = pd.unique(gpdb[gp].dropna().astype(str))
    print(f"gpdb {os.path.basename(GPDB_CSV)}: {len(genes)} reference genes for GP {gp}")
    return genes


def load_model(name, gp, paths):
    """Return (idx array, embedding matrix) for one model, subset to this GP's cells.

    Cells kept: perturbations in ``GENE_PROGRAMS[gp]`` plus the NTC controls. The scored
    embedding is the per-GP embedding column ``ds[gp]``.
    """
    existing = [p for p in paths[name] if os.path.isdir(p)]
    if not existing:
        print(f"  [skip] {name}: no embedding split found under {paths[name][0]}")
        return None

    parts = [load_from_disk(p) for p in existing]
    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    if gp not in ds.column_names:
        print(f"  [skip] {name}: no '{gp}' column")
        return None

    obs = ds.select_columns([c for c in OBS_COLS if c in ds.column_names]).to_pandas()
    whitelist = set(GENE_PROGRAMS[gp]) | {NTC_LABEL}
    keep = np.where(obs["perturbed_gene_name"].astype(str).isin(whitelist).to_numpy())[0]
    if keep.size == 0:
        print(f"  [skip] {name}: no cells matching the GP {gp} whitelist")
        return None

    # Subset before materialising the embedding.
    X = np.asarray(ds.select(keep).with_format("numpy")[gp], dtype=np.float32)
    idx = obs["idx"].astype(str).to_numpy()[keep]
    n_pert = obs["perturbed_gene_name"].astype(str).to_numpy()[keep]
    print(f"  [ok]   {name}: {X.shape[0]} cells x {X.shape[1]} dims, "
          f"{len(set(n_pert))} label classes (incl. NTC)")
    return idx, X


def build(gp, model_names, paths=None):
    """Assemble the AnnData scGraph scores: .X = log-transformable counts, .obsm = embeddings.

    ``paths`` defaults to the seed-0 MODEL_PATHS, which is what run_scgraph_null_zhu.py
    relies on.
    """
    paths = MODEL_PATHS if paths is None else paths
    loaded = {}
    for name in model_names:
        r = load_model(name, gp, paths)
        if r is not None:
            loaded[name] = r
    if not loaded:
        raise RuntimeError(f"No embeddings could be loaded for GP {gp}.")

    common = None
    for idx, _ in loaded.values():
        s = set(idx)
        common = s if common is None else (common & s)
    print(f"cells common to all {len(loaded)} models: {len(common)}")
    if not common:
        raise RuntimeError("No cells common to every model.")

    # Read the expression matrix in on-disk order (backed CSR wants ascending indices),
    # then align every embedding onto the resulting obs_names.
    expr = ad.read_h5ad(EXPR_H5AD, backed="r")
    pos = expr.obs_names.astype(str).get_indexer(sorted(common))
    if (pos < 0).any():
        missing = int((pos < 0).sum())
        raise RuntimeError(f"{missing} embedding idx values absent from {EXPR_H5AD}")
    adata = expr[np.sort(pos)].to_memory()
    del expr
    adata.obs_names = adata.obs_names.astype(str)
    adata.X = adata.X.astype(np.float32)
    print(f"expression: {adata.shape[0]} cells x {adata.shape[1]} genes (raw counts)")

    order = pd.Index(adata.obs_names)
    nan_any = np.zeros(adata.n_obs, dtype=bool)
    for name, (idx, X) in loaded.items():
        take = pd.Index(idx).get_indexer(order)
        assert (take >= 0).all(), f"{name}: alignment failed"
        Xa = X[take]
        nan_any |= np.isnan(Xa).any(axis=1)
        adata.obsm[name] = Xa
    del loaded

    if nan_any.any():
        print(f"dropping {int(nan_any.sum())} cells with NaN in some embedding")
        adata = adata[~nan_any].copy()

    adata.obs[LABEL_KEY] = adata.obs[LABEL_KEY].astype(str)
    adata.obs[BATCH_KEY] = adata.obs[BATCH_KEY].astype(str)
    print(f"--- GP {gp} summary ---")
    print(f"  {LABEL_KEY}: {adata.obs[LABEL_KEY].nunique()} classes")
    print(f"  {BATCH_KEY}: {dict(adata.obs[BATCH_KEY].value_counts())}")
    print(f"  embeddings: {list(adata.obsm)}")
    return adata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=GPS,
                    help="Gene programme(s). Default: LSB_JOBINDEX, else all three.")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES,
                    choices=MODEL_NAMES, help="Models to score.")
    ap.add_argument("--seed", type=int, default=TRIPSO_SEED,
                    help="Tripso seed to score (Tripso + Tripso_STATE only; the scFM "
                         "baselines are seed-free). Outputs are suffixed _seed<N> for "
                         "N != 0.")
    ap.add_argument("--trim-rate", type=float, default=0.05)
    ap.add_argument("--thres-batch", type=int, default=100)
    ap.add_argument("--thres-celltype", type=int, default=10)
    ap.add_argument("--hvg-reference", action="store_true",
                    help="Build the reference graph from HVG(1000) over the whole "
                         "transcriptome instead of the GP's member genes.")
    args = ap.parse_args()

    if args.gp:
        gps = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        gps = [GPS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        gps = GPS

    paths = model_paths(args.seed)
    suffix = seed_suffix(args.seed)

    for gp in gps:
        print("=" * 72)
        print(f"=== Zhu scGraph | GP={gp} | seed={args.seed} | "
              f"batch={BATCH_KEY} label={LABEL_KEY} ===")
        print("=" * 72)
        adata = build(gp, args.models, paths)

        sg = scGraph(
            adata=adata,
            batch_key=BATCH_KEY,
            label_key=LABEL_KEY,
            trim_rate=args.trim_rate,
            thres_batch=args.thres_batch,
            thres_celltype=args.thres_celltype,
            log_transform=True,     # zhu_tcells.h5ad stores raw counts
            gp_genes=None if args.hvg_reference else load_gp_genes(gp),
        )
        results = sg.main(_obsm_list=list(adata.obsm))

        out = os.path.join(HERE, f"scgraph_results_zhu_{gp}{suffix}.csv")
        results.to_csv(out)
        sg.concensus_df_pca.to_csv(
            os.path.join(HERE, f"scgraph_consensus_zhu_{gp}{suffix}.csv"))
        print(f"\nSaved -> {out}")
        print(results.sort_values("Rank-PCA", ascending=False).to_string())
        del adata, sg

    print("\nFinished scgraph (Zhu)")


if __name__ == "__main__":
    sys.exit(main())
