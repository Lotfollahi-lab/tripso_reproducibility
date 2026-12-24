"""scGraph benchmark on the endometrium atlas gene-programme embeddings (CPU).

One run per comparison. Each GP is scored over a cell subset with the *multi-class*
``celltype`` label:

    key            GP     cells (subset)                          classes   cells
    ------------   ----   ------------------------------------    -------   -------
    WNT            WNT    celltype in Glandular/Luminal/Ciliated  3          25,714
    WNT_lineage    WNT    lineage == 'Epithelial'                 ~15        ~81,000
    TGFb           TGFb   lineage contains 'Mesenchymal'          15        143,572

Binary contrasts are not used: scGraph is degenerate with 2 classes -- a 2x2 distance
matrix column-normalises to [[0,1],[1,0]] for every method, scoring a constant 1.0. For the
same reason the two eM2 macrophage comparisons (``eM2_TNFa`` / ``eM2_NFkB``, control vs
endometriosis) are not included: they have no multi-class version.

3 classes are nearly as degenerate as 2: a Spearman correlation over a 3-element column can
only take a handful of discrete values, so the ``WNT`` scores quantise (GP methods can tie
exactly, e.g. Rank-PCA 0.8333 and Corr-Weighted 0.3333). ``WNT_lineage`` scores the same GP
over the whole epithelial lineage with the fine ``celltype`` label, making it symmetric with
the TGFb run and giving the metric enough classes to discriminate. Both are kept: ``WNT``
uses the 3-class epithelial subset, ``WNT_lineage`` is the statistically usable one.

The batch covariate is the embeddings' own ``batch_key`` obs column (7 studies: Fonseca,
GarciaAlonso, Huang, Lai, Mareckova, Tan, Wang), carried onto the built AnnData. Embedding
splits ``train_set`` + ``test_set`` are pooled (282,175 cells; there is no ``val_set`` under
``runs/``).

Expression comes from ``endometriumAtlasV2_cells.h5ad`` (313,527 x 17,736); its ``.X`` is
already log1p (max 7.69, non-integer), so ``log_transform=False``. The reference graph is
built from **that GP's genes**, read from ``../../gpdb_progeny_200.csv`` -- not from an HVG
selection. The benchmark asks whether an embedding preserves the class structure of a gene
programme, so the reference has to be that programme's genes; an HVG(1000) reference would
instead measure preservation of overall transcriptomic structure. Pass ``--hvg-reference``
to build a transcriptome-wide HVG(1000) reference instead.

Known thin spot: in the WNT/epithelial subset Fonseca contributes only 114 cells (Ciliated
89, Glandular 21, Luminal 4), so it clears ``thres_batch=100`` while supplying a 4-cell
Luminal centroid; GarciaAlonso (632) and Tan (822) are likewise small. Raising the
thresholds would drop batches rather than fix the centroids, and ``scgraph_core.py``
already handles a label that is missing from the consensus graph.

The atlas h5ad ships its own ``obsm`` (``X_scVI``, ``X_umap``). ``X_scVI`` is kept as a
reference row -- it is a legitimate learned representation -- but it is a general-purpose
atlas embedding, not a GP embedding, so it is not apples-to-apples with the GP methods.
``X_umap`` is dropped: a 2-D layout is not a competing representation. See
``REFERENCE_OBSM``; anything else the atlas carries is discarded rather than silently
scored.

Usage:
    python run_scgraph_endom.py --gp WNT
    python run_scgraph_endom.py                  # all comparisons, or LSB_JOBINDEX picks one
    python run_scgraph_endom.py --gp TGFb --models Tripso_GF_frozen Geneformer

Output:
    scgraph_results_endom_<key>.csv       per-embedding Rank-PCA / Corr-PCA / Corr-Weighted
    scgraph_consensus_endom_<key>.csv     the expression-space consensus class graph
"""

import argparse
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from datasets import concatenate_datasets, load_from_disk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_core import scGraph

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(HERE)                      # .../evaluation_metrics
ENDOM_ROOT = os.path.dirname(EVAL_DIR)                # .../02.2_benchmark_scFM_endom
ENDOM_RUNS = os.path.join(ENDOM_ROOT, "runs")
TRIPSO_RUNS = os.path.join(ENDOM_ROOT, "runs_tripso")

# Full-transcriptome expression, already log1p -> the scGraph reference graph.
EXPR_H5AD = (
    "/nfs/team292/lg18/endometriosis/cellxgene_objects/endometriumAtlasV2_cells.h5ad"
)

# GP -> gene set for the reference graph. One column per GP, gene symbols, NaN-padded.
GPDB_CSV = os.path.join(ENDOM_ROOT, "gpdb_progeny_200.csv")

SPLITS = ["train_set", "test_set"]
BATCH_KEY = "batch_key"
LABEL_KEY = "celltype"
OBS_COLS = ["idx", "celltype", "lineage", "batch_key"]

# Atlas-provided obsm to keep as reference rows. Everything else the h5ad carries (e.g.
# X_umap) is dropped in build() rather than scored by accident.
REFERENCE_OBSM = ["X_scVI"]

TRIPSO_SEED = 0                 # matches the endometrium scIB precedent


def _tripso_paths(run_dir, output_sub="output_base"):
    """Registry-default paths for a run (seed TRIPSO_SEED); build() overrides per seed."""
    return [
        os.path.join(TRIPSO_RUNS, run_dir, f"seed_{TRIPSO_SEED}", output_sub,
                     "embeddings", split)
        for split in SPLITS
    ]


def _scfm_paths(run_dir):
    return [os.path.join(ENDOM_RUNS, run_dir, "embeddings", split) for split in SPLITS]


# --- Tripso freeze grid -----------------------------------------------------------------
# Each gene-embedding initialisation is trained twice: once with the pretrained word
# embeddings FROZEN (tripso's own default; run dir ``runs_tripso/{emb}``) and once with them
# TRAINABLE (``runs_tripso/{emb}_update_emb``), for seeds 0/1/2. See
# ``job_scripts/submit_freeze_grid.sh``.
#
# The display label carries the arm explicitly -- ``Tripso_GF_frozen`` / ``Tripso_GF_train``
# -- so the same label means the same arm here and in the sibling Jiang benchmark, and a
# figure combining the two datasets compares like with like.
#
# Every arm is registered unconditionally; ``build()`` scores whichever (arm, seed)
# combinations have complete embeddings on disk.
FREEZE_GRID = {
    "Tripso_GF": "geneformer",
    "Tripso_Tahoe": "tahoe_70m",
    "Tripso_STATE": "state_learned",
    # Negative control: no pretrained gene embeddings at all, just an N(0,1) table (shared
    # with the perturbseq arm: 02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso/
    # random_s{seed}.pt, one draw per seed). Plotted in its own grey, see plot_scgraph.py.
    "Tripso_Random": "random",
}


def _freeze_grid_runs():
    """{display label: (run dir, output subdir)} for both arms of every initialisation."""
    out = {}
    for label, run in FREEZE_GRID.items():
        out[f"{label}_frozen"] = (run, "output_base")
        out[f"{label}_train"] = (f"{run}_update_emb", "output_base")
    # Nonlinearity ablation: the SAME geneformer checkpoint as
    # Tripso_GF_frozen, but each per-GP transformer is replaced by a masked mean over the
    # GP's gene embeddings (gpMeanEval / TripsoMeanWrapper). The GP loss is detached from
    # the gene encoder, so the pooled gene embeddings are bit-identical to the ones the
    # transformer sees -- the aggregator is the only difference, and both arms are 512-d.
    # This is the tripso analogue of the summary-statistic GP representation used by
    # TraCSED (Maulding et al. 2025). Compare against Tripso_GF_frozen (transformer) and
    # Geneformer (mean-pooled frozen FM embeddings, no tripso training at all).
    out["Tripso_GF_frozen_mean"] = ("geneformer", "output_base_gpmean")
    return out


TRIPSO_RUN_DIRS = _freeze_grid_runs()

# Display label -> embedding split paths. Missing paths are reported and skipped.
# ``runs_tripso/state_raw`` has no embeddings/ dir and is deliberately excluded.
MODEL_PATHS = {
    **{lab: _tripso_paths(run, sub) for lab, (run, sub) in TRIPSO_RUN_DIRS.items()},
    "Geneformer": _scfm_paths("geneformer"),
    # Same checkpoint as "Geneformer", but over Geneformer's NATIVE full-transcriptome rank
    # encoding instead of tripso's GP-filtered one (shared/scfm_wrappers/geneformer_gp_cell_embeddings.py).
    "Geneformer_native": _scfm_paths("geneformer_gp"),
    # Second native checkpoint: Geneformer-V2-104M (12L, 768-d) over the SAME native
    # tokenization as Geneformer_native (gf-12L-95M-i4096, 12L, 512-d) -- both are V2, so
    # the rank encodings are identical and only the weights differ.
    "Geneformer_104M": _scfm_paths("geneformer_104m"),
    "scGPT": _scfm_paths("scgpt_gp"),
    "STATE": _scfm_paths("state_gp"),
    "Tahoe_70M": _scfm_paths("tahoe_from_tuto"),
    "scFoundation": _scfm_paths("scfoundation_gp"),
}


def _wnt_mask(obs):
    """The three epithelial celltypes the scIB WNT comparison is defined over."""
    return obs["celltype"].isin(["Glandular", "Luminal", "Ciliated"]).to_numpy()


def _epithelial_mask(obs):
    """The whole Epithelial lineage, for the fine-grained WNT run."""
    return (obs["lineage"].astype(str) == "Epithelial").to_numpy()


def _tgfb_mask(obs):
    """The whole Mesenchymal lineage (15 celltypes)."""
    return obs["lineage"].str.contains("Mesenchymal", na=False).to_numpy()


# Comparison key -> {GP embedding column, cell-subset mask}. The key is not always the GP:
# WNT and WNT_lineage score the same 'WNT' embedding over different cell subsets.
COMPARISONS = {
    "WNT": {"gp": "WNT", "mask": _wnt_mask},
    "WNT_lineage": {"gp": "WNT", "mask": _epithelial_mask},
    "TGFb": {"gp": "TGFb", "mask": _tgfb_mask},
}
KEYS = list(COMPARISONS)


# --- Tripso multi-seed support --------------------------------------------------------
# The Tripso runs are seeded (seed_0/1/2 under runs_tripso/<run>/seed_<s>/<output_sub>/).
# Score every AVAILABLE seed independently against the same reference graph, then average
# (mean + SD over seeds). Only whatever is complete on disk is used, so this run reports
# however much of the freeze grid has finished. scFM baselines are single runs and pass
# through unchanged.
SEEDS = [0, 1, 2]
SEEDED_MODELS = dict(TRIPSO_RUN_DIRS)
METRIC_COLS = ["Rank-PCA", "Corr-PCA", "Corr-Weighted"]


def _tripso_seed_paths(run_dir, seed, output_sub="output_base"):
    return [os.path.join(TRIPSO_RUNS, run_dir, f"seed_{seed}", output_sub,
                         "embeddings", split) for split in SPLITS]


def is_complete_split(path):
    """True if ``path`` is a fully written HuggingFace dataset directory.

    ``os.path.isdir`` is not enough: the training/embedding jobs are often still running
    when this benchmark is launched, and ``generate_embeddings`` creates ``train_set/``
    before it has finished writing it. state.json appears early and lists the shards, so
    the test that actually distinguishes finished from in-flight is whether every shard it
    names exists. A half-written split is treated as absent rather than loaded and scored.
    """
    state = os.path.join(path, "state.json")
    if not os.path.isfile(state):
        return False
    try:
        with open(state) as fh:
            shards = [f["filename"] for f in json.load(fh).get("_data_files", [])]
    except (OSError, ValueError, KeyError):
        return False
    return bool(shards) and all(
        os.path.isfile(os.path.join(path, s)) for s in shards)


def available_seeds(run_dir, output_sub="output_base"):
    """Seeds with at least one COMPLETE embedding split on disk (a subset of SEEDS)."""
    return [s for s in SEEDS
            if any(is_complete_split(p)
                   for p in _tripso_seed_paths(run_dir, s, output_sub))]


def aggregate_seeds(results, seed_groups):
    """Collapse per-seed obsm rows to one row per Tripso model (mean + SD over seeds).

    ``results`` is indexed by obsm label; a seeded model appears as ``<model>__seed<s>`` and
    its seed rows are averaged, while non-seeded models pass through unchanged. Adds a
    ``<metric>_sd`` column per metric and an ``n_seeds`` column.
    """
    seeded_labels = {lab for labs in seed_groups.values() for lab in labs}
    rows = {}
    for lab, row in results.iterrows():
        if lab in seeded_labels:
            continue
        rec = {m: row[m] for m in METRIC_COLS if m in results.columns}
        for m in METRIC_COLS:
            rec[f"{m}_sd"] = 0.0
            if m in results.columns:
                rec[f"{m}_seedvals"] = f"{row[m]:.6g}"
        rec["n_seeds"] = 1
        if "n_labels" in results.columns:
            rec["n_labels"] = row["n_labels"]
        rows[lab] = rec
    for model, labels in seed_groups.items():
        present = [l for l in labels if l in results.index]
        if not present:
            continue
        sub = results.loc[present]
        rec = {}
        for m in METRIC_COLS:
            if m in sub.columns:
                rec[m] = sub[m].mean()
                rec[f"{m}_sd"] = sub[m].std(ddof=1) if len(present) > 1 else 0.0
                rec[f"{m}_seedvals"] = ";".join(f"{v:.6g}" for v in sub[m].to_numpy())
        rec["n_seeds"] = len(present)
        if "n_labels" in sub.columns:
            rec["n_labels"] = sub["n_labels"].iloc[0]
        rows[model] = rec
    df = pd.DataFrame.from_dict(rows, orient="index")
    order = []
    for m in METRIC_COLS:
        order += [m, f"{m}_sd", f"{m}_seedvals"]
    order += ["n_seeds"]
    if "n_labels" in df.columns:
        order += ["n_labels"]
    return df[[c for c in order if c in df.columns]]


def load_gp_genes(gp):
    """Gene symbols defining GP ``gp``, from the gpdb CSV (one NaN-padded column per GP)."""
    gpdb = pd.read_csv(GPDB_CSV)
    if gp not in gpdb.columns:
        raise RuntimeError(
            f"GP {gp!r} is not a column of {GPDB_CSV} (columns: {list(gpdb.columns)})"
        )
    genes = pd.unique(gpdb[gp].dropna().astype(str))
    print(f"gpdb {os.path.basename(GPDB_CSV)}: {len(genes)} genes for GP {gp}")
    return genes


def load_model(name, key, paths=None):
    """Return (idx array, embedding matrix, obs frame) for one model, subset for ``key``.

    ``paths`` overrides ``MODEL_PATHS[name]`` (used to load a specific Tripso seed).

    Unlike the Jiang benchmark, the label and batch covariates are taken from the
    *embedding* obs rather than the reference h5ad's obs: ``batch_key`` is an embedding
    column (the atlas's ``obs['dataset']`` holds identical values) and the subset masks
    are defined over the same frame, so carrying both across on ``idx`` keeps one source
    of truth -- exactly what ``build_scib_h5ad.py`` does with ``BATCH_SRC``.
    """
    gp = COMPARISONS[key]["gp"]
    paths = MODEL_PATHS[name] if paths is None else paths
    existing = [p for p in paths if is_complete_split(p)]
    if not existing:
        print(f"  [skip] {name}: no embedding split found under {paths[0]}")
        return None

    parts = [load_from_disk(p) for p in existing]
    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    if gp not in ds.column_names:
        print(f"  [skip] {name}: no '{gp}' column")
        return None

    missing = [c for c in OBS_COLS if c not in ds.column_names]
    if missing:
        print(f"  [skip] {name}: missing obs column(s) {missing}")
        return None

    obs = ds.select_columns(OBS_COLS).to_pandas()
    keep = np.where(COMPARISONS[key]["mask"](obs))[0]
    if keep.size == 0:
        print(f"  [skip] {name}: no cells in the {key} subset")
        return None

    # Subset before materialising the embedding -- STATE is 2048-d over 282k pooled cells.
    X = np.asarray(ds.select(keep).with_format("numpy")[gp], dtype=np.float32)
    idx = obs["idx"].astype(str).to_numpy()[keep]
    meta = pd.DataFrame(
        {
            LABEL_KEY: obs[LABEL_KEY].astype(str).to_numpy()[keep],
            BATCH_KEY: obs[BATCH_KEY].astype(str).to_numpy()[keep],
        },
        index=idx,
    )
    print(f"  [ok]   {name}: {X.shape[0]} cells x {X.shape[1]} dims "
          f"(pooled {[os.path.basename(p) for p in existing]})")
    return idx, X, meta


def build(key, model_names):
    """Assemble the AnnData scGraph scores: .X = log1p expression, .obsm = embeddings.

    Returns ``(adata, seed_groups)`` where ``seed_groups`` maps each seeded Tripso model to
    the list of its per-seed obsm labels (for averaging in ``aggregate_seeds``).
    """
    loaded = {}        # obsm label -> (idx, X, meta)
    seed_groups = {}   # model name -> [obsm labels] that actually loaded
    for name in model_names:
        if name in SEEDED_MODELS:
            labels = []
            run_dir, output_sub = SEEDED_MODELS[name]
            for s in available_seeds(run_dir, output_sub):
                r = load_model(name, key,
                               paths=_tripso_seed_paths(run_dir, s, output_sub))
                if r is not None:
                    lab = f"{name}__seed{s}"
                    loaded[lab] = r
                    labels.append(lab)
            if labels:
                seed_groups[name] = labels
                print(f"  [seeds] {name}: scoring {len(labels)} seed(s) independently -> {labels}")
        else:
            r = load_model(name, key)
            if r is not None:
                loaded[name] = r
    if not loaded:
        raise RuntimeError(f"No embeddings could be loaded for comparison {key}.")

    common = None
    for idx, _, _ in loaded.values():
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

    # The atlas ships its own obsm; keep only the allowlisted reference embeddings so
    # nothing (e.g. X_umap) gets scored just because it happened to be in the file.
    for k in [k for k in list(adata.obsm) if k not in REFERENCE_OBSM]:
        del adata.obsm[k]
    kept = [k for k in REFERENCE_OBSM if k in adata.obsm]
    dropped = [k for k in REFERENCE_OBSM if k not in adata.obsm]
    print(f"atlas reference embeddings kept: {kept}"
          + (f" (requested but absent: {dropped})" if dropped else ""))
    xmax = float(adata.X.max())
    print(f"expression: {adata.shape[0]} cells x {adata.shape[1]} genes "
          f"(already log1p, max {xmax:.2f})")
    if xmax > 50:
        raise RuntimeError(
            f"{EXPR_H5AD} .X max is {xmax:.2f}: this does not look log1p, but the "
            "benchmark passes log_transform=False. Check the matrix before scoring."
        )

    order = pd.Index(adata.obs_names)
    nan_any = np.zeros(adata.n_obs, dtype=bool)
    meta = None
    for name, (idx, X, model_meta) in loaded.items():
        take = pd.Index(idx).get_indexer(order)
        assert (take >= 0).all(), f"{name}: alignment failed"
        Xa = X[take]
        nan_any |= np.isnan(Xa).any(axis=1)
        adata.obsm[name] = Xa
        if meta is None:
            meta = model_meta.iloc[take]
    del loaded

    # Label + batch come from the embedding obs (see load_model), aligned on obs_names.
    adata.obs[LABEL_KEY] = meta[LABEL_KEY].to_numpy()
    adata.obs[BATCH_KEY] = meta[BATCH_KEY].to_numpy()

    if nan_any.any():
        print(f"dropping {int(nan_any.sum())} cells with NaN in some embedding")
        adata = adata[~nan_any].copy()

    adata.obs[LABEL_KEY] = adata.obs[LABEL_KEY].astype(str)
    adata.obs[BATCH_KEY] = adata.obs[BATCH_KEY].astype(str)
    print(f"--- {key} (GP {COMPARISONS[key]['gp']}) summary ---")
    print(f"  {LABEL_KEY}: {adata.obs[LABEL_KEY].nunique()} classes -> "
          f"{dict(adata.obs[LABEL_KEY].value_counts())}")
    print(f"  {BATCH_KEY}: {dict(adata.obs[BATCH_KEY].value_counts())}")
    print(f"  embeddings: {list(adata.obsm)}")
    return adata, seed_groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=KEYS, metavar="KEY",
                    help=f"Comparison key(s) from {KEYS}. Default: LSB_JOBINDEX, else all.")
    ap.add_argument("--models", nargs="+", default=list(MODEL_PATHS),
                    choices=list(MODEL_PATHS), help="Models to score.")
    ap.add_argument("--trim-rate", type=float, default=0.05)
    ap.add_argument("--thres-batch", type=int, default=100)
    ap.add_argument("--thres-celltype", type=int, default=10)
    ap.add_argument("--hvg-reference", action="store_true",
                    help="Build the reference graph from HVG(1000) over the whole "
                         "transcriptome instead of the GP's genes (the upstream scGraph "
                         "behaviour).")
    ap.add_argument("--scale-reference", action="store_true",
                    help="Z-score each reference gene (unit variance, clipped at 10) before "
                         "the per-batch PCA, so the reference class graph weights all GP "
                         "genes evenly instead of being driven by its highest-variance "
                         "members. Writes *_scaled.csv so the unscaled results are kept.")
    args = ap.parse_args()

    if args.gp:
        keys = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        keys = [KEYS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        keys = KEYS

    suffix = "_scaled" if args.scale_reference else ""

    for key in keys:
        print("=" * 72)
        print(f"=== endom scGraph | {key} (GP {COMPARISONS[key]['gp']}) | "
              f"batch={BATCH_KEY} label={LABEL_KEY} ===")
        print("=" * 72)
        adata, seed_groups = build(key, args.models)

        sg = scGraph(
            adata=adata,
            batch_key=BATCH_KEY,
            label_key=LABEL_KEY,
            trim_rate=args.trim_rate,
            thres_batch=args.thres_batch,
            thres_celltype=args.thres_celltype,
            log_transform=False,    # endometriumAtlasV2_cells.h5ad is already log1p
            gp_genes=(None if args.hvg_reference
                      else load_gp_genes(COMPARISONS[key]["gp"])),
            scale_reference=args.scale_reference,
        )
        results = sg.main(_obsm_list=list(adata.obsm))
        results = aggregate_seeds(results, seed_groups)

        out = os.path.join(HERE, f"scgraph_results_endom_{key}{suffix}.csv")
        results.to_csv(out)
        sg.concensus_df_pca.to_csv(os.path.join(HERE, f"scgraph_consensus_endom_{key}{suffix}.csv"))
        print(f"\nSaved -> {out}")
        print(results.sort_values("Rank-PCA", ascending=False).to_string())
        del adata, sg

    print("\nFinished scgraph (endom)")


if __name__ == "__main__":
    sys.exit(main())
