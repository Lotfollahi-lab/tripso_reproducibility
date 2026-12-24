"""scGraph benchmark on the Jiang perturb-seq dataset (CPU).

One run per gene programme. For GP ``g`` the cell subset is ``target_pathway == g``,
the label is the perturbed ``gene`` (56 classes for TNFa, 53 for TGFb, ``NT`` included)
and the batch covariate is ``cell_type`` (6 cell lines: HT29, MCF7, K562, HAP1, BXPC3,
A549). Embedding splits ``train_set`` + ``test_set`` are pooled.

Expression comes from ``02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad`` (623,237 x
23,083 raw counts, so ``log_transform=True``). The reference graph is built from **that
GP's genes**, read from ``../../gpdb_progeny_tnfa_tgfb.csv`` -- not from an HVG selection.
The benchmark asks whether an embedding preserves the class structure of a gene programme,
so the reference has to be that programme's genes; an HVG(1000) reference would instead
measure preservation of overall transcriptomic structure. Normalisation still happens over
all 23,083 genes, so only the PCA input is restricted. Pass ``--hvg-reference`` to build a
transcriptome-wide HVG(1000) reference instead.

Note there is deliberately no ``label_key='target_pathway'`` variant: ``target_pathway``
only takes two values in this dataset (the NT controls live in ``gene``), and a 2-class
graph normalises to [[0,1],[1,0]] for every method, scoring a constant 1.0.

Usage:
    python run_scgraph_jiang.py --gp TNFa
    python run_scgraph_jiang.py                  # both GPs, or LSB_JOBINDEX picks one
    python run_scgraph_jiang.py --gp TGFb --models Tripso_GF_frozen Geneformer

Output:
    scgraph_results_jiang_<GP>.csv        per-embedding Rank-PCA / Corr-PCA / Corr-Weighted
    scgraph_consensus_jiang_<GP>.csv      the expression-space consensus class graph
"""

import argparse
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from datasets import concatenate_datasets, load_from_disk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../shared/scgraph')))  # shared scGraph cores
from scgraph_core import scGraph

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(HERE)                      # .../02.2_benchmark_scFM/evaluation_metrics
SCFM_ROOT = os.path.dirname(EVAL_DIR)                 # .../02.2_benchmark_scFM
REPRO_ROOT = os.path.dirname(SCFM_ROOT)
SCFM_RUNS = os.path.join(SCFM_ROOT, "runs")
ABLATION_RUNS = os.path.join(REPRO_ROOT, "02.2_benchmark_gene_emb_ablation", "runs")

# Full-transcriptome expression, raw counts -> the scGraph reference graph.
EXPR_H5AD = os.path.join(
    REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq", "data", "Jiang.h5ad"
)

# GP -> gene set for the reference graph. One column per GP, gene symbols, NaN-padded.
GPDB_CSV = os.path.join(SCFM_ROOT, "gpdb_progeny_tnfa_tgfb.csv")

SPLITS = ["train_set", "test_set"]
GPS = ["TNFa", "TGFb"]          # also the name of the per-cell embedding column
BATCH_KEY = "cell_type"
BATCH_FINE_KEY = "batch_fine"          # cell_type x Batch_info (--batch-mode fine)
LABEL_KEY = "gene"
OBS_COLS = ["idx", "target_pathway", "gene", "cell_type"]

TRIPSO_SEED = 0                 # matches the endometrium scIB precedent


def _ablation_seed_paths_static(run_dir, output_sub="output_base"):
    """Registry-default paths for a run (seed TRIPSO_SEED); build() overrides per seed."""
    return [
        os.path.join(ABLATION_RUNS, run_dir, f"seed_{TRIPSO_SEED}", output_sub,
                     "embeddings", split)
        for split in SPLITS
    ]


def _scfm_paths(run_dir):
    return [os.path.join(SCFM_RUNS, run_dir, "embeddings", split) for split in SPLITS]


# --- Tripso freeze grid -----------------------------------------------------------------
# Each gene-embedding initialisation is trained twice at full-dim Base (gp_latent_size =
# hidden_size): once with the pretrained word embeddings FROZEN (tripso's own default; run
# dir ``runs/{emb}_h{hidden}``) and once with them TRAINABLE
# (``runs/{emb}_h{hidden}_update_emb``), for seeds 0/1/2. See
# ``02.2_benchmark_gene_emb_ablation/job_scripts/submit_freeze_grid.sh``.
#
# The display label carries the arm explicitly -- ``Tripso_GF_frozen`` / ``Tripso_GF_train``
# -- so the same label means the same arm here and in the sibling endometrium benchmark, and
# a figure combining the two datasets compares like with like.
#
# Every arm is registered unconditionally; ``build()`` scores whichever (arm, seed)
# combinations have complete embeddings on disk.
FREEZE_GRID = {
    "Tripso_GF": "geneformer_h512",
    # Second Geneformer initialisation: Geneformer-V2-104M (12L, 768-d) instead of
    # gf-12L-95M-i4096 (12L, 512-d). Both are V2 with the same 20,275-token vocabulary, so
    # this is a checkpoint swap in the lookup table and nothing else -- the tripso-side
    # analogue of the Geneformer_native / Geneformer_104M baseline pair below.
    "Tripso_GF104": "geneformer_104m_h768",
    "Tripso_T": "tahoe_70m_h512",
    "Tripso_S": "state_learned_h2048",
    # Negative control: no pretrained gene embeddings at all, just an N(0,1) table
    # (gene_embeddings/tripso/random_s{seed}.pt, one draw per seed). Frozen = the
    # architecture never sees a learned gene representation; trainable = it has to learn one
    # from the GP training signal alone. Plotted in its own grey, see plot_scgraph.py.
    "Tripso_Random": "random_h512",
}


def _freeze_grid_runs():
    """{display label: (run dir, output subdir)} for both arms of every initialisation."""
    out = {}
    for label, run in FREEZE_GRID.items():
        out[f"{label}_frozen"] = (run, "output_base")
        out[f"{label}_train"] = (f"{run}_update_emb", "output_base")
    # Tripso_S* = the 3-random-seed state_learned run (output_global, 256-d, frozen word
    # embeddings). A different architecture from the freeze grid, kept as a reference row.
    out["Tripso_S*"] = ("state_learned", "output_global")
    # Nonlinearity ablation: the SAME geneformer_h512 checkpoint as
    # Tripso_GF_frozen, but each per-GP transformer is replaced by a masked mean over the
    # GP's gene embeddings (gpMeanEval / TripsoMeanWrapper). The GP loss is detached from
    # the gene encoder, so the pooled gene embeddings are bit-identical to the ones the
    # transformer sees -- the aggregator is the only difference, and both arms are 512-d.
    # This is the tripso analogue of the summary-statistic GP representation used by
    # TraCSED (Maulding et al. 2025). Compare against Tripso_GF_frozen (transformer) and
    # Geneformer (mean-pooled frozen FM embeddings, no tripso training at all).
    out["Tripso_GF_frozen_mean"] = ("geneformer_h512", "output_base_gpmean")
    return out


TRIPSO_RUN_DIRS = _freeze_grid_runs()

# Display label -> embedding split paths. Missing paths are reported and skipped. The seed_0
# entry here is only the registry default; build() loads every available seed.
MODEL_PATHS = {
    **{lab: _ablation_seed_paths_static(run, sub) for lab, (run, sub) in TRIPSO_RUN_DIRS.items()},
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


# --- Tripso multi-seed support --------------------------------------------------------
# The Tripso runs are seeded (seed_0/1/2 under <run>/seed_<s>/<output_sub>/). Score every
# AVAILABLE seed independently against the same reference graph, then average (mean + SD over
# seeds). Only whatever is complete on disk is used, so this run reports however much of the
# freeze grid has finished. scFM baselines are single runs and pass through unchanged.
SEEDS = [0, 1, 2]
SEEDED_MODELS = dict(TRIPSO_RUN_DIRS)
METRIC_COLS = ["Rank-PCA", "Corr-PCA", "Corr-Weighted"]


def _ablation_seed_paths(run_dir, seed, output_sub="output_base"):
    return [os.path.join(ABLATION_RUNS, run_dir, f"seed_{seed}", output_sub,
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
                   for p in _ablation_seed_paths(run_dir, s, output_sub))]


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


def load_model(name, gp, paths=None):
    """Return (idx array, embedding matrix) for one model, subset to ``target_pathway == gp``.

    ``paths`` overrides ``MODEL_PATHS[name]`` (used to load a specific Tripso seed).
    """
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

    obs = ds.select_columns([c for c in OBS_COLS if c in ds.column_names]).to_pandas()
    keep = np.where((obs["target_pathway"].astype(str) == gp).to_numpy())[0]
    if keep.size == 0:
        print(f"  [skip] {name}: no cells with target_pathway == {gp}")
        return None

    # Subset before materialising the embedding -- STATE is 2048-d over 560k pooled cells.
    X = np.asarray(ds.select(keep).with_format("numpy")[gp], dtype=np.float32)
    idx = obs["idx"].astype(str).to_numpy()[keep]
    print(f"  [ok]   {name}: {X.shape[0]} cells x {X.shape[1]} dims "
          f"(pooled {[os.path.basename(p) for p in existing]})")
    return idx, X


def build(gp, model_names, batch_mode="cell_type"):
    """Assemble the AnnData scGraph scores: .X = log-transformable counts, .obsm = embeddings.

    Returns ``(adata, seed_groups)`` where ``seed_groups`` maps each seeded Tripso model to
    the list of its per-seed obsm labels (for averaging in ``aggregate_seeds``).
    """
    loaded = {}        # obsm label -> (idx, X)
    seed_groups = {}   # model name -> [obsm labels] that actually loaded
    for name in model_names:
        if name in SEEDED_MODELS:
            run_dir, output_sub = SEEDED_MODELS[name]
            labels = []
            for s in available_seeds(run_dir, output_sub):
                r = load_model(name, gp,
                               paths=_ablation_seed_paths(run_dir, s, output_sub))
                if r is not None:
                    lab = f"{name}__seed{s}"
                    loaded[lab] = r
                    labels.append(lab)
            if labels:
                seed_groups[name] = labels
                print(f"  [seeds] {name}: scoring {len(labels)} seed(s) independently -> {labels}")
        else:
            r = load_model(name, gp)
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
    if batch_mode == "fine":
        # cell_type and Batch_info both come from Jiang.h5ad obs (retained on adata.obs).
        if "Batch_info" not in adata.obs.columns:
            raise RuntimeError(
                f"--batch-mode fine needs obs['Batch_info'] in {EXPR_H5AD} "
                f"(have: {list(adata.obs.columns)})")
        adata.obs[BATCH_FINE_KEY] = (
            adata.obs[BATCH_KEY].astype(str) + "_"
            + adata.obs["Batch_info"].astype(str))
    print(f"--- GP {gp} summary ---")
    print(f"  {LABEL_KEY}: {adata.obs[LABEL_KEY].nunique()} classes")
    print(f"  {BATCH_KEY}: {dict(adata.obs[BATCH_KEY].value_counts())}")
    if batch_mode == "fine":
        print(f"  {BATCH_FINE_KEY}: {adata.obs[BATCH_FINE_KEY].nunique()} "
              f"cell_type x Batch_info groups")
    print(f"  embeddings: {list(adata.obsm)}")
    return adata, seed_groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=GPS,
                    help="Gene programme(s). Default: LSB_JOBINDEX, else both.")
    ap.add_argument("--models", nargs="+", default=list(MODEL_PATHS),
                    choices=list(MODEL_PATHS), help="Models to score.")
    ap.add_argument("--batch-mode", choices=["cell_type", "fine"], default="cell_type",
                    help="Batch covariate for the reference graph. 'cell_type' (default, "
                         "6 cell lines) or 'fine' = cell_type x Batch_info (11-12 batches; "
                         "controls Batch_info technical structure). 'fine' writes "
                         "*_fine_batch.csv so the cell_type results are not clobbered.")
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
        gps = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        gps = [GPS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        gps = GPS

    batch_key = BATCH_FINE_KEY if args.batch_mode == "fine" else BATCH_KEY
    suffix = ("_fine_batch" if args.batch_mode == "fine" else "") \
        + ("_scaled" if args.scale_reference else "")

    for gp in gps:
        print("=" * 72)
        print(f"=== Jiang scGraph | GP={gp} | batch={batch_key} label={LABEL_KEY} ===")
        print("=" * 72)
        adata, seed_groups = build(gp, args.models, args.batch_mode)

        sg = scGraph(
            adata=adata,
            batch_key=batch_key,
            label_key=LABEL_KEY,
            trim_rate=args.trim_rate,
            thres_batch=args.thres_batch,
            thres_celltype=args.thres_celltype,
            log_transform=True,     # Jiang.h5ad stores raw counts
            gp_genes=None if args.hvg_reference else load_gp_genes(gp),
            scale_reference=args.scale_reference,
        )
        results = sg.main(_obsm_list=list(adata.obsm))
        results = aggregate_seeds(results, seed_groups)

        out = os.path.join(HERE, f"scgraph_results_jiang_{gp}{suffix}.csv")
        results.to_csv(out)
        sg.concensus_df_pca.to_csv(
            os.path.join(HERE, f"scgraph_consensus_jiang_{gp}{suffix}.csv"))
        print(f"\nSaved -> {out}")
        print(results.sort_values("Rank-PCA", ascending=False).to_string())
        del adata, sg

    print("\nFinished scgraph (Jiang)")


if __name__ == "__main__":
    sys.exit(main())
