"""scGraph benchmark on the Tahoe drug-screen dataset (CPU).

One run per gene programme -- each is a *per-GP cell subset*, not one combined run. For
GP ``g`` the subset is ``(drug == 'DMSO_TF') | moa_fine.isin(GP_MOAS[g])``, the label is
the compound identity ``drug`` (DMSO_TF included, so ``n_drugs + 1`` classes) and the
batch covariate is ``cell_line`` (50 cell lines):

    LSB_JOBINDEX  GP                       moa_fine kept                                      drugs  labels
    1             G2M_checkpoint           CDK inhibitor                                       5      6
    2             MAPK                     MEK inhibitor                                       5      6
    3             UPR                      Proteasome inhibitor, Protein synthesis inhibitor    9      10
    4             epigenetic_modification  HDAC inhibitor, DNA methyltransferase inhibitor      8      9

For the first three GPs ``GP_MOAS`` is a deliberate **restriction** of
``eval_linear_layer.py``'s ``GP_TO_MOAS``. That map also sends ``Microtubule inhibitor ->
G2M_checkpoint`` and ``Other MAPK inhibitor`` / ``RAF inhibitor -> MAPK``; those are excluded
here because this benchmark is scoped to the CDK / MEK / proteasome / protein-synthesis
inhibitors. ``epigenetic_modification`` is *not* restricted -- HDAC and DNA
methyltransferase inhibitors are the only two MoAs ``GP_TO_MOAS`` sends to it.

Only the ``test_set`` split is scored: ``runs/{scgpt_gp,state_gp,tahoe_from_tuto}`` have
no ``train_set`` (unlike Jiang, where both splits are pooled), so there is no split to
pool over. Verified test_set composition: 377,218 cells, 50 cell lines, 148 drugs
overall; DMSO_TF 22,009; CDK inhibitor 9,545 (5 drugs); MEK inhibitor 15,643 (5 drugs);
Proteasome inhibitor 4,916 (3 drugs); Protein synthesis inhibitor 11,762 (6 drugs);
HDAC inhibitor 9,117 (4 drugs); DNA methyltransferase inhibitor 7,594 (4 drugs).

Expression comes from ``tahoe_subset_moa147_dmso_10pct.h5ad`` -- 3,772,166 x **62,710**, raw
integer counts, so ``log_transform=True``. The *full transcriptome* is used on purpose rather
than ``tahoe_gp_genes.h5ad`` (same cells, same row order, but only the 5,394-gene union over
all 17 GPs): library size is a whole-cell property, and the GP-union sum is roughly a third of
the true one (median 410 vs 1,312 counts/cell), so normalising within that union would distort
per-cell scale factors. ``normalize_per_cell`` sees all 62,710 genes and only afterwards is
the matrix restricted to the GP's genes for the PCA.

Its ``var_names`` are numeric IDs, so ``build()`` swaps in ``var['gene_symbol']`` (verified
unique, 62,710/62,710) for the gpdb match. All 377,218 test_set cells are present despite the
"dmso_10pct" name -- the embeddings were generated from this same subset -- so nothing is
lost. The reference graph is built from **that GP's genes**, read from ``../../gpdb_tahoe.csv``
(199/200 G2M, 192/200 MAPK, 113/113 UPR matched), not from an HVG selection. The
``epigenetic_modification`` column is the one GP whose gpdb entry carries duplicates -- 158
rows collapsing to 106 unique symbols (all 106 present in ``var['gene_symbol']``), because it
is a union of two blocks: histones + DNMTs, and the NuRD/CoREST corepressor complex. Still far
above ``n_comps=10``, but half the size of the 200-gene G2M/MAPK sets, so its
delta-vs-null magnitudes are not directly comparable with theirs. Pass
``--hvg-reference`` to build the reference from HVGs instead (results under ``from_hvg/``). The h5ad is read
backed and subset with ascending positional indices -- 3.77M cells are never materialised.

Gene-embedding arms are discovered, not listed
----------------------------------------------
Everything under ``../../runs_gene_emb/`` is registered automatically: one entry per
(run directory, seed) as ``Tripso_{tag}_{frozen|train}__seed{N}``, so a newly trained arm
or seed enters the benchmark with no edit here (see ``_gene_emb_paths``). The seed stays in
the label rather than being averaged at load time, because the downstream side pools it:
``strip_seed`` in scgraph_null_core.py / plot_scgraph_null.py collapses an arm's seeds to
one bar whose height is the seed mean, with one dot per seed. ``check_complete`` prints
which discovered entries have embeddings and which are still only a training directory.

Completeness gate
-----------------
By default the script **raises** if any of the five *required* models -- the baseline set
Tripso, Geneformer, scGPT, STATE, Tahoe_70M -- has no embedding directory, listing which.
This is what stops an accidental 4-method run: every Tahoe scGraph number is meant to carry
the full 5-method comparison. The discovered ``runs_gene_emb/`` arms are exempt
(``OPTIONAL_MODELS``): a grid that is still filling in is reported and skipped, never a
hard error. ``--allow-missing`` downgrades the gate to a warning-and-skip for the required
set too. The gate checks the whole registry regardless of ``--models``, so narrowing
``--models`` also needs ``--allow-missing``. It runs before any embedding or expression data
is touched.

Usage:
    python run_scgraph_tahoe.py --gp UPR
    python run_scgraph_tahoe.py                          # all 4 GPs, or LSB_JOBINDEX picks one
    python run_scgraph_tahoe.py --gp MAPK --allow-missing --models Tripso STATE

Output:
    scgraph_results_tahoe_<GP>.csv        per-embedding Rank-PCA / Corr-PCA / Corr-Weighted
    scgraph_consensus_tahoe_<GP>.csv      the expression-space consensus class graph
"""

import argparse
import json
import os
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd
from datasets import concatenate_datasets, load_from_disk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../shared/scgraph')))  # shared scGraph cores
from scgraph_core import scGraph

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(HERE)                      # .../tahoe/evaluation_metrics
TAHOE_ROOT = os.path.dirname(EVAL_DIR)                # .../tahoe
TAHOE_RUNS = os.path.join(TAHOE_ROOT, "runs")

# Full-transcriptome expression (62,710 genes), raw counts -> the scGraph reference graph.
# Normalisation must see every gene; the GP-gene h5ad would give a truncated library size.
EXPR_H5AD = (
    "/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/"
    "tahoe_subset_moa147_dmso_10pct.h5ad"
)
# var_names in that file are numeric IDs; the gene symbols the gpdb uses live here.
GENE_SYMBOL_COL = "gene_symbol"

# GP -> gene set for the reference graph. One column per GP, gene symbols, NaN-padded.
GPDB_CSV = os.path.join(TAHOE_ROOT, "gpdb_tahoe.csv")

SPLITS = ["test_set"]           # runs/* have no train_set
GPS = ["G2M_checkpoint", "MAPK", "UPR",     # also the name of the per-cell embedding column
       "epigenetic_modification"]           # append only: LSB_JOBINDEX indexes this list
BATCH_KEY = "cell_line"
LABEL_KEY = "drug"
CONTROL_DRUG = "DMSO_TF"
OBS_COLS = ["idx", "drug", "cell_line", "moa_fine"]

# GP -> moa_fine classes kept, a restriction of eval_linear_layer.py's GP_TO_MOAS
# (see the module docstring for what is deliberately left out).
GP_MOAS = {
    "G2M_checkpoint": ["CDK inhibitor"],
    "MAPK": ["MEK inhibitor"],
    "UPR": ["Proteasome inhibitor", "Protein synthesis inhibitor"],
    # Not a restriction: these are the only two MoAs GP_TO_MOAS sends here.
    "epigenetic_modification": ["HDAC inhibitor", "DNA methyltransferase inhibitor"],
}

# Verified test_set composition. Mismatches are raised rather than silently scored.
EXPECTED = {
    "G2M_checkpoint": {"n_drugs": 5, "n_labels": 6, "n_cells": 22009 + 9545},
    "MAPK": {"n_drugs": 5, "n_labels": 6, "n_cells": 22009 + 15643},
    "UPR": {"n_drugs": 9, "n_labels": 10, "n_cells": 22009 + 4916 + 11762},
    "epigenetic_modification": {"n_drugs": 8, "n_labels": 9,
                                "n_cells": 22009 + 9117 + 7594},
}
EXPECTED_N_BATCHES = 50         # cell lines


def is_complete_split(path):
    """True if ``path`` is a fully written HuggingFace dataset directory.

    ``os.path.isdir`` is not enough: an embedding job still running has already created the
    split directory. state.json appears early and lists the shards, so the test that
    distinguishes finished from in-flight is whether every shard it names exists. A
    half-written split is treated as absent rather than loaded and scored.
    """
    state = os.path.join(path, "state.json")
    if not os.path.isfile(state):
        return False
    try:
        with open(state) as fh:
            shards = [f["filename"] for f in json.load(fh).get("_data_files", [])]
    except (OSError, ValueError, KeyError):
        return False
    return bool(shards) and all(os.path.isfile(os.path.join(path, s)) for s in shards)


def _emb_paths(*parts):
    return [os.path.join(TAHOE_ROOT, *parts, "embeddings", split) for split in SPLITS]


# --- Tripso freeze grid -----------------------------------------------------------------
# Each gene-embedding initialisation is trained twice at full-dim Base (gp_latent_size =
# hidden_size): with the pretrained word embeddings FROZEN (run dir
# ``runs_gene_emb/{emb}_h{hidden}``) and TRAINABLE (``..._update_emb``). See
# ``job_scripts/submit_freeze_grid.sh``. The labels carry the arm explicitly, matching
# the Jiang and endometrium benchmarks, so a figure combining datasets compares like with
# like.
#
# Seeds: the trainable arms have seeds 0/1/2, the frozen arms seed 0 only, and every run
# lives under a seed_{N} level. Each (arm, seed) is registered separately, so scgraph scores
# a seed as soon as its embeddings appear and the seed spread stays visible in the per-GP
# CSVs rather than being averaged away here. Only the model seed varies: data_seed and the
# gpEval split seed are 0 for all of them, so every seed is scored against the same test set.
#
# The suffix is ``__seed{N}``, the convention the null pipeline parses (``strip_seed`` in
# scgraph_null_core.py / plot_scgraph_null.py pools a model's seeds by stripping exactly
# this suffix). The seed-0 row is e.g. ``Tripso_GF_train__seed0``, so a notebook filtering
# on arm names needs the same strip.
# The registry is discovered from whatever ``runs_gene_emb/`` contains rather than listed
# by hand, so a new arm or seed is picked up as soon as it is trained and cannot be
# silently absent from the figures.
GENE_EMB_DIR = os.path.join(TAHOE_ROOT, "runs_gene_emb")

# Gene-embedding initialisation (the ``{emb}`` in the run-dir name ``{emb}_h{hidden}``) ->
# the short tag used in the plot labels. geneformer / state_learned are the two entries in
# train_tripso_with_gene_emb.py's EMB_MAP, i.e. everything --emb_name accepts on tahoe.
# ``random`` has no tahoe run; it is listed so that a random-init arm would get the
# repo-wide ``Tripso_Random`` name (perturbseq/scfm/.../run_scgraph_jiang.py maps
# Tripso_Random -> random_h512, the endometrium copy -> random) rather than a tahoe-only
# spelling, which is what the cross-dataset figures join on. An unlisted initialisation
# falls back to its own directory name, so discovery never drops a run that is missing
# from this dict -- add an entry only to shorten a long label or to match a cross-dataset
# name.
EMB_TAGS = {
    "geneformer": "GF",
    "state_learned": "S",
    "random": "Random",
}

# Which output head to score. train_tripso_with_gene_emb.py writes output_base (full-dim
# Base, gp_latent_size == hidden_size) and output_global side by side; all tahoe scgraph
# results use output_base, so changing this would break comparability with them.
GENE_EMB_OUTPUT = "output_base"

_HIDDEN_RE = re.compile(r"_h\d+$")


def gene_emb_label(run_dir):
    """``geneformer_h512_update_emb`` -> ``Tripso_GF_train``; ``..._h512`` -> ``Tripso_GF_frozen``.

    The arm is read off the ``_update_emb`` suffix (trainable word embeddings) and the
    ``_h{hidden}`` size marker is dropped: the grid is full-dim Base throughout, so the
    hidden size is a property of the initialisation, not a separate condition, and carrying
    it would make the labels differ between the 512-d Geneformer and 2048-d STATE arms of
    the same comparison.
    """
    arm = "train" if run_dir.endswith("_update_emb") else "frozen"
    emb = run_dir[: -len("_update_emb")] if arm == "train" else run_dir
    emb = _HIDDEN_RE.sub("", emb)
    return f"Tripso_{EMB_TAGS.get(emb, emb)}_{arm}"


# Output heads a tripso run can write that this registry does NOT read. GENE_EMB_OUTPUT is a
# single hardcoded head, so any other one would be dropped in silence -- and silence here is
# indistinguishable from "that head was never trained". The jiang runner registers both of
# these explicitly (Tripso_S* <- output_global, Tripso_GF_frozen_mean <- output_base_gpmean),
# so if they start appearing for Tahoe the fix is to register them, not to widen this warning.
_UNREGISTERED_HEADS = ("output_global", "output_base_gpmean")


def _warn_unregistered_heads(run_path, seed_entry):
    """Report any output head present on disk that GENE_EMB_OUTPUT does not pick up."""
    for head in _UNREGISTERED_HEADS:
        if head == GENE_EMB_OUTPUT:
            continue
        if os.path.isdir(os.path.join(run_path, seed_entry, head)):
            print(f"  [warn] {os.path.basename(run_path)}/{seed_entry}: {head}/ exists but "
                  f"only {GENE_EMB_OUTPUT}/ is registered -- NOT scored. Add it to "
                  f"MODEL_PATHS if it should be (see GENE_EMB_OUTPUT).")


def _seed_dirs(run_path):
    """[(seed, path-relative-parts)] for one run dir, seeded layout first.

    The expected layout is ``runs_gene_emb/{run}/seed_{N}/{output}/embeddings/``. A run
    with a flat ``{run}/{output}/`` (no seed_N level; job_scripts/migrate_runs_to_seed_layout.sh
    moves it under seed_0) is registered as seed 0 with a warning -- silently labelling it
    seed 0 would let a flat run and a real seed_0 collide, and dropping it would hide a
    trained arm from the figure.
    """
    seeds = []
    for entry in sorted(os.listdir(run_path)):
        m = re.fullmatch(r"seed_(\d+)", entry)
        if m and os.path.isdir(os.path.join(run_path, entry, GENE_EMB_OUTPUT)):
            seeds.append((int(m.group(1)), (entry, GENE_EMB_OUTPUT)))
            _warn_unregistered_heads(run_path, entry)
    if seeds:
        return sorted(seeds)
    if os.path.isdir(os.path.join(run_path, GENE_EMB_OUTPUT)):
        print(f"  [warn] {os.path.basename(run_path)}: pre-migration flat layout "
              f"({GENE_EMB_OUTPUT}/ with no seed_N level); registering it as seed 0. "
              f"Run job_scripts/migrate_runs_to_seed_layout.sh.")
        return [(0, (GENE_EMB_OUTPUT,))]
    return []


def _gene_emb_paths():
    """label -> embedding split paths for EVERY (run, seed) present under runs_gene_emb/.

    Each (arm, seed) is a separate registry entry carrying the repo-wide ``__seed{N}``
    suffix, so a seed is scored the moment its embeddings appear and the seed spread stays
    visible in the per-GP CSVs instead of being averaged away here. ``strip_seed`` in
    scgraph_null_core.py / plot_scgraph_null.py pools them again at summary and plot time --
    bar height is the seed mean, one dot per seed. Only the model seed varies across a
    label's seeds: data_seed and the gpEval split seed are 0 for all of them, so every seed
    is scored against the same test set.
    """
    if not os.path.isdir(GENE_EMB_DIR):
        print(f"  [warn] no runs_gene_emb/ at {GENE_EMB_DIR}; no gene-emb arms registered")
        return {}
    out = {}
    for run_dir in sorted(os.listdir(GENE_EMB_DIR)):
        run_path = os.path.join(GENE_EMB_DIR, run_dir)
        if not os.path.isdir(run_path) or run_dir.startswith((".", "_")):
            continue
        label = gene_emb_label(run_dir)
        for seed, parts in _seed_dirs(run_path):
            key = f"{label}__seed{seed}"
            if key in out:
                raise RuntimeError(
                    f"runs_gene_emb/: {run_dir} maps to {key}, already claimed by another "
                    f"run directory. Two run dirs reduce to the same (arm, seed) label -- "
                    f"give one a distinct EMB_TAGS entry."
                )
            out[key] = _emb_paths("runs_gene_emb", run_dir, *parts)
    return out


# Display label -> embedding split paths. `Geneformer` is a live registry entry on purpose
# (not commented out) so it activates the moment the embeddings appear -- do not remove it
# to unblock a run, use --allow-missing.
GENE_EMB_PATHS = _gene_emb_paths()

# The ``_fullgex`` suffix means the extraction read the FULL-TRANSCRIPTOME expression file
# (tahoe_subset_moa147_dmso_10pct.h5ad, 62,710 genes) rather than the 5,394-gene GP-union
# tahoe_gp_genes.h5ad. That matters because library size is a whole-cell property and these
# models emit contextual per-gene embeddings, so a cell truncated to GP genes changes every
# embedding, not just its scale -- the same reason this runner reads the full file.
# scGPT / STATE / Tahoe_70M each have both variants on disk and the _fullgex one is the
# correct choice; scFoundation has only the plain dir because submit_scfoundation.sh reads
# the full-transcriptome file, so runs/scfoundation_gp IS the fullgex extraction and there
# is no scfoundation_gp_fullgex. All four are therefore on the same input. (Geneformer is a
# different mechanism -- an average of Geneformer *gene* embeddings per GP via tripso's
# datamodule -- and takes no expression-magnitude input.)
#
# NB gene_shuffle_analysis/scgraph/run_scgraph_shuffle.py points at the PLAIN
# runs/scgpt_gp, state_gp, tahoe_from_tuto, so the two trees score different embedding runs
# under the same method names. That difference is deliberate.
MODEL_PATHS = {
    "Tripso": _emb_paths("TAHOE_global_model"),
    **GENE_EMB_PATHS,
    "Geneformer": _emb_paths("runs", "geneformer"),
    # Same checkpoint as "Geneformer", but over Geneformer's NATIVE full-transcriptome rank
    # encoding. "Geneformer" reads the tripso GPTokenizer dataset, whose rank encoding is
    # filtered down to gpdb-or-HVG genes -- the TOKEN-axis counterpart of the GP-union
    # truncation the *_fullgex runs avoid on the expression axis. See baselines/gpmean/.
    "Geneformer_native": _emb_paths("runs", "geneformer_gp"),
    # Second native checkpoint: Geneformer-V2-104M (12L, 768-d) over the SAME native
    # tokenization as Geneformer_native (gf-12L-95M-i4096, 12L, 512-d) -- both are V2, so
    # the rank encodings are identical and only the weights differ.
    "Geneformer_104M": _emb_paths("runs", "geneformer_104m"),
    "scGPT": _emb_paths("runs", "scgpt_gp_fullgex"),
    "STATE": _emb_paths("runs", "state_gp_fullgex"),
    "Tahoe_70M": _emb_paths("runs", "tahoe_from_tuto_fullgex"),
    "scFoundation": _emb_paths("runs", "scfoundation_gp"),
}

# The completeness gate guarantees the *baseline comparison* is whole -- every Tahoe number
# must carry the full method set. The gene-emb arms are a different thing: they are discovered
# from disk as soon as a run directory exists, i.e. while the arm is still training and long
# before generate_embeddings_tahoe.py has run for it, and a grid that is still filling in must
# not block a run of the models that are ready. They are therefore reported-but-optional; the
# strict gate still applies to everything else, including "Geneformer_native"
# (runs/geneformer_gp/) and "Geneformer_104M" (runs/geneformer_104m/), whose test_set
# embeddings cover the same 377,218 cells.
OPTIONAL_MODELS = set(GENE_EMB_PATHS)


def strip_seed_label(label):
    """``Tripso_GF_train__seed2`` -> ``Tripso_GF_train`` (same rule as the null/plot side)."""
    return re.sub(r"__seed\d+$", "", label)


def describe_gene_emb_registry():
    """Print what discovery found, split by whether the embeddings are actually on disk.

    A run directory exists from the first training step, so "discovered" is not "scoreable".
    Printing both lists is how a half-finished grid stays visible: an arm whose training
    finished but whose generate_embeddings_tahoe.py has not run reads as trained-but-unscored
    instead of just being silently absent from the figure.
    """
    ready, pending = [], []
    for label, paths in GENE_EMB_PATHS.items():
        (ready if any(is_complete_split(p) for p in paths) else pending).append(label)
    n_arms = len({strip_seed_label(x) for x in GENE_EMB_PATHS})
    print(f"runs_gene_emb/: discovered {len(GENE_EMB_PATHS)} (arm, seed) entries "
          f"over {n_arms} arms")
    print(f"  embeddings ready, will be scored ({len(ready)}): {ready}")
    if pending:
        print(f"  no complete test_set embeddings yet, skipped ({len(pending)}): {pending}")
        print("  -> generate those (job_scripts/submit_freeze_grid.sh) before quoting "
              "seed means for their arms")
    for arm in sorted({strip_seed_label(x) for x in ready}):
        seeds = sorted(int(l.rsplit("seed", 1)[1]) for l in ready
                       if strip_seed_label(l) == arm)
        print(f"  {arm}: seeds {seeds}  (bar = mean of {len(seeds)}, one dot per seed)")
    return ready, pending


def check_complete(allow_missing):
    """Fail before touching any data unless every REQUIRED model has embeddings."""
    missing = {
        name: paths for name, paths in MODEL_PATHS.items()
        if not any(is_complete_split(p) for p in paths)
    }
    required_missing = {n: p for n, p in missing.items() if n not in OPTIONAL_MODELS}

    # The gene-emb arms get their own report rather than a bare "missing" list: discovery
    # registers a run from its first training step, so which (arm, seed) entries actually
    # have embeddings is the thing worth printing before a multi-hour run.
    describe_gene_emb_registry()
    if not required_missing:
        present = [n for n in MODEL_PATHS if n not in missing]
        print(f"completeness gate: all required models present -> {present}")
        return

    listing = "\n".join(f"    {name} -> {paths[0]}" for name, paths in required_missing.items())
    required = [n for n in MODEL_PATHS if n not in OPTIONAL_MODELS]
    msg = (
        f"Incomplete model set: {len(required_missing)} of {len(required)} required models "
        f"have no complete embedding directory:\n{listing}\n"
        f"Every Tahoe scGraph number must carry the full {len(required)}-method set "
        f"{required}. Generate the missing embeddings and re-run, or pass "
        f"--allow-missing to score only the available methods (a partial table that is "
        f"not comparable with the other benchmarks)."
    )
    if not allow_missing:
        raise RuntimeError(msg)
    print(f"WARNING: {msg}")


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


def load_model(name, gp):
    """Return (idx array, embedding matrix, obs frame) for one model, subset to DMSO + GP MoAs.

    The obs frame carries drug / cell_line / moa_fine from the *embeddings*, not from the
    expression h5ad. The embeddings are the source of truth here -- they are what the subset
    masks are computed on -- and the expression file's obs schema varies (the
    full-transcriptome h5ad has ``cell_line_id`` where tahoe_gp_genes.h5ad has ``cell_line``).
    """
    existing = [p for p in MODEL_PATHS[name] if is_complete_split(p)]
    if not existing:
        print(f"  [skip] {name}: no embedding split found under {MODEL_PATHS[name][0]}")
        return None

    parts = [load_from_disk(p) for p in existing]
    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    if gp not in ds.column_names:
        print(f"  [skip] {name}: no '{gp}' column")
        return None

    obs = ds.select_columns([c for c in OBS_COLS if c in ds.column_names]).to_pandas()
    relevant = (
        (obs["drug"].astype(str) == CONTROL_DRUG)
        | obs["moa_fine"].astype(str).isin(GP_MOAS[gp])
    )
    keep = np.where(relevant.to_numpy())[0]
    if keep.size == 0:
        print(f"  [skip] {name}: no cells with drug == {CONTROL_DRUG} or "
              f"moa_fine in {GP_MOAS[gp]}")
        return None

    # Subset before materialising the embedding -- STATE is 2048-d over 377k cells.
    X = np.asarray(ds.select(keep).with_format("numpy")[gp], dtype=np.float32)
    idx = obs["idx"].astype(str).to_numpy()[keep]
    meta = pd.DataFrame(
        {c: obs[c].astype(str).to_numpy()[keep] for c in (LABEL_KEY, BATCH_KEY, "moa_fine")},
        index=idx,
    )
    print(f"  [ok]   {name}: {X.shape[0]} cells x {X.shape[1]} dims "
          f"(splits {[os.path.basename(p) for p in existing]})")
    return idx, X, meta


def build(gp, model_names):
    """Assemble the AnnData scGraph scores: .X = log-transformable counts, .obsm = embeddings."""
    loaded = {}
    for name in model_names:
        r = load_model(name, gp)
        if r is not None:
            loaded[name] = r
    if not loaded:
        raise RuntimeError(f"No embeddings could be loaded for GP {gp}.")

    common = None
    for idx, _, _ in loaded.values():
        s = set(idx)
        common = s if common is None else (common & s)
    print(f"cells common to all {len(loaded)} models: {len(common)}")
    if not common:
        raise RuntimeError("No cells common to every model.")

    # Read the expression matrix in on-disk order (backed CSR wants ascending indices),
    # then align every embedding onto the resulting obs_names. obs_names == obs['idx'].
    expr = ad.read_h5ad(EXPR_H5AD, backed="r")
    pos = expr.obs_names.astype(str).get_indexer(sorted(common))
    if (pos < 0).any():
        missing = int((pos < 0).sum())
        raise RuntimeError(f"{missing} embedding idx values absent from {EXPR_H5AD}")
    adata = expr[np.sort(pos)].to_memory()
    del expr
    adata.obs_names = adata.obs_names.astype(str)
    adata.X = adata.X.astype(np.float32)

    # var_names are numeric IDs in this h5ad; the gpdb is written in gene symbols.
    if GENE_SYMBOL_COL in adata.var.columns:
        sym = adata.var[GENE_SYMBOL_COL].astype(str)
        if not sym.is_unique:
            raise RuntimeError(
                f"var['{GENE_SYMBOL_COL}'] is not unique ({sym.nunique()} of {len(sym)}); "
                "deduplicate before using it as var_names."
            )
        adata.var_names = pd.Index(sym)
    else:
        raise RuntimeError(
            f"{EXPR_H5AD} has no var['{GENE_SYMBOL_COL}'] column, so the gpdb gene symbols "
            f"cannot be matched against var_names {list(adata.var_names[:3])}."
        )

    print(f"expression: {adata.shape[0]} cells x {adata.shape[1]} genes "
          f"(raw counts, full transcriptome; normalisation sees every gene)")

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

    # Label / batch / MoA come from the embedding obs, aligned on obs_names -- see
    # load_model. The expression h5ad's own obs is not used for these.
    for col in (LABEL_KEY, BATCH_KEY, "moa_fine"):
        adata.obs[col] = meta[col].to_numpy()

    if nan_any.any():
        print(f"dropping {int(nan_any.sum())} cells with NaN in some embedding")
        adata = adata[~nan_any].copy()

    adata.obs[LABEL_KEY] = adata.obs[LABEL_KEY].astype(str)
    adata.obs[BATCH_KEY] = adata.obs[BATCH_KEY].astype(str)
    adata.obs["moa_fine"] = adata.obs["moa_fine"].astype(str)
    print(f"--- GP {gp} summary ---")
    print(f"  {LABEL_KEY}: {adata.obs[LABEL_KEY].nunique()} classes")
    print(f"  moa_fine: {dict(adata.obs['moa_fine'].value_counts())}")
    print(f"  {BATCH_KEY}: {adata.obs[BATCH_KEY].nunique()} batches")
    print(f"  embeddings: {list(adata.obsm)}")
    check_spec(gp, adata)
    return adata


def check_spec(gp, adata):
    """Loudly reject a subset that disagrees with the verified test_set composition."""
    exp = EXPECTED[gp]
    labels = set(adata.obs[LABEL_KEY].unique())
    n_labels = len(labels)
    n_drugs = len(labels - {CONTROL_DRUG})
    n_batches = adata.obs[BATCH_KEY].nunique()

    if CONTROL_DRUG not in labels:
        raise RuntimeError(
            f"GP {gp}: control {CONTROL_DRUG!r} absent from the subset -- the "
            f"drug/moa_fine columns do not look like the verified Tahoe test_set."
        )
    bad = []
    if n_labels != exp["n_labels"] or n_drugs != exp["n_drugs"]:
        bad.append(f"{n_labels} label classes / {n_drugs} drugs, expected "
                   f"{exp['n_labels']} / {exp['n_drugs']} (labels: {sorted(labels)})")
    if n_batches != EXPECTED_N_BATCHES:
        bad.append(f"{n_batches} {BATCH_KEY} batches, expected {EXPECTED_N_BATCHES}")
    if bad:
        raise RuntimeError(
            f"GP {gp}: subset contradicts the verified spec -- " + "; ".join(bad)
        )
    if adata.n_obs != exp["n_cells"]:
        print(f"  WARNING: {adata.n_obs} cells, expected {exp['n_cells']} "
              f"(NaN/idx-intersection drops can account for a small deficit)")
    print(f"  spec check ok: {n_labels} labels, {n_drugs} drugs, {n_batches} batches")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gp", nargs="+", default=None, choices=GPS,
                    help="Gene programme(s). Default: LSB_JOBINDEX, else all of them.")
    ap.add_argument("--models", nargs="+", default=list(MODEL_PATHS),
                    choices=list(MODEL_PATHS), help="Models to score.")
    ap.add_argument("--allow-missing", action="store_true",
                    help="Downgrade the completeness gate to a warning and score only "
                         "the models whose embeddings exist (partial table).")
    ap.add_argument("--trim-rate", type=float, default=0.05)
    ap.add_argument("--thres-batch", type=int, default=100)
    ap.add_argument("--thres-celltype", type=int, default=10)
    ap.add_argument("--hvg-reference", action="store_true",
                    help="Build the reference graph from HVG(1000) over all 5,394 GP-union "
                         "genes instead of this GP's genes (the upstream scGraph "
                         "behaviour).")
    ap.add_argument("--scale-reference", action="store_true",
                    help="Z-score each reference gene (unit variance, clipped at 10) before "
                         "the per-batch PCA, so the reference class graph weights all GP "
                         "genes evenly instead of being driven by its highest-variance "
                         "members. Writes *_scaled.csv so the unscaled results are kept.")
    args = ap.parse_args()

    # Before any data is read: refuse a partial method set unless asked to allow it.
    check_complete(args.allow_missing)

    if args.gp:
        gps = args.gp
    elif os.environ.get("LSB_JOBINDEX", "0") not in ("", "0"):
        gps = [GPS[int(os.environ["LSB_JOBINDEX"]) - 1]]
    else:
        gps = GPS

    for gp in gps:
        print("=" * 72)
        print(f"=== Tahoe scGraph | GP={gp} | batch={BATCH_KEY} label={LABEL_KEY} ===")
        print(f"=== subset: drug == {CONTROL_DRUG} or moa_fine in {GP_MOAS[gp]} ===")
        print("=" * 72)
        adata = build(gp, args.models)

        sg = scGraph(
            adata=adata,
            batch_key=BATCH_KEY,
            label_key=LABEL_KEY,
            trim_rate=args.trim_rate,
            thres_batch=args.thres_batch,
            thres_celltype=args.thres_celltype,
            log_transform=True,     # the expression h5ad stores raw counts
            gp_genes=None if args.hvg_reference else load_gp_genes(gp),
            scale_reference=args.scale_reference,
        )
        results = sg.main(_obsm_list=list(adata.obsm))

        suffix = "_scaled" if args.scale_reference else ""
        out = os.path.join(HERE, f"scgraph_results_tahoe_{gp}{suffix}.csv")
        results.to_csv(out)
        sg.concensus_df_pca.to_csv(os.path.join(HERE, f"scgraph_consensus_tahoe_{gp}{suffix}.csv"))
        print(f"\nSaved -> {out}")
        print(results.sort_values("Rank-PCA", ascending=False).to_string())
        del adata, sg

    print("\nFinished scgraph (Tahoe)")


if __name__ == "__main__":
    sys.exit(main())
