"""Seeded linear probing of GP representations: tripso gene-embedding arms vs baselines.

Multi-seed linear probing (the single-seed, all-GP, two-task version is
``eval_linear_layer.py``). It asks:

    for MAPK, G2M_checkpoint and UPR, how well does each method's GP representation
    linearly separate the drugs that act on that program — across 3 seeds, for both
    tripso gene-embedding arms?

Setup
-----
* **Seeds.** One run per (method, seed) for seeds 0/1/2. Model seed only: every run is
  embedded from the seed-0 canonical split (``gpEval(seed=0)``), so all seeds score the
  same cells.
* **Tripso arms.** ``runs_gene_emb/{geneformer_h512,state_learned_h2048}_update_emb``
  (the arms with 3 seeds). The frozen arms are seed-0 only and are not registered by
  default.
* **Probe train split = val, not train.** Only ``geneformer_h512_update_emb/seed_0`` has
  ``train_set`` embeddings; the other runs are embedded without the train split, which
  would cost ~1.4 TB (and STATE-2048's train embed ran out of memory at 156 GB host RAM).
  ``val_set`` is the same canonical partition, disjoint from test, and the same size as
  test — ~64k cells for MAPK after subsetting, ample for a linear probe.
  Caveat: val was tripso's early-stopping monitor, so it is held out from gradients but
  not from model selection; SPECTRA is fitted on all cells and has seen both val and test.
* **MOA scope.** ``GP_MOAS`` below, not ``eval_linear_layer.GP_TO_MOAS``. ``MAPK`` is MEK
  inhibitor only and ``G2M_checkpoint`` is CDK inhibitor only, matching the 4-GP scGraph
  and moa_cosine panels. ``MAPK_all`` is the widened arm -- MEK + RAF + Other MAPK, the
  full inverse map -- matching the 17-GP scGraph run. Both are kept so the restricted and
  widened probes can be compared; ``MAPK_all`` writes to its own output directory but
  reads the ``MAPK`` feature columns via ``GP_COLUMN``.
* **moa_fine only.** The ``drug`` task is not run.

Outputs:

    evaluation_metrics_linear/linear_probing_seeds/{label}__seed{N}/{gp}/moa_fine/
        summary.json, classification_report.csv, predictions.csv, training_curves.png

Prerequisites
-------------
1. ``val_set`` embeddings for both tripso arms, all seeds (GPU)::

       SPLITS=val STAGE=embed FREEZE=false SEEDS="0 1 2" \\
           bash job_scripts/submit_freeze_grid.sh geneformer state_learned

2. EXPIMAP ``val_latent.h5ad`` for all seeds (GPU)::

       bash job_scripts/submit_expimap_extract.sh

SPECTRA needs nothing — its latent covers all cells and is split here by ``idx``.
``--list-models`` prints the registry and what is on disk without loading any data.

Usage
-----
    python eval_linear_layer_seeds.py --list-models
    python eval_linear_layer_seeds.py                            # everything
    python eval_linear_layer_seeds.py --methods Tripso_S --seeds 0
    python eval_linear_layer_seeds.py --methods Tripso_S --seeds 0 \\
        --gp_names MAPK --max-epochs 3                           # smoke test
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import scanpy as sc
from datasets import load_from_disk

import tripso


def _silence_progress_bar():
    """Stop Lightning printing a tqdm frame per batch into the LSF log.

    run_linear_probing constructs its own pl.Trainer, so `enable_progress_bar` cannot be
    passed in; it resolves `pl.Trainer` at call time, so defaulting the flag on the
    module attribute reaches it. Filtering in the job script instead would need single
    quotes, which LSF mangles inside a `bsub /bin/bash -c` body. Unfiltered, an
    eval_linear_layer.py run writes a ~365 MB log.
    """
    original = pl.Trainer

    class QuietTrainer(original):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault('enable_progress_bar', False)
            super().__init__(*args, **kwargs)

    pl.Trainer = QuietTrainer


_silence_progress_bar()

# Reuse eval_linear_layer.py's per-GP cell selection verbatim, so the only differences from
# that protocol are the seed axis, the arms, the split and the MOA scope.
from eval_linear_layer import (
    ROOT_DIR,
    GP_TO_MOAS,
    subset_dataset_to_gp,
    subset_adata_to_gp,
    subset_adata_by_idx,
)

np.random.seed(0)

OUTPUT_BASE = ROOT_DIR / "evaluation_metrics_linear" / "linear_probing_seeds"
RUNS_GENE_EMB = ROOT_DIR / "runs_gene_emb"
GLOBAL_EMB_DIR = ROOT_DIR / "TAHOE_global_model" / "embeddings"

TASK = "moa_fine"
DEFAULT_GPS = ["MAPK", "MAPK_all", "G2M_checkpoint", "UPR"]
SEEDS = [0, 1, 2]

# GP -> moa_fine classes kept. Copied from evaluation_metrics/scgraph/run_scgraph_tahoe.py
# (not imported: that module pulls in scgraph_core and scanpy machinery for a five-line
# dict). A deliberate restriction of eval_linear_layer.GP_TO_MOAS — it also maps
# `Microtubule inhibitor -> G2M_checkpoint` and `Other MAPK inhibitor` / `RAF inhibitor ->
# MAPK`, which are excluded here so the probe is scoped to the CDK / MEK / proteasome /
# protein-synthesis inhibitors, exactly as the scGraph and moa_cosine panels are.
GP_MOAS = {
    "G2M_checkpoint": ["CDK inhibitor"],
    "MAPK": ["MEK inhibitor"],
    # The widened MAPK arm: every moa_fine that maps to MAPK, i.e. the straight inverse of
    # eval_linear_layer.MOA_FINE_MAP rather than the MEK-only restriction above. This is
    # the definition the 17-GP scGraph run
    # (evaluation_metrics/scgraph/run_scgraph_null_all_tahoe_gp.py) uses, so the probe and
    # the scGraph panel describe the same cells. It is a SEPARATE key rather than a
    # redefinition of "MAPK" so the restricted and widened results are both kept and can be
    # plotted side by side -- see GP_COLUMN for how it still reads the MAPK feature columns.
    "MAPK_all": ["Other MAPK inhibitor", "MEK inhibitor", "RAF inhibitor"],
    "UPR": ["Proteasome inhibitor", "Protein synthesis inhibitor"],
}

# Output key -> the GP name used to SELECT FEATURES (the HF dataset column, or the
# var-name substring for the AnnData latents). Only aliases need an entry; anything
# absent selects on its own name. This is what lets "MAPK_all" write to its own output
# directory while still probing the MAPK representation -- there is no MAPK_all column
# anywhere, and inventing one would mean regenerating every embedding.
GP_COLUMN = {"MAPK_all": "MAPK"}

# Tripso run directory -> figure label. Only the trainable-word-embedding arms are
# registered: the frozen arms (`geneformer_h512`, `state_learned_h2048`) exist at seed 0
# only, so they have no seed axis to average over.
TRIPSO_ARMS = {
    "geneformer_h512_update_emb": "Tripso_GF",
    "state_learned_h2048_update_emb": "Tripso_S",
}
BASELINE_METHODS = ["expimap", "spectra"]


# ── Input discovery ───────────────────────────────────────────────────────────


def is_complete_split(path):
    """True when an HF split directory is fully written.

    ``isdir`` is not enough: an embedding job still running has already created the
    directory, and state.json lists the shards before they all exist. Borrowed from
    evaluation_metrics/scgraph/run_scgraph_tahoe.py.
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
        os.path.isfile(os.path.join(path, s)) for s in shards
    )


def baseline_dir(method, seed):
    """Seed 0 lives flat; seed N under seed_N. Matches eval_baselines.run_dir."""
    return ROOT_DIR / method if seed == 0 else ROOT_DIR / method / f"seed_{seed}"


def registry():
    """Every (label, seed) this script can score, with its input paths and status."""
    entries = []

    for run_dir, label in TRIPSO_ARMS.items():
        for seed in SEEDS:
            emb = RUNS_GENE_EMB / run_dir / f"seed_{seed}" / "output_base" / "embeddings"
            paths = {"val": emb / "val_set", "test": emb / "test_set"}
            missing = [s for s, p in paths.items() if not is_complete_split(str(p))]
            entries.append({
                "label": label, "seed": seed, "kind": "dataset",
                "paths": paths, "missing": missing,
            })

    for seed in SEEDS:
        d = baseline_dir("expimap", seed)
        paths = {"val": d / "val_latent.h5ad", "test": d / "test_latent.h5ad"}
        entries.append({
            "label": "expimap", "seed": seed, "kind": "expimap",
            "paths": paths,
            "missing": [s for s, p in paths.items() if not p.exists()],
        })

    for seed in SEEDS:
        p = baseline_dir("spectra", seed) / "spectra_latent.h5ad"
        entries.append({
            "label": "spectra", "seed": seed, "kind": "spectra",
            "paths": {"latent": p},
            "missing": [] if p.exists() else ["latent"],
        })

    return entries


def canonical_split_idx():
    """(train, val, test) idx sets of the canonical seed-0 partition.

    TAHOE_global_model/embeddings has no val_set, so val is taken as the complement
    over the SPECTRA latent's cells (it covers every cell). Exact: gpEval's
    random_split partitions the dataset.
    """
    train = set(load_from_disk(str(GLOBAL_EMB_DIR / "train_set"))["idx"])
    test = set(load_from_disk(str(GLOBAL_EMB_DIR / "test_set"))["idx"])
    if train & test:
        raise ValueError(f"train and test idx overlap by {len(train & test)} cells")
    return train, test


# ── Per-entry input loading ───────────────────────────────────────────────────


def load_entry(entry, spectra_cache):
    """Return (data_type, train_adata_or_ds, test_adata_or_ds) for one registry entry."""
    kind, paths = entry["kind"], entry["paths"]

    if kind == "dataset":
        return ("dataset",
                load_from_disk(str(paths["val"])),
                load_from_disk(str(paths["test"])))

    if kind == "expimap":
        return ("h5ad",
                sc.read_h5ad(str(paths["val"])),
                sc.read_h5ad(str(paths["test"])))

    if kind == "spectra":
        latent = sc.read_h5ad(str(paths["latent"]))
        train_idx, test_idx = spectra_cache["train"], spectra_cache["test"]
        all_idx = set(
            latent.obs["idx"] if "idx" in latent.obs.columns else latent.obs_names
        )
        val_idx = all_idx - train_idx - test_idx
        if len(train_idx) + len(val_idx) + len(test_idx) != len(all_idx):
            raise ValueError("train/val/test do not partition the SPECTRA latent")
        print(f"    spectra split: train {len(train_idx)}  val {len(val_idx)}  "
              f"test {len(test_idx)}  (of {len(all_idx)})")
        return ("h5ad",
                subset_adata_by_idx(latent, val_idx),
                subset_adata_by_idx(latent, test_idx))

    raise ValueError(f"unknown kind {kind!r}")


def subset_to_gp(data_type, obj, relevant_moas):
    if data_type == "dataset":
        return subset_dataset_to_gp(obj, relevant_moas)
    return subset_adata_to_gp(obj, relevant_moas)


def n_cells(data_type, obj):
    return obj.num_rows if data_type == "dataset" else obj.n_obs


# ── Main ──────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    labels = sorted({e["label"] for e in registry()})
    p.add_argument("--methods", nargs="+", default=labels, choices=labels)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--gp_names", nargs="+", default=DEFAULT_GPS)
    p.add_argument("--list-models", action="store_true",
                   help="Print the registry and what is on disk, then exit.")
    p.add_argument("--force", action="store_true",
                   help="Rerun even if summary.json already exists.")
    # Probe hyper-parameters, forwarded to tripso.run_linear_probing. Defaults match
    # eval_linear_layer.py so the two are comparable.
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0,
                   help="Probe RNG seed (val carve-out + init). Not the model seed.")
    p.add_argument("--no-class-weights", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # The restricted scope must stay a subset of the reference map, or the two figures
    # would silently be describing different cell sets.
    for gp, moas in GP_MOAS.items():
        col = GP_COLUMN.get(gp, gp)
        extra = set(moas) - set(GP_TO_MOAS.get(col, []))
        if extra:
            raise ValueError(
                f"GP_MOAS[{gp!r}] has MOAs absent from "
                f"eval_linear_layer.GP_TO_MOAS[{col!r}]: {sorted(extra)}"
            )

    entries = [e for e in registry()
               if e["label"] in args.methods and e["seed"] in args.seeds]

    if args.list_models:
        print(f"{'label':<12} {'seed':<5} {'kind':<9} status")
        for e in registry():
            status = "ready" if not e["missing"] else f"MISSING {','.join(e['missing'])}"
            print(f"{e['label']:<12} {e['seed']:<5} {e['kind']:<9} {status}")
        print(f"\nGPs: {', '.join(DEFAULT_GPS)}   task: {TASK}")
        for gp in DEFAULT_GPS:
            col = GP_COLUMN.get(gp, gp)
            alias = f"  (features: {col})" if col != gp else ""
            print(f"  {gp:<16} DMSO + {GP_MOAS.get(gp)}{alias}")
        return

    probe_kwargs = dict(
        val_size=args.val_size, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience, lr=args.lr,
        weight_decay=args.weight_decay, num_workers=args.num_workers,
        seed=args.seed, no_class_weights=args.no_class_weights,
    )

    spectra_cache = {}
    if any(e["kind"] == "spectra" and not e["missing"] for e in entries):
        train_idx, test_idx = canonical_split_idx()
        spectra_cache = {"train": train_idx, "test": test_idx}

    skipped = []
    for e in entries:
        tag = f"{e['label']}__seed{e['seed']}"
        print(f"\n=== {tag} ({e['kind']}) ===")
        if e["missing"]:
            msg = f"{tag}: missing {', '.join(e['missing'])}"
            print(f"  [SKIP] {msg}")
            skipped.append(msg)
            continue

        data_type, train_all, test_all = load_entry(e, spectra_cache)

        for gp in args.gp_names:
            relevant = GP_MOAS.get(gp)
            if not relevant:
                print(f"  [SKIP] GP {gp!r}: not in GP_MOAS")
                continue
            out = OUTPUT_BASE / tag / gp / TASK
            if (out / "summary.json").exists() and not args.force:
                print(f"  {gp}: summary.json exists — skipping (use --force)")
                continue

            gp_col = GP_COLUMN.get(gp, gp)
            train_gp = subset_to_gp(data_type, train_all, relevant)
            test_gp = subset_to_gp(data_type, test_all, relevant)
            print(f"  {gp}: DMSO + {relevant}  (features: {gp_col})  "
                  f"train(val split)={n_cells(data_type, train_gp)}  "
                  f"test={n_cells(data_type, test_gp)}")

            # AnnData latents select GP dimensions by case-insensitive substring:
            # EXPIMAP upper-cases the GP (G2M_CHECKPOINT), SPECTRA prefixes its factor
            # index (4-X-global-X-G2M_checkpoint, plus cell-line-specific factors).
            extra = {} if data_type == "dataset" else dict(
                feature_mode="gp_vars_contains")

            try:
                summary = tripso.run_linear_probing(
                    data_type=data_type,
                    gp=gp_col,
                    label_col=TASK,
                    train_path=train_gp,
                    test_path=test_gp,
                    output_dir=str(out),
                    **extra,
                    **probe_kwargs,
                )
            except (KeyError, ValueError) as err:
                # KeyError: GP / label column absent. ValueError: no vars matched.
                msg = f"{tag} / {gp}: {err}"
                print(f"  [SKIP] {msg}")
                skipped.append(msg)
                continue

            # n_features is not constant across methods, and for SPECTRA not even
            # across seeds (its factor labelling is unstable) — record it next to
            # the metric so the figure caption can carry it.
            print(f"    n_features={summary['n_features']}  "
                  f"accuracy={summary['accuracy']:.4f}  "
                  f"macro_f1={summary['macro_f1']:.4f}  "
                  f"classes={summary['classes']}")
            print(f"    -> {out}")

    print(f"\nDone. Results under {OUTPUT_BASE}/")
    if skipped:
        print(f"{len(skipped)} run(s) skipped:")
        for s in skipped:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
