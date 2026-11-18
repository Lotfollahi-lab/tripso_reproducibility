"""Logistic-regression GP probing of the EXPIMAP and SPECTRA latents, on TRIPSO's split.

Companion to ``eval_tripso_arms.py``, which does the same for the tripso arms. Together they
put every method in the endometrium F1 comparison on ONE data split -- tripso's, drawn with
``train_tripso.DATA_SEED = 0``.

Why this is a separate script from eval.py
------------------------------------------
``eval.run_evaluation`` reads HuggingFace embedding datasets, which is what tripso writes.
EXPIMAP and SPECTRA produce AnnData latents instead, so they need the ``pp_scalar`` path of
the baseline kNN evaluation script (``eval_knn.py``), reproduced here. The scoring itself is
``tripso.Evaluate.downstream.calc_eval_metrics``, the same function every other number in
the benchmark goes through, so the output CSVs are format-identical.

Logistic regression only, no kNN -- kNN on a 250k-cell train split is most of the runtime.

The two methods differ in what "the split" means
------------------------------------------------
``expimap``  TRAINED on tripso's train split (``run_expimap.py``), so it has its own
             ``train_latent.h5ad`` / ``test_latent.h5ad`` per seed and the probe just reads
             them. Its train cells are tripso's train cells; test is genuinely held out.
``spectra``  NOT retrained. SPECTRA is fitted on all 313,527 cells, so its latent already
             covers every cell and re-splitting it is exact. The latents from
             ``spectra/spectra_{1,2,3}/`` are read in place and split by tripso's idx lists.
             CAVEAT: because SPECTRA saw all cells during fitting, its "test" score is not a
             held-out score in the sense the other methods' are.

Replicate naming
----------------
Both methods are written as ``seed_{0,1,2}`` so every method has one path rule. For SPECTRA
those map to the runs ``spectra_{1,2,3}`` in order; the mapping is printed and recorded in
``sources.json`` beside the outputs, because "seed_0" is this script's name for it, not
something SPECTRA itself recorded.

Quirks of the latents
---------------------
* SPECTRA spells cell type ``cell_type``; everything else uses ``celltype``. Renamed here.
* SPECTRA's latent has no ``idx`` column -- its ``obs_names`` are the ids, so the split is
  applied on the index.
* SPECTRA has TWO factors matching "TGFb" (``9-X-global-X-TGFb`` and ``49-X-uSMCs-X-TGFb``)
  and one matching "WNT". ``calc_eval_metrics`` selects a GP's features by
  ``var.index.str.contains(gp, case=False)``, so its TGFb probe sees 2 features and its WNT
  probe sees 1. This selector is used as is, matching the baseline kNN evaluation.
* EXPIMAP's terms are upper-case (``WNT``, ``TGFB``); the selector is case-insensitive.

Tasks (identical to eval.run_evaluation, so tripso and the baselines are scored alike)
--------------------------------------------------------------------------------------
    WNT  -> cells whose celltype matches Glandular|Luminal|Ciliated
            ``ct_broad_id``  Ciliated (incl. preCiliated) vs Secretory -- eval.ct_broad_labels
            ``celltype_id``  the 8 granular epithelial classes
    TGFb -> Mesenchymal cells with Binary Stage in {Proliferative, Secretory}
            ``stage_id``     Proliferative vs Secretory

Outputs
-------
    evaluation_metrics/linear_probing_seeds/{Expimap,Spectra}/seed_{n}/logistic_regression/
        ct_broad_id_from_WNT.csv, celltype_id_from_WNT.csv, stage_id_from_TGFb.csv

Environment: ``tripso_env_2026`` (needs tripso + scanpy). CPU only.

Usage:
    python eval_baselines_splits.py --list
    python eval_baselines_splits.py                          # both methods, seeds 0 1 2
    python eval_baselines_splits.py --method spectra
    python eval_baselines_splits.py --method expimap --seeds 0
    python eval_baselines_splits.py --out-suffix _fixciliated   # -> linear_probing_seeds_fixciliated/
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import scanpy as sc
from sklearn import preprocessing

from tripso.Utils.utils import encode_labels_h5ad
from tripso.Evaluate.downstream import calc_eval_metrics

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from eval import ct_broad_labels  # noqa: E402  -- the one Ciliated-vs-Secretory rule

np.random.seed(0)

ROOT_DIR = Path(__file__).parent.resolve()
REPRO_ROOT = ROOT_DIR.parent
OUTPUT_BASE = ROOT_DIR / "evaluation_metrics" / "linear_probing_seeds"

# The split, as in run_expimap.py: any runs_tripso arm/seed gives the same idx lists.
SPLIT_EMB = (ROOT_DIR / "runs_tripso" / "geneformer_update_emb" / "seed_0"
             / "output_base" / "embeddings")

# seed -> the 02.1 SPECTRA run it comes from. SPECTRA has no seed of its own on disk; these
# are the three independent fits, taken in order.
SPECTRA_RUNS = {
    0: REPRO_ROOT / "02.1_benchmarking_repeat/endometrium/spectra/spectra_1/spectra_latent.h5ad",
    1: REPRO_ROOT / "02.1_benchmarking_repeat/endometrium/spectra/spectra_2/spectra_latent.h5ad",
    2: REPRO_ROOT / "02.1_benchmarking_repeat/endometrium/spectra/spectra_3/spectra_latent.h5ad",
}
SEEDS = [0, 1, 2]
METHODS = ["expimap", "spectra"]
LABELS = {"expimap": "Expimap", "spectra": "Spectra"}


def expimap_dir(seed):
    return ROOT_DIR / f"expimap_seed{seed}"


# ── Preprocessing (the eval_knn.py `pp_scalar` path) ─────────────────────────

def pp_scalar(adata, gp, filter_var, str_to_match, idx_to_keep=None):
    """One GP's features, for the cells a task keeps, optionally restricted to a split.

    Mirrors ``eval_knn.pp_scalar``. The GP subset is redundant with the one
    ``calc_eval_metrics`` applies -- both use the same case-insensitive substring on
    ``var.index`` -- but it is kept so the StandardScaler below is fitted on exactly the
    features the probe sees, as in the reference. (Standardisation is column-wise, so the
    two orders give identical numbers; this way the equivalence needs no argument.)
    """
    out = adata[:, adata.var.index.str.contains(gp, case=False)]
    out = out[out.obs[filter_var].str.contains(str_to_match, na=False)]
    if idx_to_keep is not None:
        col = "idx" if "idx" in out.obs.columns else None
        keep = out.obs["idx"] if col else out.obs.index.to_series()
        out = out[keep.isin(idx_to_keep).to_numpy()]
    return out.copy()


def scale(train, test):
    """Standardise on the train split's statistics, as every other probe here does."""
    scaler = preprocessing.StandardScaler().fit(train.X)
    train.X = scaler.transform(train.X)
    test.X = scaler.transform(test.X)


def encode(train, test, label, label_id):
    """Encode `label` on train and carry the SAME mapping to test.

    calc_eval_metrics reads back both ``label_id`` and ``label`` from test.obs to name the
    output classes, so both columns have to survive onto the test object.
    """
    train = encode_labels_h5ad(train, label, label_id)
    conv = train.obs[[label, label_id]].drop_duplicates()
    test.obs[label_id] = test.obs[label].map(dict(zip(conv[label], conv[label_id])))
    return train, test


# ── The three tasks ──────────────────────────────────────────────────────────

def score_wnt(train_full, test_full, train_idx, test_idx, out_lr):
    train = pp_scalar(train_full, "WNT", "celltype", "Glandular|Luminal|Ciliated", train_idx)
    test = pp_scalar(test_full, "WNT", "celltype", "Glandular|Luminal|Ciliated", test_idx)
    print(f"  WNT  train={train.shape}  test={test.shape}")

    for adata in (train, test):
        adata.obs["ct_broad"] = ct_broad_labels(adata.obs["celltype"])
    train, test = encode(train, test, "ct_broad", "ct_broad_id")
    train, test = encode(train, test, "celltype", "celltype_id")

    scale(train, test)
    for label_id in ("ct_broad_id", "celltype_id"):
        calc_eval_metrics(train, test, "WNT", label_id, output_dir=str(out_lr),
                          data_type="h5ad", model_type="logistic")


def score_tgfb(train_full, test_full, train_idx, test_idx, out_lr):
    train = pp_scalar(train_full, "TGFb", "lineage", "Mesenchymal", train_idx)
    test = pp_scalar(test_full, "TGFb", "lineage", "Mesenchymal", test_idx)

    for adata in (train, test):
        adata.obs.rename(columns={"Binary Stage": "stage"}, inplace=True)
    train = train[train.obs["stage"].isin(["Proliferative", "Secretory"])].copy()
    test = test[test.obs["stage"].isin(["Proliferative", "Secretory"])].copy()
    print(f"  TGFb train={train.shape}  test={test.shape}")

    train, test = encode(train, test, "stage", "stage_id")
    scale(train, test)
    calc_eval_metrics(train, test, "TGFb", "stage_id", output_dir=str(out_lr),
                      data_type="h5ad", model_type="logistic")


# ── Loading ──────────────────────────────────────────────────────────────────

def load_split_idx():
    from datasets import load_from_disk
    train_idx = set(load_from_disk(str(SPLIT_EMB / "train_set"))["idx"])
    test_idx = set(load_from_disk(str(SPLIT_EMB / "test_set"))["idx"])
    print(f"split from {SPLIT_EMB}\n  train={len(train_idx):,}  test={len(test_idx):,}")
    return train_idx, test_idx


def load_method(method, seed):
    """(train_adata, test_adata, source) for one (method, seed), or None if inputs are absent.

    EXPIMAP arrives already split (run_expimap.py trains it on this partition); SPECTRA arrives as
    one all-cells latent that the caller splits by idx.
    """
    if method == "expimap":
        d = expimap_dir(seed)
        train_p, test_p = d / "train_latent.h5ad", d / "test_latent.h5ad"
        if not train_p.is_file() or not test_p.is_file():
            print(f"  [SKIP] expimap seed {seed}: no latents at {d} "
                  "-- run run_expimap.py first")
            return None
        return sc.read_h5ad(train_p), sc.read_h5ad(test_p), str(d)

    path = SPECTRA_RUNS[seed]
    if not path.is_file():
        print(f"  [SKIP] spectra seed {seed}: {path} not found")
        return None
    latent = sc.read_h5ad(path)
    # SPECTRA spells it cell_type; everything downstream expects celltype.
    if "cell_type" in latent.obs.columns and "celltype" not in latent.obs.columns:
        latent.obs = latent.obs.rename(columns={"cell_type": "celltype"})
    # One object for both splits: pp_scalar restricts each to its own idx list.
    return latent, latent.copy(), str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--list", action="store_true",
                   help="Print what is on disk for every method/seed and exit.")
    p.add_argument("--out-suffix", default="",
                   help="Append to the output dir name: linear_probing_seeds{suffix}/.")
    args = p.parse_args()
    out_base = OUTPUT_BASE.with_name(OUTPUT_BASE.name + args.out_suffix)

    if args.list:
        for seed in SEEDS:
            d = expimap_dir(seed)
            have = all((d / f"{s}_latent.h5ad").is_file() for s in ("train", "test"))
            print(f"  expimap seed {seed}  {'ready' if have else 'MISSING':<8} {d}")
        for seed, path in SPECTRA_RUNS.items():
            print(f"  spectra seed {seed}  "
                  f"{'ready' if path.is_file() else 'MISSING':<8} {path}")
        return 0

    train_idx, test_idx = load_split_idx()

    for method in args.method:
        sources = {}
        for seed in args.seeds:
            loaded = load_method(method, seed)
            if loaded is None:
                continue
            train_full, test_full, source = loaded
            out_lr = out_base / LABELS[method] / f"seed_{seed}" / "logistic_regression"
            out_lr.mkdir(parents=True, exist_ok=True)
            print(f"\n### {LABELS[method]} | seed {seed} | {source}")
            score_wnt(train_full, test_full, train_idx, test_idx, out_lr)
            score_tgfb(train_full, test_full, train_idx, test_idx, out_lr)
            sources[f"seed_{seed}"] = source

        if sources:
            # "seed_N" is this script's name for a SPECTRA run, not something SPECTRA
            # recorded, so the mapping is written down next to the numbers.
            meta = out_base / LABELS[method] / "sources.json"
            meta.write_text(json.dumps(
                {"method": method, "split": str(SPLIT_EMB), "sources": sources}, indent=2))
            print(f"\n  provenance -> {meta}")

    print(f"\nDone -> {out_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
