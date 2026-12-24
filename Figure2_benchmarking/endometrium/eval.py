"""
Evaluate scFM baseline GP embeddings on the endometrium dataset (kNN + logistic regression).

Evaluations:
  WNT  → predict epithelial cell type (Glandular / Luminal / Ciliated), and the broad
         Ciliated vs Secretory label (``ct_broad_labels``: preCiliated counts as Ciliated)
  TGFb → predict menstrual stage (Proliferative vs Secretory) in Mesenchymal cells

Outputs
-------
evaluation_metrics/{model_name}/
    knn/                      ← WNT and TGFb kNN metrics
    logistic_regression/      ← WNT and TGFb logistic regression

Usage
-----
    python eval.py
    python eval.py --model_name geneformer
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from datasets import load_from_disk
from sklearn import preprocessing

from tripso.Utils.utils import encode_labels_h5ad
from tripso.Evaluate.downstream import calc_eval_metrics

np.random.seed(0)

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()
OUTPUT_BASE = ROOT_DIR / "evaluation_metrics"

# MODEL_NAMES = ["geneformer", "scgpt", "tahoe_70b", "state"]
MODEL_NAMES = ["geneformer", "tahoe_70m"]

OBS_COLS = ["idx", "celltype", "lineage", "Binary Stage", "TGFb_prop_genes", "Endometriosis_stage"]

# Celltypes that make up "Ciliated" in the broad Ciliated vs Secretory task. The epithelial
# subset is selected with the regex Glandular|Luminal|Ciliated, which also matches
# preCiliated; an exact == "Ciliated" test would put those cells into Secretory.
CILIATED_CLASSES = ("Ciliated", "preCiliated")


def ct_broad_labels(celltype):
    """Broad epithelial label: Ciliated (incl. preCiliated) vs Secretory (everything else)."""
    is_cil = pd.Series(np.asarray(celltype)).isin(CILIATED_CLASSES).to_numpy()
    return np.where(is_cil, "Ciliated", "Secretory")

# ── Embedding preprocessing ───────────────────────────────────────────────────


def pp_tripso(data, gp, obs_cols, filter_var=None, str_to_match=None):
    """Convert a HuggingFace dataset split into AnnData for one GP."""
    adata = sc.AnnData(
        X=np.array(data[gp]),
        obs=data.select_columns(obs_cols).to_pandas(),
    )
    if filter_var is not None:
        adata = adata[adata.obs[filter_var].str.contains(str_to_match)]
    adata.var.index = [f"{gp}_{i}" for i in range(adata.shape[1])]
    return adata


# ── Main evaluation function ──────────────────────────────────────────────────


def run_evaluation(model_name: str, output_dir: Path, emb_path=None, out_label: str = None,
                   knn: bool = True):
    """Run the full kNN + logistic regression evaluation for one baseline model.

    `emb_path` and `out_label` override where embeddings are read from and where metrics
    are written, so an arm living outside runs_tripso/ (e.g. split_by_donor/) can be
    scored by exactly this code rather than a copy of it. By default embeddings are read
    from runs_tripso/{model_name}/seed_0/output_base/ and metrics go under tripso_{model_name}/.
    `knn=False` skips the kNN head (most of the runtime) and scores logistic regression only.
    """
    if emb_path is None:
        # emb_path = ROOT_DIR / "runs" / model_name / "embeddings"
        emb_path = ROOT_DIR / "runs_tripso" / model_name / "seed_0" / "output_base" / "embeddings"
    emb_path = Path(emb_path)
    train_path = emb_path / "train_set"
    test_path = emb_path / "test_set"

    if not train_path.exists() or not test_path.exists():
        print(f"  [SKIP] Embeddings not found: {emb_path}")
        return

    print(f"\n=== Evaluating {model_name} ===")

    train_set = load_from_disk(str(train_path)).shuffle(seed=0)
    test_set = load_from_disk(str(test_path)).shuffle(seed=0)

    if out_label is None:
        # out_label = model_name
        out_label = f'tripso_{model_name}'
    out_knn = os.path.join(str(output_dir), out_label, "knn")
    out_lr = os.path.join(str(output_dir), out_label, "logistic_regression")

    # ── WNT: predict epithelial cell type ─────────────────────────────────────
    print("  WNT cell type")

    wnt_train = pp_tripso(train_set, "WNT", OBS_COLS, "celltype", "Glandular|Luminal|Ciliated")
    wnt_test = pp_tripso(test_set, "WNT", OBS_COLS, "celltype", "Glandular|Luminal|Ciliated")

    # broad label: Ciliated (incl. preCiliated) vs Secretory
    for adata in (wnt_train, wnt_test):
        adata.obs["ct_broad"] = ct_broad_labels(adata.obs["celltype"])

    wnt_train = encode_labels_h5ad(wnt_train, "ct_broad", "ct_broad_id")
    conv_df = wnt_train.obs[["ct_broad", "ct_broad_id"]].drop_duplicates()
    conv_dict = dict(zip(conv_df["ct_broad"], conv_df["ct_broad_id"]))
    wnt_test.obs["ct_broad_id"] = wnt_test.obs["ct_broad"].map(conv_dict)

    wnt_train = encode_labels_h5ad(wnt_train, "celltype", "celltype_id")
    conv_df = wnt_train.obs[["celltype", "celltype_id"]].drop_duplicates()
    conv_dict = dict(zip(conv_df["celltype"], conv_df["celltype_id"]))
    wnt_test.obs["celltype_id"] = wnt_test.obs["celltype"].map(conv_dict)

    if knn:
        calc_eval_metrics(wnt_train, wnt_test, "WNT", "celltype_id",
                          output_dir=out_knn, k=15, data_type="h5ad")
        calc_eval_metrics(wnt_train, wnt_test, "WNT", "ct_broad_id",
                          output_dir=out_knn, k=15, data_type="h5ad")

    print("  WNT logistic regression")
    scaler = preprocessing.StandardScaler().fit(wnt_train.X)
    wnt_train.X = scaler.transform(wnt_train.X)
    wnt_test.X = scaler.transform(wnt_test.X)

    calc_eval_metrics(wnt_train, wnt_test, "WNT", "celltype_id",
                      output_dir=out_lr, data_type="h5ad", model_type="logistic")
    calc_eval_metrics(wnt_train, wnt_test, "WNT", "ct_broad_id",
                      output_dir=out_lr, data_type="h5ad", model_type="logistic")

    # ── TGFb: predict menstrual stage in Mesenchymal cells ────────────────────
    print("  TGFb stage")

    tgf_train = pp_tripso(train_set, "TGFb", OBS_COLS, "lineage", "Mesenchymal")
    tgf_test = pp_tripso(test_set, "TGFb", OBS_COLS, "lineage", "Mesenchymal")

    tgf_train.obs = tgf_train.obs.rename(columns={"Binary Stage": "stage"})
    tgf_test.obs = tgf_test.obs.rename(columns={"Binary Stage": "stage"})

    tgf_train = tgf_train[tgf_train.obs["stage"].isin(["Proliferative", "Secretory"])].copy()
    tgf_test = tgf_test[tgf_test.obs["stage"].isin(["Proliferative", "Secretory"])].copy()

    tgf_train = encode_labels_h5ad(tgf_train, "stage", "stage_id")
    conv_df = tgf_train.obs[["stage", "stage_id"]].drop_duplicates()
    conv_dict = dict(zip(conv_df["stage"], conv_df["stage_id"]))
    tgf_test.obs["stage_id"] = tgf_test.obs["stage"].map(conv_dict)

    if knn:
        calc_eval_metrics(tgf_train, tgf_test, "TGFb", "stage_id",
                          output_dir=out_knn, k=15, data_type="h5ad")

    print("  TGFb logistic regression")
    scaler = preprocessing.StandardScaler().fit(tgf_train.X)
    tgf_train.X = scaler.transform(tgf_train.X)
    tgf_test.X = scaler.transform(tgf_test.X)

    calc_eval_metrics(tgf_train, tgf_test, "TGFb", "stage_id",
                      output_dir=out_lr, data_type="h5ad", model_type="logistic")

    print(f"  Saved → {output_dir}/{out_label}/")


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate scFM baseline GP embeddings on endometrium."
    )
    p.add_argument(
        "--model_name", default=None, choices=MODEL_NAMES,
        help="Single model to evaluate (default: all).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = OUTPUT_BASE
    output_dir.mkdir(parents=True, exist_ok=True)

    models = [args.model_name] if args.model_name else MODEL_NAMES
    for model_name in models:
        run_evaluation(model_name, output_dir)

    print("\nAll evaluations complete.")


if __name__ == "__main__":
    main()
