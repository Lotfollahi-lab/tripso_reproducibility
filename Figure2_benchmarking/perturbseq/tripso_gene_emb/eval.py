"""
Evaluate gene program embeddings for all embedding types and seeds.

Runs the same kNN + logistic regression evaluation as the main perturbseq
benchmark.

Outputs
-------
evaluation_metrics/{emb_name}/seed_{seed}/
    knn/                                  ← TNFa and TGFb kNN metrics
    logistic_regression/                  ← TNFa and TGFb logistic regression
    knn_top_{1,2,3,4,5,10}/             ← top-k gene evaluation (kNN)
    logistic_regression_top_{1,2,3,4,5,10}/

Usage
-----
    # All embedding types and seeds
    python eval.py

    # Single embedding type
    python eval.py --emb_names geneformer random

    # Single seed
    python eval.py --seeds 0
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

PERTURBSEQ_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/perturbseq"
)

TOP_K_GENES_PATH = PERTURBSEQ_DIR / "top_k_genes.pkl"
OUTPUT_BASE = ROOT_DIR / "evaluation_metrics"

EMB_NAMES = [
    # These double as run-directory names. "random_update_emb" is the 256-d reduce random
    # run: it was trained with --freeze_gene_emb true, but tripso only honours that flag on
    # the pretrained branch of GeneWrapper (gp_model.py:185-214), so its gene embeddings
    # trained anyway, hence the _update_emb name. See scripts/make_random_gene_emb.py for
    # how the frozen random arms are obtained.
    "random_update_emb",
    "geneformer",
    "scgpt",
    "tahoe_70m",
    "tahoe_1b",
    "state_raw",
    "state_learned",
    "geneformer_h512",
    "tahoe_70m_h512",
    # Geneformer-V2-104M (768-d) initialisation, both arms of the freeze grid. The 768-d
    # twin of geneformer_h512 / geneformer_h512_update_emb — same 12-layer V2 family, newer
    # checkpoint. Base-only runs, so the loader falls back to output_base.
    "geneformer_104m_h768",
    "geneformer_104m_h768_update_emb",
]
SEEDS = [0, 1, 2]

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

    # Drop cells whose embedding contains NaNs (downstream sklearn models reject them).
    finite_mask = np.isfinite(np.asarray(adata.X)).all(axis=1)
    n_nan = int((~finite_mask).sum())
    if n_nan:
        print(f"  [NaN] {gp}: dropping {n_nan}/{adata.n_obs} cells with NaN embeddings")
        adata = adata[finite_mask].copy()
    return adata


# ── Top-k gene evaluation ─────────────────────────────────────────────────────

def do_gene_eval(topk_genes, adata_train_in, adata_test_in, gp, out_dir_label, k, output_dir):
    adata_train = adata_train_in[adata_train_in.obs["gene"].isin(topk_genes)].copy()
    adata_train = adata_train[adata_train.obs["target_pathway"] == gp].copy()
    adata_test = adata_test_in[adata_test_in.obs["gene"].isin(topk_genes)]
    adata_test = adata_test[adata_test.obs["target_pathway"] == gp]

    adata_train = encode_labels_h5ad(adata_train, "gene", "gene_id")
    enc_df = adata_train.obs[["gene", "gene_id"]].drop_duplicates()
    enc_dict = dict(zip(enc_df["gene"], enc_df["gene_id"]))
    adata_test.obs["gene_id"] = adata_test.obs["gene"].map(enc_dict)

    calc_eval_metrics(
        adata_train, adata_test, gp, "gene_id",
        output_dir=os.path.join(output_dir, out_dir_label, f"knn_top_{k}"),
        k=30, data_type="h5ad",
    )

    scaler = preprocessing.StandardScaler().fit(adata_train.X)
    adata_train.X = scaler.transform(adata_train.X)
    adata_test.X = scaler.transform(adata_test.X)

    calc_eval_metrics(
        adata_train, adata_test, gp, "gene_id",
        output_dir=os.path.join(output_dir, out_dir_label, f"logistic_regression_top_{k}"),
        data_type="h5ad", model_type="logistic",
    )


# ── Main evaluation function ──────────────────────────────────────────────────

def run_evaluation(emb_name: str, seed: int, topk_genes: dict, output_dir: Path,
                   run_dir=None, out_label: str = None):
    """Run the full kNN + logistic regression evaluation for one run.

    `run_dir` and `out_label` override where the run is read from and where its metrics
    are written, so an arm living outside runs/ (e.g. split_by_batch/) can be scored by
    exactly this code rather than a copy of it. Both default to the derived paths.
    """
    run_dir = Path(run_dir) if run_dir is not None else ROOT_DIR / "runs" / emb_name / f"seed_{seed}"
    emb_path = None
    for candidate in ("output_global", "output_base"):
        candidate_path = run_dir / candidate / "embeddings"
        if (candidate_path / "train_set").exists() and (candidate_path / "test_set").exists():
            emb_path = candidate_path
            print(f"  [INFO] Using {candidate}/embeddings")
            break

    if emb_path is None:
        print(f"  [SKIP] Embeddings not found in output_global or output_base: {run_dir}")
        return

    train_path = emb_path / "train_set"
    test_path  = emb_path / "test_set"

    if out_label is None:
        out_label = f"{emb_name}/seed_{seed}"
    print(f"\n=== Evaluating {out_label} ===")

    train_set = load_from_disk(str(train_path)).shuffle(seed=0)
    test_set  = load_from_disk(str(test_path)).shuffle(seed=0)

    obs_cols = ["idx", "target_pathway", "gene"]

    # ── TNFa ─────────────────────────────────────────────────────────────────
    tnf_train = pp_tripso(train_set, "TNFa", obs_cols)
    tnf_train = encode_labels_h5ad(tnf_train, "target_pathway", "target_pathway_id")
    conv_df = tnf_train.obs[["target_pathway", "target_pathway_id"]].drop_duplicates()
    conv_dict = dict(zip(conv_df["target_pathway"], conv_df["target_pathway_id"]))

    tnf_test = pp_tripso(test_set, "TNFa", obs_cols)
    tnf_test.obs["target_pathway_id"] = tnf_test.obs["target_pathway"].map(conv_dict)

    # ── TGFb ─────────────────────────────────────────────────────────────────
    tgf_train = pp_tripso(train_set, "TGFb", obs_cols)
    tgf_train = encode_labels_h5ad(tgf_train, "target_pathway", "target_pathway_id")
    conv_df = tgf_train.obs[["target_pathway", "target_pathway_id"]].drop_duplicates()
    conv_dict_tgf = dict(zip(conv_df["target_pathway"], conv_df["target_pathway_id"]))

    tgf_test = pp_tripso(test_set, "TGFb", obs_cols)
    tgf_test.obs["target_pathway_id"] = tgf_test.obs["target_pathway"].map(conv_dict_tgf)

    # ── Evaluate TNFa ────────────────────────────────────────────────────────
    print("  TNFa kNN")
    calc_eval_metrics(
        tnf_train, tnf_test, "TNFa", "target_pathway_id",
        output_dir=os.path.join(str(output_dir), out_label, "knn"),
        k=30, data_type="h5ad",
    )

    for k in [1, 2, 3, 4, 5, 10]:
        do_gene_eval(
            topk_genes[f"TNFa_top_{k}"],
            tnf_train, tnf_test, "TNFa", out_label, k, str(output_dir),
        )

    print("  TNFa logistic regression")
    scaler = preprocessing.StandardScaler().fit(tnf_train.X)
    tnf_train.X = scaler.transform(tnf_train.X)
    tnf_test.X  = scaler.transform(tnf_test.X)
    calc_eval_metrics(
        tnf_train, tnf_test, "TNFa", "target_pathway_id",
        output_dir=os.path.join(str(output_dir), out_label, "logistic_regression"),
        data_type="h5ad", model_type="logistic",
    )

    # ── Evaluate TGFb ────────────────────────────────────────────────────────
    print("  TGFb kNN")
    calc_eval_metrics(
        tgf_train, tgf_test, "TGFb", "target_pathway_id",
        output_dir=os.path.join(str(output_dir), out_label, "knn"),
        k=30, data_type="h5ad",
    )

    for k in [1, 2, 3, 4, 5, 10]:
        do_gene_eval(
            topk_genes[f"TGFb_top_{k}"],
            tgf_train, tgf_test, "TGFb", out_label, k, str(output_dir),
        )

    print("  TGFb logistic regression")
    scaler = preprocessing.StandardScaler().fit(tgf_train.X)
    tgf_train.X = scaler.transform(tgf_train.X)
    tgf_test.X  = scaler.transform(tgf_test.X)
    calc_eval_metrics(
        tgf_train, tgf_test, "TGFb", "target_pathway_id",
        output_dir=os.path.join(str(output_dir), out_label, "logistic_regression"),
        data_type="h5ad", model_type="logistic",
    )

    print(f"  Saved → {output_dir}/{out_label}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate gene embedding ablation runs."
    )
    p.add_argument(
        "--emb_names", nargs="+", default=EMB_NAMES,
        help="Embedding types to evaluate (default: all).",
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS,
        help="Seeds to evaluate (default: 0 1 2).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    topk_genes = pd.read_pickle(str(TOP_K_GENES_PATH))
    output_dir = OUTPUT_BASE
    output_dir.mkdir(parents=True, exist_ok=True)

    for emb_name in args.emb_names:
        for seed in args.seeds:
            run_evaluation(emb_name, seed, topk_genes, output_dir)

    print("\nAll evaluations complete.")


if __name__ == "__main__":
    main()
