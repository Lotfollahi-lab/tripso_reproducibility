"""Assemble the Perturb-seq scIB benchmark object (publication panel).

Builds an AnnData whose ``obsm`` holds one entry per (method, gene program) so that
``run_scib.py`` can benchmark them all in one pass:

    X_tripso_TGFb_seed{0,1,2}   Tripso GP embedding, 512-d
    X_tripso_TNFa_seed{0,1,2}
    X_expr_TGFb                 log-normalised expression of the GP's genes
    X_expr_TNFa

Tripso is ``geneformer_h512_update_emb`` (02.2 gene-embedding ablation): Geneformer init,
hidden_size=512, gp_latent_size=512, trainable gene embeddings, read from the ``output_base``
layout (one dir per seed). All three seeds are included as separate scIB rows so the seed
spread is visible in the table.

The log_expr baseline and the ``Batch_info`` / ``target_pathway`` / ``cell_type`` obs
columns follow ``02.1_benchmarking_repeat/perturbseq/evaluation_metrics/run_scib.py``.

Only the test split is used.

Reads ~62k x 512 per source -> run on LSF, not the login node.
"""

import argparse
import os

import numpy as np
import scanpy as sc
from datasets import load_from_disk

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

ABLATION_RUNS = os.path.join(
    REPRO_ROOT, "02.2_benchmark_gene_emb_ablation", "runs", "geneformer_h512_update_emb"
)
LOG_EXPR_DIR = os.path.join(
    REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq",
    "baselines", "log_expr", "embeddings", "test_set",
)
OUT_PATH = os.path.join(HERE, "gp_emb_obsm_test_set.h5ad")

GPS = ["TGFb", "TNFa"]
# The scIB label/batch keys, carried from the Tripso dataset. 'idx' becomes the index.
OBS_COLS = ["Batch_info", "target_pathway", "cell_type", "idx"]


def tripso_embeddings_path(seed):
    return os.path.join(ABLATION_RUNS, f"seed_{seed}", "output_base", "embeddings", "test_set")


def as_indexed_adata(dataset, gp):
    """One GP column of a HF dataset -> AnnData indexed by ``idx``."""
    adata = sc.AnnData(
        X=np.array(dataset[gp]),
        obs=dataset.select_columns(["idx"]).to_pandas(),
    )
    adata.obs = adata.obs.set_index("idx")
    return adata


def build(seeds):
    # The seed-0 Tripso dataset defines the cell order and carries the obs columns.
    ref_path = tripso_embeddings_path(seeds[0])
    if not os.path.isdir(ref_path):
        raise FileNotFoundError(f"embeddings not found: {ref_path}")
    print(f"[ref] loading {ref_path}")
    ref = load_from_disk(ref_path)

    adata = sc.AnnData(
        X=np.zeros((ref.num_rows, 1), dtype=np.float32),  # placeholder; run_scib replaces it
        obs=ref.select_columns(OBS_COLS).to_pandas(),
    )
    adata.obs = adata.obs.set_index("idx")
    print(f"[ref] {adata.n_obs} cells")

    # Tripso, one obsm key per (seed, GP). Every source is realigned by `idx` rather than
    # trusting row order: the three seeds are independent exports and only share the split
    # because data_seed is pinned to 0.
    for seed in seeds:
        path = tripso_embeddings_path(seed)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"embeddings not found: {path}")
        print(f"[seed {seed}] loading {path}")
        emb = load_from_disk(path)
        for gp in GPS:
            sub = as_indexed_adata(emb, gp)
            sub = sub[adata.obs_names]
            key = f"X_tripso_{gp}_seed{seed}"
            adata.obsm[key] = np.asarray(sub.X)
            print(f"  {key}: {adata.obsm[key].shape}")

    # log_expr baseline (single run, no seeds).
    if not os.path.isdir(LOG_EXPR_DIR):
        raise FileNotFoundError(f"log_expr embeddings not found: {LOG_EXPR_DIR}")
    print(f"[log_expr] loading {LOG_EXPR_DIR}")
    expr = load_from_disk(LOG_EXPR_DIR)
    for gp in GPS:
        sub = as_indexed_adata(expr, gp)
        sub = sub[adata.obs_names]
        key = f"X_expr_{gp}"
        adata.obsm[key] = np.asarray(sub.X)
        print(f"  {key}: {adata.obsm[key].shape}")

    return adata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args()

    adata = build(args.seeds)
    print(f"\nwriting {args.out}")
    adata.write_h5ad(args.out)
    print(f"done: {adata.n_obs} cells x {len(adata.obsm)} embeddings")


if __name__ == "__main__":
    main()
