"""Train EXPIMAP on the endometrium atlas, on TRIPSO's data split, for one seed.

Data split
----------
Every tripso run uses **split seed 0** (``train_tripso.DATA_SEED = 0``, passed to both
training and ``gpEval``). EXPIMAP is trained here on that same split so its latents can be
compared cell-for-cell with tripso's. An EXPIMAP fitted on a different 80/10/10 draw of the
same 313,527 cells cannot simply be re-scored on tripso's test idx: two independent draws
share only ~10% of their test cells, so most of tripso's test cells would have been in
EXPIMAP's training data.

Settings
--------
Hyperparameters: ``hidden_layer_sizes=[256, 128, 64]``,
``recon_loss='nb'``, ``condition_key='batch_key'``, ``alpha=0.1``, ``alpha_kl=0.001``,
100 epochs with ``alpha_epoch_anneal=50`` and an early-stopping block.

  * **One script with ``--seed``**; seeds are 0/1/2, matching the tripso seed axis.
  * **No UMAP.** ``sc.pp.neighbors`` + ``sc.tl.umap`` would only add ``.obsp``/``.obsm``
    entries -- ``X`` is untouched -- and nothing downstream of the linear probe reads them.
    On 250k training cells that is most of the post-training wall time.

What it trains on
-----------------
TRIPSO's TRAIN split only (250,821 cells), read from
``runs_tripso/geneformer_update_emb/seed_0/output_base/embeddings/train_set``. Val and test
stay unseen. Any tripso arm or seed would give the same idx lists -- the split is pinned by
``DATA_SEED`` and does not vary with the model seed -- but one path is named so the
provenance is unambiguous.

The cells come from ``02.1_benchmarking_repeat/endometrium/data/processed/input_h5ad/
endometrium_gp_genes.h5ad`` (the same 313,527 cells the split partitions); the GP database
is ``gpdb_progeny_200.csv`` in this folder.

Outputs
-------
    expimap_seed{N}/model/               the trained EXPIMAP
    expimap_seed{N}/train_latent.h5ad    latents for the cells it trained on
    expimap_seed{N}/test_latent.h5ad     latents for the held-out test cells
    expimap_seed{N}/gpdb_progeny_T.txt   the .gmt this run annotated with

Probe these with ``eval_baselines_splits.py --method expimap``; nothing here writes metrics.

Environment: the scarches conda env (``/software/cellgen/team292/mm58/envs/scarches-py310``).
1 GPU. Submit with ``job_scripts/submit_expimap.sh``.

Usage:
    python run_expimap.py --seed 0
    python run_expimap.py --seed 1 --out_dir /somewhere/else
"""

import argparse
import os
import random

import numpy as np
import pandas as pd
import scanpy as sc
import scarches as sca
import torch
from datasets import load_from_disk

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(ROOT_DIR)

# The cells. 02.2/data/processed holds only a symlink to the HF dataset, so the h5ad is
# read from the 02.1 tree -- the same 313,527 cells the split partitions.
DATA_PATH = os.path.join(REPRO_ROOT, "02.1_benchmarking_repeat", "endometrium", "data",
                         "processed", "input_h5ad", "endometrium_gp_genes.h5ad")
# Byte-identical to the 02.1 copy; the local one is used so this tree is self-contained.
GPDB_PATH = os.path.join(ROOT_DIR, "gpdb_progeny_200.csv")
# The split. Any runs_tripso arm/seed gives the same idx lists (DATA_SEED=0 pins them);
# this one is named so a reader can check the provenance without guessing.
SPLIT_EMB = os.path.join(ROOT_DIR, "runs_tripso", "geneformer_update_emb", "seed_0",
                         "output_base", "embeddings")

SEEDS = [0, 1, 2]

# EXPIMAP hyperparameters -- see the module docstring.
HIDDEN_LAYER_SIZES = [256, 128, 64]
RECON_LOSS = "nb"
CONDITION_KEY = "batch_key"
ALPHA = 0.1
ALPHA_KL = 0.001
N_EPOCHS = 100
ALPHA_EPOCH_ANNEAL = 50
EARLY_STOPPING_KWARGS = {
    "early_stopping_metric": "val_unweighted_loss",
    "threshold": 0,
    "patience": 50,
    "reduce_lr": True,
    "lr_patience": 13,
    "lr_factor": 0.1,
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, choices=SEEDS,
                   help="RNG seed for model init / training (default: 0).")
    p.add_argument("--out_dir", default=None,
                   help="Output directory (default: <root>/expimap_seed<seed>).")
    p.add_argument("--force", action="store_true",
                   help="Retrain even if test_latent.h5ad already exists.")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(ROOT_DIR, f"expimap_seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"seed={args.seed}  out_dir={out_dir}")

    done = os.path.join(out_dir, "test_latent.h5ad")
    if os.path.exists(done) and not args.force:
        print(f"{done} exists; nothing to do (pass --force to retrain)")
        return 0

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── GP annotations ───────────────────────────────────────────────────────
    gpdb = pd.read_csv(GPDB_PATH).drop(columns=["Trail"])
    # add_annotations matches on the term name, and a space would split the .gmt columns.
    gpdb.columns = [c.replace(" ", "_") for c in gpdb.columns]
    # Written per-seed rather than to the working directory, so concurrent seed jobs cannot
    # race on one file.
    gmt_path = os.path.join(out_dir, "gpdb_progeny_T.txt")
    gpdb.T.to_csv(gmt_path, sep="\t")

    print(f"reading {DATA_PATH}")
    adata_full = sc.read_h5ad(DATA_PATH)
    # min_genes=1 / clean=False: matched to the other GP methods.
    sca.utils.add_annotations(adata_full, gmt_path, min_genes=1, clean=False)
    adata_full._inplace_subset_var(adata_full.varm["I"].sum(1) > 0)
    print(f"after annotation subset: {adata_full.shape}")

    # ── TRIPSO's split ───────────────────────────────────────────────────────
    train_idx = set(load_from_disk(os.path.join(SPLIT_EMB, "train_set"))["idx"])
    test_idx = set(load_from_disk(os.path.join(SPLIT_EMB, "test_set"))["idx"])
    print(f"split from {SPLIT_EMB}: train={len(train_idx):,}  test={len(test_idx):,}")

    adata = adata_full[adata_full.obs.index.isin(train_idx)].copy()
    adata_test = adata_full[adata_full.obs.index.isin(test_idx)].copy()
    print(f"train: {adata.shape}   test: {adata_test.shape}")
    # A silent mismatch here (obs_names not being the idx the embeddings carry) would train
    # on the wrong cells and still complete, so it is checked rather than assumed.
    if len(adata) != len(train_idx) or len(adata_test) != len(test_idx):
        raise SystemExit(
            f"split does not line up with the h5ad: matched {len(adata):,}/{len(train_idx):,} "
            f"train and {len(adata_test):,}/{len(test_idx):,} test cells -- are obs_names "
            "the same ids as the embeddings' 'idx' column?")

    # ── Train ────────────────────────────────────────────────────────────────
    intr_cvae = sca.models.EXPIMAP(
        adata=adata,
        condition_key=CONDITION_KEY,
        hidden_layer_sizes=HIDDEN_LAYER_SIZES,
        recon_loss=RECON_LOSS,
    )
    intr_cvae.train(
        n_epochs=N_EPOCHS,
        alpha_epoch_anneal=ALPHA_EPOCH_ANNEAL,
        alpha=ALPHA,
        alpha_kl=ALPHA_KL,
        weight_decay=0.0,
        early_stopping_kwargs=EARLY_STOPPING_KWARGS,
        use_early_stopping=True,
        monitor_only_val=False,
        seed=args.seed,
    )
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    intr_cvae.save(model_dir + "/", overwrite=True)
    print(f"model -> {model_dir}")

    # ── Latents ──────────────────────────────────────────────────────────────
    # mean=False / only_active=False: the probe wants the full GP latent, not
    # the active-terms subset, and not the posterior mean.
    for split_name, ad_split in (("train", adata), ("test", adata_test)):
        ad_split.obsm["X_cvae"] = intr_cvae.get_latent(
            ad_split.X, ad_split.obs[CONDITION_KEY], mean=False, only_active=False)
        latent = sc.AnnData(X=ad_split.obsm["X_cvae"], obs=ad_split.obs)
        # The GP names: calc_eval_metrics selects a GP's columns by substring-matching
        # var.index, so these have to be the GP names and nothing else.
        latent.var.index = adata.uns["terms"]
        path = os.path.join(out_dir, f"{split_name}_latent.h5ad")
        latent.write_h5ad(path)
        print(f"{split_name} latent {latent.shape} -> {path}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
