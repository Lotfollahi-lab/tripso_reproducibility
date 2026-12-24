"""
Train Tripso (Base only) on the endometrium dataset and generate per-cell GP embeddings.

Settings: tissue="HECA", weighted cell-type sampling, gpdb_progeny_200, and a per-embedding
batch size (see BATCH_SIZE).

Produces Tripso_GF / Tripso_Tahoe / Tripso_State GP embeddings for the endometrium
benchmark, scored alongside the scFM baselines by eval.py / eval_tripso_arms.py and the
scGraph benchmark.

**Base model only (no Global)** — the full-dim Base path: gp_latent_size = hidden_size,
embeddings read from the Base checkpoint. The data split is pinned by DATA_SEED = 0 for
every model seed.

Outputs
-------
    runs_tripso/{run_name}/seed_{seed}/output_base/                    (checkpoints)
    runs_tripso/{run_name}/seed_{seed}/output_base/embeddings/{train,test,val}_set
    runs_tripso/{run_name}/seed_{seed}/output_base_gpmean/embeddings/{train,test}_set
        (--gp_aggregation mean; same checkpoint, per-GP transformers replaced by a
         masked mean over the GP's gene embeddings -- the nonlinearity ablation)

where run_name is {emb_name} with frozen gene embeddings (tripso's default) and
{emb_name}_update_emb with --freeze_gene_emb false.

Usage
-----
    python train_tripso.py --emb_name geneformer --seed 0            # train + embed
    python train_tripso.py --emb_name tahoe_70m --seed 0 --stage base
    python train_tripso.py --emb_name tahoe_70m --seed 0 --stage embed
    python train_tripso.py --emb_name state_learned --seed 0 --freeze_gene_emb false
    python train_tripso.py --emb_name geneformer --seed 0 --stage embed \
        --gp_aggregation mean                                   # nonlinearity ablation
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import tripso
from tripso.Evaluate.downstream import gpMeanEval

# ── Paths ──────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()  # .../02.2_benchmark_scFM_endom

# Endometrium tokenised data / GPDB / atlas live in 02.1_... and are shared read-only.
ENDOM_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/endometrium"
)
DATA_DIR      = ENDOM_DIR / "data/processed/input_dataset"
GPDB_PATH     = ENDOM_DIR / "gpdb_progeny_200.csv"
GPDB_WITH_HVG = ENDOM_DIR / "gpdb_with_hvg.csv"
ADATA_PATH    = ENDOM_DIR / "data/processed/input_h5ad/endometrium_gp_genes.h5ad"  # Global only

# Converted .pt gene-embedding tensors (reused from the gene-emb ablation; keyed by
# the shared tokenizer vocab, so they apply to the endometrium gene set too).
EMB_DIR = (
    ROOT_DIR.parent / "02.2_benchmark_gene_emb_ablation" / "gene_embeddings" / "tripso"
)

TISSUE = "HECA"

# ── Embedding map ───────────────────────────────────────────────────────────────

EMB_NAMES = ["random", "geneformer", "geneformer_104m", "tahoe_70m", "state_raw",
             "state_learned"]

EMB_MAP = {
    # `random` is resolved per seed by resolve_emb() below, not from this dict.
    "random":     None,
    "geneformer": "gf-12L-95M-i4096",
    # Geneformer-V2-104M (12L, 768-d), the newer V2 checkpoint of the 512-d
    # gf-12L-95M-i4096 above. Registered here but not trained on endometrium — the
    # table is written by 02.2_benchmark_gene_emb_ablation/scripts/
    # extract_geneformer_gene_emb.py (token-id-indexed, so dataset-independent).
    "geneformer_104m": str(EMB_DIR / "geneformer_104m.pt"),
    "tahoe_70m":  str(EMB_DIR / "tahoe_70m.pt"),
    "state_raw":  str(EMB_DIR / "state_raw.pt"),
    "state_learned": str(EMB_DIR / "state_learned.pt"),
}

# Per-device training batch size, per embedding, as recorded in the wandb config.yaml of
# the trained runs — the 512-d embeddings fit 128/device, the 2048-d ones need 32
# (state_raw runs out of memory even at 32, hence 16).
# Keep in step with the GPU count in job_scripts/submit_tripso.sh: with DDP the
# effective batch is batch_size x n_gpus, with 2 GPUs for geneformer / tahoe_70m and
# 4 GPUs for state_learned.
BATCH_SIZE = {
    "random":        128,
    "geneformer":    128,
    # 768-d, only 1.5x geneformer, so it uses the full 128. Unlike the entries around it
    # this value is untested on endometrium — drop to 96 or 64 if the job runs out of memory.
    "geneformer_104m": 128,
    "tahoe_70m":     128,
    "state_raw":     16,
    "state_learned": 32,
}

SEEDS = [0, 1, 2]

# The train/val/test split seed, deliberately NOT the model seed: tripso falls back to
# data_seed = seed when it is None (Train/training.py:268), which would re-draw the split
# per seed. Used for BOTH training and embedding generation so they agree.
DATA_SEED = 0

# ── Helpers ─────────────────────────────────────────────────────────────────────

def get_gp_inputs() -> list:
    """GP columns to train on: every gpdb column except the 'Trail' GP."""
    gpdb = pd.read_csv(GPDB_PATH)
    return [g for g in gpdb.columns if g != "Trail"]


def load_all_genes(gp_inputs: list) -> list:
    """All unique genes the model sees: GP genes (gp_inputs) + HVG.

    Mirrors run_gplearner.py: union of each GP column in gpdb_with_hvg plus the
    'HVG' column.
    """
    gpdb_with_hvg = pd.read_csv(GPDB_WITH_HVG)
    genes = set()
    for gp in gp_inputs:
        genes.update(gpdb_with_hvg[gp].dropna().tolist())
    genes.update(gpdb_with_hvg["HVG"].dropna().tolist())
    return list(genes)


def get_hidden_size(use_gene_embeddings) -> int:
    """Infer hidden_size from the gene-embedding spec (None / gf name -> 512; .pt -> shape[1])."""
    if use_gene_embeddings is None or use_gene_embeddings == "gf-12L-95M-i4096":
        return 512
    if isinstance(use_gene_embeddings, str) and use_gene_embeddings.endswith(".pt"):
        pt_path = Path(use_gene_embeddings)
        if not pt_path.exists():
            raise FileNotFoundError(f"Gene embedding file not found: {pt_path}")
        return int(torch.load(pt_path, map_location="cpu").shape[1])
    return 512


def resolve_emb(emb_name: str, seed: int):
    """Gene-embedding spec for this run. `random` is seed-specific.

    The random arm reads a pre-drawn N(0,1) table
    (02.2_benchmark_gene_emb_ablation/scripts/make_random_gene_emb.py) instead of letting
    tripso initialise one in-model, because `freeze_word_embeddings` is honoured only on the
    pretrained branch of GeneWrapper.__init__ (gp_model.py:185-214) -- passing None there
    gives a plain nn.Embedding that trains regardless of the flag. One table per seed, so
    the random draw still varies with the seed. Same files as the perturbseq arm; the tables
    are keyed by the shared tokenizer vocab.
    """
    if emb_name == "random":
        pt_path = EMB_DIR / f"random_s{seed}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(
                f"Random gene embedding table not found: {pt_path}\n"
                "Run: python ../02.2_benchmark_gene_emb_ablation/scripts/"
                "make_random_gene_emb.py"
            )
        return str(pt_path)
    return EMB_MAP[emb_name]


def get_run_name(emb_name: str, freeze_gene_emb: bool) -> str:
    """Run directory name: bare {emb_name} when frozen, {emb_name}_update_emb when trainable."""
    return emb_name if freeze_gene_emb else f"{emb_name}_update_emb"


def str2bool(v: str) -> bool:
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {v!r}")


def get_output_dir(run_name: str, seed: int, run_dir=None) -> Path:
    """Base-model output dir (full-dim, no-global). One per (run_name, seed).

    `run_dir` overrides the derived runs_tripso/{run_name}/seed_{n} path so an
    alternative-split arm can live outside runs_tripso/ (see split_by_donor/).
    """
    if run_dir is not None:
        return Path(run_dir) / "output_base"
    return ROOT_DIR / "runs_tripso" / run_name / f"seed_{seed}" / "output_base"


# ── Training ──────────────────────────────────────────────────────────────────

def train_base(emb_name, run_name, seed, all_genes, gp_inputs, use_gene_embeddings,
               bert_config, gp_latent_size, split_indices=None, run_dir=None):
    output_dir = get_output_dir(run_name, seed, run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = BATCH_SIZE[emb_name]

    print(f"\n=== Base | run={run_name} | seed={seed} | "
          f"hidden_size={bert_config['hidden_size']} | gp_latent_size={gp_latent_size} | "
          f"batch_size={batch_size} | "
          f"freeze_word_embeddings={bert_config['freeze_word_embeddings']} ===")

    tripso.train(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type="Base",
        bert_config=bert_config,
        seed=seed,
        data_seed=DATA_SEED,
        # When set, replaces the random 80/10/10 split; data_seed then only seeds the
        # samplers. None keeps tripso's seeded random split (the runs_tripso/ arms).
        split_indices=split_indices,
        all_genes=all_genes,
        gp_inputs=gp_inputs,
        # Architecture
        n_heads=8,
        n_blocks=2,
        gp_latent_size=gp_latent_size,
        # Optimisation
        batch_size=batch_size,  # per-embedding, see BATCH_SIZE above
        n_epochs=20,
        lr=1e-4,
        weight_decay=1e-4,
        lr_scheduler="ReduceLROnPlateau",
        warmup=10,
        mgm=0.25,
        # Endometrium-specific: weighted sampling over cell types (run_gplearner.py)
        sampler="weighted",
        sample_by="celltype",
        # Embeddings
        use_gene_embeddings=use_gene_embeddings,
        fm_encoder_pkg="from_scratch",
        use_flash=True,
        use_pos_emb="sin_cos",
        use_l2_norm=False,
        precision="bf16-mixed",
    )


# ── Embedding generation ───────────────────────────────────────────────────────

def generate_embeddings(run_name, seed, gp_aggregation="cls",
                        split_indices=None, run_dir=None):
    """Embed with the trained Base model.

    gp_aggregation='cls' (default) is the normal path: the per-GP transformer's <GP>
    token, written to output_base/embeddings/.

    gp_aggregation='mean' is the nonlinearity ablation: the same
    checkpoint and the same trained gene encoder, but each per-GP transformer is
    replaced by a masked mean over the GP's genes. Because the GP loss is detached
    from the gene encoder, the pooled gene embeddings are bit-identical to the ones
    the transformer sees, so the aggregator is the only difference. Written to a
    sibling output_base_gpmean/embeddings/ so the output_base/ embeddings are untouched.
    """
    ckpt_dir = get_output_dir(run_name, seed, run_dir)
    base_ckpt = ckpt_dir / "checkpoints" / "last.ckpt"
    if not base_ckpt.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found: {base_ckpt}\nRun --stage base first."
        )

    if gp_aggregation == "mean":
        evaluator_cls = gpMeanEval
        output_dir = ckpt_dir.parent / "output_base_gpmean"
        # scGraph pools train_set + test_set only; val is never read, so skip it here.
        splits = ["train", "test"]
    else:
        evaluator_cls = tripso.gpEval
        output_dir = ckpt_dir
        splits = ["train", "test", "val"]

    # data_seed is echoed so a run's own log proves which split it used: pl.seed_everything
    # inside gpEval prints "Seed set to <n>", and that n must equal DATA_SEED, not `seed`.
    print(f"\n=== Embeddings | run={run_name} | seed={seed} | data_seed={DATA_SEED} "
          f"| gp_aggregation={gp_aggregation} ===")
    gp_eval = evaluator_cls(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        # Checkpoint is read from path_to_trained_model/checkpoints/last.ckpt while
        # embeddings are written under output_dir, so the mean arm can share the
        # trained run's checkpoint without writing into its directory.
        path_to_trained_model=str(ckpt_dir),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type="Base",
        # seed=DATA_SEED, NOT the model seed. gpEval has a single `seed` and hands it
        # straight to txDataModule (Evaluate/downstream.py -> txDataModule(seed=self.seed)),
        # where it seeds the train/val/test `random_split` (Datamodules/datamodule.py:351).
        # train_base pins the training split with data_seed=DATA_SEED while varying the
        # model seed, so passing the model seed here would embed a DIFFERENT split than the
        # model trained on. The checkpoint path is output_dir/checkpoints/last.ckpt,
        # independent of seed, so pinning this does not change which model is loaded.
        seed=DATA_SEED,
        # When set, the same fixed split the model was trained on is re-used here, so
        # `split` selects the trained partition rather than a fresh random draw.
        split_indices=split_indices,
        batch_size = 32
    )
    for split in splits:
        print(f"  Generating {split} embeddings...")
        gp_eval.generate_embeddings(split=split, precision="bf16-mixed")
    print(f"  Done → {output_dir}/embeddings/")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Tripso (Base) + embed on endometrium.")
    p.add_argument("--emb_name", required=True, choices=EMB_NAMES,
                   help="Gene embedding initialisation, e.g. geneformer, tahoe_70m, random.")
    p.add_argument("--seed", type=int, default=0, choices=SEEDS, help="Random seed.")
    p.add_argument("--stage", default="all", choices=["base", "embed", "all"],
                   help="'base' trains the Base model; 'embed' generates embeddings "
                        "from the trained Base model; 'all' (default) does both.")
    p.add_argument("--freeze_gene_emb", default=True, type=str2bool,
                   help="Keep the pretrained gene (word) embeddings frozen. True "
                        "(default) is tripso's own default and reproduces the existing "
                        "runs; False makes them trainable and writes to "
                        "runs_tripso/{emb_name}_update_emb/.")
    p.add_argument("--gp_aggregation", default="cls", choices=["cls", "mean"],
                   help="How the embed stage pools each GP. 'cls' (default) is the "
                        "per-GP transformer's <GP> token -> output_base/embeddings/. "
                        "'mean' replaces the per-GP transformers with a masked mean "
                        "over the GP's gene embeddings (nonlinearity ablation), "
                        "reusing the same checkpoint -> output_base_gpmean/embeddings/.")
    p.add_argument("--split_indices", default=None,
                   help="Path to an .npz with 'train'/'val'/'test' index arrays, replacing "
                        "the default random 80/10/10 split (see "
                        "split_by_donor/make_splits.py). Unset (default) uses the "
                        "random split. Applies to both stages, which must agree.")
    p.add_argument("--run_dir", default=None,
                   help="Override the output location. Unset (default) writes to "
                        "runs_tripso/{run_name}/seed_{seed}/output_base/; when set, "
                        "writes to {run_dir}/output_base/.")
    return p.parse_args()


def main():
    args = parse_args()
    use_gene_embeddings = resolve_emb(args.emb_name, args.seed)

    gp_inputs = get_gp_inputs()
    all_genes = load_all_genes(gp_inputs)
    hidden_size = get_hidden_size(use_gene_embeddings)
    gp_latent_size = hidden_size  # full-dim Base ("no global")
    run_name = get_run_name(args.emb_name, args.freeze_gene_emb)

    bert_config = {
        "hidden_size": hidden_size,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "tokenization_input_size": 4096,
        "tokenization_vocab_size": 20275,
        "torch_dtype": "bf16-mixed",
        "use_flash": True,
        "use_pos_emb": "sin_cos",
        "use_l2_norm": False,
        "max_seq_len": len(all_genes),
        "mlm_masking_prob": 0.25,
        "freeze_word_embeddings": args.freeze_gene_emb,
    }

    print(f"emb_name={args.emb_name}  run_name={run_name}  seed={args.seed}  "
          f"hidden_size={hidden_size}  gp_latent_size={gp_latent_size}  "
          f"freeze_gene_emb={args.freeze_gene_emb}  n_gp={len(gp_inputs)}  "
          f"all_genes={len(all_genes)}")
    if args.split_indices is not None:
        print(f"split_indices={args.split_indices}")
    if args.run_dir is not None:
        print(f"run_dir={args.run_dir}")

    if args.stage in ("base", "all"):
        train_base(args.emb_name, run_name, args.seed, all_genes, gp_inputs,
                   use_gene_embeddings, bert_config, gp_latent_size,
                   split_indices=args.split_indices, run_dir=args.run_dir)
    if args.stage in ("embed", "all"):
        generate_embeddings(run_name, args.seed, gp_aggregation=args.gp_aggregation,
                            split_indices=args.split_indices, run_dir=args.run_dir)

    print(f"\nDone: stage={args.stage} | {run_name} | seed={args.seed}")


if __name__ == "__main__":
    main()
