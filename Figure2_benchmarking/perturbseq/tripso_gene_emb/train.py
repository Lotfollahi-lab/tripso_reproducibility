"""
Train Tripso for the gene embedding ablation (perturbseq benchmark).

Trains Base then Global model in sequence for a given embedding and seed.
Outputs go to: runs/{run_name}/seed_{seed}/output_{base,global}/ where run_name is
               {emb_name}                              (reduce   + frozen embeddings)
               {emb_name}_update_emb                   (reduce   + trainable embeddings)
               {emb_name}_h{hidden_size}               (original + frozen embeddings)
               {emb_name}_h{hidden_size}_update_emb    (original + trainable embeddings)

Usage
-----
    python train.py --emb_name geneformer --seed 0 --model_type Base --tripso_latent_size reduce
    python train.py --emb_name geneformer --seed 0 --model_type Base --tripso_latent_size original
    python train.py --emb_name state_learned --seed 0 --model_type Base \
        --tripso_latent_size original --freeze_gene_emb false

"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import tripso

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()

# Tokenised data lives in 02.1_... and is shared read-only
PERTURBSEQ_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/perturbseq"
)
DATA_DIR   = PERTURBSEQ_DIR / "data/processed/input_dataset"
GPDB_PATH  = PERTURBSEQ_DIR / "gpdb_progeny_tnfa_tgfb.csv"
ADATA_PATH = PERTURBSEQ_DIR / "data/processed/input_h5ad/perturbseq_gp_genes.h5ad"

# Converted .pt tensors for non-geneformer embeddings
EMB_DIR = ROOT_DIR / "gene_embeddings/tripso"

# ── Embedding map ─────────────────────────────────────────────────────────────

EMB_NAMES = [
    "random",
    "geneformer",
    "geneformer_104m",
    "scgpt",
    "tahoe_70m",
    "tahoe_1b",
    "state_raw",
    "state_learned",
]

EMB_MAP = {
    # `random` is resolved per seed by resolve_emb() below, not from this dict.
    "random":        None,
    "geneformer":    "gf-12L-95M-i4096",
    # Geneformer-V2-104M (12 layers, 768-d), the newer checkpoint of the same V2 family as
    # gf-12L-95M-i4096 (12 layers, 512-d) above: same vocabulary, same 4096-token window,
    # more pretraining data and a wider embedding. A real .pt table rather than a string
    # because tripso only special-cases the 95M name (gp_model.py:185-214). Its rows need no
    # Ensembl remap -- the 104M token dictionary is byte-identical to tripso's, so row i is
    # already token i; see scripts/extract_geneformer_gene_emb.py.
    "geneformer_104m": str(EMB_DIR / "geneformer_104m.pt"),
    "scgpt":         str(EMB_DIR / "scgpt.pt"),
    "tahoe_70m":     str(EMB_DIR / "tahoe_70m.pt"),
    "tahoe_1b":      str(EMB_DIR / "tahoe_1b.pt"),
    "state_raw":     str(EMB_DIR / "state_raw.pt"),
    "state_learned": str(EMB_DIR / "state_learned.pt"),
}

SEEDS = [0, 1, 2]

# The train/val/test split seed, deliberately NOT the model seed: tripso falls back to
# data_seed = seed when it is None (Train/training.py:268), which would re-draw the split
# per seed and confound init variance with split variance. Must match generate_embeddings.py.
DATA_SEED = 0

TISSUE = "pert"

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_all_genes(gpdb_with_hvg: Path) -> list:
    """All unique gene names from the extended GPDB (GP genes + HVG)."""
    df = pd.read_csv(gpdb_with_hvg)
    genes = set()
    for col in df.columns:
        genes.update(df[col].dropna().tolist())
    return list(genes)


def get_hidden_size(use_gene_embeddings) -> int:
    """
    Infer hidden_size from the gene embedding specification.
    - None → random init → 512
    - 'gf-12L-95M-i4096' → Geneformer word embeddings → 512
    - path ending in .pt → load tensor and read shape[1]
    """
    if use_gene_embeddings is None:
        return 512
    if use_gene_embeddings == "gf-12L-95M-i4096":
        return 512
    if isinstance(use_gene_embeddings, str) and use_gene_embeddings.endswith(".pt"):
        pt_path = Path(use_gene_embeddings)
        if not pt_path.exists():
            raise FileNotFoundError(
                f"Gene embedding file not found: {pt_path}\n"
                "Run the extraction + conversion steps first."
            )
        w = torch.load(pt_path, map_location="cpu")
        return int(w.shape[1])
    return 512


def resolve_emb(emb_name: str, seed: int):
    """Gene-embedding spec for this run. `random` is seed-specific.

    The random arm reads a pre-drawn N(0,1) table (scripts/make_random_gene_emb.py) instead
    of letting tripso initialise one in-model, because `freeze_word_embeddings` is honoured
    only on the pretrained branch of GeneWrapper.__init__ (gp_model.py:185-214) -- passing
    None there gives a plain nn.Embedding that trains regardless of the flag. One table per
    seed, so the random draw still varies with the seed.
    """
    if emb_name == "random":
        pt_path = EMB_DIR / f"random_s{seed}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(
                f"Random gene embedding table not found: {pt_path}\n"
                "Run: python scripts/make_random_gene_emb.py"
            )
        return str(pt_path)
    return EMB_MAP[emb_name]


def get_run_name(emb_name: str, hidden_size: int, tripso_latent_size: str,
                 freeze_gene_emb: bool) -> str:
    """Run directory name for a (embedding, latent-size, freeze) combination.

    Frozen runs (tripso's default, freeze_word_embeddings=True) use the bare names --
    runs/geneformer, runs/geneformer_h512; trainable runs add the _update_emb suffix.
    """
    name = emb_name if tripso_latent_size == "reduce" else f"{emb_name}_h{hidden_size}"
    return name if freeze_gene_emb else f"{name}_update_emb"


def str2bool(v: str) -> bool:
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {v!r}")


def get_output_dir(run_name: str, seed: int, stage: str, run_dir=None) -> Path:
    """Where this run writes. `run_dir` overrides the derived runs/{run_name}/seed_{n} path
    so an alternative-split arm can live outside runs/ (see split_by_batch/)."""
    if run_dir is not None:
        return Path(run_dir) / f"output_{stage}"
    return ROOT_DIR / "runs" / run_name / f"seed_{seed}" / f"output_{stage}"


# ── Training ──────────────────────────────────────────────────────────────────

def train_base(run_name: str, seed: int, all_genes: list, use_gene_embeddings, bert_config: dict, gp_latent_size: int,
               split_indices=None, run_dir=None):
    output_dir = get_output_dir(run_name, seed, "base", run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Base | run={run_name} | seed={seed} | hidden_size={bert_config['hidden_size']} | gp_latent_size={gp_latent_size} ===")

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
        # samplers. None keeps tripso's seeded random split (the standard runs/ arms).
        split_indices=split_indices,
        all_genes=all_genes,
        # Architecture
        n_heads=8,
        n_blocks=2,
        gp_latent_size=gp_latent_size,
        # Optimisation
        batch_size=256,
        n_epochs=20,
        lr=1e-4,
        weight_decay=1e-4,
        lr_scheduler="ReduceLROnPlateau",
        warmup=10,
        mgm=0.25,
        # Embeddings
        use_gene_embeddings=use_gene_embeddings,
        fm_encoder_pkg="from_scratch",
        use_flash=True,
        use_pos_emb="sin_cos",
        use_l2_norm=False,
        precision="bf16-mixed",
    )


def train_global(run_name: str, seed: int, all_genes: list, use_gene_embeddings, bert_config: dict, gp_latent_size: int,
                 split_indices=None, run_dir=None):
    base_dir = get_output_dir(run_name, seed, "base", run_dir)
    base_ckpt = base_dir / "checkpoints" / "last.ckpt"
    if not base_ckpt.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found: {base_ckpt}\n"
            "Run --model_type Base first."
        )

    output_dir = get_output_dir(run_name, seed, "global", run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Global | run={run_name} | seed={seed} | gp_latent_size={gp_latent_size} ===")

    tripso.train(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type="Global",
        bert_config=bert_config,
        seed=seed,
        data_seed=DATA_SEED,
        split_indices=split_indices,
        all_genes=all_genes,
        path_to_base_model=str(base_dir),
        adata_path=str(ADATA_PATH),
        # Architecture
        n_heads=8,
        n_blocks=2,
        gp_latent_size=gp_latent_size,
        global_attn_heads=8,
        global_attn_dropout=0.2,
        # Training
        batch_size=256,
        n_epochs=5,
        lr=1e-3,
        weight_decay=1e-4,
        global_loss="reconstruction",
        reconstruction_loss="nb",
        global_training="sequential",
        mgm=0.25,
        # Embeddings
        use_gene_embeddings=use_gene_embeddings,
        fm_encoder_pkg="from_scratch",
        use_flash=True,
        precision="bf16-mixed",
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train Tripso for gene embedding ablation."
    )
    p.add_argument(
        "--emb_name", required=True, choices=EMB_NAMES,
        help="Gene embedding initialisation to use.",
    )
    p.add_argument(
        "--seed", required=True, type=int, choices=SEEDS,
        help="Random seed.",
    )
    p.add_argument(
        "--model_type", required=True, choices=["Base", "Global"],
        help=(
            "Stage to run: Base (train base model), "
            "Global (train global model, requires Base)."
        ),
    )
    p.add_argument(
        "--tripso_latent_size", default="reduce", choices=["original", "reduce"],
        help=(
            "GP latent size strategy: "
            "'reduce' (default) sets gp_latent_size=256 (outputs to runs/{emb_name}/...); "
            "'original' sets gp_latent_size=hidden_size (outputs to runs/{emb_name}_h{hidden_size}/...)."
        ),
    )
    p.add_argument(
        "--freeze_gene_emb", default=True, type=str2bool,
        help=(
            "Keep the pretrained gene (word) embeddings frozen. "
            "True (default) keeps them frozen; False makes them trainable "
            "and appends '_update_emb' to the run name."
        ),
    )
    p.add_argument(
        "--split_indices", default=None,
        help=(
            "Path to an .npz with 'train'/'val'/'test' index arrays, replacing the default "
            "random 80/10/10 split. Unset (default) "
            "uses the random split. Must match generate_embeddings.py."
        ),
    )
    p.add_argument(
        "--run_dir", default=None,
        help=(
            "Override the output location. Unset (default) writes to "
            "runs/{run_name}/seed_{seed}/output_{stage}/; when set, writes to "
            "{run_dir}/output_{stage}/."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()
    emb_name = args.emb_name
    seed = args.seed
    use_gene_embeddings = resolve_emb(emb_name, seed)

    all_genes = load_all_genes(PERTURBSEQ_DIR / "gpdb_with_hvg.csv")
    hidden_size = get_hidden_size(use_gene_embeddings)

    gp_latent_size = hidden_size if args.tripso_latent_size == "original" else 256
    run_name = get_run_name(emb_name, hidden_size, args.tripso_latent_size,
                            args.freeze_gene_emb)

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
        'mlm_masking_prob': 0.25,
        'freeze_word_embeddings': args.freeze_gene_emb,
    }

    print(f"emb_name={emb_name}  seed={seed}  hidden_size={hidden_size}  gp_latent_size={gp_latent_size}  freeze_gene_emb={args.freeze_gene_emb}  run_name={run_name}  all_genes={len(all_genes)}")
    if args.split_indices is not None:
        print(f"split_indices={args.split_indices}")
    if args.run_dir is not None:
        print(f"run_dir={args.run_dir}")

    if args.model_type == "Base":
        train_base(run_name, seed, all_genes, use_gene_embeddings, bert_config, gp_latent_size,
                   split_indices=args.split_indices, run_dir=args.run_dir)
    elif args.model_type == "Global":
        train_global(run_name, seed, all_genes, use_gene_embeddings, bert_config, gp_latent_size,
                     split_indices=args.split_indices, run_dir=args.run_dir)
    print(f"\nDone: {args.model_type} | {run_name} | seed={seed}")


if __name__ == "__main__":
    main()
