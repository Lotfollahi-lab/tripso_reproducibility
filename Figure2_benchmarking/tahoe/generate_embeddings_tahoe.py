"""
Generate GP embeddings from a trained TAHOE model (GPU required).

Embeddings are saved to {model_dir}/embeddings/{train_set,test_set}/ as
HuggingFace datasets for downstream evaluation.

The model directory can be given three ways:

  * default            → TAHOE_global_model/ (the reference W&B run)
  * --emb_name NAME    → the matching gene-embedding ablation run under
                         runs_gene_emb/{run}/seed_{seed}/, resolved via
                         train_tripso_with_gene_emb so the run naming has a single
                         definition. That ablation trains the Base model only, so
                         --stage defaults to base and the model is loaded as
                         model_type='Base'. Pick the seed with --seed (default 0).
  * --model_dir PATH   → any tripso output directory

The gpEval seed is fixed at 0 for every run: it selects the train/val/test partition,
not the model, and every seed is trained with data_seed=0 (see DATA_SEED in
train_tripso_with_gene_emb.py). Deriving it from --seed would score each model on a
different test split.

Usage
-----
    python generate_embeddings_tahoe.py
    python generate_embeddings_tahoe.py --emb_name state_learned --seed 1
    python generate_embeddings_tahoe.py --emb_name geneformer --stage global
    python generate_embeddings_tahoe.py \
        --model_dir runs_gene_emb/geneformer_h512_update_emb/seed_0/output_base \
        --model_type Base
"""

import argparse
from pathlib import Path

import tripso

from train_tripso_with_gene_emb import (
    DEFAULT_SEED,
    EMB_MAP,
    SEEDS,
    get_output_dir,
    resolve_run,
    str2bool,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR  = Path(__file__).parent.resolve()
MODEL_DIR = ROOT_DIR / "TAHOE_global_model"
GPDB_PATH = ROOT_DIR / "gpdb_tahoe.csv"
DATA_DIR  = Path(
    "/lustre/scratch126/cellgen/lotfollahi/ha11/tripso"
    "/10_revisions_tahoe/data/processed/input_dataset"
)

TISSUE = "tahoe"


# ── Checkpoint symlink ────────────────────────────────────────────────────────

def setup_checkpoint_symlink(model_dir: Path):
    """Create {model_dir}/checkpoints/last.ckpt → ../model.ckpt.

    tripso.gpEval always looks for {output_dir}/checkpoints/last.ckpt, but the
    W&B download places the file at TAHOE_global_model/model.ckpt. Runs trained
    here already write checkpoints/last.ckpt, so this is a no-op for them.
    """
    ckpt_link = model_dir / "checkpoints" / "last.ckpt"
    if ckpt_link.exists():
        return
    flat_ckpt = model_dir / "model.ckpt"
    if not flat_ckpt.exists():
        raise FileNotFoundError(
            f"No checkpoint found for {model_dir}: neither "
            f"checkpoints/last.ckpt nor model.ckpt exists."
        )
    ckpt_link.parent.mkdir(parents=True, exist_ok=True)
    ckpt_link.symlink_to(flat_ckpt)
    print(f"Created symlink: {ckpt_link} → {flat_ckpt}")


# ── Main logic ────────────────────────────────────────────────────────────────

def generate_embeddings(model_dir: Path, model_type: str, splits: list,
                        data_dir: Path = DATA_DIR, gpdb_path: Path = GPDB_PATH):
    setup_checkpoint_symlink(model_dir)
    print(f"\n=== Generating GP embeddings | {model_dir} | {model_type} ===")

    gp_eval = tripso.gpEval(
        dataset_path=str(data_dir),
        gpdb_path=str(gpdb_path),
        output_dir=str(model_dir),
        tissue=TISSUE,
        model_type=model_type,
        # Split seed, NOT the model seed — pinned at 0 for every run so all seeds are
        # scored on the same test set (see the module docstring).
        seed=0,
    )

    for split in splits:
        print(f"  Generating {split} embeddings...")
        gp_eval.generate_embeddings(split=split, precision="bf16-mixed")

    print(f"  Done → {model_dir}/embeddings/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate GP embeddings from a trained TAHOE model."
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--emb_name", choices=sorted(EMB_MAP),
        help=(
            "Use the gene-embedding ablation run for this embedding "
            "(runs_gene_emb/...). Omit both --emb_name and --model_dir to use "
            "the reference TAHOE_global_model/."
        ),
    )
    src.add_argument(
        "--model_dir",
        help="Explicit tripso output directory (overrides --emb_name).",
    )
    p.add_argument(
        "--tripso_latent_size", default="original", choices=["original", "reduce"],
        help=(
            "With --emb_name: which run to read, matching the flag the model was "
            "trained with (default: original)."
        ),
    )
    p.add_argument(
        "--seed", default=DEFAULT_SEED, type=int, choices=SEEDS,
        help=(
            "With --emb_name: which model seed's run directory to read "
            "(runs_gene_emb/{run}/seed_{seed}/, default 0). This never changes the "
            "gpEval split seed, which is fixed at 0."
        ),
    )
    p.add_argument(
        "--stage", default="base", choices=["base", "global"],
        help=(
            "With --emb_name: which stage's output directory to read. Default 'base', "
            "since the gene-embedding ablation trains the Base model only."
        ),
    )
    p.add_argument(
        "--model_type", default=None, choices=["Base", "Global"],
        help="Model class to load (default: inferred from --stage, or Global).",
    )
    p.add_argument(
        "--splits", nargs="+", default=["train", "test"],
        help="Splits to generate (default: train test).",
    )
    p.add_argument(
        "--freeze_gene_emb", default=True, type=str2bool,
        help=(
            "Keep the pretrained gene (word) embeddings frozen. True (default) is tripso's "
            "own default and writes to runs_gene_emb/{emb}_h{dim}/; False makes them "
            "trainable and appends '_update_emb'. Matches "
            "the perturbseq and endometrium scripts."
        ),
    )
    p.add_argument("--data_dir", default=str(DATA_DIR), help="Tokenised dataset path.")
    p.add_argument("--gpdb_path", default=str(GPDB_PATH), help="Gene-program database csv.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.model_dir:
        model_dir = Path(args.model_dir).resolve()
        model_type = args.model_type or "Global"
    elif args.emb_name:
        run_name, _, _ = resolve_run(
            args.emb_name, args.tripso_latent_size, args.freeze_gene_emb
        )
        model_dir = get_output_dir(run_name, args.stage, args.seed)
        model_type = args.model_type or args.stage.capitalize()
    else:
        model_dir = MODEL_DIR
        model_type = args.model_type or "Global"

    generate_embeddings(
        model_dir=model_dir,
        model_type=model_type,
        splits=args.splits,
        data_dir=Path(args.data_dir),
        gpdb_path=Path(args.gpdb_path),
    )


if __name__ == "__main__":
    main()
