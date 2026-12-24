"""
Generate GP embeddings from a trained model (gene embedding ablation).

For the standard (reduce) case, reads from the Global model.
For the full-dim (original) case, reads from the Base model at runs/{emb_name}_h{hidden_size}/.

Usage
-----
    python generate_embeddings.py --emb_name geneformer --seed 0
    python generate_embeddings.py --emb_name geneformer --seed 0 --tripso_latent_size original

    # full-dim run whose Global stage was trained on top of its Base: --model_stage
    # overrides the stage --tripso_latent_size would otherwise imply, so the export
    # carries cell_token -> runs/{run}/seed_N/output_global/embeddings/
    python generate_embeddings.py --emb_name geneformer --seed 0 \
        --tripso_latent_size original --freeze_gene_emb false --model_stage global

    # nonlinearity ablation: same checkpoint, per-GP transformers replaced by a masked
    # mean over the GP's gene embeddings -> runs/{run}/seed_N/output_base_gpmean/
    python generate_embeddings.py --emb_name geneformer --seed 0 \
        --tripso_latent_size original --gp_aggregation mean
"""

import argparse
from pathlib import Path

import torch
import tripso
from tripso.Evaluate.downstream import gpMeanEval

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()

PERTURBSEQ_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/perturbseq"
)
DATA_DIR  = PERTURBSEQ_DIR / "data/processed/input_dataset"
GPDB_PATH = PERTURBSEQ_DIR / "gpdb_progeny_tnfa_tgfb.csv"

EMB_DIR = ROOT_DIR / "gene_embeddings/tripso"

TISSUE = "pert"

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
    # Geneformer-V2-104M (12 layers, 768-d) — the newer V2 checkpoint alongside the 512-d
    # gf-12L-95M-i4096 above. See train.py's EMB_MAP for why it is a .pt rather than a
    # string, and scripts/extract_geneformer_gene_emb.py for why its rows need no remap.
    "geneformer_104m": str(EMB_DIR / "geneformer_104m.pt"),
    "scgpt":         str(EMB_DIR / "scgpt.pt"),
    "tahoe_70m":     str(EMB_DIR / "tahoe_70m.pt"),
    "tahoe_1b":      str(EMB_DIR / "tahoe_1b.pt"),
    "state_raw":     str(EMB_DIR / "state_raw.pt"),
    "state_learned": str(EMB_DIR / "state_learned.pt"),
}

SEEDS = [0, 1, 2]

# The train/val/test split seed. Fixed across model seeds so every seed of a run is
# trained AND embedded on the same partition; see generate_embeddings() and train.py.
DATA_SEED = 0

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_hidden_size(use_gene_embeddings) -> int:
    if use_gene_embeddings is None:
        return 512
    if use_gene_embeddings == "gf-12L-95M-i4096":
        return 512
    if isinstance(use_gene_embeddings, str) and use_gene_embeddings.endswith(".pt"):
        pt_path = Path(use_gene_embeddings)
        if not pt_path.exists():
            raise FileNotFoundError(f"Gene embedding file not found: {pt_path}")
        w = torch.load(pt_path, map_location="cpu")
        return int(w.shape[1])
    return 512


def resolve_emb(emb_name: str, seed: int):
    """Gene-embedding spec for this run; mirrors train.py's resolve_emb.

    Only used here to derive hidden_size for the run-directory name (gpEval rebuilds the
    model from the checkpoint), but kept identical to train.py so the two cannot drift.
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
    """Must stay in step with train.py's get_run_name."""
    name = emb_name if tripso_latent_size == "reduce" else f"{emb_name}_h{hidden_size}"
    return name if freeze_gene_emb else f"{name}_update_emb"


def str2bool(v: str) -> bool:
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {v!r}")


def get_output_dir(run_name: str, seed: int, stage: str, run_dir=None) -> Path:
    """Where this run lives. `run_dir` overrides the derived runs/{run_name}/seed_{n} path;
    must match the value given to train.py."""
    if run_dir is not None:
        return Path(run_dir) / f"output_{stage}"
    return ROOT_DIR / "runs" / run_name / f"seed_{seed}" / f"output_{stage}"


# ── Main logic ────────────────────────────────────────────────────────────────

def generate_embeddings(seed: int, run_name: str, model_stage: str,
                        gp_aggregation: str = "cls",
                        split_indices=None, run_dir=None):
    """Embed with a trained model.

    gp_aggregation='cls' (default) is the normal path: the per-GP transformer's <GP>
    token, written to output_{stage}/embeddings/.

    gp_aggregation='mean' is the nonlinearity ablation: the same
    checkpoint and the same trained gene encoder, but each per-GP transformer is
    replaced by a masked mean over the GP's genes. Because the GP loss is detached
    from the gene encoder, the pooled gene embeddings are bit-identical to the ones
    the transformer sees, so the aggregator is the only difference. Written to a
    sibling output_{stage}_gpmean/embeddings/ so the output_{stage}/ embeddings are untouched.
    """
    ckpt_dir = get_output_dir(run_name, seed, model_stage, run_dir)

    if gp_aggregation == "mean":
        evaluator_cls = gpMeanEval
        output_dir = ckpt_dir.parent / f"output_{model_stage}_gpmean"
    else:
        evaluator_cls = tripso.gpEval
        output_dir = ckpt_dir

    print(f"\n=== Embeddings | run={run_name} | seed={seed} | model_stage={model_stage} "
          f"| data_seed={DATA_SEED} | gp_aggregation={gp_aggregation} ===")

    # seed=DATA_SEED, NOT the model seed. gpEval has a single `seed` and hands it straight
    # to txDataModule (Evaluate/downstream.py -> txDataModule(seed=self.seed)), where it is
    # the generator for the train/val/test `random_split` (Datamodules/datamodule.py:351).
    # train.py pins the training split with data_seed=0 while varying the model seed, so
    # passing the model seed here would read a DIFFERENT split than the model was trained
    # on -- two independent draws whose test sets overlap only ~10%. The checkpoint is
    # located as output_dir/checkpoints/last.ckpt, independent of seed, so pinning this is
    # safe and does not change which model is loaded.
    gp_eval = evaluator_cls(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        # Checkpoint is read from path_to_trained_model/checkpoints/last.ckpt while
        # embeddings are written under output_dir, so the mean arm can share the
        # trained run's checkpoint without writing into its directory.
        path_to_trained_model=str(ckpt_dir),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type=model_stage.capitalize(),
        seed=DATA_SEED,
        # When set, the same fixed split the model was trained on is re-used here, so
        # `split` selects the trained partition rather than a fresh random draw.
        split_indices=split_indices,
    )

    for split in ["train", "test"]:
        print(f"  Generating {split} embeddings...")
        gp_eval.generate_embeddings(split=split, precision="bf16-mixed")

    print(f"  Done → {output_dir}/embeddings/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate GP embeddings from a trained model."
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
        "--tripso_latent_size", default="reduce", choices=["original", "reduce"],
        help=(
            "'reduce' (default): reads Global model from runs/{emb_name}/; "
            "'original': reads Base model from runs/{emb_name}_h{hidden_size}/."
        ),
    )
    p.add_argument(
        "--freeze_gene_emb", default=True, type=str2bool,
        help=(
            "Whether the run being read back was trained with frozen gene embeddings. "
            "False selects the '_update_emb' run directory. Must match the training call."
        ),
    )
    p.add_argument(
        "--model_stage", default=None, choices=["base", "global"],
        help=(
            "Which trained stage to read back. By default this follows "
            "--tripso_latent_size ('original' -> base, 'reduce' -> global), which is the "
            "stage each grid trains. Pass it explicitly for the off-diagonal case: a "
            "full-dim run whose Global stage was trained on top of its Base, where the "
            "default would read the Base checkpoint and so never emit cell_token."
        ),
    )
    p.add_argument(
        "--gp_aggregation", default="cls", choices=["cls", "mean"],
        help=(
            "How each GP is pooled. 'cls' (default) is the per-GP transformer's <GP> "
            "token -> output_{stage}/embeddings/. 'mean' replaces the per-GP "
            "transformers with a masked mean over the GP's gene embeddings "
            "(nonlinearity ablation), reusing the same checkpoint -> "
            "output_{stage}_gpmean/embeddings/."
        ),
    )
    p.add_argument(
        "--split_indices", default=None,
        help=(
            "Path to the .npz with 'train'/'val'/'test' index arrays the model was trained "
            "with. Must match the value given to train.py, or the embedded splits will not "
            "be the trained ones."
        ),
    )
    p.add_argument(
        "--run_dir", default=None,
        help="Override the run location; must match the value given to train.py.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    use_gene_embeddings = resolve_emb(args.emb_name, args.seed)

    hidden_size = get_hidden_size(use_gene_embeddings)
    run_name = get_run_name(args.emb_name, hidden_size, args.tripso_latent_size,
                            args.freeze_gene_emb)
    default_stage = "base" if args.tripso_latent_size == "original" else "global"
    model_stage = args.model_stage or default_stage

    generate_embeddings(args.seed, run_name, model_stage,
                        gp_aggregation=args.gp_aggregation,
                        split_indices=args.split_indices, run_dir=args.run_dir)
    print(f"\nDone: Embeddings | {run_name} | seed={args.seed}")


if __name__ == "__main__":
    main()
