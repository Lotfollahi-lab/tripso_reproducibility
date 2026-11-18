"""
Run scFM baseline: extract GP embeddings using foundation model encoders.

Uses gpEvalFMBaseline from tripso.Evaluate.downstream, which delegates to
txDataModule (correct padding via custom_collate, exact split via seed=0) and
pl.Trainer.test() (standard embeddings/{split}_set/ output format).

No training is involved — these are zero-shot representations produced by
averaging the foundation model's gene embeddings within each gene program.

Outputs
-------
runs/{model_name}/embeddings/train_set/
runs/{model_name}/embeddings/test_set/

Usage
-----
    python run_baseline.py --model_name geneformer
    python run_baseline.py --model_name scgpt --batch_size 16
    python run_baseline.py --model_name tahoe_70b
    python run_baseline.py --model_name state
"""

import argparse
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()
ABLATION_DIR = ROOT_DIR.parent / "02.2_benchmark_gene_emb_ablation"

DATA_DIR = ROOT_DIR / "data" / "processed" / "input_dataset"
GPDB_PATH = ROOT_DIR / "gpdb_progeny_200.csv"

SCGPT_CKPT = "/lustre/scratch126/cellgen/lotfollahi/hk11/scGPT_models/scGPT_human"
STATE_CKPT = ABLATION_DIR / "models/state/SE-600M/se600m_epoch16.ckpt"
STATE_PROTEIN_EMB = ABLATION_DIR / "models/state/SE-600M/protein_embeddings.pt"
TAHOE_CKPT = ABLATION_DIR / "job_scripts/hf_cache/models--tahoebio--Tahoe-x1/snapshots/d218a580b9c2500ae9dfc8367a398545e6f017a8/70m-model"

# Geneformer model used to tokenise this dataset — needed by txDataModule
TOKENIZER_NAME = "gf-12L-95M-i4096"

MODEL_NAMES = ["geneformer", "scgpt", "tahoe_70b", "state"]

# ── Evaluator factory ─────────────────────────────────────────────────────────

COMMON_KWARGS = dict(
    gp_latent_size=256,
    n_blocks=2,
    num_heads=8,
    mgm_mask_ratio=0.25,
    do_ensembl_conversion=True,
)


def build_evaluator(model_name: str, batch_size: int):
    import pandas as pd
    from tripso.Evaluate.downstream import gpEvalFMBaseline

    gpdb = pd.read_csv(GPDB_PATH)
    gp_inputs = [g for g in gpdb.columns.tolist() if g != "Trail"]

    shared = dict(
        gpdb_path=str(GPDB_PATH),
        dataset_path=str(DATA_DIR),
        output_dir=str(ROOT_DIR / "runs" / model_name),
        batch_size=batch_size,
        seed=0,
        gp_inputs=gp_inputs,
        gene_format='symbol',
        tokenizer_fm_encoder_name=TOKENIZER_NAME,
    )

    if model_name == "geneformer":
        return gpEvalFMBaseline(
            fm_encoder_pkg="geneformer",
            fm_encoder_name="gf-12L-95M-i4096",
            fmbaseline_kwargs=COMMON_KWARGS,
            **shared,
        )
    elif model_name == "scgpt":
        return gpEvalFMBaseline(
            fm_encoder_pkg="scgpt",
            fm_encoder_name=str(SCGPT_CKPT),
            fmbaseline_kwargs=COMMON_KWARGS,
            **shared,
        )
    elif model_name == "tahoe_70b":
        return gpEvalFMBaseline(
            fm_encoder_pkg="tahoe",
            fm_encoder_name=str(TAHOE_CKPT),
            fmbaseline_kwargs=COMMON_KWARGS,
            **shared,
        )
    elif model_name == "state":
        return gpEvalFMBaseline(
            fm_encoder_pkg="state",
            fm_encoder_name=str(STATE_CKPT),
            fmbaseline_kwargs={
                **COMMON_KWARGS,
                "state_hidden_size": 512,
                "protein_embeddings_path": str(STATE_PROTEIN_EMB),
            },
            **shared,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate GP embeddings using a scFM baseline (no training)."
    )
    p.add_argument(
        "--model_name", required=True, choices=MODEL_NAMES,
        help="Foundation model to use as the gene encoder.",
    )
    p.add_argument(
        "--batch_size", type=int, default=32,
        help="Inference batch size (default: 32).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading evaluator: {args.model_name}")
    evaluator = build_evaluator(args.model_name, args.batch_size)

    for split in ["train", "test"]:
        print(f"\n=== Generating {split} embeddings ===")
        evaluator.generate_embeddings(split=split)

    print(f"\nDone: embeddings saved to runs/{args.model_name}/embeddings/")


if __name__ == "__main__":
    main()
