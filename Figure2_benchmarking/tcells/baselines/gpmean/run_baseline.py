"""gpMean baseline for Zhu T-cells: GP embeddings by averaging FM gene embeddings.

Zero-shot foundation-model baseline. For each cell, the GP embedding is the mean
of the FM's per-gene contextual embeddings over the genes belonging to the GP
(tripso's AverageNonZero). Uses gpEvalFMBaseline (model_type='Mean'), which reuses
tripso's txDataModule -> the exact same seed-0 split as the tripso model.

This script covers the FMs whose gene encoder plugs into tripso's dataloader:
Geneformer and Tahoe70M (also scgpt/state/tahoe_1b entries for completeness, though
scGPT/STATE production runs use the custom scripts in this dir).

Outputs (canonical HF layout, shared with the tripso model + other baselines):
    runs/{model_name}/embeddings/{train,test}_set/

Usage:
    python baselines/gpmean/run_baseline.py --model_name geneformer --batch_size 128
    python baselines/gpmean/run_baseline.py --model_name tahoe_70m --batch_size 64
"""

import argparse
import os
import sys
from pathlib import Path

# Make scripts/config.py importable for canonical Zhu T-cell paths.
ZHU_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ZHU_ROOT / 'scripts'))
from config import GPDB_PATH, ROOT_DIR, get_tokenized_dir  # noqa: E402

# scFM checkpoints live in the gene-embedding-ablation benchmark dir.
REPRO_ROOT = Path(ROOT_DIR).parent
ABLATION_DIR = REPRO_ROOT / '02.2_benchmark_gene_emb_ablation'

DATA_DIR = get_tokenized_dir()  # Zhu T-cells tokenized HF dataset

SCGPT_CKPT = '/lustre/scratch126/cellgen/lotfollahi/hk11/scGPT_models/scGPT_human'
STATE_CKPT = ABLATION_DIR / 'models/state/SE-600M/se600m_epoch16.ckpt'
STATE_PROTEIN_EMB = ABLATION_DIR / 'models/state/SE-600M/protein_embeddings.pt'
TAHOE_CKPT = ABLATION_DIR / 'job_scripts/hf_cache/models--tahoebio--Tahoe-x1/snapshots/d218a580b9c2500ae9dfc8367a398545e6f017a8/70m-model'
TAHOE_1B_CKPT = ABLATION_DIR / 'job_scripts/hf_cache/models--tahoebio--Tahoe-x1/snapshots/d218a580b9c2500ae9dfc8367a398545e6f017a8/1b-model'

# Geneformer model used to tokenise Zhu T-cells — needed by txDataModule.
TOKENIZER_NAME = 'gf-12L-95M-i4096'

MODEL_NAMES = ['geneformer', 'scgpt', 'tahoe_70m', 'tahoe_1b', 'state']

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
    gp_inputs = gpdb.columns.tolist()

    shared = dict(
        gpdb_path=str(GPDB_PATH),
        dataset_path=str(DATA_DIR),
        output_dir=os.path.join(ROOT_DIR, 'runs', model_name),
        batch_size=batch_size,
        seed=0,
        gp_inputs=gp_inputs,
        gene_format='symbol',
        tokenizer_fm_encoder_name=TOKENIZER_NAME,
    )

    if model_name == 'geneformer':
        return gpEvalFMBaseline(
            fm_encoder_pkg='geneformer', fm_encoder_name='gf-12L-95M-i4096',
            fmbaseline_kwargs=COMMON_KWARGS, **shared,
        )
    elif model_name == 'scgpt':
        return gpEvalFMBaseline(
            fm_encoder_pkg='scgpt', fm_encoder_name=str(SCGPT_CKPT),
            fmbaseline_kwargs=COMMON_KWARGS, **shared,
        )
    elif model_name == 'tahoe_70m':
        return gpEvalFMBaseline(
            fm_encoder_pkg='tahoe', fm_encoder_name=str(TAHOE_CKPT),
            fmbaseline_kwargs=COMMON_KWARGS, **shared,
        )
    elif model_name == 'tahoe_1b':
        return gpEvalFMBaseline(
            fm_encoder_pkg='tahoe', fm_encoder_name=str(TAHOE_1B_CKPT),
            fmbaseline_kwargs=COMMON_KWARGS, **shared,
        )
    elif model_name == 'state':
        return gpEvalFMBaseline(
            fm_encoder_pkg='state', fm_encoder_name=str(STATE_CKPT),
            fmbaseline_kwargs={
                **COMMON_KWARGS,
                'state_hidden_size': 512,
                'protein_embeddings_path': str(STATE_PROTEIN_EMB),
            },
            **shared,
        )
    raise ValueError(f'Unknown model: {model_name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name', required=True, choices=MODEL_NAMES)
    p.add_argument('--batch_size', type=int, default=32)
    args = p.parse_args()

    print(f'Loading evaluator: {args.model_name}')
    evaluator = build_evaluator(args.model_name, args.batch_size)

    # test set only: the zhu-tcells scFM benchmark embeds all cells but the test split
    # only (the cosine-condition + kNN evals both operate on the test set). This also
    # makes runs/geneformer/embeddings a test-only split source for the scGPT/STATE/Tahoe
    # custom extractors.
    for split in ['test']:
        print(f'\n=== Generating {split} embeddings ===')
        evaluator.generate_embeddings(split=split)

    print(f'\nDone: embeddings -> runs/{args.model_name}/embeddings/')


if __name__ == '__main__':
    main()
