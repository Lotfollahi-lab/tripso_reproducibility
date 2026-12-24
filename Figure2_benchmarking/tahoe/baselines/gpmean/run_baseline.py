"""gpMean baseline for TAHOE: GP embeddings by averaging FM gene embeddings.

Zero-shot foundation-model baseline. For each cell, the GP embedding is the mean
of the FM's per-gene contextual embeddings over the genes belonging to the GP
(tripso's AverageNonZero). Uses gpEvalFMBaseline (model_type='Mean'), which reuses
tripso's txDataModule -> the exact same seed-0 split as the TAHOE global tripso run
in TAHOE_global_model/embeddings.

This is the tripso-native path, used for the FMs whose gene encoder plugs straight
into tripso's dataloader — Geneformer (and Tahoe70M). The scGPT / STATE / Tahoe-x1
production runs in this directory instead use the standalone streaming extractors
(scgpt_gp_cell_embeddings.py, state_gp_cell_embeddings.py,
tahoe_gp_cell_embeddings.py), which read the raw-count h5ad and take the split
verbatim from TAHOE_global_model/embeddings. Both paths write the same layout.

Outputs (canonical HF layout, shared with the tripso model + other baselines):
    runs/{run_name}/embeddings/{train,test}_set/

Usage:
    python baselines/gpmean/run_baseline.py --model_name geneformer --batch_size 128
    python baselines/gpmean/run_baseline.py --model_name tahoe_70m --batch_size 64 --splits test
"""

import argparse
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parents[2]        # tahoe/
REPRO_ROOT = ROOT_DIR.parent
ABLATION_DIR = REPRO_ROOT / '02.2_benchmark_gene_emb_ablation'

GPDB_PATH = ROOT_DIR / 'gpdb_tahoe.csv'

# Tokenized TAHOE HF dataset — same path the TAHOE global model was trained /
# embedded from (see generate_embeddings_tahoe.py), so seed=0 reproduces its split.
DATA_DIR = Path(
    '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso'
    '/10_revisions_tahoe/data/processed/input_dataset'
)

# scFM checkpoints live in the gene-embedding-ablation benchmark dir.
SCGPT_CKPT = '/lustre/scratch126/cellgen/lotfollahi/hk11/scGPT_models/scGPT_human'
STATE_CKPT = ABLATION_DIR / 'models/state/SE-600M/se600m_epoch16.ckpt'
STATE_PROTEIN_EMB = ABLATION_DIR / 'models/state/SE-600M/protein_embeddings.pt'
TAHOE_CKPT = ABLATION_DIR / 'job_scripts/hf_cache/models--tahoebio--Tahoe-x1/snapshots/d218a580b9c2500ae9dfc8367a398545e6f017a8/70m-model'
TAHOE_1B_CKPT = ABLATION_DIR / 'job_scripts/hf_cache/models--tahoebio--Tahoe-x1/snapshots/d218a580b9c2500ae9dfc8367a398545e6f017a8/1b-model'

# Geneformer model used to tokenise TAHOE — needed by txDataModule.
# Matches train_tripso.py (use_gene_embeddings='gf-12L-95M-i4096').
TOKENIZER_NAME = 'gf-12L-95M-i4096'

MODEL_NAMES = ['geneformer', 'scgpt', 'tahoe_70m', 'tahoe_1b', 'state']

# runs/ subdirectory per model. Geneformer MUST stay `runs/geneformer`: the scGraph
# benchmark hardcodes that path and gates on its existence
# (MODEL_PATHS in evaluation_metrics/scgraph/run_scgraph_tahoe.py), and it matches the
# Norman / Zhu T-cell layout. The `_gp` suffix on the others follows the naming of the
# custom-extractor runs (runs/scgpt_gp, runs/state_gp).
RUN_NAMES = {
    'geneformer': 'geneformer',
    'scgpt': 'scgpt_gp_tripso_path',      # production scGPT run is runs/scgpt_gp
    'tahoe_70m': 'tahoe_70m_gp',          # production Tahoe run is runs/tahoe_from_tuto
    'tahoe_1b': 'tahoe_1b_gp',
    'state': 'state_gp_tripso_path',      # production STATE run is runs/state_gp
}

COMMON_KWARGS = dict(
    gp_latent_size=256,
    n_blocks=2,
    num_heads=8,
    mgm_mask_ratio=0.25,
    do_ensembl_conversion=True,
)


def build_evaluator(model_name: str, batch_size: int, run_name: str):
    import pandas as pd
    from tripso.Evaluate.downstream import gpEvalFMBaseline

    gpdb = pd.read_csv(GPDB_PATH)
    gp_inputs = gpdb.columns.tolist()

    shared = dict(
        gpdb_path=str(GPDB_PATH),
        dataset_path=str(DATA_DIR),
        output_dir=str(ROOT_DIR / 'runs' / run_name),
        batch_size=batch_size,
        seed=0,
        gp_inputs=gp_inputs,
        gene_format='symbol',              # gpdb_tahoe.csv stores gene symbols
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
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument(
        '--splits', nargs='+', default=['test'], choices=['train', 'test', 'val'],
        help='Splits to embed. Default test only, matching the scGPT/STATE/Tahoe '
             'gpMean runs in runs/ and every downstream TAHOE eval '
             '(linear probe, UPR centroid cosine), which all read test_set.',
    )
    p.add_argument(
        '--precision', default='bf16-mixed',
        help="Trainer precision. bf16-mixed matches generate_embeddings_tahoe.py "
             "and the mixed-precision autocast used by the custom extractors; "
             "pass 32 for full precision.",
    )
    p.add_argument(
        '--run_name', default=None,
        help='Override the runs/ subdirectory (default: per-model name in RUN_NAMES).',
    )
    args = p.parse_args()

    run_name = args.run_name or RUN_NAMES[args.model_name]

    print(f'Loading evaluator: {args.model_name} -> runs/{run_name}')
    evaluator = build_evaluator(args.model_name, args.batch_size, run_name)

    for split in args.splits:
        print(f'\n=== Generating {split} embeddings ===')
        evaluator.generate_embeddings(split=split, precision=args.precision)

    print(f'\nDone: embeddings -> runs/{run_name}/embeddings/')


if __name__ == '__main__':
    main()
