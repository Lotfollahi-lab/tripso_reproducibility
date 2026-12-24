"""Train the Base Tripso model for the noisy-GP ablation.

Each seed uses its own GPDB (gpdb_noisy_seed{seed}.csv), so the noise sampling
and model weight initialisation are jointly controlled by --seed.  data_seed is
fixed at 0 across all runs.  Embeddings are extracted directly from the Base
model (no Global stage needed for this ablation).

--run ikzf1_cardiac trains the same model with gpdb_ikzf1_cardiac_seed{seed}.csv
(the noisy gpdb + GP_IKZF1_CARDIAC). It reuses the noisy_gp tokenization and runs
on 1 GPU with batch_size=512, matching the 4 x 128 effective batch of noisy_gp.

Usage:
    python scripts/02_train.py --seed 0
    python scripts/02_train.py --seed 1
    python scripts/02_train.py --seed 2
    python scripts/02_train.py --run ikzf1_cardiac --seed 0

Outputs:
    runs/{run}/seed_{seed}/output_base/
"""

import argparse
import os

import pandas as pd
import scanpy as sc

import tripso

ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(ROOT_DIR, 'data', 'processed', 'zeng.h5ad')
DATASET_PATH = os.path.join(ROOT_DIR, 'data', 'processed', 'input_dataset', 'noisy_gp')

# run name -> (gpdb file prefix, overrides of BASE_KWARGS)
RUNS = {
    'noisy_gp':      ('gpdb_noisy',         {}),
    'ikzf1_cardiac': ('gpdb_ikzf1_cardiac', {'batch_size': 512}),
}


def gpdb_path(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, f'{RUNS[run][0]}_seed{seed}.csv')

def base_model_dir(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}', 'output_base')


# ── Fixed hyperparameters ────────────────────────────────────────────────────

BERT_CONFIG = {
    'hidden_size': 512,
    'num_hidden_layers': 2,
    'num_attention_heads': 8,
    'tokenization_input_size': 4096,
    'mlm_masking_prob': 0.25,
    'use_pos_emb': 'sin_cos',
    'use_l2_norm': False,
    'tokenization_vocab_size': 20275,
    'torch_dtype': 'bf16',
    'use_flash': True,
}

BASE_KWARGS = dict(
    batch_size=128,
    mgm=0.25,
    n_heads=8,
    n_epochs=20,
    n_blocks=2,
    weight_decay=1e-4,
    lr=1e-4,
    lr_scheduler='ReduceLROnPlateau',
    sampler='weighted',
    sample_by='Sorting',
    precision='bf16-mixed',
    fm_encoder_pkg='from_scratch',
    use_l2_norm=False,
    use_gene_embeddings='gf-12L-95M-i4096',
    use_flash=True,
    use_pos_emb='sin_cos',
    init_sparsity=0,
    gp_latent_size=256,
)


def build_all_genes(run: str, seed: int):
    """Gene union from the seed-specific GPDB + HVG (constant across seeds and runs)."""
    gpdb = pd.read_csv(gpdb_path(run, seed))
    genes = set()
    for col in gpdb.columns:
        genes.update(gpdb[col].dropna().values)
    zeng = sc.read_h5ad(DATA_PATH)
    hvg = zeng[:, zeng.var['HVG_intersect3000']].var_names
    genes.update(hvg)
    return list(genes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int, choices=[0, 1, 2])
    parser.add_argument('--run', default='noisy_gp', choices=list(RUNS))
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override the run batch_size (e.g. 128 after a CUDA OOM at 512)')
    args = parser.parse_args()

    seed      = args.seed
    run       = args.run
    this_gpdb = gpdb_path(run, seed)

    if not os.path.exists(this_gpdb):
        raise FileNotFoundError(
            f'{this_gpdb} not found. Run scripts/00_make_gpdb.py '
            '(or 00b_make_gpdb_ikzf1_cardiac.py) first.'
        )
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f'Tokenized dataset not found at {DATASET_PATH}. '
            'Run scripts/01_tokenize.py first.'
        )

    all_genes   = build_all_genes(run, seed)
    bert_config = {**BERT_CONFIG, 'max_seq_len': len(all_genes)}
    base_kwargs = {**BASE_KWARGS, **RUNS[run][1]}
    if args.batch_size is not None:
        base_kwargs['batch_size'] = args.batch_size

    print(f'\n=== Training Base | run={run} | seed={seed} ===')
    print(f'  GPDB      : {this_gpdb}')
    print(f'  all_genes : {len(all_genes)}')
    print(f'  batch_size: {base_kwargs["batch_size"]}')

    output_dir = base_model_dir(run, seed)
    os.makedirs(output_dir, exist_ok=True)

    tripso.train(
        dataset_path=DATASET_PATH,
        gpdb_path=this_gpdb,
        output_dir=output_dir,
        tissue='zeng',
        model_type='Base',
        bert_config=bert_config,
        seed=seed,
        all_genes=all_genes,
        gp_inputs=None,
        warmup=10,
        data_seed=0,
        **base_kwargs,
    )

    print(f'\nDone. Output -> {output_dir}')


if __name__ == '__main__':
    main()
