"""Train Base or Global Tripso model for a given ablation run.

Always run Base first, then Global (Global initialises from Base).

Usage:
    python scripts/02_train.py --run main   --seed 0 --model_type Base
    python scripts/02_train.py --run main   --seed 0 --model_type Global
    python scripts/02_train.py --run no_hvg --seed 0 --model_type Base

Outputs:
    runs/{run}/seed_{s}/output_base/    (Base)
    runs/{run}/seed_{s}/output_global/  (Global)
"""

import argparse
import os
import sys

import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    ROOT_DIR, GPDB_PATH,
    TRAINING_RUNS, TOKENIZATION_VARIANTS,
    get_tokenized_dir, get_input_h5ad_dir,
    get_base_model_dir, get_global_model_dir,
)

import tripso


# ── Fixed hyperparameters (shared across all runs) ──────────────────────────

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

GLOBAL_KWARGS = dict(
    batch_size=64,
    mgm=0.25,
    n_heads=8,
    n_epochs=5,
    n_blocks=2,
    weight_decay=1e-4,
    lr=1e-3,
    sampler='weighted',
    sample_by='Sorting',
    precision='bf16-mixed',
    fm_encoder_pkg='from_scratch',
    use_gene_embeddings='gf-12L-95M-i4096',
    global_loss='reconstruction',
    reconstruction_loss='nb',
    global_attn_heads=8,
    global_attn_dropout=0.2,
    gp_latent_size=256,
)


def get_emb_hidden_size(use_gene_embeddings):
    """Native embedding dim -> Base hidden_size.

    None (random init) and the Geneformer word-embedding tag both use 512; a .pt
    lookup table uses its second dimension (e.g. scGPT 512, STATE-raw 5120)."""
    if use_gene_embeddings is None or use_gene_embeddings == 'gf-12L-95M-i4096':
        return 512
    import torch
    w = torch.load(use_gene_embeddings, map_location='cpu')
    return int(w.shape[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()),
                        help='Run name (see config.TRAINING_RUNS)')
    parser.add_argument('--seed', required=True, type=int,
                        help='Random seed')
    parser.add_argument('--model_type', required=True, choices=['Base', 'Global'],
                        help='Which model stage to train')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override the Base batch size (e.g. 128 on an OOM resubmit)')
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed
    model_type = args.model_type

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid seeds: {run_cfg['seeds']}")

    tok_variant = run_cfg['tokenization']
    dataset_path = get_tokenized_dir(tok_variant)
    gp_inputs = run_cfg['gp_inputs']
    global_training = run_cfg['global_training']
    warmup = run_cfg['warmup']

    # Compute all_genes from the tokenization variant
    tok_cfg = TOKENIZATION_VARIANTS[tok_variant]
    gpdb = pd.read_csv(GPDB_PATH)
    all_genes_set = set()
    for gp in tok_cfg['gps']:
        if gp in gpdb.columns:
            all_genes_set.update(gpdb[gp].dropna().values)
    if tok_cfg['include_hvg']:
        from config import DATA_PATH
        zeng = sc.read_h5ad(DATA_PATH)
        hvg = zeng[:, zeng.var['HVG_intersect3000']].var_names
        all_genes_set.update(hvg)
    all_genes = list(all_genes_set)

    bert_config = {**BERT_CONFIG, 'max_seq_len': len(all_genes)}

    # ── Per-run overrides ───────────────────────────────────────────────────
    # Longer Base training (n_epochs) and the gene-embedding ablation
    # ('emb' block sets the lookup table, gp_latent_size, freeze flag, and the
    # matching Base hidden_size).
    base_kwargs = dict(BASE_KWARGS)
    if 'n_epochs' in run_cfg:
        base_kwargs['n_epochs'] = run_cfg['n_epochs']
    # Per-run batch size (e.g. 1-GPU runs at 512 to match a 4 x 128 effective
    # batch); --batch_size overrides it.
    if 'batch_size' in run_cfg:
        base_kwargs['batch_size'] = run_cfg['batch_size']
    if args.batch_size is not None:
        base_kwargs['batch_size'] = args.batch_size
    # Large-GP ablation: a per-run gpdb (e.g. GATA1+TAL1 merged). all_genes above
    # still uses the main gpdb vocab, which is a superset of any run's GP genes.
    gpdb_path = run_cfg.get('gpdb_path', GPDB_PATH)
    emb = run_cfg.get('emb')
    if emb is not None:
        base_kwargs['use_gene_embeddings'] = emb['use_gene_embeddings']
        base_kwargs['gp_latent_size'] = emb['gp_latent_size']
        bert_config = {
            **bert_config,
            'hidden_size': get_emb_hidden_size(emb['use_gene_embeddings']),
            'freeze_word_embeddings': emb['freeze'],
        }

    print(f'\n=== Training {model_type} | run={run_name} | seed={seed} ===')
    print(f'  tokenization={tok_variant}  global_training={global_training}  warmup={warmup}')
    print(f'  gp_inputs={gp_inputs}  all_genes={len(all_genes)}')
    print(f'  n_epochs={base_kwargs["n_epochs"]}  gp_latent_size={base_kwargs["gp_latent_size"]}  '
          f'hidden_size={bert_config["hidden_size"]}  batch_size={base_kwargs["batch_size"]}')
    if emb is not None:
        print(f'  emb: use_gene_embeddings={emb["use_gene_embeddings"]}  freeze={emb["freeze"]}')

    if model_type == 'Base':
        output_dir = get_base_model_dir(run_name, seed)
        os.makedirs(output_dir, exist_ok=True)

        tripso.train(
            dataset_path=dataset_path,
            gpdb_path=gpdb_path,
            output_dir=output_dir,
            tissue='zeng',
            model_type='Base',
            bert_config=bert_config,
            seed=seed,
            all_genes=all_genes,
            gp_inputs=gp_inputs,
            warmup=warmup,
            data_seed = 0,
            **base_kwargs,
        )

    elif model_type == 'Global':
        base_model_dir = get_base_model_dir(run_name, seed)
        if not os.path.exists(os.path.join(base_model_dir, 'checkpoints', 'last.ckpt')):
            raise FileNotFoundError(
                f"Base model checkpoint not found at {base_model_dir}. "
                "Run with --model_type Base first."
            )

        output_dir = get_global_model_dir(run_name, seed)
        os.makedirs(output_dir, exist_ok=True)

        adata_path = os.path.join(get_input_h5ad_dir(tok_variant), 'zeng_gp_genes.h5ad')

        tripso.train(
            dataset_path=dataset_path,
            gpdb_path=gpdb_path,
            output_dir=output_dir,
            tissue='zeng',
            model_type='Global',
            bert_config=bert_config,
            seed=seed,
            all_genes=all_genes,
            gp_inputs=gp_inputs,
            global_training=global_training,
            path_to_base_model=base_model_dir,
            adata_path=adata_path,
            warmup=warmup,
            data_seed = 0,
            **GLOBAL_KWARGS,
        )

    print(f'\nDone. Output -> {output_dir}')


if __name__ == '__main__':
    main()
