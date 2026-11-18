"""Train Base or Global Tripso model for the T-cell dataset.

Always run Base first, then Global (Global initialises from Base).

Sampling is UNIFORM (sampler=None): genome-scale perturbations, no curated group
balancing.

Usage:
    python scripts/03_train.py --run main --seed 0 --model_type Base
    python scripts/03_train.py --run main --seed 0 --model_type Global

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
    GPDB_PATH, DATA_PATH,
    ALL_GPS, INCLUDE_HVG,
    TRAINING_RUNS,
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
    'freeze_word_embeddings': False,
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
    sampler=None,                 # uniform sampling (no weighted / group balancing)
    precision='bf16-mixed',
    fm_encoder_pkg='from_scratch',
    use_l2_norm=False,
    use_gene_embeddings='gf-12L-95M-i4096',
    use_flash=True,
    use_pos_emb='sin_cos',
    init_sparsity=0,
    gp_latent_size=512,
)

GLOBAL_KWARGS = dict(
    batch_size=64,
    mgm=0.25,
    n_heads=8,
    n_epochs=5,
    n_blocks=2,
    weight_decay=1e-4,
    lr=1e-3,
    sampler=None,                 # uniform sampling (no weighted / group balancing)
    precision='bf16-mixed',
    fm_encoder_pkg='from_scratch',
    use_gene_embeddings='gf-12L-95M-i4096',
    global_loss='reconstruction',
    reconstruction_loss='nb',
    global_attn_heads=8,
    global_attn_dropout=0.2,
    gp_latent_size=512,
)


def compute_all_genes():
    """Genes in the tokenization vocabulary = GP union (+ HVG), present in data."""
    adata = sc.read_h5ad(DATA_PATH, backed = 'r')
    gpdb = pd.read_csv(GPDB_PATH)
    gp_genes = set()
    for gp in ALL_GPS:
        gp_genes.update(gpdb[gp].dropna().values)
    if INCLUDE_HVG:
        gp_genes.update(adata.var_names[adata.var['highly_variable']])
    return [g for g in gp_genes if g in set(adata.var_names)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--model_type', required=True, choices=['Base', 'Global'])
    args = parser.parse_args()

    run_name, seed, model_type = args.run, args.seed, args.model_type

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid seeds: {run_cfg['seeds']}")

    dataset_path = get_tokenized_dir()
    gp_inputs = run_cfg['gp_inputs']
    global_training = run_cfg['global_training']
    warmup = run_cfg['warmup']

    all_genes = compute_all_genes()
    bert_config = {**BERT_CONFIG, 'max_seq_len': len(all_genes)}

    print(f'\n=== Training {model_type} | run={run_name} | seed={seed} ===')
    print(f'  global_training={global_training}  warmup={warmup}')
    print(f'  gp_inputs={gp_inputs}  all_genes={len(all_genes)}  sampler=uniform')

    if model_type == 'Base':
        output_dir = get_base_model_dir(run_name, seed)
        os.makedirs(output_dir, exist_ok=True)

        tripso.train(
            dataset_path=dataset_path,
            gpdb_path=GPDB_PATH,
            output_dir=output_dir,
            tissue='zhu_tcells',
            model_type='Base',
            bert_config=bert_config,
            seed=seed,
            all_genes=all_genes,
            gp_inputs=gp_inputs,
            warmup=warmup,
            data_seed=0,
            **BASE_KWARGS,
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

        adata_path = os.path.join(get_input_h5ad_dir(), 'zhu_tcells_gp_genes.h5ad')

        tripso.train(
            dataset_path=dataset_path,
            gpdb_path=GPDB_PATH,
            output_dir=output_dir,
            tissue='zhu_tcells',
            model_type='Global',
            bert_config=bert_config,
            seed=seed,
            all_genes=all_genes,
            gp_inputs=gp_inputs,
            global_training=global_training,
            path_to_base_model=base_model_dir,
            adata_path=adata_path,
            warmup=warmup,
            data_seed=0,
            **GLOBAL_KWARGS,
        )

    print(f'\nDone. Output -> {output_dir}')


if __name__ == '__main__':
    main()
