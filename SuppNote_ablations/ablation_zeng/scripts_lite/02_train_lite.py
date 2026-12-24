"""Train the Tripso *Lite* base model (base only) for the Zeng study.

Same configuration as the ``main`` Base run in ``scripts/02_train.py`` but with
``model_type='Lite'`` (single shared encoder backbone + per-GP MLM heads) and
no Global stage. The ``--run`` argument selects one of the Lite runs defined in
``config.LITE_RUNS`` (the full-GP baseline ``lite`` or a 1/5/20-GP variant).

Usage:
    python scripts_lite/02_train_lite.py --run lite       --seed 0
    python scripts_lite/02_train_lite.py --run lite_5gp   --seed 0
    python scripts_lite/02_train_lite.py --run lite_1gp_TAL1 --seed 0

Outputs:
    runs/{run}/seed_{s}/output_base/
"""

import argparse
import os
import sys

import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, DATA_PATH,
    LITE_RUNS, TOKENIZATION_VARIANTS,
    get_tokenized_dir, get_lite_model_dir,
)

import tripso


# ── Fixed hyperparameters (mirror scripts/02_train.py Base config verbatim) ──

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='lite', choices=list(LITE_RUNS.keys()),
                        help='Lite run name (see config.LITE_RUNS)')
    parser.add_argument('--seed', required=True, type=int, help='Random seed')
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed

    run_cfg = LITE_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid seeds: {run_cfg['seeds']}")

    tok_variant = run_cfg['tokenization']
    dataset_path = get_tokenized_dir(tok_variant)
    gp_inputs = run_cfg['gp_inputs']
    warmup = run_cfg['warmup']

    # Compute all_genes from the tokenization variant (same as scripts/02_train.py)
    tok_cfg = TOKENIZATION_VARIANTS[tok_variant]
    gpdb = pd.read_csv(GPDB_PATH)
    all_genes_set = set()
    for gp in tok_cfg['gps']:
        if gp in gpdb.columns:
            all_genes_set.update(gpdb[gp].dropna().values)
    if tok_cfg['include_hvg']:
        zeng = sc.read_h5ad(DATA_PATH)
        hvg = zeng[:, zeng.var['HVG_intersect3000']].var_names
        all_genes_set.update(hvg)
    all_genes = list(all_genes_set)

    bert_config = {**BERT_CONFIG, 'max_seq_len': len(all_genes)}

    output_dir = get_lite_model_dir(run_name, seed)
    os.makedirs(output_dir, exist_ok=True)

    print(f'\n=== Training Lite (base) | run={run_name} | seed={seed} ===')
    print(f'  tokenization={tok_variant}  warmup={warmup}')
    print(f'  gp_inputs={gp_inputs}  all_genes={len(all_genes)}')

    tripso.train(
        dataset_path=dataset_path,
        gpdb_path=GPDB_PATH,
        output_dir=output_dir,
        tissue='zeng',
        model_type='Lite',
        bert_config=bert_config,
        seed=seed,
        all_genes=all_genes,
        gp_inputs=gp_inputs,
        warmup=warmup,
        data_seed=0,
        **BASE_KWARGS,
    )

    print(f'\nDone. Output -> {output_dir}')


if __name__ == '__main__':
    main()
