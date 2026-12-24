"""Reusable Base/Global training calls for the Tahoe Tripso pipeline.

Imported by 02_train_tahoe.py. The `overrides` kwargs allow shrinking epochs /
batch_size / limit_*_batches (e.g. for a smoke test) and redirecting paths without
duplicating the config.

Note the obs column is sample_by='moa_fine' (NOT 'moa-fine').
"""

import tripso

from tahoe_common import (
    DATA_DIR,
    GPDB_PATH,
    GP_GENES_H5AD,
    OUTPUT_BASE,
    OUTPUT_GLOBAL,
    SAMPLE_BY,
    TISSUE,
)

FM_EMB = 'gf-12L-95M-i4096'


def _report(tag, kwargs):
    print(f'=== {tag} ===')
    for k in ('output_dir', 'dataset_path', 'n_epochs', 'batch_size', 'sample_by',
              'sampler', 'precision', 'limit_train_batches', 'limit_val_batches'):
        if k in kwargs:
            print(f'  {k} = {kwargs[k]}')


def train_base(all_genes, config_dict, gpdb_path=GPDB_PATH,
               output_dir=OUTPUT_BASE, dataset_path=DATA_DIR, **overrides):
    kwargs = dict(
        dataset_path=dataset_path,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        batch_size=128,
        mgm=0.25,
        tissue=TISSUE,
        model_type='Base',
        n_heads=8,
        n_blocks=2,
        n_epochs=20,
        use_flash=True,
        weight_decay=1e-4,
        lr_scheduler='ReduceLROnPlateau',
        lr=1e-4,
        sampler='weighted',
        sample_by=SAMPLE_BY,
        precision='bf16-mixed',
        fm_encoder_pkg='from_scratch',
        bert_config=config_dict,
        use_l2_norm=False,
        seed=0,
        all_genes=all_genes,
        gp_latent_size=256,
        use_gene_embeddings=FM_EMB,
        use_pos_emb='sin_cos',
        warmup=10,
        init_sparsity=0,
    )
    kwargs.update(overrides)
    _report('Base model', kwargs)
    tripso.train(**kwargs)


def train_global(all_genes, config_dict, gpdb_path=GPDB_PATH,
                 output_dir=OUTPUT_GLOBAL, dataset_path=DATA_DIR,
                 path_to_base_model=OUTPUT_BASE, adata_path=GP_GENES_H5AD,
                 **overrides):
    kwargs = dict(
        dataset_path=dataset_path,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        batch_size=64,
        mgm=0.25,
        tissue=TISSUE,
        model_type='Global',
        n_heads=8,
        n_blocks=2,
        n_epochs=5,
        global_loss='reconstruction',
        reconstruction_loss='nb',
        global_training='sequential',
        global_attn_heads=8,
        global_attn_dropout=0.2,
        adata_path=adata_path,
        path_to_base_model=path_to_base_model,
        lr=1e-3,
        sampler='weighted',
        sample_by=SAMPLE_BY,
        weight_decay=1e-4,
        precision='bf16-mixed',
        fm_encoder_pkg='from_scratch',
        bert_config=config_dict,
        use_gene_embeddings=FM_EMB,
        seed=0,
        all_genes=all_genes,
        gp_latent_size=256,
    )
    kwargs.update(overrides)
    _report('Global model', kwargs)
    tripso.train(**kwargs)
