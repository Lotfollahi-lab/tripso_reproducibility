"""Skin xenium5k GP discovery (GPFinder).

Starts from the progeny_200 Base model in run_1/output_base and adds the xenium5k
discovery block: reconstruction loss, finetune, weighted sampler by Patient_status,
seed 0, data_seed 0, 5 epochs, lr 1e-4, 128 cells per optimizer step
(2 GPUs x batch 8 x accumulate 8), other arguments at their defaults.

Settings this run enforces:
  - the Base is loaded from its final checkpoint, output_base/checkpoints/last.ckpt
    (epoch 19; checkpoint_file=None)
  - n_blocks=2 and use_flash=True are passed, matching the Base, so the progeny
    encoders keep both Base blocks
  - the progeny encoders (encoder.0-13) are copied from the Base and frozen; the
    xenium5k discovery encoder (encoder.14) is trained

Refuses to start if output_gpfinder/checkpoints already exists (Lightning would
otherwise write last-v1.ckpt next to a stale last.ckpt).

Usage: python 00_run_gpfinder.py [--batch_size 8] [--accumulate_grad_batches 8]
"""
import argparse
import os

import pandas as pd
from tripso.Train.training_flexi import run_training_from_select_gps

parser = argparse.ArgumentParser()
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--accumulate_grad_batches', type=int, default=8)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

# Directory paths for loading/saving
skin_dir = 'tripso_reproducibility/05_gpfinder/skin'
root_dir = os.path.join(skin_dir, 'run_1_fixed')
data_dir = os.path.join(skin_dir, 'data/processed/input_dataset')
adata_path = os.path.join(skin_dir, 'data/processed/input_h5ad/skin_gp_genes.h5ad')

output_dir = os.path.join(root_dir, 'output_gpfinder')
base_model_path = os.path.join(skin_dir, 'run_1/output_base')

# a reused dir makes Lightning write last-v1.ckpt next to a stale last.ckpt.
# Only in the launching process: Lightning's DDP launcher re-runs this script for
# rank 1 (with LOCAL_RANK set) after rank 0 may already have created the dir.
if 'LOCAL_RANK' not in os.environ and os.path.exists(os.path.join(output_dir, 'checkpoints')):
    raise RuntimeError(f'{output_dir}/checkpoints already exists; move it aside first')

gpdb_path = os.path.join(skin_dir, 'gpdb_progeny_200.csv')
gpdb = pd.read_csv(gpdb_path)
gp_inputs = list(gpdb.columns)

gpdb_with_hvg_path = os.path.join(skin_dir, 'gpdb_with_xenium.csv')
gpdb_with_hvg = pd.read_csv(gpdb_with_hvg_path)

# define list of genes to use
all_genes = pd.read_csv(os.path.join(skin_dir, 'genes_to_keep.csv'))['genes_to_keep'].tolist()

# define model training arguments
tissue = 'skin'
n_heads = 8
n_blocks = 2
n_epochs = 5
lr = 1e-4

# Configuration from the provided config file
config_dict = {
    'hidden_size' : 512,
    'num_hidden_layers' : 2,
    'num_attention_heads' : 8,
    'tokenization_input_size' : 4096,
    'mlm_masking_prob' : 0.25,
    'use_pos_emb' : 'sin_cos',
    'use_l2_norm' : False,
    'tokenization_vocab_size': 20275,
    'torch_dtype' : 'bf16',
    'use_flash' : True,
    'max_seq_len': len(all_genes),
}

run_training_from_select_gps(
    adata_path=adata_path,
    dataset_path=data_dir,
    gpdb_path=gpdb_with_hvg_path,
    gpdb_old=gpdb_path,
    output_dir=output_dir,
    tissue=tissue,
    model_type_old='Base',
    model_type='Global',
    global_loss='reconstruction',
    global_training='finetune',
    path_to_base_model=base_model_path,
    checkpoint_file=None,  # -> output_base/checkpoints/last.ckpt
    gp_inputs_new=gpdb_with_hvg.columns.tolist(), # use all GPs
    gp_inputs_old=gp_inputs,
    fm_encoder_pkg='from_scratch',
    bert_config=config_dict,
    precision='bf16-mixed',
    gp_of_interest=None, # use all GP blocks in the Global training
    seed=args.seed,
    data_seed=0,
    all_genes=all_genes,
    lr=lr,
    n_epochs=n_epochs,
    batch_size=args.batch_size,
    n_heads=n_heads,
    n_blocks=n_blocks,
    use_flash=True,
    gp_latent_size=256,
    calc_gp_loss=False,
    use_gene_embeddings='gf-12L-95M-i4096',
    sampler='weighted',
    sample_by='Patient_status',
    accumulate_grad_batches=args.accumulate_grad_batches,
)
