"""xenium5k attention matrix for one split of the skin GPFinder (output_gpfinder/).

gpEval loads output_gpfinder/checkpoints/last.ckpt unconditionally (it does not use
resolve_checkpoint), so this script refuses to run if last.ckpt is missing, if a
last-v*.ckpt sits next to it, or if the checkpoint is not 2-block.

Writes output_gpfinder/attention/xenium5k_attention_{split}_set.h5ad.

The same split may be submitted on both tiger22 (-q inference) and farm22 (-q gpu); the
first job to start claims it with an atomic mkdir of output_gpfinder/attention/.claim_{split}
on lustre, and any later job for that split exits 0 without running. A failed run removes
its claim so a still-pending duplicate can take over; a finished run leaves a DONE file in it.

Usage: python 01_run_eval_attention.py --split {train,val,test}
"""
import argparse
import glob
import os
import shutil
import socket
import sys

import tripso
import pandas as pd
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--split', required=True, choices=['train', 'val', 'test'])
args = parser.parse_args()

skin_dir = 'tripso_reproducibility/05_gpfinder/skin'
data_dir = os.path.join(skin_dir, 'data/processed/input_dataset')
output_dir = os.path.join(skin_dir, 'run_1_fixed/output_gpfinder')
gpdb_path = os.path.join(skin_dir, 'gpdb_with_xenium.csv')
gpdb = pd.read_csv(gpdb_path)
gp = 'xenium5k'

ckpt_dir = os.path.join(output_dir, 'checkpoints')
last = os.path.join(ckpt_dir, 'last.ckpt')
if not os.path.isfile(last):
    raise FileNotFoundError(f'{last} not found: did training finish?')
versioned = glob.glob(os.path.join(ckpt_dir, 'last-v*.ckpt'))
if versioned:
    raise RuntimeError(f'{ckpt_dir} has {versioned}: last.ckpt may be stale')
ckpt = torch.load(last, map_location='cpu', weights_only=False)
enc_idx = list(gpdb.columns).index(gp)
blk1 = [k for k in ckpt['state_dict'] if f'multi_gp_encoder.encoder.{enc_idx}.blocks.1.' in k]
if not blk1:
    raise RuntimeError(f'{last} has no encoder.{enc_idx}.blocks.1: not a 2-block GPFinder')
print(f'Checkpoint {last}: epoch {ckpt["epoch"]}, global_step {ckpt["global_step"]}', flush=True)
del ckpt

attn_dir = os.path.join(output_dir, 'attention')
os.makedirs(attn_dir, exist_ok=True)
claim = os.path.join(attn_dir, f'.claim_{args.split}')
me = f'job {os.environ.get("LSB_JOBID", "?")} on {socket.gethostname()}'
try:
    os.mkdir(claim)
except FileExistsError:
    holder = open(os.path.join(claim, 'holder')).read().strip() if os.path.exists(os.path.join(claim, 'holder')) else '?'
    print(f'{args.split} already claimed by {holder}; {me} exits without running', flush=True)
    sys.exit(0)
with open(os.path.join(claim, 'holder'), 'w') as f:
    f.write(me + '\n')
print(f'{args.split} claimed by {me}', flush=True)

try:
    gp_downstream = tripso.gpEval(
        dataset_path=data_dir,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        tissue='skin',
        model_type='Global',
        batch_size=64,
    )

    gp_downstream.generate_attention_matrix(
        gp_for_forward=None,
        gp_for_downstream=gp,
        genes_to_keep=gpdb[gp].dropna().tolist(),
        precision='16-mixed',
        split=args.split,
    )
except BaseException:
    shutil.rmtree(claim, ignore_errors=True)  # let a pending duplicate take over
    raise
with open(os.path.join(claim, 'DONE'), 'w') as f:
    f.write(me + '\n')
