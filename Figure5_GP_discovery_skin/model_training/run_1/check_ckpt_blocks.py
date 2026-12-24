"""Check the skin GPFinder checkpoint written by 00_run_gpfinder.py.

The GPFinder has 14 progeny encoders (encoder.0-13, copied from the Base and frozen)
and the xenium5k discovery encoder (encoder.14, trained).

  [0] the training log loaded the Base last.ckpt at epoch 19 and printed the same
      progeny GP sizes as the reference training log (REF_LOG); last.ckpt is at the
      final epoch
  [1] encoder.0-13 (blocks 0 AND 1, plus cls/norm/decoder) and gf_wrapper are
      bit-identical to the Base last.ckpt: copied with both blocks, and frozen
  [2] encoder.14 has 2 blocks and was trained: LayerNorm weights moved away from their
      init of exactly 1
For reference, the same numbers are printed for the checkpoint at OLD_LAST.

Exits 0 and prints ALL CHECKS PASSED only if every check passes.

Usage: python check_ckpt_blocks.py --log <GPFinder training .out>   (CPU, ~1 GB of ckpts)
"""
import argparse
import glob
import os
import re

import torch

SKIN = 'tripso_reproducibility/05_gpfinder/skin'
BASE_LAST = os.path.join(SKIN, 'run_1/output_base/checkpoints/last.ckpt')
NEW_DIR = os.path.join(SKIN, 'run_1_fixed/output_gpfinder/checkpoints')
OLD_LAST = os.path.join(SKIN, 'run_1/output_gpfinder_by_disease/checkpoints/last.ckpt')
REF_LOG = os.path.join(SKIN, 'run_1_gpfinder_training_logs/275016_train.out')  # progeny_200
N_KNOWN = 14
DISC = 14
N_EPOCHS = 5  # 00_run_gpfinder.py

parser = argparse.ArgumentParser()
parser.add_argument('--log', required=True)
args = parser.parse_args()


def load(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return ck['state_dict'], ck.get('epoch'), ck.get('global_step')


def enc(sd, i, sub=''):
    tag = f'multi_gp_encoder.encoder.{i}.{sub}'
    return {k: v for k, v in sd.items() if tag in k}


def n_blocks(sd, i):
    return len({m.group(1) for k in enc(sd, i, 'blocks.')
                for m in [re.search(rf'encoder\.{i}\.blocks\.(\d+)\.', k)] if m})


def max_abs_diff(a, b):
    missing = [k for k in a if k not in b]
    if missing:
        return f'MISSING {len(missing)} keys'
    if any(a[k].shape != b[k].shape for k in a):
        return 'SHAPE MISMATCH'
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def ln_dev(g):
    """Mean |w - 1| over LayerNorm weights (init is exactly 1)."""
    ws = [v.float() for k, v in g.items() if re.search(r'norm\d?\.weight$', k)]
    return sum((w - 1).abs().mean().item() for w in ws) / len(ws) if ws else float('nan')


def gp_sizes(log):
    with open(log) as f:
        return dict(re.findall(r'Number of genes in GP (\S+) (\d+)', f.read()))


ok = True

# [0] log
with open(args.log) as f:
    text = f.read()
loads = re.findall(r'Loading checkpoint (\S+) \(epoch (\d+), global_step (\d+)\)', text)
print(f'[0] checkpoint loads in log: {loads}')
good = [l for l in loads if l[0] == BASE_LAST and l[1] == '19']
print(f'    Base last.ckpt at epoch 19 loaded: {bool(good)}')
ok &= bool(good)
new_sizes, ref_sizes = gp_sizes(args.log), gp_sizes(REF_LOG)
shared = sorted(set(new_sizes) & set(ref_sizes))
diff = {g: (ref_sizes[g], new_sizes[g]) for g in shared if ref_sizes[g] != new_sizes[g]}
print(f'    GP sizes vs {os.path.basename(REF_LOG)}: {len(shared)} shared GPs, differing: {diff or "none"}')
ok &= len(shared) >= N_KNOWN and not diff

base, be, bs = load(BASE_LAST)
last, le, ls = load(os.path.join(NEW_DIR, 'last.ckpt'))
print(f'\nBase last: epoch {be} step {bs} | GPFinder last: epoch {le} step {ls}')
# training finished: the chain does not rely on 00_'s exit code (see submit_gpfinder_tiger.sh)
print(f'    last.ckpt at final epoch {N_EPOCHS - 1}: {le == N_EPOCHS - 1}')
ok &= le == N_EPOCHS - 1

# [1] frozen transfer
print('[1] encoder.0-13 and gf_wrapper vs Base last (expect 0)')
worst = 0.0
for i in range(N_KNOWN):
    nb = n_blocks(base, i)
    d = max_abs_diff(enc(base, i), last)
    if isinstance(d, str) or nb != 2:
        print(f'    encoder.{i}: Base blocks={nb} diff={d}')
        ok = False
    else:
        worst = max(worst, d)
print(f'    max|diff| over encoder.0-13 (2 blocks each): {worst}')
ok &= worst == 0
gfw = {k: v for k, v in base.items() if 'gf_wrapper' in k}
d = max_abs_diff(gfw, last)
print(f'    gf_wrapper ({len(gfw)} tensors): max|diff| = {d}')
ok &= d == 0

# [2] discovery encoder
print(f'[2] encoder.{DISC} (xenium5k): blocks = {n_blocks(last, DISC)}')
ok &= n_blocks(last, DISC) == 2
for blk in (0, 1):
    dev = ln_dev(enc(last, DISC, f'blocks.{blk}.'))
    print(f'    block {blk}: LayerNorm mean|w-1| = {dev:.4f} (0 = never trained)')
    ok &= dev > 0
dated = glob.glob(os.path.join(NEW_DIR, '20*_gp_transformer_skin_Global_*.ckpt'))
for p in dated:
    mid, me, ms = load(p)
    num = sum(((last[k].float() - mid[k].float()) ** 2).sum().item() for k in enc(last, DISC))
    den = sum((mid[k].float() ** 2).sum().item() for k in enc(mid, DISC))
    print(f'    rel change {os.path.basename(p)} (epoch {me} step {ms}) -> last: {(num / den) ** 0.5:.4f}')

# reference: the run_1/output_gpfinder_by_disease checkpoint (OLD_LAST)
old, oe, os_ = load(OLD_LAST)
print(f'\n[ref] run_1/output_gpfinder_by_disease last (epoch {oe} step {os_}):')
print(f'    encoder.0 blocks = {n_blocks(old, 0)}, encoder.{DISC} blocks = {n_blocks(old, DISC)}')
print(f'    encoder.{DISC} block 0 LayerNorm mean|w-1| = {ln_dev(enc(old, DISC, "blocks.0.")):.4f}')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
raise SystemExit(0 if ok else 1)
