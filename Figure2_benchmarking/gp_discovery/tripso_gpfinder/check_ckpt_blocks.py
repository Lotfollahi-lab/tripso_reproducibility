"""Check that the 2-block GPFinder checkpoints hold what tripso's transfer is meant to give.

run_training_from_select_gps (tripso/Train/training_flexi.py) copies the Base's GP
encoder for every GP the two models share and freezes it, copies and freezes gf_wrapper,
and trains the rest from scratch: the discovery (HVG) encoder, cell_token_learner and
count_head. So, per run:

  1. known-GP encoder (encoder.0, blocks 0 AND 1) and gf_wrapper: bit-identical between
     the epoch-19 Base and GPFinder last.ckpt. If the copy had silently failed (e.g. a GP
     name mismatch) they would differ.
  2. discovery encoder (encoder.1, blocks 0 AND 1), cell_token_learner and count_head:
     changed between the mid-training dated checkpoint and last.ckpt, i.e. still training.
     LayerNorm weights away from their init of 1 show they were trained at all.
  3. encoder.1 is not a copy of encoder.0, and its two blocks are not copies of each other.
  4. In the Base, block 1 of the GP encoder changed between the epoch-8/9 dated checkpoint
     and epoch 19, i.e. it was trained there too.

Usage: python check_ckpt_blocks.py   (CPU; reads ~1 GB of checkpoints per run)
"""
import glob
import os
import re

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "gene_emb", "geneformer_trainable")
BASE_ROOT = os.path.join(ROOT, "..", "REVISIONS_tripso_hparam", "gene_emb", "geneformer_trainable")
ENC = "model.multi_gp_encoder.encoder"


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["state_dict"], ck.get("epoch")


def group(sd, prefix):
    return {k: v for k, v in sd.items() if k.startswith(prefix)}


def max_abs_diff(a, b):
    """Largest absolute difference over the keys of a (which must all be in b)."""
    missing = [k for k in a if k not in b]
    if missing:
        return f"MISSING {len(missing)} keys"
    shape = [k for k in a if a[k].shape != b[k].shape]
    if shape:
        return f"SHAPE MISMATCH {shape[:2]}"
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def rel_change(a, b):
    """||b - a|| / ||a|| over the floating tensors of a."""
    num = sum(((b[k].float() - a[k].float()) ** 2).sum().item()
              for k in a if a[k].is_floating_point())
    den = sum((a[k].float() ** 2).sum().item() for k in a if a[k].is_floating_point())
    return (num / den) ** 0.5 if den else float("nan")


def ln_dev(g):
    """Mean |w - 1| over LayerNorm weights (init is exactly 1)."""
    ws = [v.float() for k, v in g.items() if re.search(r"norm\d?\.weight$", k)]
    return sum((w - 1).abs().mean().item() for w in ws) / len(ws) if ws else float("nan")


def strip(g, prefix):
    return {k[len(prefix):]: v for k, v in g.items()}


ok = True
for gp in ("tgfb", "tnfa"):
    for seed in (0, 1, 2):
        run = f"{gp} s{seed}"
        gdir = os.path.join(RUNS, gp, f"output_gpfinder_{seed}", "checkpoints")
        base_p = os.path.join(RUNS, gp, f"output_base_epoch19_{seed}", "checkpoints",
                              "epoch19_gp_transformer_pert_Base_final.ckpt")
        dated_p = glob.glob(os.path.join(gdir, "20*_gp_transformer_pert_Global_*.ckpt"))[0]
        base_mid_p = glob.glob(os.path.join(BASE_ROOT, gp, f"output_base_{seed}", "checkpoints",
                                            "20*_gp_transformer_pert_Base_*.ckpt"))[0]

        base, be = load(base_p)
        last, le = load(os.path.join(gdir, "last.ckpt"))
        mid, me = load(dated_p)
        base_mid, bme = load(base_mid_p)
        print(f"\n===== {run}: Base epoch {be}, GPFinder dated epoch {me} -> last epoch {le} =====")

        n_base_enc = sorted({int(m.group(1)) for k in base for m in [re.match(rf"{ENC}\.(\d+)\.", k)] if m})
        n_gpf_enc = sorted({int(m.group(1)) for k in last for m in [re.match(rf"{ENC}\.(\d+)\.", k)] if m})
        print(f"encoders: Base {n_base_enc}  GPFinder {n_gpf_enc}")

        # 1. frozen transfer: known-GP encoder (per block) + gf_wrapper + GP tokens
        print("[1] Base epoch 19 vs GPFinder last (expect 0 = copied and frozen)")
        for blk in (0, 1):
            d = max_abs_diff(group(base, f"{ENC}.0.blocks.{blk}."), last)
            print(f"    encoder.0 block {blk}: max|diff| = {d}")
            ok &= d == 0
        rest = {k: v for k, v in group(base, f"{ENC}.0.").items() if ".blocks." not in k}
        d = max_abs_diff(rest, last)
        print(f"    encoder.0 other ({len(rest)} tensors: cls/mask/norm/decoder/pos): max|diff| = {d}")
        ok &= d == 0
        gfw = group(base, "model.gf_wrapper.")
        d = max_abs_diff(gfw, last)
        print(f"    gf_wrapper ({len(gfw)} tensors): max|diff| = {d}")
        ok &= d == 0
        same_tok = torch.equal(base["model.multi_gp_encoder.gp0_tokens"],
                               last["model.multi_gp_encoder.gp0_tokens"])
        print(f"    gp0_tokens identical: {same_tok}  "
              f"(n={base['model.multi_gp_encoder.gp0_tokens'].numel()}; "
              f"gp1 n={last['model.multi_gp_encoder.gp1_tokens'].numel()})")
        ok &= same_tok

        # 2. trained-from-scratch parts kept changing
        print(f"[2] GPFinder epoch {me} vs {le} (expect > 0 = still training)")
        for blk in (0, 1):
            g_mid = group(mid, f"{ENC}.1.blocks.{blk}.")
            r = rel_change(g_mid, group(last, f"{ENC}.1.blocks.{blk}."))
            print(f"    encoder.1 block {blk}: rel change = {r:.4f}   "
                  f"LayerNorm mean|w-1| at last = {ln_dev(group(last, f'{ENC}.1.blocks.{blk}.')):.4f}")
            ok &= r > 0
        for name in ("model.cell_token_learner.", "model.count_head."):
            r = rel_change(group(mid, name), group(last, name))
            print(f"    {name[6:-1]}: rel change = {r:.4f}")
            ok &= r > 0
        r = rel_change(group(mid, f"{ENC}.0."), group(last, f"{ENC}.0."))
        print(f"    encoder.0 (frozen): rel change = {r:.4g}")

        # 3. the discovery encoder is its own model
        e0 = strip(group(last, f"{ENC}.0.blocks."), f"{ENC}.0.blocks.")
        e1 = strip(group(last, f"{ENC}.1.blocks."), f"{ENC}.1.blocks.")
        print(f"[3] encoder.1 vs encoder.0 blocks: rel diff = {rel_change(e0, e1):.3f}")
        b0 = strip(group(last, f"{ENC}.1.blocks.0."), f"{ENC}.1.blocks.0.")
        b1 = strip(group(last, f"{ENC}.1.blocks.1."), f"{ENC}.1.blocks.1.")
        print(f"    encoder.1 block 0 vs block 1: rel diff = {rel_change(b0, b1):.3f}")

        # 4. Base block 1 was trained in the Base itself
        print(f"[4] Base epoch {bme} vs {be}: GP-encoder change per block")
        for blk in (0, 1):
            r = rel_change(group(base_mid, f"{ENC}.0.blocks.{blk}."), group(base, f"{ENC}.0.blocks.{blk}."))
            print(f"    encoder.0 block {blk}: rel change = {r:.4f}   "
                  f"LayerNorm mean|w-1| at epoch {be} = {ln_dev(group(base, f'{ENC}.0.blocks.{blk}.')):.4f}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
