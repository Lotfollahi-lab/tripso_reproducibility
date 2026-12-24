"""Shared completeness logic for the gene_emb Base / GPFinder stages.

Both 00_run_gpfinder_2blocks.py (which decides whether to retrain a stage) and
01_run_eval_gene_emb.py (which decides whether a stage may be evaluated) import from
here, so the rule that decides when a checkpoint is finished exists in one place and
the two cannot drift apart. It guards against a mid-training save being treated as a
finished stage:

  * ModelCheckpoint(save_last=True, every_n_train_steps=500) rewrites last.ckpt
    continuously, so a crashed attempt always leaves one behind. Deciding by mere
    existence would let GPFinder finetune from a barely trained Base and still
    exit 0 looking complete.
  * A stage that stops below max_epochs is not necessarily broken. GPFinder runs
    under EarlyStopping(monitor='val/pearson', patience=3), so halting at epoch 5
    of 10 is normal convergence. Only the EarlyStopping callback's stopped_epoch
    distinguishes that from a run killed at epoch 6 by a DataLoader crash — the
    epoch number alone cannot, and treating early stops as partial would retrain
    those seeds on every invocation.
"""

import argparse
import os
import time

import torch

# Epoch budgets. Single source of truth: they set both what training runs and what
# the completeness checks expect. Keeping them anywhere else means a change to one
# silently invalidates the other — 00_ trains for N epochs while 01_ tests for M.
BASE_N_EPOCHS = 20
GPFINDER_N_EPOCHS = 10

# ── Run-directory naming ──────────────────────────────────────────────────────
# The gene embedding table can be frozen (tripso's default) or finetuned with the
# rest of the model. The two are different models, so they must not share a run
# directory: with one name the second arm would either be skipped as "already
# complete" or overwrite the first. The flag is encoded in the directory name instead.
#
# Frozen uses the plain name — gene_emb/geneformer/... — which is the path rebuild/
# check_gene_emb_stages.py, submit_eval.sh and the plotting notebooks read.
# Trainable gets the suffix: gene_emb/geneformer_trainable/...
EMB_NAMES = ["geneformer", "state_learned"]
TRAINABLE_SUFFIX = "_trainable"


def emb_run_name(emb_name, freeze_emb):
    """Directory name for an arm: 'geneformer' frozen, 'geneformer_trainable' not."""
    return emb_name if freeze_emb else f"{emb_name}{TRAINABLE_SUFFIX}"


def split_run_name(run_name):
    """Inverse of emb_run_name: 'geneformer_trainable' -> ('geneformer', False)."""
    if run_name.endswith(TRAINABLE_SUFFIX):
        return run_name[: -len(TRAINABLE_SUFFIX)], False
    return run_name, True


def str2bool(value):
    """argparse type for an explicit true/false flag (shell scripts pass a word)."""
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if value.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def stage_is_complete(output_dir, n_epochs):
    """Did this stage finish, or is its last.ckpt a mid-training save?

    Complete means it reached the final epoch, or EarlyStopping deliberately
    halted it. Anything else is a truncated run.

    Parameters
    ----------
    output_dir : str
        Stage directory holding ``checkpoints/last.ckpt``.
    n_epochs : int
        The stage's max_epochs, so the final epoch index is ``n_epochs - 1``.

    Returns
    -------
    (bool, str)
        Whether the stage is complete, and a human-readable reason.
    """
    ckpt = os.path.join(output_dir, "checkpoints/last.ckpt")
    if not os.path.exists(ckpt):
        return False, "no checkpoint"

    try:
        ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):
        try:
            ck = torch.load(ckpt, map_location="cpu")
        except Exception as exc:
            return False, f"unreadable checkpoint ({type(exc).__name__})"

    epoch = ck.get("epoch")
    stopped_epoch = 0
    for key, state in (ck.get("callbacks") or {}).items():
        if "EarlyStopping" in str(key) and isinstance(state, dict):
            stopped_epoch = state.get("stopped_epoch") or 0

    if epoch == n_epochs - 1:
        return True, f"ran to max_epochs (epoch {epoch})"
    if stopped_epoch:
        return True, f"EarlyStopping halted training at epoch {stopped_epoch}"
    return False, (f"partial: epoch {epoch} of {n_epochs - 1} and EarlyStopping "
                   f"did not fire")


def clear_partial_stage(output_dir):
    """Move a partial stage aside so training restarts clean rather than resuming.

    tripso's resume_training only reloads weights — optimizer, LR scheduler and
    epoch counter all reset — so a "resumed" run is not comparable to one that
    trained straight through. Retraining from scratch is the reproducible choice.
    Nothing is deleted; the old directory keeps a timestamp suffix.

    Two guards:

    1. Only rank 0 touches the filesystem. Lightning's DDP launcher re-executes
       the training script once per rank, so every rank runs main(). Without this
       a later rank renames the directory rank 0 is already writing into, leaving
       stray .superseded_ directories that hold nothing but seconds-old wandb logs.
    2. Only an actual checkpoint is moved. "No checkpoint" is a fresh run with
       nothing to clear; renaming there just discards the directory the logger
       has already created.
    """
    if os.environ.get("LOCAL_RANK", "0") != "0" or os.environ.get("NODE_RANK", "0") != "0":
        return
    if not os.path.isdir(output_dir):
        return
    if not os.path.exists(os.path.join(output_dir, "checkpoints/last.ckpt")):
        return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = f"{output_dir}.superseded_{stamp}"
    os.rename(output_dir, dest)
    print(f"  moved partial stage aside -> {os.path.basename(dest)}", flush=True)
