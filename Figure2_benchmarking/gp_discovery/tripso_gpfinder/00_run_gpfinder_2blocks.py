"""
GPFinder trained with n_blocks=2 on top of existing Base models.

Runs the GPFinder stage of 00_run_gpfinder_gene_emb.py with two
arguments set to what the Base stage was trained with:

  * ``n_blocks=N_BLOCKS`` (2; tripso's default is 1). run_training_from_select_gps
    builds the "old" (Base) model with this n_blocks and then filters the Base
    state_dict down to the keys that model has (training_flexi.py,
    ``{k: v ... if k in model_state_dict}``). If it does not match the Base, block 1
    of every Base GP encoder is silently dropped and GPFinder trains 1-block encoders.
  * ``use_flash=USE_FLASH`` (True; tripso's default is False). This only selects the
    attention kernel in the GP encoders (torch SDPA instead of the explicit softmax
    path) and adds no parameters, so the Base weights load identically. gpEval switches
    flash off itself when it extracts attention matrices.

Everything else — data, GPDBs, optimiser, epochs, sampler, precision, and the other
tripso defaults the GPFinder call inherits (weight_decay, mgm) — is the same as in
00_run_gpfinder_gene_emb.py.

The Base stage is NOT retrained. It is read from

    {base_root}/gene_emb/{arm}/{gp_of_interest}/output_base_{seed}/

(--base_root, by default the REVISIONS_tripso_hparam directory written by
submit_gene_emb.sh), trained with n_blocks=2, and must have run to its final epoch.
GPFinder does NOT load it from there, though. tripso's find_latest_file only matches
dated ``*_gp_transformer_pert_Base*.ckpt`` files, never last.ckpt, and the only dated
file in those folders is the ModelCheckpoint top-1 by train/loss_step: an epoch 8 or 9
model out of 20.

So GPFinder loads from

    {root_dir}/gene_emb/{arm}/{gp_of_interest}/output_base_epoch19_{seed}/checkpoints/
        epoch19_gp_transformer_pert_Base_final.ckpt

which prepare_base_epoch19.sh copies from the Base's last.ckpt. Before training, this script
checks that folder holds exactly that one matching file and that it is the final epoch.

Outputs
-------
    {root_dir}/gene_emb/{arm}/{gp_of_interest}/output_gpfinder_{seed}/

with {arm} as in 00_run_gpfinder_gene_emb.py (``{emb_name}``, or ``{emb_name}_trainable``
with --freeze_emb false).

Usage
-----
    python 00_run_gpfinder_2blocks.py --emb_name geneformer --freeze_emb false \
        --gp_known tgfb --gp_of_interest tnfa --root_dir <root_dir> --seed 0
"""

import argparse
import glob
import os
from pathlib import Path

import pandas as pd
import torch
from tripso.Train.training_flexi import run_training_from_select_gps

# Shared with 01_run_eval_gene_emb.py so the two cannot drift apart.
from stage_utils import (BASE_N_EPOCHS, EMB_NAMES, GPFINDER_N_EPOCHS,
                         clear_partial_stage, emb_run_name, stage_is_complete,
                         str2bool)

# Model training parameters — identical to 00_run_gpfinder_gene_emb.py. N_BLOCKS and
# USE_FLASH are what the Base models were trained with; GPFinder uses them too.
N_HEADS = 8
N_BLOCKS = 2
USE_FLASH = True
LR = 1e-4
# Per-GPU batch. Training uses 256 cells per step: 2 GPUs x 128, or on 1 GPU pass
# --batch_size 256 (submit_gpfinder.sh does this).
BATCH_SIZE = 128

# ── Gene embeddings ───────────────────────────────────────────────────────────
# Same tables as the 02.2 gene-embedding ablation. 'gf-12L-95M-i4096' is resolved
# by tripso to its bundled Geneformer word-embedding tensor.
EMB_DIR = Path(
    "tripso_reproducibility"
    "/02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso"
)

EMB_MAP = {
    "geneformer":    "gf-12L-95M-i4096",
    "state_learned": str(EMB_DIR / "state_learned.pt"),
}

# ── Inputs shared with REVISIONS_tripso_hparam (read-only) ────────────────────
# The inputs built under ../REVISIONS_tripso_hparam/rebuild/ and the trained
# Base models are reused as they are, not copied.
REVISIONS_TRIPSO_HPARAM = Path(
    "tripso_reproducibility"
    "/05_gpfinder/REVISIONS_tripso_hparam"
)
DEFAULT_DATA_ROOT = REVISIONS_TRIPSO_HPARAM / "rebuild" / "inputs"
DEFAULT_BASE_ROOT = REVISIONS_TRIPSO_HPARAM

# The staged epoch-19 Base; must match CKPT_NAME in prepare_base_epoch19.sh.
BASE_CKPT_NAME = "epoch19_gp_transformer_pert_Base_final.ckpt"
# What tripso's find_latest_file globs for (tissue='pert', model_type_old='Base').
BASE_CKPT_PATTERN = "*_gp_transformer_pert_Base*.ckpt"


def check_staged_base(staged_dir):
    """Refuse to train unless find_latest_file can only pick the final-epoch Base."""
    matches = sorted(glob.glob(os.path.join(staged_dir, "checkpoints", BASE_CKPT_PATTERN)))
    names = [os.path.basename(m) for m in matches]
    if names != [BASE_CKPT_NAME]:
        raise RuntimeError(
            f"{staged_dir}/checkpoints must hold exactly {BASE_CKPT_NAME}, found {names}.\n"
            "Run prepare_base_epoch19.sh first."
        )
    ck = torch.load(matches[0], map_location="cpu", mmap=True, weights_only=False)
    if ck.get("epoch") != BASE_N_EPOCHS - 1:
        raise RuntimeError(
            f"Staged Base is epoch {ck.get('epoch')}, expected {BASE_N_EPOCHS - 1}: {matches[0]}"
        )
    return matches[0], ck.get("epoch")


def get_hidden_size(use_gene_embeddings) -> int:
    """Infer hidden_size from the gene embedding spec (gf name -> 512; .pt -> shape[1])."""
    if use_gene_embeddings == "gf-12L-95M-i4096":
        return 512
    pt_path = Path(use_gene_embeddings)
    if not pt_path.exists():
        raise FileNotFoundError(f"Gene embedding file not found: {pt_path}")
    return int(torch.load(pt_path, map_location="cpu").shape[1])


def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="output", help="Main directory where all subfolders are located")
    parser.add_argument("--gp_of_interest", type=str)
    parser.add_argument("--gp_known")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--emb_name", required=True, choices=EMB_NAMES,
                        help="Gene embedding initialisation.")
    parser.add_argument("--freeze_emb", type=str2bool, default=True,
                        metavar="true|false",
                        help="Must match the Base run being reused: false selects "
                             "gene_emb/{emb_name}_trainable/.")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="Directory holding one subdirectory per arm; see DEFAULT_DATA_ROOT.")
    parser.add_argument("--base_root", type=str, default=str(DEFAULT_BASE_ROOT),
                        help="Tree holding the trained Base models (read-only).")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Per-GPU batch size. Keep batch_size x n_gpus = 256 to match "
                             "the 2 x 128 cells per step of the Base runs.")

    return parser.parse_args()


def main():
    args = parse_arguments()

    ARM_DIR = os.path.join(args.data_root, args.gp_of_interest)
    DATA_DIR = os.path.join(ARM_DIR, "data/processed")
    adata_fn = os.path.join(DATA_DIR, f"input_h5ad/{args.gp_of_interest}_gp_genes.h5ad")
    dataset_fn = os.path.join(DATA_DIR, "input_dataset")

    genes_to_keep = pd.read_csv(os.path.join(ARM_DIR, "genes_to_keep.csv"))
    ALL_GENES = genes_to_keep['genes_to_keep'].tolist()
    GPDB_PATH = os.path.join(ARM_DIR, f'gpdb_{args.gp_known}.csv')

    # Embedding-specific model width; the GP latent follows it (full-dim).
    USE_GENE_EMBEDDINGS = EMB_MAP[args.emb_name]
    HIDDEN_SIZE = get_hidden_size(USE_GENE_EMBEDDINGS)
    GP_LATENT_SIZE = HIDDEN_SIZE

    ARM_NAME = emb_run_name(args.emb_name, args.freeze_emb)
    RUN_DIR = os.path.join(args.root_dir, "gene_emb", ARM_NAME, args.gp_of_interest)
    # Where Base was trained (checked for completeness) and the staged epoch-19 copy
    # GPFinder actually loads.
    BASE_DIR = os.path.join(args.base_root, "gene_emb", ARM_NAME, args.gp_of_interest,
                            f'output_base_{args.seed}')
    STAGED_BASE_DIR = os.path.join(RUN_DIR, f'output_base_epoch19_{args.seed}')

    print(f"emb_name={args.emb_name}  freeze_emb={args.freeze_emb}  arm={ARM_NAME}  "
          f"hidden_size={HIDDEN_SIZE}  gp_latent_size={GP_LATENT_SIZE}  n_blocks={N_BLOCKS}  "
          f"use_flash={USE_FLASH}  batch_size={args.batch_size}  "
          f"gp_known={args.gp_known}  gp_of_interest={args.gp_of_interest}  seed={args.seed}  "
          f"all_genes={len(ALL_GENES)}\n  base <- {STAGED_BASE_DIR}\n  -> {RUN_DIR}")

    # Model configuration dictionary — identical to 00_run_gpfinder_gene_emb.py.
    config_dict = {
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "tokenization_input_size": 4096,
        "mlm_masking_prob": 0.25,
        "use_pos_emb": "sin_cos",
        "use_l2_norm": False,
        "tokenization_vocab_size": 20275,
        "torch_dtype": 'bf16',
        "use_flash": True,
        "max_seq_len": len(ALL_GENES),
        "freeze_word_embeddings": args.freeze_emb,
    }

    # The Base is borrowed, never trained or moved here: clear_partial_stage on it
    # would rename a directory in the other tree.
    base_done, base_why = stage_is_complete(BASE_DIR, BASE_N_EPOCHS)
    print(f"Base stage: {base_why} -> {'reuse' if base_done else 'ERROR'}", flush=True)
    if not base_done:
        raise RuntimeError(
            f"Base model is not complete ({base_why}): {BASE_DIR}\n"
            "This script does not train Base. Finish it in REVISIONS_tripso_hparam first."
        )
    staged_ckpt, staged_epoch = check_staged_base(STAGED_BASE_DIR)
    print(f"Staged Base: epoch {staged_epoch} -> {staged_ckpt}", flush=True)

    ######################################
    # Train GPFinder
    ######################################

    GPDB_OLD = GPDB_PATH
    GPDB_NEW = os.path.join(ARM_DIR, f'gpdb_{args.gp_known}_with_hvg.csv')

    # GP inputs
    gp_inputs_old = list(pd.read_csv(GPDB_OLD).columns)

    GPFINDER_DIR = os.path.join(RUN_DIR, f'output_gpfinder_{args.seed}')

    # Skip only a COMPLETE GPFinder model; retrain a partial one from scratch.
    gpf_done, gpf_why = stage_is_complete(GPFINDER_DIR, GPFINDER_N_EPOCHS)
    print(f"GPFinder stage: {gpf_why} -> {'skip' if gpf_done else 'train'}", flush=True)
    if gpf_done:
        return
    else:
        clear_partial_stage(GPFINDER_DIR)
        run_training_from_select_gps(
                adata_path=adata_fn,
                dataset_path=dataset_fn,
                gpdb_path=GPDB_NEW,
                gpdb_old=GPDB_OLD,
                output_dir=GPFINDER_DIR,
                tissue='pert',
                model_type_old='Base',
                model_type='Global',
                global_loss='reconstruction', # 'supervised' or 'reconstruction'
                reconstruction_loss='nb',
                global_training = 'finetune',
                path_to_base_model=STAGED_BASE_DIR,
                gp_inputs_new=None, # use all GPs
                gp_inputs_old=gp_inputs_old,
                fm_encoder_pkg='from_scratch',
                bert_config=config_dict,
                sampler='weighted',
                sample_by='target_pathway',
                seed=args.seed,
                data_seed=0,
                all_genes=ALL_GENES,
                lr=LR,
                n_epochs=GPFINDER_N_EPOCHS,
                batch_size=args.batch_size,
                gp_latent_size=GP_LATENT_SIZE,
                n_heads=N_HEADS,
                n_blocks=N_BLOCKS,    # must match the Base; tripso's default is 1
                use_flash=USE_FLASH,  # as in the Base; tripso's default is False
                calc_gp_loss=False,
                use_gene_embeddings=USE_GENE_EMBEDDINGS,
                precision='bf16-mixed',
            )


if __name__ == "__main__":
    main()
