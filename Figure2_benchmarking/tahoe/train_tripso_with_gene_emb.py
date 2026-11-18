"""
Train Tripso on the Tahoe-100M MoA subset with alternative gene-embedding
initialisations and *trainable* word embeddings.

This is the gene-embedding ablation of the TAHOE run. Everything except the gene
embedding table and `freeze_word_embeddings` matches the reference TAHOE training
config (preprocessing/02_train_tahoe.py + train_lib.py, whose Global output is
TAHOE_global_model/).

Only the Base model is needed for this ablation; --stage defaults to base.

Embeddings
----------
    geneformer      Geneformer word embeddings, 512-d ('gf-12L-95M-i4096')
    state_learned   STATE learned gene embeddings, 2048-d (read from the .pt)

Both .pt tables are the token-id-indexed (20275, dim) tensors produced by
perturbseq/tripso_gene_emb/scripts/convert_to_tripso_emb.py; they are keyed
on the Geneformer vocabulary and are therefore dataset-independent, so the same
files serve the perturbseq ablation and this Tahoe run.

`freeze_word_embeddings=False` is passed through bert_config — tripso's default
is True (Models/gp_model.py), so it must be set explicitly.

--seed sets the model seed only; the train/val/test split is fixed by DATA_SEED = 0
for every seed, so all seeds share the same split.

Outputs
-------
    runs_gene_emb/{run_name}/seed_{seed}/output_base/
    runs_gene_emb/{run_name}/seed_{seed}/output_global/

    run_name = {emb_name}_h{hidden_size}[_update_emb]    (--tripso_latent_size original, default)
             = {emb_name}[_update_emb]                   (--tripso_latent_size reduce)
    The _update_emb suffix is added when --freeze_gene_emb false (trainable word
    embeddings); with the default --freeze_gene_emb true it is omitted.

Usage
-----
    python train_tripso_with_gene_emb.py --emb_name geneformer
    python train_tripso_with_gene_emb.py --emb_name state_learned --seed 1
    python train_tripso_with_gene_emb.py --emb_name geneformer --stage global
"""

import argparse
import pickle
from pathlib import Path

import h5py
import pandas as pd
import torch
import tripso

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()

# Tokenised data + gp-genes AnnData produced by preprocessing/ steps 00/01; shared read-only.
TAHOE_PIPELINE_DIR = Path(
    "/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/10_revisions_tahoe"
)
TAHOE_DATA_DIR = Path("/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe")

DATA_DIR      = TAHOE_PIPELINE_DIR / "data/processed/input_dataset"
GP_GENES_H5AD = TAHOE_PIPELINE_DIR / "data/processed/input_h5ad/tahoe_gp_genes.h5ad"
ORIG_H5AD     = TAHOE_DATA_DIR / "tahoe_subset_moa147_dmso_10pct.h5ad"
HVG_SYMBOLS_TXT = TAHOE_DATA_DIR / "hvg_out/hvg_gene_symbols.txt"

GPDB_PATH = ROOT_DIR / "gpdb_tahoe.csv"
RUNS_DIR  = ROOT_DIR / "runs_gene_emb"

# Converted .pt gene embedding tables (perturbseq ablation writes them; they are
# indexed by Geneformer token id, so they are reusable here as-is).
EMB_DIR = Path(
    "tripso_reproducibility"
    "/02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso"
)

# ── Config (identical to the reference TAHOE run) ─────────────────────────────

TISSUE = "tahoe"
SAMPLE_BY = "moa_fine"

# Model seeds. --seed picks one; without --seed the run is seed 0.
SEEDS = [0, 1, 2]
DEFAULT_SEED = 0

# The train/val/test split seed, passed explicitly as data_seed and deliberately NOT the
# model seed: tripso falls back to data_seed = seed when it is None (Train/training.py:268),
# so each seed would silently re-draw the split and confound init variance with split
# variance. generate_embeddings_tahoe.py passes gpEval(seed=0) for every seed, i.e. the same
# partition, so this must stay 0.
DATA_SEED = 0

EMB_MAP = {
    "geneformer":    "gf-12L-95M-i4096",
    # Geneformer-V2-104M (12L, 768-d), the newer V2 checkpoint of the 512-d
    # gf-12L-95M-i4096 above. Registered here but no Tahoe run uses it. The table is
    # written by the gene-embedding ablation's extract_geneformer_gene_emb.py
    # (token-id-indexed, so dataset-independent and reused as-is).
    "geneformer_104m": str(EMB_DIR / "geneformer_104m.pt"),
    "state_learned": str(EMB_DIR / "state_learned.pt"),
}

# Base batch size per embedding. 128 is the reference TAHOE value; STATE's learned
# embeddings are 2048-d (4x Geneformer), and with gp_latent_size=hidden_size the
# activations scale with it, so halve the batch to stay inside GPU memory.
# geneformer_104m is 768-d, only 1.5x Geneformer, so it uses the full 128; drop it to
# 96 or 64 if it OOMs (this value is untested).
BASE_BATCH_SIZE = {
    "geneformer":      128,
    "geneformer_104m": 128,
    "state_learned":   64,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_hidden_size(use_gene_embeddings: str) -> int:
    """Embedding width implied by the gene embedding table.

    'gf-12L-95M-i4096' → 512; a .pt table → its shape[1].
    """
    if use_gene_embeddings == "gf-12L-95M-i4096":
        return 512
    pt_path = Path(use_gene_embeddings)
    if not pt_path.exists():
        raise FileNotFoundError(
            f"Gene embedding file not found: {pt_path}\n"
            "Run the extraction + conversion steps in "
            "02.2_benchmark_gene_emb_ablation first."
        )
    w = torch.load(pt_path, map_location="cpu")
    return int(w.shape[1])


def load_gpdb_symbols() -> set:
    """Union of HGNC symbols across all gpdb_tahoe.csv columns."""
    gpdb = pd.read_csv(GPDB_PATH)
    syms = set()
    for col in gpdb.columns:
        syms.update(gpdb[col].dropna().astype(str).values)
    return syms


def load_hvg_symbols() -> set:
    """The 3000 precomputed batch-aware HVG symbols."""
    with open(HVG_SYMBOLS_TXT) as fh:
        return {ln.strip() for ln in fh if ln.strip()}


def present_symbols() -> set:
    """Gene symbols present in the Tahoe subset (read cheaply via h5py)."""
    with h5py.File(ORIG_H5AD, "r") as f:
        gs = f["var"]["gene_symbol"][:]
    return {s.decode() if isinstance(s, bytes) else str(s) for s in gs}


def build_all_genes(verbose=True) -> list:
    """(gpdb U HVG) symbols intersected with the symbols present in the subset.

    Reproduces tahoe_common.build_all_genes so that all_genes / max_seq_len match
    the gene set the dataset was tokenised with.
    """
    gp_syms = load_gpdb_symbols()
    hvg_syms = load_hvg_symbols()
    in_subset = (gp_syms | hvg_syms) & present_symbols()
    all_genes = sorted(in_subset)

    if verbose:
        tok = pickle.load(open(tripso.TOKEN_DICTIONARY_FILE, "rb"))
        emap = pickle.load(open(tripso.ENSEMBL_MAPPING_FILE, "rb"))
        emap_valid = {k: v for k, v in emap.items() if v in tok}
        resolved = sum(
            1 for g in in_subset
            if (emap_valid.get(g) or emap_valid.get(g.upper())) is not None
        )
        print("--- all_genes construction ---")
        print(f"  n_gpdb_symbols: {len(gp_syms)}")
        print(f"  n_hvg_symbols: {len(hvg_syms)}")
        print(f"  n_raw_union: {len(gp_syms | hvg_syms)}")
        print(f"  n_present_in_subset: {len(in_subset)}")
        print(f"  n_resolving_to_gf_vocab: {resolved}")
        print(f"  -> len(all_genes) passed to model: {len(all_genes)}")

    return all_genes


def str2bool(v: str) -> bool:
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {v!r}")


def make_config_dict(max_seq_len: int, hidden_size: int,
                     freeze_gene_emb: bool = False) -> dict:
    """Reference TAHOE bert config, with the embedding width and the word-embedding
    freeze setting substituted in."""
    return {
        "hidden_size": hidden_size,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "tokenization_input_size": 4096,
        "mlm_masking_prob": 0.25,
        "use_pos_emb": "sin_cos",
        "use_l2_norm": False,
        "tokenization_vocab_size": 20275,
        "torch_dtype": "bf16",
        "use_flash": True,
        "max_seq_len": max_seq_len,
        "freeze_word_embeddings": freeze_gene_emb,
    }


def get_output_dir(run_name: str, stage: str, seed: int = DEFAULT_SEED) -> Path:
    """runs_gene_emb/{run_name}/seed_{seed}/output_{stage}.

    Also imported by generate_embeddings_tahoe.py, and mirrored by the SEED level in
    job_scripts/submit_freeze_grid.sh — the three must agree or the skip checks there
    look at the wrong directory.
    """
    return RUNS_DIR / run_name / f"seed_{seed}" / f"output_{stage}"


def resolve_run(emb_name: str, tripso_latent_size: str = "original",
                freeze_gene_emb: bool = False):
    """(run_name, hidden_size, gp_latent_size) for an embedding + latent + freeze choice.

    Also imported by generate_embeddings_tahoe.py so the run directory naming has
    a single definition.

    ``freeze_gene_emb`` selects the arm of the freeze grid: True keeps the pretrained word
    embeddings frozen (tripso's own default) and drops the ``_update_emb`` suffix. It
    defaults to False (the trainable arm) here; the CLI default is True, matching the
    perturbseq and endometrium scripts.
    """
    hidden_size = get_hidden_size(EMB_MAP[emb_name])
    base = f"{emb_name}_h{hidden_size}" if tripso_latent_size == "original" else emb_name
    gp_latent = hidden_size if tripso_latent_size == "original" else 256
    run_name = base if freeze_gene_emb else f"{base}_update_emb"
    return run_name, hidden_size, gp_latent


# ── Training ──────────────────────────────────────────────────────────────────

def train_base(run_name, all_genes, config_dict, use_gene_embeddings, gp_latent_size,
               batch_size, seed):
    output_dir = get_output_dir(run_name, "base", seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Base | run={run_name} | seed={seed} "
        f"| hidden_size={config_dict['hidden_size']} "
        f"| gp_latent_size={gp_latent_size} | batch_size={batch_size} ==="
    )

    tripso.train(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type="Base",
        bert_config=config_dict,
        seed=seed,
        data_seed=DATA_SEED,
        all_genes=all_genes,
        # Architecture
        n_heads=8,
        n_blocks=2,
        gp_latent_size=gp_latent_size,
        # Optimisation
        batch_size=batch_size,
        n_epochs=20,
        lr=1e-4,
        weight_decay=1e-4,
        lr_scheduler="ReduceLROnPlateau",
        warmup=10,
        mgm=0.25,
        init_sparsity=0,
        sampler="weighted",
        sample_by=SAMPLE_BY,
        # Embeddings
        use_gene_embeddings=use_gene_embeddings,
        fm_encoder_pkg="from_scratch",
        use_flash=True,
        use_pos_emb="sin_cos",
        use_l2_norm=False,
        precision="bf16-mixed",
    )


def train_global(run_name, all_genes, config_dict, use_gene_embeddings, gp_latent_size,
                 batch_size, seed):
    base_dir = get_output_dir(run_name, "base", seed)
    base_ckpt = base_dir / "checkpoints" / "last.ckpt"
    if not base_ckpt.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found: {base_ckpt}\nRun --stage base first."
        )

    output_dir = get_output_dir(run_name, "global", seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Global | run={run_name} | seed={seed} | gp_latent_size={gp_latent_size} "
        f"| batch_size={batch_size} ==="
    )

    tripso.train(
        dataset_path=str(DATA_DIR),
        gpdb_path=str(GPDB_PATH),
        output_dir=str(output_dir),
        tissue=TISSUE,
        model_type="Global",
        bert_config=config_dict,
        seed=seed,
        data_seed=DATA_SEED,
        all_genes=all_genes,
        path_to_base_model=str(base_dir),
        adata_path=str(GP_GENES_H5AD),
        # Architecture
        n_heads=8,
        n_blocks=2,
        gp_latent_size=gp_latent_size,
        global_attn_heads=8,
        global_attn_dropout=0.2,
        # Optimisation
        batch_size=batch_size,
        n_epochs=5,
        lr=1e-3,
        weight_decay=1e-4,
        global_loss="reconstruction",
        reconstruction_loss="nb",
        global_training="sequential",
        mgm=0.25,
        sampler="weighted",
        sample_by=SAMPLE_BY,
        # Embeddings
        use_gene_embeddings=use_gene_embeddings,
        fm_encoder_pkg="from_scratch",
        precision="bf16-mixed",
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Train Tripso on Tahoe with alternative gene embeddings "
            "(trainable word embeddings)."
        )
    )
    p.add_argument(
        "--emb_name", required=True, choices=sorted(EMB_MAP),
        help="Gene embedding initialisation.",
    )
    p.add_argument(
        "--seed", default=DEFAULT_SEED, type=int, choices=SEEDS,
        help=(
            "Model seed, passed to tripso as seed= and written to "
            "runs_gene_emb/{run}/seed_{seed}/. Default 0. "
            "data_seed stays 0 for every seed, so the train/val/test split "
            "is shared and only the initialisation varies."
        ),
    )
    p.add_argument(
        "--stage", default="base", choices=["base", "global", "both"],
        help=(
            "Which model(s) to train. Default 'base' — the ablation only needs the "
            "Base model; 'global'/'both' remain available."
        ),
    )
    p.add_argument(
        "--batch_size", type=int, default=None,
        help=(
            "Override the Base batch size (default: "
            + ", ".join(f"{k}={v}" for k, v in BASE_BATCH_SIZE.items())
            + "). The Global stage uses half this value, as in the reference run."
        ),
    )
    p.add_argument(
        "--tripso_latent_size", default="original", choices=["original", "reduce"],
        help=(
            "GP latent size: 'original' (default) sets gp_latent_size=hidden_size and "
            "writes to runs_gene_emb/{emb_name}_h{hidden_size}_update_emb/; "
            "'reduce' keeps gp_latent_size=256, as in the reference TAHOE run, and "
            "writes to runs_gene_emb/{emb_name}_update_emb/."
        ),
    )
    p.add_argument(
        "--freeze_gene_emb", default=True, type=str2bool,
        help=(
            "Keep the pretrained gene (word) embeddings frozen. True (default) is tripso's "
            "own default and writes to runs_gene_emb/{emb}_h{dim}/; False makes them "
            "trainable and appends '_update_emb'. Matches "
            "the perturbseq and endometrium scripts."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()
    use_gene_embeddings = EMB_MAP[args.emb_name]
    run_name, hidden_size, gp_latent_size = resolve_run(
        args.emb_name, args.tripso_latent_size, args.freeze_gene_emb
    )

    base_batch_size = args.batch_size or BASE_BATCH_SIZE[args.emb_name]
    global_batch_size = max(base_batch_size // 2, 1)

    all_genes = build_all_genes(verbose=True)
    config_dict = make_config_dict(len(all_genes), hidden_size, args.freeze_gene_emb)

    print(
        f"\nemb_name={args.emb_name}  seed={args.seed}  data_seed={DATA_SEED}  "
        f"hidden_size={hidden_size}  "
        f"gp_latent_size={gp_latent_size}  run_name={run_name}  "
        f"batch_size={base_batch_size}  max_seq_len={config_dict['max_seq_len']}  "
        f"freeze_word_embeddings={args.freeze_gene_emb}\n"
    )

    if args.stage in ("base", "both"):
        train_base(run_name, all_genes, config_dict, use_gene_embeddings,
                   gp_latent_size, base_batch_size, args.seed)
    if args.stage in ("global", "both"):
        train_global(run_name, all_genes, config_dict, use_gene_embeddings,
                     gp_latent_size, global_batch_size, args.seed)

    print(
        f"\nDone: {args.stage} | {run_name} | seed {args.seed} → "
        f"{RUNS_DIR / run_name / f'seed_{args.seed}'}"
    )


if __name__ == "__main__":
    main()
