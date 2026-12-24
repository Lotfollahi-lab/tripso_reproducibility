"""
virtual env: /software/cellgen/team292/mm58/venvs/state_2026/bin/activate

extract_gene_embeddings.py
==========================
Extracts learned gene embeddings from a STATE checkpoint and stores them
in an HDF5 file keyed by Ensembl gene ID.

Background
----------
STATE uses ESM-2 (esm2_t48_15B_UR50D) protein language model embeddings as
raw gene features (5120-d per gene).  These raw ESM-2 vectors are then
projected through a shared encoder layer (Linear → LayerNorm → SiLU) to
produce the *learned* gene embeddings used during training and inference.

This script extracts both:
  1. raw  – the pre-trained ESM-2 protein embeddings  (shape: n_genes × 5120)
  2. learned – raw embeddings after the STATE encoder projection
               (shape: n_genes × d_model, typically 512)

Output format: HDF5  (.h5)
  /ensembl_ids            – (n_genes,) UTF-8 byte-string dataset
  /raw_embeddings         – (n_genes, 5120)  float32, ESM-2 vectors
  /learned_embeddings     – (n_genes, d_model) float32, after STATE encoder

Convenience metadata stored in HDF5 attributes:
  - creation_date
  - checkpoint_path
  - d_model (learned embedding dimension)
  - esm2_dim (raw embedding dimension = 5120)
  - n_genes

Usage
-----
  # Minimal – loads protein embeddings from checkpoint or config
  python extract_gene_embeddings.py \
      --checkpoint path/to/state.ckpt \
      --output gene_embeddings.h5

  # With an explicit protein-embeddings file (overrides checkpoint/config)
  python extract_gene_embeddings.py \
      --checkpoint path/to/state.ckpt \
      --protein_embeds path/to/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt \
      --output gene_embeddings.h5

  # CPU-only
  python extract_gene_embeddings.py \
      --checkpoint path/to/state.ckpt \
      --output gene_embeddings.h5 \
      --device cpu

  # Extract only raw ESM-2 embeddings (no checkpoint needed)
  python extract_gene_embeddings.py \
      --protein_embeds path/to/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt \
      --output gene_embeddings.h5 \
      --raw_only

Loading the output
------------------
  import h5py, numpy as np

  with h5py.File("gene_embeddings.h5", "r") as f:
      ids     = f["ensembl_ids"][:].astype(str)          # array of Ensembl IDs
      raw     = f["raw_embeddings"][:]                    # (n_genes, 5120)
      learned = f["learned_embeddings"][:]               # (n_genes, d_model)

  # Build a lookup dict
  learned_by_gene = dict(zip(ids, learned))
  raw_by_gene     = dict(zip(ids, raw))
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_protein_embeds(path: str) -> dict:
    """Load the raw ESM-2 protein embeddings dict {gene_id: tensor}."""
    log.info(f"Loading protein embeddings from {path}")
    embeds = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(embeds, dict):
        raise TypeError(
            f"Expected a dict {{gene_id: tensor}}, got {type(embeds)}. "
            "Check that you are pointing at the all_embeddings .pt file."
        )
    log.info(f"  → {len(embeds):,} genes, embedding dim = {next(iter(embeds.values())).shape[-1]}")
    return embeds


def load_checkpoint_artifacts(checkpoint_path: str, device: str):
    """
    Load model and protein embeddings from a STATE Lightning checkpoint.

    Returns
    -------
    model : StateEmbeddingModel (in eval mode) or None
    protein_embeds : dict {gene_id: tensor} or None
    """
    try:
        # Lazy import so the script can run in --raw_only mode without state installed
        from state.emb.nn.model import StateEmbeddingModel
        from omegaconf import OmegaConf
    except ImportError:
        log.error(
            "Could not import 'state'. Make sure the STATE package is installed "
            "(pip install -e /path/to/state-main) or use --raw_only."
        )
        sys.exit(1)

    log.info(f"Loading checkpoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # ---- recover config ----
    cfg = None
    if isinstance(ckpt, dict):
        if "cfg_yaml" in ckpt:
            cfg = OmegaConf.create(ckpt["cfg_yaml"])
        elif "hyper_parameters" in ckpt:
            hp = ckpt.get("hyper_parameters", {}) or {}
            if "cfg_yaml" in hp:
                cfg = OmegaConf.create(hp["cfg_yaml"])
            elif "cfg" in hp and hp["cfg"] is not None:
                cfg = OmegaConf.create(hp["cfg"])

    if cfg is None:
        log.error(
            "No config found in checkpoint. "
            "Pass --config /path/to/config.yaml or use --raw_only."
        )
        sys.exit(1)

    # ---- recover protein embeddings ----
    protein_embeds = None
    if isinstance(ckpt, dict) and "protein_embeds_dict" in ckpt:
        log.info("  → Found protein_embeds_dict packaged inside checkpoint")
        protein_embeds = ckpt["protein_embeds_dict"]

    # ---- load model weights ----
    model = StateEmbeddingModel.load_from_checkpoint(
        checkpoint_path,
        dropout=0.0,
        strict=False,
        cfg=cfg,
        weights_only=False,
        map_location=device,
    )
    model = model.to(device).eval()
    log.info(f"  → Model loaded (d_model={model.d_model})")

    return model, cfg, protein_embeds


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def extract_embeddings(
    protein_embeds: dict,
    model=None,
    device: str = "cpu",
    batch_size: int = 512,
) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    """
    Parameters
    ----------
    protein_embeds : dict {gene_id: tensor}  (raw ESM-2, shape [5120])
    model          : StateEmbeddingModel or None; if None only raw embeddings
                     are returned.
    device         : torch device string
    batch_size     : genes processed per forward pass

    Returns
    -------
    gene_ids      : list of str, length n_genes
    raw_matrix    : np.ndarray (n_genes, esm2_dim)
    learned_matrix: np.ndarray (n_genes, d_model) or None
    """
    gene_ids = sorted(protein_embeds.keys())
    n = len(gene_ids)
    esm2_dim = next(iter(protein_embeds.values())).shape[-1]

    log.info(f"Extracting embeddings for {n:,} genes  (ESM-2 dim={esm2_dim})")

    raw_matrix = np.zeros((n, esm2_dim), dtype=np.float32)
    for i, gid in enumerate(gene_ids):
        raw_matrix[i] = protein_embeds[gid].float().numpy()

    if model is None:
        return gene_ids, raw_matrix, None

    # --- learned embeddings via model.gene_embedding_layer ---
    d_model = model.d_model
    learned_matrix = np.zeros((n, d_model), dtype=np.float32)

    # Determine inference precision
    if device.startswith("cuda"):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    model = model.to(device, dtype=dtype).eval()
    gene_embedding_layer = model.gene_embedding_layer

    log.info(f"Running gene_embedding_layer  (d_model={d_model}, batch={batch_size})")
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_ids = gene_ids[start:end]
            batch_tensors = torch.stack(
                [protein_embeds[gid].float() for gid in batch_ids]
            ).to(device, dtype=dtype)

            out = gene_embedding_layer(batch_tensors)   # (B, d_model)
            learned_matrix[start:end] = out.float().cpu().numpy()

            if (start // batch_size) % 10 == 0:
                log.info(f"  {end:,} / {n:,} genes processed")

    log.info("Extraction complete.")
    return gene_ids, raw_matrix, learned_matrix


# ---------------------------------------------------------------------------
# HDF5 save
# ---------------------------------------------------------------------------

def save_hdf5(
    output_path: str,
    gene_ids: list[str],
    raw_matrix: np.ndarray,
    learned_matrix: np.ndarray | None,
    checkpoint_path: str | None = None,
):
    """
    Save to HDF5.

    Schema
    ------
    /ensembl_ids          (n_genes,)      variable-length UTF-8 strings
    /raw_embeddings       (n_genes, 5120) float32
    /learned_embeddings   (n_genes, d)    float32   [omitted in --raw_only mode]

    Attributes on the root group:
      creation_date, checkpoint_path, esm2_dim, d_model, n_genes
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Writing HDF5 → {output_path}")

    dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(output_path, "w") as f:
        # Gene IDs
        f.create_dataset(
            "ensembl_ids",
            data=np.array(gene_ids, dtype=object),
            dtype=dt,
            compression="gzip",
        )

        # Raw ESM-2 embeddings
        f.create_dataset(
            "raw_embeddings",
            data=raw_matrix,
            dtype="float32",
            compression="gzip",
            compression_opts=4,
            chunks=(min(512, len(gene_ids)), raw_matrix.shape[1]),
        )

        # Learned embeddings (optional)
        if learned_matrix is not None:
            f.create_dataset(
                "learned_embeddings",
                data=learned_matrix,
                dtype="float32",
                compression="gzip",
                compression_opts=4,
                chunks=(min(512, len(gene_ids)), learned_matrix.shape[1]),
            )

        # Root attributes for quick inspection
        f.attrs["creation_date"] = datetime.now().isoformat()
        f.attrs["n_genes"] = len(gene_ids)
        f.attrs["esm2_dim"] = raw_matrix.shape[1]
        f.attrs["d_model"] = learned_matrix.shape[1] if learned_matrix is not None else -1
        f.attrs["checkpoint_path"] = checkpoint_path or "n/a"
        f.attrs["has_learned_embeddings"] = learned_matrix is not None

    log.info(f"Saved {len(gene_ids):,} gene embeddings to {output_path}")
    _print_summary(output_path)


def _print_summary(path: str):
    with h5py.File(path, "r") as f:
        ids = f["ensembl_ids"][:].astype(str)
        raw = f["raw_embeddings"]
        print("\n=== Output summary ===")
        print(f"  File            : {path}")
        print(f"  Genes           : {len(ids):,}")
        print(f"  ESM-2 dim       : {raw.shape[1]}")
        if "learned_embeddings" in f:
            print(f"  Learned dim     : {f['learned_embeddings'].shape[1]}")
        print(f"  First 5 IDs     : {list(ids[:5])}")
        print(f"  Attrs           : {dict(f.attrs)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract STATE gene embeddings and save to HDF5.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--checkpoint", "-c",
        default=None,
        help="Path to STATE Lightning checkpoint (.ckpt). Required unless --raw_only.",
    )
    p.add_argument(
        "--protein_embeds", "-p",
        default=None,
        help=(
            "Path to the pre-computed ESM-2 protein embeddings .pt file "
            "(dict {gene_id: tensor}).  If omitted, the path is read from "
            "the checkpoint's embedded config or --config."
        ),
    )
    p.add_argument(
        "--output", "-o",
        default="gene_embeddings.h5",
        help="Output HDF5 file path  (default: gene_embeddings.h5).",
    )
    p.add_argument(
        "--device", "-d",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available, else cpu).",
    )
    p.add_argument(
        "--batch_size", "-b",
        type=int,
        default=512,
        help="Batch size for the forward pass through gene_embedding_layer (default: 512).",
    )
    p.add_argument(
        "--raw_only",
        action="store_true",
        help=(
            "Skip the STATE model entirely; only extract and store raw ESM-2 "
            "embeddings.  Requires --protein_embeds."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.raw_only:
        # ------------------------------------------------------------------ #
        # Raw-only mode: no checkpoint needed                                 #
        # ------------------------------------------------------------------ #
        if not args.protein_embeds:
            log.error("--raw_only requires --protein_embeds.")
            sys.exit(1)
        protein_embeds = load_protein_embeds(args.protein_embeds)
        gene_ids, raw_matrix, learned_matrix = extract_embeddings(
            protein_embeds, model=None
        )
    else:
        # ------------------------------------------------------------------ #
        # Full mode: load checkpoint + optionally override protein_embeds     #
        # ------------------------------------------------------------------ #
        if not args.checkpoint:
            log.error("--checkpoint is required (or use --raw_only).")
            sys.exit(1)

        model, cfg, protein_embeds_from_ckpt = load_checkpoint_artifacts(
            args.checkpoint, device=args.device
        )

        # Precedence: CLI flag > packaged in checkpoint > config path
        if args.protein_embeds:
            protein_embeds = load_protein_embeds(args.protein_embeds)
        elif protein_embeds_from_ckpt is not None:
            log.info("Using protein embeddings packaged in checkpoint.")
            protein_embeds = protein_embeds_from_ckpt
        else:
            # Fall back to path stored in config
            from state.emb.utils import get_embedding_cfg
            emb_path = get_embedding_cfg(cfg).all_embeddings
            protein_embeds = load_protein_embeds(emb_path)

        gene_ids, raw_matrix, learned_matrix = extract_embeddings(
            protein_embeds,
            model=model,
            device=args.device,
            batch_size=args.batch_size,
        )

    save_hdf5(
        output_path=args.output,
        gene_ids=gene_ids,
        raw_matrix=raw_matrix,
        learned_matrix=learned_matrix,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()