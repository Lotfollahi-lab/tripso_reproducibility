"""
Convert gene embeddings from HDF5 (ensembl_id → float32 vector) to the
weight-tensor format expected by Tripso's nn.Embedding.

The Tripso gene embedding table has shape (vocab_size, emb_dim), where
row i is the embedding for the gene whose Geneformer token ID is i.
Genes not present in the source model are left as zero vectors.

No dimensionality reduction is applied — the native embedding dim is
preserved.  The hidden_size in bert_config must be set to match when
calling tripso.train().

Usage
-----
    # scGPT (512-d embeddings key)
    python convert_to_tripso_emb.py \\
        --h5_path gene_embeddings/raw/scgpt.h5 \\
        --output  gene_embeddings/tripso/scgpt.pt

    # STATE learned (key = learned_embeddings)
    python convert_to_tripso_emb.py \\
        --h5_path      gene_embeddings/raw/state.h5 \\
        --output       gene_embeddings/tripso/state_learned.pt \\
        --embedding_key learned_embeddings

    # STATE raw ESM-2 (key = raw_embeddings)
    python convert_to_tripso_emb.py \\
        --h5_path      gene_embeddings/raw/state.h5 \\
        --output       gene_embeddings/tripso/state_raw.pt \\
        --embedding_key raw_embeddings

Output
------
    .pt file containing a float32 tensor of shape (20275, emb_dim).
    Load with: torch.load(path)  →  nn.Embedding.from_pretrained(w, padding_idx=0)
"""

import argparse
import logging
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

VOCAB_SIZE = 20275
TOKEN_DICT_PATH = Path(
    "/nfs/team361/mm58/RENAMING/tripso/tripso/Utils/"
    "geneformer_token_dictionary_may2025.pkl"
)
ENSEMBL_DICT_PATH = Path(
    "/nfs/team361/mm58/RENAMING/tripso/tripso/Utils/"
    "geneformer_ensembl_dictionary_may2025.pkl"
)


def load_token_dict(path: Path) -> dict:
    """Load the Geneformer token dictionary {ensembl_id: token_id (int)}."""
    with open(path, "rb") as f:
        token_dict = pickle.load(f)
    if not isinstance(token_dict, dict):
        token_dict = token_dict.to_dict()
    log.info("Token dict: %d entries", len(token_dict))
    return token_dict


def load_ensembl_dict(path: Path) -> dict:
    """Load the gene-symbol → ensembl_id mapping."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    if not isinstance(d, dict):
        d = d.to_dict()
    log.info("Ensembl dict: %d entries", len(d))
    return d


def maybe_translate_to_ensembl(ids: list, ensembl_dict: dict) -> list:
    """
    If ids look like gene symbols rather than Ensembl IDs, translate them.
    Returns the translated list (untranslatable symbols stay as-is).
    """
    if not ids or ids[0].startswith("ENSG"):
        return ids
    translated = [ensembl_dict.get(g, g) for g in ids]
    n_hit = sum(1 for orig, tr in zip(ids, translated) if orig != tr)
    log.info("Symbol→Ensembl translation: %d / %d converted", n_hit, len(ids))
    return translated


def load_hdf5_embeddings(h5_path: Path, embedding_key: str):
    """
    Load embeddings and ensembl IDs from an HDF5 file.

    Returns
    -------
    ensembl_ids : list[str]
    embeddings  : np.ndarray of shape (n_genes, emb_dim), float32
    """
    with h5py.File(h5_path, "r") as f:
        if "ensembl_ids" not in f:
            raise KeyError(f"'ensembl_ids' dataset not found in {h5_path}")
        if embedding_key not in f:
            available = list(f.keys())
            raise KeyError(
                f"Embedding key '{embedding_key}' not found in {h5_path}. "
                f"Available keys: {available}"
            )

        raw_ids = f["ensembl_ids"][:]
        ensembl_ids = [
            s.decode() if isinstance(s, bytes) else s for s in raw_ids
        ]
        embeddings = f[embedding_key][:].astype(np.float32)

    log.info(
        "Loaded %d gene embeddings  shape=%s  key='%s'",
        len(ensembl_ids), embeddings.shape, embedding_key,
    )
    return ensembl_ids, embeddings


def build_weight_tensor(
    ensembl_ids: list,
    embeddings: np.ndarray,
    token_dict: dict,
) -> torch.Tensor:
    """
    Build the (VOCAB_SIZE, emb_dim) weight tensor indexed by token ID.

    Genes not present in the source model (or not in the token dict) remain
    as zero vectors — they will be initialised randomly when the model loads
    via nn.Embedding.from_pretrained with freeze=False, or stay zero for
    frozen embeddings.
    """
    emb_dim = embeddings.shape[1]
    id_to_row = {eid: i for i, eid in enumerate(ensembl_ids)}

    weight = np.zeros((VOCAB_SIZE, emb_dim), dtype=np.float32)

    n_mapped = 0
    for ensembl_id, tok_id in token_dict.items():
        if ensembl_id in id_to_row:
            weight[tok_id] = embeddings[id_to_row[ensembl_id]]
            n_mapped += 1

    n_tokens = len(token_dict)
    log.info(
        "Mapped %d / %d tokens  (%.1f%%)  emb_dim=%d",
        n_mapped, n_tokens, 100 * n_mapped / n_tokens, emb_dim,
    )

    return torch.from_numpy(weight)


def convert(h5_path: str, output_pt: str, embedding_key: str) -> None:
    h5_path = Path(h5_path)
    output_pt = Path(output_pt)
    output_pt.parent.mkdir(parents=True, exist_ok=True)

    token_dict = load_token_dict(TOKEN_DICT_PATH)
    ensembl_dict = load_ensembl_dict(ENSEMBL_DICT_PATH)
    ensembl_ids, embeddings = load_hdf5_embeddings(h5_path, embedding_key)
    ensembl_ids = maybe_translate_to_ensembl(ensembl_ids, ensembl_dict)
    weight = build_weight_tensor(ensembl_ids, embeddings, token_dict)

    torch.save(weight, output_pt)
    size_mb = output_pt.stat().st_size / 1e6
    log.info("Saved → %s  shape=%s  (%.1f MB)", output_pt, tuple(weight.shape), size_mb)


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert HDF5 gene embeddings to Tripso nn.Embedding .pt format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--h5_path", required=True,
        help="Input HDF5 file (output of an extract_gene_emb.py script).",
    )
    p.add_argument(
        "--output", required=True,
        help="Output .pt file path.",
    )
    p.add_argument(
        "--embedding_key", default="embeddings",
        help=(
            "HDF5 dataset key to read (default: 'embeddings'). "
            "Use 'learned_embeddings' or 'raw_embeddings' for STATE."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.h5_path, args.output, args.embedding_key)
