"""
Extract static gene embeddings from Tahoe-x1 (70m and 1b) directly from
safetensors checkpoints — 
this avoids a conflict where llm foundary requires cuda 12.6 
which is not available on farm

Dependencies (minimal):
    pip install torch --index-url https://download.pytorch.org/whl/cu121
    pip install safetensors huggingface_hub h5py numpy

Usage:
    python extract_tahoe_gene_embeddings.py
    python extract_tahoe_gene_embeddings.py --model_sizes 70m
    python extract_tahoe_gene_embeddings.py --out_dir ./embeddings

Output: one HDF5 file per model size, e.g.
    tahoe_gene_embeddings/tahoe_x1_70m_gene_embeddings.h5

Each HDF5 file contains:
    /ensembl_ids   : (n_genes,)        UTF-8 strings
    /embeddings    : (n_genes, d_model) float32
    attrs: model_size, n_genes, embed_dim, hf_repo
"""

import argparse
import json
import logging
import re
from pathlib import Path

import h5py
import numpy as np
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

HF_REPO = "tahoebio/Tahoe-x1"

# Candidate tensor key patterns for the gene embedding weight matrix.
# We'll search the safetensors file for the first match.
GENE_EMB_KEY_PATTERNS = [
    r".*gene_embedding\.weight$",
    r".*gene_emb\.weight$",
    r".*embedding\.weight$",   # broad fallback — filtered by shape below
]


def is_ensembl_id(token: str) -> bool:
    return bool(re.match(r"ENS[A-Z]*G\d+", token, re.IGNORECASE))


def download_checkpoint(model_size: str, cache_dir: Path) -> Path:
    """Download the safetensors checkpoint for a given model size."""
    filename = f"{model_size}-model/model.safetensors"
    log.info("Downloading %s from %s …", filename, HF_REPO)
    local_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=filename,
        cache_dir=str(cache_dir),
    )
    log.info("Checkpoint cached at %s", local_path)
    return Path(local_path)


def find_vocab_file(model_size: str, cache_dir: Path, repo_dir: Path | None) -> Path | None:
    """
    Try to locate the vocabulary JSON file.
    Search order:
      1. Cloned repo directory (tahoe-x1/vocab/ or similar)
      2. HuggingFace hub (if a vocab file exists there)
    Returns None if not found — caller will fall back to key enumeration.
    """
    # Common vocab filenames used by Tahoe-x1
    vocab_candidates = [
        "vocab.json",
        "gene_vocab.json",
        f"{model_size}-model/vocab.json",
        f"{model_size}-model/gene_vocab.json",
        "tokenizer/vocab.json",
    ]

    # 1. Search cloned repo
    if repo_dir is not None:
        for pattern in ["vocab*.json", "**/vocab*.json", "**/gene_vocab*.json"]:
            for p in repo_dir.glob(pattern):
                log.info("Found vocab file in repo: %s", p)
                return p

    # 2. Try HuggingFace hub
    try:
        all_files = list(list_repo_files(HF_REPO))
        for candidate in vocab_candidates:
            if candidate in all_files:
                local = hf_hub_download(
                    repo_id=HF_REPO,
                    filename=candidate,
                    cache_dir=str(cache_dir),
                )
                log.info("Downloaded vocab from HF: %s", local)
                return Path(local)
    except Exception as e:
        log.warning("Could not list/download vocab from HF: %s", e)

    return None


def load_vocab(vocab_path: Path) -> dict[str, int]:
    """Load vocab JSON → {token: index}."""
    with open(vocab_path) as f:
        data = json.load(f)
    # Handle both {"token": idx} and {"model": {"vocab": {...}}} layouts
    if isinstance(data, dict):
        # Flatten if nested
        if all(isinstance(v, int) for v in data.values()):
            return data
        for v in data.values():
            if isinstance(v, dict) and all(isinstance(x, int) for x in v.values()):
                return v
    raise ValueError(f"Unrecognised vocab format in {vocab_path}")


def find_gene_embedding_key(st: safe_open, vocab_size_hint: int | None) -> str:
    """
    Scan the safetensors keys for the gene embedding weight matrix.
    Returns the matching key name.
    """
    all_keys = list(st.keys())
    log.info("Safetensors contains %d tensors. Searching for gene embedding …", len(all_keys))

    # 1. Try exact pattern matches
    for pattern in GENE_EMB_KEY_PATTERNS[:-1]:   # skip broad fallback first
        for key in all_keys:
            if re.match(pattern, key):
                t = st.get_tensor(key)
                log.info("  Candidate (pattern match): %s  shape=%s", key, tuple(t.shape))
                if len(t.shape) == 2:
                    return key

    # 2. Broad fallback — largest 2-D embedding-shaped tensor whose first dim
    #    matches vocab size if known, otherwise just the largest
    embedding_keys = []
    for key in all_keys:
        t = st.get_tensor(key)
        if len(t.shape) == 2 and t.shape[0] > 1000:   # >1000 rows → likely vocab-sized
            embedding_keys.append((t.shape[0] * t.shape[1], key, t.shape))

    if not embedding_keys:
        raise RuntimeError(
            "No suitable embedding tensor found. "
            f"Available keys:\n{chr(10).join(all_keys)}"
        )

    embedding_keys.sort(reverse=True)

    if vocab_size_hint:
        for _, key, shape in embedding_keys:
            if shape[0] == vocab_size_hint:
                log.info("  Matched by vocab size: %s  shape=%s", key, shape)
                return key

    # Fall back to largest
    _, key, shape = embedding_keys[0]
    log.info("  Using largest 2-D tensor as fallback: %s  shape=%s", key, shape)
    return key


def extract_embeddings(
    checkpoint_path: Path,
    vocab: dict[str, int] | None,
) -> tuple[np.ndarray, list[str]]:
    """
    Open the safetensors file, find the gene embedding matrix, and
    align rows with Ensembl IDs from the vocab.
    """
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as st:
        vocab_size_hint = len(vocab) if vocab else None
        emb_key = find_gene_embedding_key(st, vocab_size_hint)
        weight = st.get_tensor(emb_key).float().numpy()   # (vocab_size, d_model)

    log.info("Gene embedding matrix shape: %s", weight.shape)

    if vocab is None:
        # No vocab available — return all rows with integer string IDs.
        # User can post-filter by re-running with a vocab file.
        log.warning(
            "No vocabulary file found. Returning all %d embedding rows "
            "with index-based IDs. Re-run with --repo_dir pointing to the "
            "cloned tahoe-x1 repo to get Ensembl IDs.", weight.shape[0]
        )
        ensembl_ids = [str(i) for i in range(weight.shape[0])]
        return weight.astype(np.float32), ensembl_ids

    # Filter to Ensembl gene IDs only, sorted
    gene_tokens = sorted(
        [(token, idx) for token, idx in vocab.items() if is_ensembl_id(token)],
        key=lambda x: x[0],
    )

    if not gene_tokens:
        raise RuntimeError(
            "Vocab loaded but no Ensembl IDs found. "
            "Check vocab file format or update is_ensembl_id()."
        )

    ensembl_ids = [t for t, _ in gene_tokens]
    row_indices = [i for _, i in gene_tokens]
    embeddings = weight[row_indices, :]

    log.info("Extracted %d Ensembl gene embeddings, dim=%d", len(ensembl_ids), embeddings.shape[1])
    return embeddings.astype(np.float32), ensembl_ids


def save_hdf5(
    embeddings: np.ndarray,
    ensembl_ids: list[str],
    model_size: str,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tahoe_x1_{model_size}_gene_embeddings.h5"
    n_genes, d = embeddings.shape
    chunk_rows = min(1024, n_genes)

    with h5py.File(out_path, "w") as f:
        f.create_dataset(
            "ensembl_ids",
            data=np.array(ensembl_ids, dtype=object),
            dtype=h5py.special_dtype(vlen=str),
            compression="gzip", compression_opts=4,
        )
        f.create_dataset(
            "embeddings",
            data=embeddings,
            dtype="float32",
            chunks=(chunk_rows, d),
            compression="gzip", compression_opts=4,
        )
        f.attrs["model_size"] = model_size
        f.attrs["hf_repo"]    = HF_REPO
        f.attrs["n_genes"]    = n_genes
        f.attrs["embed_dim"]  = d

    mb = out_path.stat().st_size / 1e6
    log.info("Saved → %s  (%.1f MB,  %d genes × %d dims)", out_path, mb, n_genes, d)
    return out_path


def verify(path: Path) -> None:
    with h5py.File(path, "r") as f:
        ids  = f["ensembl_ids"][:]
        embs = f["embeddings"][:]
    first = ids[0].decode() if isinstance(ids[0], bytes) else ids[0]
    assert len(ids) == embs.shape[0]
    log.info("Verify OK — %d genes, dim=%d, first_id=%s", len(ids), embs.shape[1], first)


# ── Public loader ──────────────────────────────────────────────────────────

def load_gene_embeddings(h5_path: str | Path) -> dict:
    """
    Load saved embeddings back into memory.

    Returns dict with keys:
        embeddings  : np.ndarray (n_genes, embed_dim)
        ensembl_ids : list[str]
        model_size  : str
    """
    with h5py.File(h5_path, "r") as f:
        raw  = f["ensembl_ids"][:]
        ids  = [s.decode() if isinstance(s, bytes) else s for s in raw]
        embs = f["embeddings"][:]
        size = f.attrs.get("model_size", "unknown")
    return {"embeddings": embs, "ensembl_ids": ids, "model_size": size}


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_sizes", nargs="+", default=["70m", "1b"],
                   choices=["70m", "1b", "3b"])
    p.add_argument("--out_dir",  default="./tahoe_gene_embeddings")
    p.add_argument("--cache_dir", default="./hf_cache",
                   help="Where to cache HuggingFace downloads.")
    p.add_argument("--repo_dir", default=None,
                   help="Path to cloned tahoe-x1 repo (used to find vocab files).")
    return p.parse_args()


def main():
    args   = parse_args()
    out    = Path(args.out_dir)
    cache  = Path(args.cache_dir)
    repo   = Path(args.repo_dir) if args.repo_dir else None

    # Try to find vocab once (same vocab for all model sizes)
    vocab_path = find_vocab_file("70m", cache, repo)
    vocab = load_vocab(vocab_path) if vocab_path else None
    if vocab:
        ensembl_count = sum(1 for t in vocab if is_ensembl_id(t))
        log.info("Vocab loaded: %d tokens total, %d Ensembl IDs", len(vocab), ensembl_count)
    else:
        log.warning("No vocab file found — will save all embedding rows with index IDs.")

    for size in args.model_sizes:
        log.info("=" * 60)
        log.info("Model size: %s", size)
        ckpt = download_checkpoint(size, cache)
        embs, ids = extract_embeddings(ckpt, vocab)
        path = save_hdf5(embs, ids, size, out)
        verify(path)

    log.info("=" * 60)
    log.info("Done.")
    log.info(
        "\nTo load results:\n"
        "  from extract_tahoe_gene_embeddings import load_gene_embeddings\n"
        "  data = load_gene_embeddings('tahoe_gene_embeddings/tahoe_x1_70m_gene_embeddings.h5')\n"
        "  data['ensembl_ids'][0]   # → 'ENSG00000000003'\n"
        "  data['embeddings'][0]    # → float32 array"
    )


if __name__ == "__main__":
    main()