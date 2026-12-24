#!/usr/bin/env python
"""
Fetch Tahoe-100M *metadata* from the Hugging Face Hub (NOT the 338 GB expression data).

Pulls only the small standalone tables + tutorials you need to plan a downsample /
HVG / Geneformer-tokenization run, and mirrors them under --out-dir preserving the
repo's metadata/ and tutorials/ layout.

Tahoe-100M is public (CC0). An HF token is optional but avoids rate limits; if you
have one exported as HF_TOKEN or HUGGING_FACE_HUB_TOKEN (e.g. via
`source ~/.secrets/hf_token`) it is picked up automatically.

Deps: huggingface_hub
    pip install -U huggingface_hub

Examples
--------
# list everything in the repo (no download)
python fetch_metadata.py --out-dir ./tahoe_meta --list

# download the core metadata (a few MB total)
python fetch_metadata.py --out-dir ./tahoe_meta

# also grab the 2.29 GB per-cell obs table
python fetch_metadata.py --out-dir ./tahoe_meta --with-obs
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "tahoebio/Tahoe-100M"
REPO_TYPE = "dataset"

# Small, always-useful files. Total of these is well under ~10 MB except as noted.
CORE_FILES = [
    "README.md",
    "metadata/gene_metadata.parquet",       # gene_symbol, ensembl_id (Ensembl 109/GRCh38), token_id
    "metadata/drug_metadata.parquet",       # drug, moa-fine, targets, canonical_smiles, ...  <- MoA filter
    "metadata/cell_line_metadata.parquet",  # cell line driver mutations etc.
    "metadata/sample_metadata.parquet",     # per-sample QC + concentration
    "metadata/gene_vocabulary.json",        # ~1.7 MB
    "tutorials/loading_data.ipynb",
    "tutorials/hackathon_setup.md",
]

# 2.29 GB: per-cell labels (drug/sample/cell line/plate/pass_filter, ...) for all ~95.6M cells.
# Handy for counting / planning without streaming expression. Optional.
OBS_FILE = "metadata/obs_metadata.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="Local directory to mirror the metadata into.")
    ap.add_argument("--with-obs", action="store_true",
                    help="Also download metadata/obs_metadata.parquet (2.29 GB).")
    ap.add_argument("--revision", default="main",
                    help="Repo revision/branch/commit (default: main).")
    ap.add_argument("--list", action="store_true",
                    help="Just list files in the repo and exit (no download).")
    args = ap.parse_args()

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
             or os.environ.get("HUGGING_FACE_HUB_TOKEN"))

    if args.list:
        for f in list_repo_files(REPO_ID, repo_type=REPO_TYPE,
                                 revision=args.revision, token=token):
            print(f)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = list(CORE_FILES) + ([OBS_FILE] if args.with_obs else [])

    for rel in targets:
        print(f"[fetch] {rel}")
        local = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=rel,
            revision=args.revision,
            local_dir=str(args.out_dir),
            token=token,
        )
        print(f"        -> {local}")

    print("\nDone. Metadata saved under:", args.out_dir.resolve())
    print("The 338 GB expression_data (data/train-*.parquet) was NOT downloaded; "
          "it is streamed on demand by build_subset_hvg.py.")


if __name__ == "__main__":
    main()
