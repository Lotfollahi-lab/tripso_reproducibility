#!/usr/bin/env python
"""
Concatenate the worker part_*.h5ad files into ONE raw-count subset .h5ad.

This is the exact subset the HVGs were computed on:
  * MoA-filtered drugs (147) + DMSO_TF vehicle controls,
  * 10% deterministic (blake2b-on-barcode) subsample,
  * raw counts on the FULL Tahoe gene axis (62,710 genes, token_id-indexed var).

Optionally merges the seurat_v3 HVG results from hvg_table.csv into `.var` (adds
`highly_variable`, `highly_variable_rank`, `variances_norm`, ...) so the file is
self-contained -- you can later restrict to HVGs with `adata[:, adata.var.highly_variable]`.

NOTE: holds the whole subset in RAM (~110 GB for ~3.8M cells) -- run on hugemem,
not the head node. See submit_save_subset.bsub.

Deps: anndata pandas (already in the tripso venv).

Example
-------
python save_subset_h5ad.py \
    --parts-dir /lustre/.../tahoe/hvg_parts \
    --out       /lustre/.../tahoe/tahoe_subset_moa147_dmso_10pct.h5ad \
    --hvg-table /lustre/.../tahoe/hvg_out/hvg_table.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Columns copied from hvg_table.csv into var (if --hvg-table is given). Indexed by token_id.
HVG_COLS = [
    "n_cells", "highly_variable", "highly_variable_rank",
    "means", "variances", "variances_norm", "highly_variable_nbatches",
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--parts-dir", required=True, type=Path,
                    help="Directory of worker part_*.h5ad files.")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output .h5ad path for the single concatenated subset.")
    ap.add_argument("--hvg-table", type=Path, default=None,
                    help="Optional hvg_table.csv to merge HVG flags into var "
                         "(aligned on token_id; genes not in the table get highly_variable=False).")
    ap.add_argument("--compression", default="gzip", choices=["none", "gzip", "lzf"],
                    help="h5ad compression (default gzip).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite --out if it already exists.")
    args = ap.parse_args()

    if args.out.exists() and not args.overwrite:
        sys.exit(f"{args.out} already exists (use --overwrite to replace).")

    import anndata as ad
    import pandas as pd

    parts = sorted(args.parts_dir.glob("part_*.h5ad"))
    if not parts:
        sys.exit(f"No part_*.h5ad found in {args.parts_dir}")
    print(f"[save] concatenating {len(parts)} parts", flush=True)

    adatas = [ad.read_h5ad(p) for p in parts]
    adata = ad.concat(adatas, axis=0, join="outer", merge="same", index_unique=None)
    del adatas
    adata.obs_names_make_unique()
    print(f"[save] subset: cells={adata.n_obs}  genes={adata.n_vars}", flush=True)

    if args.hvg_table:
        if not args.hvg_table.exists():
            sys.exit(f"--hvg-table not found: {args.hvg_table}")
        hv = pd.read_csv(args.hvg_table, index_col=0)
        hv.index = hv.index.astype(str)
        for col in HVG_COLS:
            if col in hv.columns:
                adata.var[col] = hv[col].reindex(adata.var_names)
        if "highly_variable" in adata.var:
            adata.var["highly_variable"] = (
                adata.var["highly_variable"].fillna(False).astype(bool)
            )
            n_hvg = int(adata.var["highly_variable"].sum())
            print(f"[save] merged HVG flags from {args.hvg_table.name}: "
                  f"{n_hvg} highly_variable genes", flush=True)

    comp = None if args.compression == "none" else args.compression
    args.out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(args.out, compression=comp)
    print(f"[save] wrote {args.out}  ({adata.n_obs} cells x {adata.n_vars} genes)", flush=True)


if __name__ == "__main__":
    main()
