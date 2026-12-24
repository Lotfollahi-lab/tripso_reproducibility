#!/usr/bin/env python
"""
Downsample Tahoe-100M by drug Mechanism-of-Action and compute highly variable genes
(HVGs) on the resulting custom subset -- WITHOUT bulk-downloading the dataset up front.
Each ~100 MB Parquet shard is fetched on demand in a SINGLE GET, parsed in memory, and
discarded. (A single GET per shard -- rather than many small parquet range-reads -- is
deliberate: HF rate-limits *requests*, so range-reads at array-scale trip the quota.)

Pipeline (map/reduce, designed for an LSF job array)
----------------------------------------------------
  mode=plan     Load drug_metadata, apply the MoA filter, print the kept drug list
                (sanity-check the "147 of 379" number before launching anything).

  mode=worker   Process a contiguous range of shards [--shard-start, --shard-end):
                stream each shard, keep only cells whose `drug` survives the MoA
                filter, optionally subsample (deterministic hash on the cell barcode),
                rebuild a sparse raw-count AnnData on the FULL Tahoe gene axis, and
                write one part .h5ad. Embarrassingly parallel across shards.

  mode=reduce   Concatenate all part .h5ad files and run scanpy's seurat_v3 HVG
                selection (on raw counts, batch-aware by cell line). Writes the HVG
                table + ID lists, and optionally the concatenated subset.

MoA filter (default)
--------------------
  keep = drug_metadata[~drug_metadata['moa-fine'].isin([
             'unclear', 'Adrenoceptor agonist',
             'Multi-TK inhibitor', 'Other TK inhibitor'])]
  -> ~147 of 379 compounds. Override with --drop-moa.

Why this is correct for Geneformer-adjacent work
------------------------------------------------
  * Tahoe `expressions` are RAW COUNTS (what seurat_v3 and the Geneformer tokenizer
    both want). Do NOT normalize/log before this.
  * The first entry of every genes/expressions list is a CLS marker (sentinel
    expression). It is removed here by an `expressions > 0` filter PLUS a token-ID
    bounds check, so it is dropped whether or not it is present -- no reliance on a
    brittle "drop index 0".
  * Genes are Tahoe integer token_ids, not Ensembl IDs. The fixed gene axis (and the
    ensembl_id / gene_symbol columns in var) come from gene_metadata.

NOTE: HVGs are an analysis artifact and are *orthogonal* to Geneformer tokenization
      (Geneformer ranks over its own ~20k vocab and does not use HVGs). Use this
      subset/HVG output for baselines, scVI/PCA/clustering, feature-restricted
      comparators, etc. -- not as a pre-filter for the tokenizer.

Deps: numpy pandas scipy anndata scanpy scikit-misc pyarrow huggingface_hub
    pip install -U numpy pandas scipy anndata scanpy scikit-misc pyarrow huggingface_hub

This file is import-light per mode: `plan` needs only pandas; `worker` adds
pyarrow/huggingface_hub/anndata; `reduce` adds scanpy/scikit-misc.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

TOTAL_SHARDS = 3388                     # train-00000-of-03388 ... train-03387-of-03388
SHARD_FMT = "data/train-{idx:05d}-of-03388.parquet"
DEFAULT_DROP_MOA = ["unclear", "Adrenoceptor agonist",
                    "Multi-TK inhibitor", "Other TK inhibitor"]
# Vehicle/control labels that live only in the expression data's `drug` column
# (not in drug_metadata). Kept by default so HVGs see an untreated baseline.
DEFAULT_CONTROLS = ["DMSO_TF"]
# Columns we actually read from each shard (skip canonical_smiles/pubchem_cid to save bytes).
READ_COLUMNS = ["genes", "expressions", "drug", "BARCODE_SUB_LIB_ID",
                "cell_line_id", "moa-fine", "sample", "plate"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def hf_token_from_env():
    """Pick up an HF token under any of the common env-var spellings.

    Note the easy-to-miss difference: HUGGINGFACE_HUB_TOKEN (one word) vs
    HUGGING_FACE_HUB_TOKEN (two words). We accept all so a token is actually
    used (authenticated requests get a much higher rate-limit than anonymous).
    """
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(var)
        if val:
            return val.strip()
    return None


def gene_meta_path(meta_dir: Path) -> Path:
    return Path(meta_dir) / "metadata" / "gene_metadata.parquet"


def drug_meta_path(meta_dir: Path) -> Path:
    return Path(meta_dir) / "metadata" / "drug_metadata.parquet"


def build_gene_axis(meta_dir: Path):
    """Fixed gene axis from gene_metadata, ordered by token_id."""
    gm = pd.read_parquet(gene_meta_path(meta_dir))
    for col in ("token_id", "ensembl_id", "gene_symbol"):
        if col not in gm.columns:
            sys.exit(f"gene_metadata is missing expected column '{col}'. "
                     f"Found: {list(gm.columns)}")
    gm = gm.sort_values("token_id").reset_index(drop=True)
    token_ids = gm["token_id"].to_numpy().astype(np.int64)
    ensembl = gm["ensembl_id"].astype(str).str.split(".").str[0].to_numpy()  # strip version
    symbols = gm["gene_symbol"].astype(str).to_numpy()
    n_genes = len(gm)
    max_tok = int(token_ids.max())
    # dense token_id -> column-index lookup; -1 means "not a gene column"
    tok2col = np.full(max_tok + 1, -1, dtype=np.int64)
    tok2col[token_ids] = np.arange(n_genes, dtype=np.int64)
    return token_ids, ensembl, symbols, n_genes, max_tok, tok2col


def keep_drugs_from_moa(meta_dir: Path, drop_moa):
    """MoA-filtered set of *compound* drug labels (from drug_metadata only)."""
    dm = pd.read_parquet(drug_meta_path(meta_dir))
    if "moa-fine" not in dm.columns or "drug" not in dm.columns:
        sys.exit(f"drug_metadata needs 'drug' and 'moa-fine'. Found: {list(dm.columns)}")
    mask = ~dm["moa-fine"].isin(list(drop_moa))
    keep = set(dm.loc[mask, "drug"].astype(str).tolist())
    return keep, dm


def build_keep_set(meta_dir: Path, drop_moa, controls):
    """MoA-kept compounds UNION control/vehicle labels.

    Control labels (e.g. DMSO_TF) are *not* present in drug_metadata -- they are
    only in the expression data's `drug` column -- so they must be added
    explicitly here rather than derived from the MoA filter. Returns
    (keep, moa_keep, controls, dm) so callers can report the counts separately.
    """
    moa_keep, dm = keep_drugs_from_moa(meta_dir, drop_moa)
    controls = [str(c) for c in (controls or [])]
    keep = set(moa_keep) | set(controls)
    return keep, moa_keep, controls, dm


def keep_cell(barcode: str, frac: float, salt: str) -> bool:
    """Deterministic subsample decision based only on the barcode (parallel-safe)."""
    if frac >= 1.0:
        return True
    h = hashlib.blake2b(f"{salt}:{barcode}".encode(), digest_size=8).digest()
    return (int.from_bytes(h, "big") % 1_000_000) < int(frac * 1_000_000)


# --------------------------------------------------------------------------- #
# Worker: per-shard streaming -> sparse part .h5ad
# --------------------------------------------------------------------------- #
_G: dict = {}  # per-process globals, populated by _init_worker (fork-friendly)


def _init_worker(repo, revision, tok2col, max_tok, n_genes,
                 keep_drugs, frac, salt, batch_size, token, max_retries):
    _G.update(
        repo=repo, rev=revision, tok2col=tok2col, max_tok=max_tok, n_genes=n_genes,
        keep=keep_drugs, frac=frac, salt=salt, batch_size=batch_size,
        token=token, max_retries=max_retries,
    )


def _download_shard_bytes(repo: str, rev: str, idx: int, token, max_retries: int,
                          timeout: float = 120.0) -> bytes:
    """Fetch a whole shard in a SINGLE GET (not range-reads) with 429-aware backoff.

    Rationale: HF rate-limits *requests* (5000 resolver req / 5 min, authenticated),
    not bytes. Streaming a parquet shard with column projection issues hundreds of
    small range-reads per shard; at array-scale that instantly trips the quota.
    One GET per ~100 MB shard keeps us comfortably under it and lets transient 429s
    self-heal via backoff (honouring Retry-After) instead of failing the task.
    """
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import get_session

    url = hf_hub_url(repo_id=repo, filename=SHARD_FMT.format(idx=idx),
                     repo_type="dataset", revision=rev or "main")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = get_session().get(url, headers=headers, timeout=timeout)
            if resp.status_code == 429:
                ra = resp.headers.get("Retry-After")
                wait = float(ra) if (ra and ra.isdigit()) else min(120.0, 2.0 ** attempt)
                time.sleep(wait + random.uniform(0.0, 1.0))
                continue
            resp.raise_for_status()
            return resp.content
        except Exception as e:  # noqa: BLE001 -- retry any transient network error
            last_err = e
            time.sleep(min(120.0, 2.0 ** attempt) + random.uniform(0.0, 1.0))
    raise RuntimeError(
        f"shard {idx}: download failed after {max_retries} retries (last error: {last_err})"
    )


def process_one_shard(shard_idx: int):
    """Download one shard (single GET), filter+subsample, return (csr, obs_df) or None."""
    import pyarrow.parquet as pq

    repo, rev, token = _G["repo"], _G["rev"], _G["token"]
    tok2col, max_tok, n_genes = _G["tok2col"], _G["max_tok"], _G["n_genes"]
    keep, frac, salt, batch_size = _G["keep"], _G["frac"], _G["salt"], _G["batch_size"]

    raw = _download_shard_bytes(repo, rev, shard_idx, token, _G["max_retries"])
    rows, cols, vals, obs = [], [], [], []
    r = 0
    with io.BytesIO(raw) as buf:                          # whole shard in RAM (~100 MB)
        pf = pq.ParquetFile(buf)
        for batch in pf.iter_batches(batch_size=batch_size, columns=READ_COLUMNS):
            drug_col = batch.column("drug").to_pylist()
            bc_col = batch.column("BARCODE_SUB_LIB_ID").to_pylist()
            cl_col = batch.column("cell_line_id").to_pylist()
            moa_col = batch.column("moa-fine").to_pylist()
            smp_col = batch.column("sample").to_pylist()
            plt_col = batch.column("plate").to_pylist()
            genes_arr = batch.column("genes")             # ListArray; convert per kept row only
            expr_arr = batch.column("expressions")
            for i in range(len(drug_col)):
                d = drug_col[i]
                if d not in keep:
                    continue
                bc = bc_col[i]
                if not keep_cell(bc, frac, salt):
                    continue
                g = np.asarray(genes_arr[i].as_py(), dtype=np.int64)
                x = np.asarray(expr_arr[i].as_py(), dtype=np.float32)
                m = x > 0                                  # drop CLS sentinel (-2) and any non-positive
                g, x = g[m], x[m]
                inb = (g >= 0) & (g <= max_tok)            # drop any special token out of gene range
                g, x = g[inb], x[inb]
                c = tok2col[g]
                ok = c >= 0
                c, x = c[ok], x[ok]
                if c.size == 0:
                    continue
                cols.append(c.astype(np.int32))
                vals.append(x)
                rows.append(np.full(c.size, r, dtype=np.int32))
                obs.append((bc, d, cl_col[i], moa_col[i], smp_col[i], plt_col[i]))
                r += 1
    if r == 0:
        return None
    X = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(r, n_genes), dtype=np.float32,
    )
    obs_df = pd.DataFrame(
        obs, columns=["BARCODE_SUB_LIB_ID", "drug", "cell_line_id", "moa_fine", "sample", "plate"]
    )
    return X, obs_df


def run_worker(args):
    import anndata as ad

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"part_{args.shard_start:05d}_{args.shard_end:05d}.h5ad"
    if out_path.exists() and not args.overwrite:
        print(f"[skip] {out_path} exists (use --overwrite to redo)")
        return

    token = hf_token_from_env()
    print(f"[worker] HF auth: {'token found (authenticated)' if token else 'NONE (anonymous, lower rate limit)'}")
    token_ids, ensembl, symbols, n_genes, max_tok, tok2col = build_gene_axis(args.meta_dir)
    keep, moa_keep, controls, _ = build_keep_set(args.meta_dir, args.drop_moa, args.keep_control)
    print(f"[worker] kept drugs after MoA filter: {len(moa_keep)}"
          + (f"  (+{len(controls)} control labels {controls})  total={len(keep)}"
             if controls else ""))

    shards = list(range(args.shard_start, min(args.shard_end, TOTAL_SHARDS)))
    if not shards:
        print("[worker] empty shard range; nothing to do.")
        return
    nproc = args.nproc or len(os.sched_getaffinity(0))
    nproc = max(1, min(nproc, len(shards)))
    print(f"[worker] shards [{shards[0]}, {shards[-1]}]  nproc={nproc}  "
          f"frac={args.subsample_frac}")

    ctx = mp.get_context("fork")
    with ctx.Pool(
        nproc,
        initializer=_init_worker,
        initargs=(args.repo_id, args.revision, tok2col, max_tok, n_genes,
                  keep, args.subsample_frac, args.seed_salt, args.batch_size, token,
                  args.max_retries),
    ) as pool:
        results = [r for r in pool.map(process_one_shard, shards) if r is not None]

    if not results:
        print("[worker] no cells kept in this shard range; no part written.")
        return

    X = sp.vstack([r[0] for r in results], format="csr")
    obs = pd.concat([r[1] for r in results], ignore_index=True)
    var = pd.DataFrame({"ensembl_id": ensembl, "gene_symbol": symbols},
                       index=pd.Index([str(t) for t in token_ids], name="token_id"))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obs_names = obs["BARCODE_SUB_LIB_ID"].astype(str).values
    adata.obs_names_make_unique()
    adata.write_h5ad(out_path)
    print(f"[worker] wrote {out_path}  cells={adata.n_obs}  genes={adata.n_vars}")


# --------------------------------------------------------------------------- #
# Reduce: concat parts -> seurat_v3 HVGs
# --------------------------------------------------------------------------- #
def run_reduce(args):
    import anndata as ad
    import scanpy as sc
    try:
        import skmisc  # noqa: F401  (loess backend for seurat_v3)
    except ImportError:
        sys.exit("seurat_v3 needs scikit-misc:  pip install scikit-misc")

    parts_dir = Path(args.parts_dir)
    parts = sorted(parts_dir.glob("part_*.h5ad"))
    if not parts:
        sys.exit(f"No part_*.h5ad found in {parts_dir}")
    print(f"[reduce] concatenating {len(parts)} parts")

    adatas = [ad.read_h5ad(p) for p in parts]
    adata = ad.concat(adatas, axis=0, join="outer", merge="same", index_unique=None)
    del adatas
    adata.obs_names_make_unique()
    print(f"[reduce] subset: cells={adata.n_obs}  genes={adata.n_vars}")

    # Optionally drop poorly-annotated genes whose "symbol" is just an Ensembl ID
    # (gene_symbol starts with 'ENSG'). We never inspect HVG identity downstream, and
    # these tend to carry lower normalized variance, so focus on characterised genes.
    if args.drop_unsymboled_genes:
        sym = adata.var["gene_symbol"].astype(str)
        keep_sym = ~sym.str.startswith("ENSG")
        n0 = adata.n_vars
        adata = adata[:, keep_sym.to_numpy()].copy()
        print(f"[reduce] drop ENSG-symboled (unannotated) genes: {n0} -> {adata.n_vars}")

    # Resolve batch key(s). Multiple columns are CROSSED into a single batch label,
    # so HVGs must be variable WITHIN each combination (e.g. cell_line_id x plate).
    batch_keys = [k for k in (args.batch_key or []) if k]
    for k in batch_keys:
        if k not in adata.obs.columns:
            sys.exit(f"batch_key '{k}' not in obs ({list(adata.obs.columns)})")
    if not batch_keys:
        batch_key = None
    elif len(batch_keys) == 1:
        batch_key = batch_keys[0]
    else:
        batch_key = "_hvg_batch"
        adata.obs[batch_key] = (
            adata.obs[batch_keys].astype(str).agg("|".join, axis=1).astype("category")
        )
        print(f"[reduce] crossed batch key {batch_keys} -> "
              f"{adata.obs[batch_key].nunique()} batches")
    print(f"[reduce] batch-aware HVG by: {batch_keys or 'None (pooled)'}")

    # Drop ultra-rare genes before HVG. The full 62,710-gene axis carries thousands
    # of genes seen in a handful of cells; seurat_v3 fits a per-batch loess on
    # log mean vs log var, and those near-zero-mean genes make the loess design
    # near-singular -> "There are other near singularities" (scanpy #1504). They
    # can never be HVGs anyway, so removing them is lossless for the result.
    n_before = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=args.min_cells)
    print(f"[reduce] filter_genes(min_cells={args.min_cells}): {n_before} -> {adata.n_vars} genes")

    # seurat_v3 operates on RAW COUNTS (already in adata.X) and needs n_top_genes.
    # The same loess can still hit singularities on a hard batch; the robust remedy
    # is a larger span. Try the requested span first, then escalate (rather than
    # failing this expensive job and forcing a full reload/re-concat).
    span_candidates = sorted({s for s in (args.span, 0.5, 0.7, 1.0) if s >= args.span})
    last_err = None
    for span in span_candidates:
        try:
            sc.pp.highly_variable_genes(
                adata, flavor="seurat_v3", n_top_genes=args.n_top_genes,
                batch_key=batch_key, span=span,
            )
            print(f"[reduce] seurat_v3 HVG succeeded with span={span}")
            break
        except ValueError as e:
            print(f"[reduce] seurat_v3 span={span} failed ({e}); trying a larger span")
            last_err = e
    else:
        sys.exit(f"seurat_v3 loess failed at all spans {span_candidates}; last error: {last_err}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    var = adata.var.copy()
    var.to_csv(out_dir / "hvg_table.csv")
    hv = var[var["highly_variable"]]
    (out_dir / "hvg_token_ids.txt").write_text("\n".join(hv.index.astype(str)) + "\n")
    (out_dir / "hvg_ensembl_ids.txt").write_text("\n".join(hv["ensembl_id"].astype(str)) + "\n")
    (out_dir / "hvg_gene_symbols.txt").write_text("\n".join(hv["gene_symbol"].astype(str)) + "\n")
    print(f"[reduce] HVGs: {len(hv)} / {adata.n_vars}  ->  {out_dir/'hvg_table.csv'}")

    if args.save_subset:
        subset_path = out_dir / "subset_filtered.h5ad"
        adata.write_h5ad(subset_path)
        print(f"[reduce] wrote full raw-count subset -> {subset_path} "
              f"(this is large; ~20 KB/cell sparse)")


# --------------------------------------------------------------------------- #
# Plan: just report the MoA filter result
# --------------------------------------------------------------------------- #
def run_plan(args):
    keep, moa_keep, controls, dm = build_keep_set(
        args.meta_dir, args.drop_moa, args.keep_control)
    n_total = dm["drug"].astype(str).nunique()
    print(f"drop moa-fine categories: {args.drop_moa}")
    print(f"kept drugs (MoA filter): {len(moa_keep)} / {n_total}")
    if controls:
        print(f"plus control labels (always kept, not in drug_metadata): {controls}")
    print(f"total kept drug labels: {len(keep)}")
    for d in sorted(keep):
        print(f"  {d}")


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", required=True, choices=["plan", "worker", "reduce"])
    ap.add_argument("--meta-dir", required=True, type=Path,
                    help="Dir created by fetch_metadata.py (contains metadata/*.parquet).")
    ap.add_argument("--drop-moa", nargs="*", default=DEFAULT_DROP_MOA,
                    help="moa-fine categories to drop (default: the four from the request).")
    ap.add_argument("--keep-control", nargs="*", default=DEFAULT_CONTROLS,
                    help="Control/vehicle drug labels to ALWAYS keep, regardless of MoA. "
                         "These live only in the expression data's `drug` column (not in "
                         "drug_metadata). Default: DMSO_TF. Pass with no values to disable "
                         "(e.g. `--keep-control`).")

    # worker
    ap.add_argument("--repo-id", default="tahoebio/Tahoe-100M")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=TOTAL_SHARDS)
    ap.add_argument("--out-dir", type=Path, help="worker: parts dir; reduce: results dir.")
    ap.add_argument("--subsample-frac", type=float, default=0.10,
                    help="Fraction of MoA-filtered cells to keep (hash on barcode). "
                         "0.10 of ~37M filtered cells ~ a few M cells -- plenty for HVGs. "
                         "Set 1.0 to keep ALL filtered cells (see notes: memory-heavy).")
    ap.add_argument("--nproc", type=int, default=0, help="0 = all available cores.")
    ap.add_argument("--batch-size", type=int, default=2048, help="Parquet read batch size.")
    ap.add_argument("--max-retries", type=int, default=10,
                    help="Per-shard download retries with exponential/Retry-After backoff "
                         "(handles HF 429 rate-limiting).")
    ap.add_argument("--seed-salt", default="tahoe_hvg_v1",
                    help="Salt for the deterministic subsample (change to resample).")
    ap.add_argument("--overwrite", action="store_true")

    # reduce
    ap.add_argument("--parts-dir", type=Path, help="reduce: dir of worker part_*.h5ad.")
    ap.add_argument("--n-top-genes", type=int, default=3000)
    ap.add_argument("--min-cells", type=int, default=10,
                    help="reduce: drop genes detected in fewer than this many cells "
                         "before HVG (stabilizes seurat_v3 loess; lossless for HVGs).")
    ap.add_argument("--span", type=float, default=0.5,
                    help="reduce: seurat_v3 loess span (scanpy default 0.3 is "
                         "singularity-prone on many-batch data; 0.5 is safer, and the "
                         "job auto-escalates to 0.7/1.0 if it still fails).")
    ap.add_argument("--batch-key", nargs="*", default=["cell_line_id"],
                    help="obs column(s) for batch-aware HVGs. Multiple columns are crossed "
                         "into one batch label (e.g. --batch-key cell_line_id plate). "
                         "Pass with no values to disable (pooled HVGs).")
    ap.add_argument("--drop-unsymboled-genes", action="store_true",
                    help="reduce: drop genes whose gene_symbol is an Ensembl ID (starts "
                         "with 'ENSG'); keeps only HGNC-annotated genes.")
    ap.add_argument("--save-subset", action="store_true",
                    help="reduce: also write the concatenated raw-count subset .h5ad.")
    return ap


def main():
    args = build_parser().parse_args()
    if args.mode == "plan":
        run_plan(args)
    elif args.mode == "worker":
        if args.out_dir is None:
            sys.exit("--out-dir is required for --mode worker")
        run_worker(args)
    elif args.mode == "reduce":
        if args.parts_dir is None or args.out_dir is None:
            sys.exit("--parts-dir and --out-dir are required for --mode reduce")
        run_reduce(args)


if __name__ == "__main__":
    main()
