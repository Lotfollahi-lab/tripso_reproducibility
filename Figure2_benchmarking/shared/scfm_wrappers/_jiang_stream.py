#!/usr/bin/env python
# coding: utf-8
"""
_jiang_stream.py -- memory-bounded, single-pass writer for the jiang / HF-output mode
of the gpMean baselines, shared by the per-model embedding scripts.

Each cell is encoded by the model exactly once, but no more than one chunk's embeddings
are held in memory: as each chunk is reduced to per-GP means, its rows are written
straight to a temporary Arrow file (one per split) via a streaming `ArrowWriter`. Peak RAM
is therefore O(chunk_size x n_gp x d_model), independent of the dataset size or the number
of gene programs. (Pre-allocating dense (n_cells, d_model) arrays for every split and GP
does not fit in memory at TAHOE scale, ~3.77M cells, or for STATE's 2048-dim per-gene
embeddings.) The temp file is then handed to `Dataset.from_file` (memory-mapped) and
re-saved with `save_to_disk(num_shards=...)` so the result is a normal, properly-sharded HF
dataset dir that `load_from_disk` memory-maps and reads quickly (mirroring the tripso run's
~25k-cells-per-shard layout).

Output schema: the split + every non-embedding column are copied verbatim from the tripso
FM run at `split_embeddings_dir` (joined on `idx`), and only the embedding columns (`<GP>`,
`<GP>_prop_genes`, `length`) are computed. Rows within a split are emitted in input-h5ad
order rather than the reference run's order. Every downstream eval treats each split as an
unordered bag of cells (it shuffles before fitting and reads columns row-aligned), so this
is immaterial; all baselines share the same (h5ad) order, so they stay mutually consistent.
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("gpmean_jiang")

# Non-embedding target: keep ~this many cells per output shard (matches the tripso run,
# whose train_set is ~3.0M cells across 120 shards).
_CELLS_PER_SHARD = 25_000


def _list_array(arr2d, pa):
    """Build a pyarrow list<float32> column from a (n, d) numpy array WITHOUT going via
    Python lists (which is the memory blow-up we are avoiding)."""
    arr2d = np.ascontiguousarray(arr2d, dtype=np.float32)
    n, d = arr2d.shape
    values = pa.array(arr2d.reshape(-1))
    offsets = pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, values)


def stream_jiang_hf(
    *,
    reduce_chunk_fn,
    input_h5ad,
    split_embeddings_dir,
    out_dir,
    gp_names,
    gp_sizes,
    chunk_size=8192,
    max_cells_per_split=0,
    splits=("train", "test"),
    open_backed=None,
    log=logger,
):
    """Stream `input_h5ad` through `reduce_chunk_fn` once and write per-GP mean embeddings
    to <out_dir>/embeddings/{train_set,test_set} as sharded HF datasets.

    Parameters
    ----------
    reduce_chunk_fn : callable(adata_chunk) -> (emb, counts, lengths)
        Runs one in-memory (chunk) AnnData through the model and returns, in chunk cell
        order:  emb {gp: (n, d) float32}, counts {gp: (n,) int}, lengths (n,) int64.
        (This is exactly the per-chunk reduction each script already implements.)
    input_h5ad : str            Path to the AnnData; read backed and streamed in chunks.
    split_embeddings_dir : str  Dir with train_set/ and test_set/ HF datasets from the
                                tripso FM run; their `idx` column defines split + metadata.
    out_dir : str               Output dir; datasets go to <out_dir>/embeddings/*_set.
    gp_names : list[str]        Gene-program column names.
    gp_sizes : dict[str, int]   Denominator for <GP>_prop_genes (# GP genes in the model
                                vocab / protein embeddings), min 1.
    chunk_size : int            Cells read into memory per streaming chunk.
    max_cells_per_split : int   If >0, only the first N cells of each split (smoke test).
    splits : sequence[str]      Which reference splits to process (subset of
                                {"train", "test"}). Default: both. When only "test" is
                                requested, ONLY the test cells are read from the h5ad and
                                model-forwarded (see the row-index streaming below), so the
                                cost scales with the test set, not the full ~3.77M cells --
                                and only <out_dir>/embeddings/test_set is written.
    open_backed : callable(path) -> AnnData
        Optional opener; defaults to anndata.read_h5ad(path, backed="r").
    """
    import anndata as ad
    import pyarrow as pa
    from datasets import Dataset, Features, Sequence, Value, load_from_disk
    from datasets.arrow_writer import ArrowWriter

    if not out_dir:
        raise ValueError("out_dir is required together with split_embeddings_dir")

    split_dir = Path(split_embeddings_dir)
    emb_drop = (set(gp_names) | {f"{gp}_prop_genes" for gp in gp_names}
                | {"gene_encoder_cls", "cell_token", "length"})

    splits = [str(s) for s in splits]
    bad = [s for s in splits if s not in ("train", "test")]
    if bad or not splits:
        raise ValueError(f"splits must be a non-empty subset of {{'train','test'}}, got {splits}")

    # ---- reference split: metadata (memory-mapped) + idx -> (split, row) --------------
    ref_meta = {}
    idx_to_slot = {}
    n_split = {}
    for split in splits:
        ds = load_from_disk(str(split_dir / f"{split}_set"))
        if max_cells_per_split and max_cells_per_split < len(ds):
            ds = ds.select(range(max_cells_per_split))
        for pos, cell_id in enumerate(str(x) for x in ds["idx"]):
            idx_to_slot[cell_id] = (split, pos)
        ref_meta[split] = ds.remove_columns(
            [c for c in ds.column_names if c in emb_drop])
        n_split[split] = len(ds)
        log.info(f"[split] {split}: {len(ds)} cells | metadata cols kept: "
                 f"{ref_meta[split].column_names}")

    # metadata schema is identical across splits; take it from the first requested one
    meta_cols = list(ref_meta[splits[0]].column_names)

    # ---- output Features = metadata features + embedding features ---------------------
    out_features = Features({
        **{c: ref_meta[splits[0]].features[c] for c in meta_cols},
        **{gp: Sequence(Value("float32")) for gp in gp_names},
        **{f"{gp}_prop_genes": Value("float32") for gp in gp_names},
        "length": Value("int64"),
    })
    out_schema = out_features.arrow_schema
    out_order = list(out_features.keys())

    # ---- one temp Arrow file per split, written incrementally -------------------------
    emb_out_dir = Path(out_dir) / "embeddings"
    emb_out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = {sp: str(emb_out_dir / f".{sp}_stream.arrow") for sp in n_split}
    writers = {sp: ArrowWriter(features=out_features, path=tmp_path[sp],
                               writer_batch_size=1000)
               for sp in n_split}
    written = {sp: 0 for sp in n_split}

    def _write_rows(sp, meta_tbl, emb, counts, lengths, rows):
        """Assemble and stream one (split, chunk-subset) table to that split's writer."""
        arrays, names = [], []
        for col in out_order:
            names.append(col)
            if col in meta_cols:
                arrays.append(meta_tbl.column(col))
            elif col in gp_sizes and col in gp_names:
                arrays.append(_list_array(emb[col][rows], pa))
            elif col.endswith("_prop_genes"):
                gp = col[: -len("_prop_genes")]
                arrays.append(pa.array(
                    (counts[gp][rows] / gp_sizes[gp]).astype(np.float32)))
            elif col == "length":
                arrays.append(pa.array(lengths[rows].astype(np.int64)))
            else:  # pragma: no cover
                raise KeyError(f"unexpected output column {col!r}")
        tbl = pa.Table.from_arrays(arrays, names=names)
        writers[sp].write_table(tbl.cast(out_schema))
        written[sp] += len(rows)

    # ---- stream ONLY the needed h5ad rows, in ascending-row chunks --------------------
    # We first map every needed reference `idx` to its row in the input h5ad and read the
    # cells strictly by those (sorted) rows, rather than scanning the whole file and
    # sub-filtering each contiguous chunk. This matters when `splits` is a strict subset
    # (e.g. test only, ~11% of TAHOE's ~3.77M cells scattered throughout): I/O, chunk
    # materialisation AND model forwards then all scale with the needed cells, and every
    # model batch is a full chunk of needed cells instead of ~11%-occupied. When both
    # splits are requested and every cell is found, the row list is 0..N-1 and each chunk
    # is a contiguous run -> a plain slice, identical to a full sequential scan.
    import pandas as pd

    opener = open_backed or (lambda p: ad.read_h5ad(p, backed="r"))
    adata = opener(input_h5ad)
    obs_names = np.asarray(adata.obs_names).astype(str)
    N = adata.n_obs

    obs_index = pd.Index(obs_names)
    if not obs_index.is_unique:
        raise ValueError("input h5ad obs_names are not unique; cannot map reference `idx` "
                         "to rows unambiguously")
    needed_ids = np.fromiter(idx_to_slot.keys(), dtype=object, count=len(idx_to_slot))
    row_of = obs_index.get_indexer(needed_ids)        # -1 where a ref idx is absent
    n_absent = int((row_of < 0).sum())
    needed_rows = np.sort(row_of[row_of >= 0]).astype(np.int64)
    n_chunks = (len(needed_rows) + chunk_size - 1) // chunk_size
    log.info(f"[jiang] h5ad has {N} cells; {len(needed_rows)}/{len(idx_to_slot)} needed "
             f"cells (splits={splits}) found -> reading only those in {n_chunks} chunks of "
             f"{chunk_size}" + (f"; {n_absent} reference idx absent from the h5ad"
                                if n_absent else ""))

    total_done = 0
    for k in range(0, len(needed_rows), chunk_size):
        batch_rows = needed_rows[k:k + chunk_size]
        lo, hi = int(batch_rows[0]), int(batch_rows[-1])
        if hi - lo + 1 == len(batch_rows):            # contiguous run -> plain slice
            chunk = adata[lo:hi + 1].to_memory()
        else:                                          # sorted fancy-index: needed rows only
            chunk = adata[batch_rows].to_memory()
        chunk = chunk.copy()
        chunk_ids = obs_names[batch_rows]
        emb, counts, lengths = reduce_chunk_fn(chunk)
        lengths = np.asarray(lengths)

        # group this chunk's cells by split, preserving the reference metadata row order
        # within the group so metadata joins the right embedding.
        by_split = {sp: [] for sp in n_split}       # split -> list[(local_row, ref_pos)]
        for j, cid in enumerate(chunk_ids):
            sp, pos = idx_to_slot[str(cid)]
            by_split[sp].append((j, pos))
        for sp, pairs in by_split.items():
            if not pairs:
                continue
            rows = np.array([p[0] for p in pairs], dtype=np.int64)
            ref_pos = [p[1] for p in pairs]
            meta_tbl = ref_meta[sp].select(ref_pos).flatten_indices().data.table
            _write_rows(sp, meta_tbl, emb, counts, lengths, rows)

        total_done += len(batch_rows)
        log.info(f"[jiang] chunk rows {lo}-{hi}: wrote {len(batch_rows)} "
                 f"(cumulative {total_done}/{len(needed_rows)})")

    for sp in n_split:
        writers[sp].finalize()
        miss = n_split[sp] - written[sp]
        if miss:
            log.warning(f"[warn] {sp}: {miss}/{n_split[sp]} reference cells not found in "
                        f"the h5ad (omitted from the output)")

    # ---- re-save each temp file as a properly sharded HF dataset ----------------------
    for sp in n_split:
        ds = Dataset.from_file(tmp_path[sp])           # memory-mapped, no full load
        num_shards = max(1, round(len(ds) / _CELLS_PER_SHARD)) if len(ds) else 1
        target = emb_out_dir / f"{sp}_set"
        ds.save_to_disk(str(target), num_shards=num_shards)   # streams shards from mmap
        del ds
        Path(tmp_path[sp]).unlink(missing_ok=True)
        log.info(f"[done] {sp}_set: {written[sp]} cells -> {target} "
                 f"({num_shards} shards)")
