"""Preprocess the Marson CD4+ T-cell Perturb-seq cell-level h5ads.

Each raw file
`D{donor}_{condition}.assigned_guide.h5ad` is one donor x condition. There is NO
`culture_condition`/`donor_id` obs column — both are parsed from the filename.

Filter (keep cells with a single assigned guide, targeting or non-targeting, passing QC):
    guide_id.notna() & (guide_id != 'multi-guide') & (~low_quality)
    & guide_type in {'targeting', 'non-targeting'}

Raw UMI counts are kept in `X`. obs_names are prefixed with donor_condition to stay
unique across files (so the on-disk concat needs no re-indexing).

Because the raw files are enormous (~120-170 GB each), each file is read in backed mode
and only the filtered subset is loaded into memory. This supports a download-and-filter
loop (see data/README_download.txt): process one file, keep its small filtered part,
delete the raw, repeat, then concat.

Usage:
    python 00_preprocessing.py                 # process ALL data/D*_*.assigned_guide.h5ad, then concat
    python 00_preprocessing.py --file PATH      # process ONE file -> data/filtered_parts/<name>.filtered.h5ad
    python 00_preprocessing.py --concat-only    # concat existing parts -> data/zhu_tcells_filtered.h5ad
    python 00_preprocessing.py --filter-de      # DE-quality-filter parts -> data/zhu_tcells_filtered_de.h5ad

Output:
    data/filtered_parts/<name>.filtered.h5ad   (per-file)
    data/zhu_tcells_filtered.h5ad              (concatenated, full ~664 GB — optional)
    data/zhu_tcells_filtered_de.h5ad           (DE-quality-filtered, ~2.9M cells — the file
                                                the downstream pipeline consumes)
"""

import argparse
import glob
import os

import anndata as ad
import numpy as np

ROOT_DIR = 'tripso_reproducibility/11.2_zhu_tcells'
DATA_DIR = os.path.join(ROOT_DIR, 'data')
PARTS_DIR = os.path.join(DATA_DIR, 'filtered_parts')
RAW_GLOB = os.path.join(DATA_DIR, 'D*_*.assigned_guide.h5ad')
FILTERED_H5AD = os.path.join(DATA_DIR, 'zhu_tcells_filtered.h5ad')

# DE-quality-filtered output: only non-targeting controls + perturbations that pass the
# DE-stats filter below. This is the file the downstream pipeline (config.FILTERED_H5AD)
# actually consumes; the full `FILTERED_H5AD` above (~664 GB) can be deleted once this is
# built and verified.
FILTERED_DE_H5AD = os.path.join(DATA_DIR, 'zhu_tcells_filtered_de.h5ad')

GUIDE_TYPES_KEEP = ['targeting', 'non-targeting']

# ── DE-based perturbation filter ────────────────────────────────────────────
# Keep only well-powered, clean on-target perturbations (Rest/Stim8hr, significant
# on-target knockdown, no off-target flag, >10 DE genes). Perturbations are matched to
# cells on ENSEMBL id (obs['perturbed_gene_id'] <-> DE 'target_contrast'), which is
# unambiguous. Gene-level union over conditions: a gene is kept if it passes in Rest OR
# Stim8hr. This shrinks the dataset from 19.1M cells to ~2.9M (15%), so the whole thing
# stays memory-tractable and the 664 GB full concat is never needed.
DE_STATS_CSV = ('tripso_reproducibility/'
                '11.2_zhu_tcells/data/DE_stats.suppl_table.csv')
DE_CONDITIONS = ['Rest', 'Stim8hr']
DE_MIN_CATEGORY = '>10 DE genes'


def parse_donor_condition(path):
    """`.../D1_Stim8hr.assigned_guide.h5ad` -> ('D1', 'Stim8hr')."""
    stem = os.path.basename(path).split('.')[0]   # 'D1_Stim8hr'
    donor, _, condition = stem.partition('_')
    return donor, condition


def filter_one(path):
    """Read one raw file in backed mode, apply the QC/guide filter, return the subset."""
    donor, condition = parse_donor_condition(path)
    print(f'\n[{donor} {condition}] reading {path} (backed) ...')
    adata = ad.read_h5ad(path, backed='r')
    obs = adata.obs

    mask = (
        obs['guide_id'].notna().to_numpy()
        & (obs['guide_id'].astype(str).to_numpy() != 'multi-guide')
        & (~obs['low_quality'].to_numpy().astype(bool))
        & (obs['guide_type'].isin(GUIDE_TYPES_KEEP).to_numpy())
    )
    print(f'  cells: {adata.n_obs:,} -> {int(mask.sum()):,} pass filter')

    sub = adata[mask].to_memory()
    adata.file.close()

    # Provenance columns (not present in the raw obs).
    sub.obs['donor_id'] = donor
    sub.obs['culture_condition'] = condition
    sub.obs_names = f'{donor}_{condition}_' + sub.obs_names.astype(str)

    return sub


def _assert_has_counts(adata, context):
    """Fail loudly if `adata.X` is missing/empty.

    The raw files are assumed to keep UMI counts in `.X`; if a future file instead
    stashes them in a layer or `.raw`, catch it here — while the raw file is still on
    disk — rather than discovering an X-less concat only in 01_prepare_data.py.
    """
    if adata.X is None:
        raise ValueError(
            f'{context}: adata.X is None (no expression matrix). The raw file may keep '
            f'counts in a layer or .raw instead of .X. layers={list(adata.layers)}, '
            f'has_raw={adata.raw is not None}.'
        )
    if 0 in adata.X.shape:
        raise ValueError(f'{context}: adata.X has an empty dimension {adata.X.shape}.')
    is_empty = adata.X.nnz == 0 if hasattr(adata.X, 'nnz') else not np.any(adata.X)
    if is_empty:
        raise ValueError(f'{context}: adata.X is all zeros — counts did not load.')


def process_file(path):
    os.makedirs(PARTS_DIR, exist_ok=True)
    donor, condition = parse_donor_condition(path)
    out = os.path.join(PARTS_DIR, f'{donor}_{condition}.filtered.h5ad')
    sub = filter_one(path)
    _assert_has_counts(sub, f'filtered part {donor}_{condition}')
    sub.write_h5ad(out)
    print(f'  wrote {out}  ({sub.n_obs:,} cells x {sub.n_vars:,} genes, '
          f'nnz={getattr(sub.X, "nnz", "dense"):,})')
    return out


def concat_parts():
    from anndata.experimental import concat_on_disk

    parts = sorted(glob.glob(os.path.join(PARTS_DIR, '*.filtered.h5ad')))
    if not parts:
        raise FileNotFoundError(f'No filtered parts under {PARTS_DIR}. Run per-file first.')
    print(f'\nConcatenating {len(parts)} filtered parts on disk ...')
    for p in parts:
        print(f'  - {os.path.basename(p)}')

    # Stream the concat straight to disk (never holds all cells in memory). All files
    # share the same reference genes, so an inner join keeps the full gene set. obs_names
    # are already donor_condition-prefixed, so no re-indexing is needed.
    concat_on_disk(
        parts,
        FILTERED_H5AD,
        axis=0,
        join='inner',
        merge='same',
        label='source_file',
        keys=[os.path.basename(p) for p in parts],
    )

    # Verify the on-disk concat actually produced X
    import h5py
    with h5py.File(FILTERED_H5AD, 'r') as _f:
        if 'X' not in _f:
            raise RuntimeError(
                f'{FILTERED_H5AD} was written but has no X (top-level keys: '
                f'{list(_f.keys())}). The concat was likely interrupted mid-write. '
                f'Do NOT delete the filtered parts — re-run the concat in a job with '
                f'more walltime/memory (the X for this dataset is ~600+ GB).'
            )

    combined = ad.read_h5ad(FILTERED_H5AD, backed='r')
    assert combined.X is not None, 'concat produced no X'
    print(f'\nSaved {FILTERED_H5AD}  ({combined.n_obs:,} cells x {combined.n_vars:,} genes)')
    print(f'  X: {combined.X.shape}, dtype={combined.X.dtype}')
    print(f'  donors:     {sorted(combined.obs["donor_id"].unique())}')
    print(f'  conditions: {sorted(combined.obs["culture_condition"].unique())}')
    print(f'  guide_type: {combined.obs["guide_type"].value_counts().to_dict()}')


def significant_perturbations():
    """Return the set of ENSEMBL ids of perturbations passing the DE-stats filter."""
    import pandas as pd

    de = pd.read_csv(DE_STATS_CSV, index_col=0)
    keep = (
        de['culture_condition'].isin(DE_CONDITIONS)
        & (de['ontarget_significant'] == True)   # noqa: E712  (explicit: column is bool)
        & (de['offtarget_flag'] == False)        # noqa: E712
        & (de['n_total_genes_category'] == DE_MIN_CATEGORY)
    )
    genes = set(de.loc[keep, 'target_contrast'])
    print(f'  DE filter -> {len(genes):,} significant perturbations '
          f'(conditions={DE_CONDITIONS}, ontarget_significant, no offtarget_flag, '
          f'{DE_MIN_CATEGORY!r})')
    return genes


def filter_de_and_concat():
    """Build the DE-quality-filtered dataset directly from the filtered parts.

    For each of the 8 filtered parts, read it in BACKED mode and load only the kept rows
    (non-targeting controls + cells whose perturbed gene passes `significant_perturbations`)
    into memory. Concatenate the 8 small subsets in memory and write once.

    Peak memory ~200 GB: the 8 kept subsets are ~100 GB combined, transiently doubled by
    the concat. The full 19.1M-cell matrix is never materialised.
    """
    genes = significant_perturbations()

    parts = sorted(glob.glob(os.path.join(PARTS_DIR, '*.filtered.h5ad')))
    if not parts:
        raise FileNotFoundError(f'No filtered parts under {PARTS_DIR}. Run per-file first.')

    subs, keys, n_in, n_out = [], [], 0, 0
    for p in parts:
        name = os.path.basename(p)
        adata = ad.read_h5ad(p, backed='r')
        obs = adata.obs
        is_ctrl = obs['guide_type'].astype(str).to_numpy() == 'non-targeting'
        in_gene = obs['perturbed_gene_id'].astype(str).isin(genes).to_numpy()
        mask = is_ctrl | in_gene
        print(f'  [{name}] {adata.n_obs:,} -> {int(mask.sum()):,} kept '
              f'({int(is_ctrl.sum()):,} control + {int((in_gene & ~is_ctrl).sum()):,} perturbed)')
        sub = adata[mask].to_memory()
        adata.file.close()
        subs.append(sub)
        keys.append(name)
        n_in += adata.n_obs
        n_out += int(mask.sum())

    print(f'\nConcatenating {len(subs)} DE-filtered subsets in memory '
          f'({n_in:,} -> {n_out:,} cells) ...')
    # All parts share the same reference genes; obs_names are already donor_condition-
    # prefixed and unique, so no re-indexing is needed.
    combined = ad.concat(subs, axis=0, join='inner', merge='same',
                         label='source_file', keys=keys)
    del subs
    _assert_has_counts(combined, 'DE-filtered concat')
    combined.write_h5ad(FILTERED_DE_H5AD)

    print(f'\nSaved {FILTERED_DE_H5AD}  ({combined.n_obs:,} cells x {combined.n_vars:,} genes)')
    print(f'  conditions: {combined.obs["culture_condition"].value_counts().to_dict()}')
    print(f'  guide_type: {combined.obs["guide_type"].value_counts().to_dict()}')
    print(f'  donors:     {sorted(combined.obs["donor_id"].unique())}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default=None,
                        help='Process a single raw h5ad -> its filtered part (no concat).')
    parser.add_argument('--concat-only', action='store_true',
                        help='Only concatenate existing filtered parts (full ~664 GB output).')
    parser.add_argument('--filter-de', action='store_true',
                        help='DE-quality-filter the existing parts (controls + significant '
                             'perturbations) and concat in memory -> zhu_tcells_filtered_de.h5ad.')
    args = parser.parse_args()

    if args.filter_de:
        filter_de_and_concat()
        return

    if args.concat_only:
        concat_parts()
        return

    if args.file:
        process_file(args.file)
        return

    # Default: process every raw file present, then concatenate.
    raw_files = sorted(glob.glob(RAW_GLOB))
    if not raw_files:
        raise FileNotFoundError(
            f'No raw files match {RAW_GLOB}. Download them first '
            f'(see data/README_download.txt).'
        )
    print(f'Found {len(raw_files)} raw files to process.')
    for path in raw_files:
        process_file(path)
    concat_parts()


if __name__ == '__main__':
    main()
