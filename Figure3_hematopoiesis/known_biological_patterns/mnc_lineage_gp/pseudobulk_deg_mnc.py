"""Pseudobulk DESeq2 for the MNC lineage contrasts. CPU, spectra_env venv.

One table per contrast in config.CONTRASTS (7 in total; the four ery_vs_mk panels share
a single DEG table). Pseudobulk is by donor x collapsed group, so merged groups
(Mono = 27_CD14_Mono + 28_CD16_Mono, cDC = 24_cDC1 + 25_cDC2) are summed into one
sample per donor rather than contributing two pseudo-replicates.

Design is ~ group + donor, restricted to donors contributing both groups. Donor nests
within tissue, so blocking on donor also absorbs most of the fetal/adult composition
difference between the two groups.

Usage:
    python pseudobulk_deg_mnc.py                              # all contrasts
    python pseudobulk_deg_mnc.py memp_vs_gmp                  # one contrast
    python pseudobulk_deg_mnc.py cdc_vs_pdc cd14_vs_cd16      # several

Output: deg/{contrast}_deg.csv, indexed by ensembl_id.
"""

import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import decoupler as dc

from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats
from pydeseq2.preprocessing import deseq2_norm_fit

import config

N_CPUS = 4


def load_mnc():
    adata = sc.read_h5ad(config.MNC_H5AD)
    # X is already raw counts here and layers['counts'] holds the same matrix, so use
    # the layer directly rather than re-deriving it.
    assert 'counts' in adata.layers, 'mnc.h5ad has no counts layer'
    print(f'loaded {adata.shape[0]} cells x {adata.shape[1]} genes', flush=True)
    return adata


def run_contrast(mnc, name):
    c = config.CONTRASTS[name]
    query, ref = c['query'], c['ref']

    cell_types = mnc.obs[config.OBS_CELLTYPE].astype(str)
    sub = mnc[cell_types.isin(query + ref)].copy()

    sub.obs['group'] = np.where(
        sub.obs[config.OBS_CELLTYPE].astype(str).isin(query), 'query', 'ref')
    # Drop unused categories -- they would pollute the crosstab-based donor pairing below.
    sub.obs[config.OBS_DONOR] = sub.obs[config.OBS_DONOR].astype(str)

    print(f'  cells: {sub.obs["group"].value_counts().to_dict()}', flush=True)

    # Collapse to one sample per (donor, group): merged groups are summed, not treated
    # as separate pseudo-replicates.
    pdata = dc.pp.pseudobulk(
        sub,
        sample_col=config.OBS_DONOR,
        groups_col='group',
        layer='counts',
        mode='sum',
    )

    # decoupler 2.x emits the full donor x group cartesian product, so donor/group
    # combinations with no cells come back as all-zero rows. A single all-zero sample
    # makes every gene's log-mean -inf, which leaves DESeq2's median-of-ratios with zero
    # usable genes and NaN size factors -- silently, with no exception. There is no
    # min_cells argument on pseudobulk in v2; it lives in filter_samples.
    n_before = pdata.n_obs
    dc.pp.filter_samples(pdata,
                         min_cells=config.MIN_CELLS_PER_SAMPLE,
                         min_counts=config.MIN_COUNTS_PER_SAMPLE)
    print(f'  pseudobulk samples: {n_before} -> {pdata.n_obs} after filtering', flush=True)

    # Pair donors only *after* the sample filter: doing it first would keep a donor whose
    # query sample is about to be dropped, re-creating the imbalance.
    pdata.obs[config.OBS_DONOR] = pdata.obs[config.OBS_DONOR].astype(str)
    pdata.obs['group'] = pdata.obs['group'].astype(str)
    counts = pd.crosstab(pdata.obs[config.OBS_DONOR], pdata.obs['group'])
    paired = counts[(counts.get('query', 0) > 0) & (counts.get('ref', 0) > 0)].index
    pdata = pdata[pdata.obs[config.OBS_DONOR].isin(paired)].copy()

    print(f'  paired donors: {len(paired)} '
          f'(expected {c["n_paired_donors"]}) -> {pdata.n_obs} samples', flush=True)
    if len(paired) < config.MIN_PAIRED_DONORS:
        raise ValueError(f'{name}: only {len(paired)} paired donors')
    if 'psbulk_cells' in pdata.obs:
        assert (pdata.obs['psbulk_cells'] > 0).all(), f'{name}: empty pseudobulk sample'

    sc.pp.filter_genes(pdata, min_cells=1)

    # Cheap guard for the failure above: if normalisation has no usable genes the whole
    # fit is NaN, and DESeq2 will not tell us.
    X = np.asarray(pdata.X.todense()) if hasattr(pdata.X, 'todense') else np.asarray(pdata.X)
    _, usable = deseq2_norm_fit(X)
    print(f'  genes usable for size factors: {usable.sum()} / {pdata.n_vars}', flush=True)
    if usable.sum() < 1000:
        raise ValueError(f'{name}: only {usable.sum()} genes usable for size factors')

    inference = DefaultInference(n_cpus=N_CPUS)
    # pydeseq2 0.4.11 uses the design_factors list API (the design="~..." formula string
    # is 0.5.x). It rewrites '_' -> '-' in factor names and levels, which is harmless for
    # group/donor and query/ref -- never pass a raw cell_type string as a design level.
    dds = DeseqDataSet(
        adata=pdata,
        design_factors=['group', config.OBS_DONOR],
        ref_level=['group', 'ref'],
        refit_cooks=True,
        inference=inference,
    )
    dds.deseq2()
    assert np.isfinite(dds.obsm['size_factors']).all(), f'{name}: non-finite size factors'

    stat_res = DeseqStats(dds, contrast=['group', 'query', 'ref'], inference=inference)
    stat_res.summary()
    results_df = stat_res.results_df

    os.makedirs(config.DEG_DIR, exist_ok=True)
    out = config.deg_csv(name)
    results_df.to_csv(out)
    n_finite = int(np.isfinite(results_df['log2FoldChange']).sum())
    print(f'  {len(results_df)} genes ({n_finite} with finite log2FC) -> {out}', flush=True)


def main():
    names = sys.argv[1:] or list(config.CONTRASTS)
    unknown = [n for n in names if n not in config.CONTRASTS]
    if unknown:
        raise KeyError(f'unknown contrast(s) {unknown}; known: {list(config.CONTRASTS)}')

    mnc = load_mnc()
    for name in names:
        c = config.CONTRASTS[name]
        print(f'=== {name}: {c["query_label"]} (query) vs {c["ref_label"]} (ref) ===',
              flush=True)
        run_contrast(mnc, name)

    print(f'Finished MNC pseudobulk DEG: {names}', flush=True)


if __name__ == '__main__':
    main()
