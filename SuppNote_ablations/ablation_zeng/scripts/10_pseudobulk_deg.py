"""Pseudobulk differential expression for a scenario's query-vs-ref cell groups.

Counts are pseudobulked per (donor x cell type, mode='sum') and a group-only
DESeq2 model is fit; the log2 fold-change is query-vs-ref so it lines up in sign
with the tripso importance effect_size computed downstream.

Group-only design (design = ~ group); the Zeng adata and scenario definitions are
read from config.

Requires an env with decoupler + pydeseq2 (spectra_env), NOT the tripso env.

Usage:
    python scripts/10_pseudobulk_deg.py --scenario hoxa9_hsc_vs_myeloid

Output:
    evaluations/pseudobulk_deg/{scenario}/deg.csv
    (DESeq2 results table indexed by gene symbol; log2FoldChange = query vs ref)
"""

import argparse
import os
import sys

import numpy as np
import scanpy as sc
import decoupler as dc

from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    DATA_PATH, SCENARIOS, ROOT_DIR, IMPORTANCE_DEG_CELLTYPE_COL,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', required=True, choices=list(SCENARIOS.keys()))
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]
    ct_col = IMPORTANCE_DEG_CELLTYPE_COL
    query, ref = scenario['query'], scenario['ref']

    out_dir = os.path.join(ROOT_DIR, 'evaluations', 'pseudobulk_deg', args.scenario)
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n=== pseudobulk DEG | scenario={args.scenario} ===')
    print(f'  query={query}  ref={ref}')

    # ── Load + subset ──────────────────────────────────────────────────────
    adata = sc.read_h5ad(DATA_PATH)
    # zeng.h5ad .X is raw integer counts; var_names are gene symbols.
    adata.layers['counts'] = adata.X.copy()

    keep = query + ref
    adata = adata[adata.obs[ct_col].isin(keep)].copy()
    adata.obs['group'] = np.where(adata.obs[ct_col].isin(query), 'query', 'ref')
    print('  cells per cell type:\n', adata.obs[ct_col].value_counts())
    print('  cells per group:\n', adata.obs['group'].value_counts())

    # ── Pseudobulk (donor x cell type, summed counts) ──────────────────────
    pdata = dc.pp.pseudobulk(
        adata,
        sample_col='donor',
        groups_col=ct_col,
        layer='counts',
        mode='sum',
    )
    # Re-derive the binary group label on the pseudobulk samples.
    pdata.obs['group'] = np.where(pdata.obs[ct_col].isin(query), 'query', 'ref')
    print(f'  {pdata.n_obs} pseudobulk samples; group counts:\n',
          pdata.obs['group'].value_counts())

    # Drop genes that are all-zero across pseudobulk samples (helps DESeq2 fit).
    sc.pp.filter_genes(pdata, min_cells=1)

    # ── DESeq2 (group-only design) ─────────────────────────────────────────
    inference = DefaultInference(n_cpus=4)
    dds = DeseqDataSet(
        adata=pdata,
        design_factors='group',
        ref_level=['group', 'ref'],
        refit_cooks=True,
        inference=inference,
    )
    dds.deseq2()

    stat_res = DeseqStats(
        dds,
        contrast=['group', 'query', 'ref'],
        inference=inference,
    )
    stat_res.summary()
    results_df = stat_res.results_df

    out_csv = os.path.join(out_dir, 'deg.csv')
    results_df.to_csv(out_csv)
    print(f'\nDone. DEG (log2FoldChange = query vs ref) -> {out_csv}')


if __name__ == '__main__':
    main()
