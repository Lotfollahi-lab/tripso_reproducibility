##############################################
# ssGSEA baseline (metacell version) for HSC GP-activity scoring.
#
# Metacell/pseudobulk scoring (CLR-normalize -> per-group mean -> single-sample
# GSEA):
#   * input is the HSC CD34 atlas (cd34.h5ad, all study=='Isobe_CD34'),
#   * a metacell is {donor}_{tissue}_{cell_type},
#   * each program is scored only within its own relevant cell types,
#   * NO train/test split (concat the whole relevant subset).
#
# One output AnnData per config: ssgsea/{name}_scores.h5ad, one row per metacell
# (pseudobulk), obs = donor/tissue/cell_type, single program score in .X.
#
# The vectorised CLR / metacell-mean are numerically identical to the stock
# sc_ssGSEA Expression methods.
##############################################

import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy.sparse import issparse, csr_matrix

from sc_ssGSEA.sc_ssGSEA import read_gmt, run_ssgsea_parallel

here = os.path.dirname(os.path.abspath(__file__))
adata_path = os.path.join(here, 'data', 'cd34.h5ad')
gpdb_path = os.path.join(here, 'gpdb_jakstat_ikzf1.csv')
output_dir = os.path.join(here, 'ssgsea')

# columns whose combination defines a metacell (per user)
GROUP_COLUMNS = ['donor', 'tissue', 'cell_type']

# each program scored only in its own relevant cell types (study is all Isobe_CD34)
CONFIGS = [
    {'name': 'jak_stat', 'program': 'JAK-STAT', 'cell_types': ['1_LT-HSC', '2_ST-HSC', '3_MPP']},
    {'name': 'ikzf1', 'program': 'GP_IKZF1', 'cell_types': ['9_LMPP', '10_CLP']},
]

N_JOBS = int(os.environ.get('LSB_DJOB_NUMPROC', os.environ.get('LSB_MAX_NUM_PROCESSORS', 4)))


def clr_normalize_per_gene(X):
    """Vectorised per-gene CLR (margin=2), zeros preserved.

    denom_g = exp(sum_c log1p(x_cg) / n_cells);  out_cg = log1p(x_cg / denom_g).
    Numerically identical to sc_ssGSEA Expression._normalize_sparse_matrix.
    """
    n_cells = X.shape[0]
    Xcsc = X.tocsc()
    data = Xcsc.data.astype(np.float64)
    indptr = Xcsc.indptr

    log1p_data = np.log1p(data)
    cum = np.concatenate(([0.0], np.cumsum(log1p_data)))
    col_log_sum = cum[indptr[1:]] - cum[indptr[:-1]]
    del log1p_data, cum

    denom = np.exp(col_log_sum / n_cells)                 # one per gene
    denom_per_entry = np.repeat(denom, np.diff(indptr))
    new_data = np.log1p(data / denom_per_entry).astype(np.float32)

    Xcsc = Xcsc.astype(np.float32)
    Xcsc.data = new_data
    return Xcsc.tocsr()


def metacell_means(Xnorm, group_labels, gene_names):
    """Per-group mean of the normalized matrix -> genes x metacells DataFrame.

    group_labels: 1-D array of the metacell label per cell (positional).
    """
    codes, groups = pd.factorize(group_labels, sort=True)
    sizes = np.bincount(codes)
    n_groups = len(groups)
    n_cells = Xnorm.shape[0]

    M = csr_matrix(
        (1.0 / sizes[codes], (codes, np.arange(n_cells))),
        shape=(n_groups, n_cells),
    )
    means = (M @ Xnorm).toarray()                          # n_groups x n_genes
    metacells = pd.DataFrame(means.T, index=gene_names, columns=list(groups))
    return metacells, codes, list(groups)


def main(min_cells=1, output_dir=output_dir):
    os.makedirs(output_dir, exist_ok=True)

    gpdb = pd.read_csv(gpdb_path)

    # write the gene programs out as a GMT and parse (name<TAB>desc<TAB>genes...)
    gmt_path = os.path.join(output_dir, 'gpdb.gmt')
    with open(gmt_path, 'w') as f:
        for gp in gpdb.columns:
            genes = gpdb[gp].dropna().astype(str).tolist()
            f.write('\t'.join([gp, gp] + genes) + '\n')
    gene_sets, _ = read_gmt(gmt_path)

    adata_full = sc.read_h5ad(adata_path)
    gene_names = adata_full.var_names.to_list()

    for cfg in CONFIGS:
        program, name, cell_types = cfg['program'], cfg['name'], cfg['cell_types']
        print(f'=== ssgsea | {program} in {cell_types} ===', flush=True)

        sub = adata_full[
            (adata_full.obs['study'] == 'Isobe_CD34')
            & (adata_full.obs['cell_type'].isin(cell_types))
        ]
        obs = sub.obs.reset_index(drop=True)          # positional (barcodes not unique)
        X = sub.layers['counts'] if 'counts' in sub.layers else sub.X
        X = X.tocsr() if issparse(X) else csr_matrix(X)

        # composite metacell key {donor}_{tissue}_{cell_type}
        composite = obs[GROUP_COLUMNS[0]].astype(str)
        for col in GROUP_COLUMNS[1:]:
            composite = composite.str.cat(obs[col].astype(str), sep='_')
        composite = composite.values

        Xnorm = clr_normalize_per_gene(X)
        metacells, codes, groups = metacell_means(Xnorm, composite, gene_names)

        # drop small metacells (CLR above is still over all of the config's cells)
        n_cells = pd.Series(np.bincount(codes), index=groups)
        keep = n_cells.index[n_cells >= min_cells]
        print(f'keeping {len(keep)}/{len(groups)} metacells with >= {min_cells} cells', flush=True)
        metacells = metacells.loc[:, keep]

        # score each metacell (genes x metacells) -> program x metacell -> metacell x program
        scores = run_ssgsea_parallel(metacells, gene_sets.loc[[program]],
                                     n_job=N_JOBS, file_path=None)
        scores = scores.T
        scores = scores.loc[:, [program]]

        # one obs row per metacell (GROUP_COLUMNS are constant within a metacell)
        obs['_metacell'] = composite
        obs_meta = obs.groupby('_metacell', observed=True)[GROUP_COLUMNS].first()
        obs_meta = obs_meta.reindex(scores.index)
        obs_meta['n_cells'] = n_cells.reindex(obs_meta.index).values

        adata_scores = ad.AnnData(
            X=np.array(scores.values, dtype=np.float32),
            obs=obs_meta,
            var=pd.DataFrame(index=[program]),
        )
        out_path = os.path.join(output_dir, f'{name}_scores.h5ad')
        adata_scores.write_h5ad(out_path)
        print(f'wrote {out_path}  ({adata_scores.n_obs} metacells, program {program})', flush=True)

    print('Finished ssgsea', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-cells', type=int, default=1,
                        help='drop metacells with fewer cells (default 1 = keep all)')
    parser.add_argument('--output-dir', default=output_dir)
    args = parser.parse_args()
    main(min_cells=args.min_cells, output_dir=args.output_dir)
