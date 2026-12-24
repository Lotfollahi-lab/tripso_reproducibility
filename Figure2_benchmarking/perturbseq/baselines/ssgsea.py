##############################################
# ssGSEA baseline (metacell version)
#
# Mirrors run_sc_ssgsea.py from the genepattern Single.Cell.ssGSEA package
# (https://github.com/genepattern/Single.Cell.ssGSEA, installed as sc_ssGSEA):
#
#   1. read counts, CLR-normalize,
#   2. aggregate cells into *metacells* (mean normalized expression per group),
#   3. score each metacell against every gene program with single-sample GSEA
#      (Barbie et al. 2009).
#
# Averaging within a metacell reduces the noise that sparse single-cell counts
# inject into the rank-based ssGSEA statistic.
# see preprint https://www.biorxiv.org/content/10.1101/2024.06.03.597180v2.full
#
# Here a metacell is defined per-perturbation as
# {cell_type}_{target_pathway}_{Batch_info}_{sample_ID}_{gene}
# (~20k groups for Jiang.h5ad), so ssGSEA runs on ~20k samples rather than 623k
# cells. `gene` is part of the key so every metacell has a single perturbed gene,
# which the downstream per-gene linear probing (do_gene_eval) needs.
#
# Only the metacells are saved (one row per pseudobulk), not one row per cell, so
# no identical rows end up in both train and test. Train/test is therefore defined
# at the metacell level: each metacell inherits the split of the majority of its
# constituent cells (using the Tripso run_1 idx as the reference cell-level split).
#
# We follow the sc_ssGSEA.Expression class, but with a custom parser subclass
# because (a) Jiang.h5ad has no `.raw` (counts live in `.X`), and (b) the class's
# stock `_normalize_sparse_matrix` (densifies gene-blocks) and `_get_metacells`
# (O(n_cells^2) index lookup) do not scale to 623k cells. `load()` below is a
# vectorised but numerically identical reimplementation of those two methods:
# the CLR is exactly the package `clr()` (log1p(x / exp(mean(log1p(x)))) applied
# per gene across all cells, zeros preserved) and the metacell is the same
# per-group mean of the normalized matrix.
##############################################

import os

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from datasets import load_from_disk
from scipy.sparse import issparse, csr_matrix

from sc_ssGSEA.sc_ssGSEA import read_gmt, run_ssgsea_parallel
from sc_ssGSEA.Expression import Expression

root_dir = 'tripso_reproducibility/02.1_benchmarking_repeat/perturbseq'
output_dir = os.path.join(root_dir, 'baselines', 'ssgsea')

# columns whose combination defines a metacell (one perturbed gene per metacell)
GROUP_COLUMNS = ['cell_type', 'target_pathway', 'Batch_info', 'sample_ID', 'gene']

N_JOBS = int(os.environ.get('LSB_DJOB_NUMPROC', os.environ.get('LSB_MAX_NUM_PROCESSORS', 4)))


class JiangMetacellExpression(Expression):
    """Custom sc_ssGSEA parser for Jiang.h5ad.

    Reproduces H5AD_Expression.load() (CLR normalization + metacell means) but:
      * reads counts from adata.X (Jiang.h5ad has no `.raw`),
      * groups cells by a composite key built from several obs columns, and
      * uses vectorised CLR / group-mean so it runs at 623k-cell scale.

    The numerical result is identical to the stock class methods.
    """

    def __init__(self, filepath, group_columns, chip_file_path=None):
        # the base class expects a single group_column_name; we build a composite
        # key instead, so pass a readable description and keep the real list.
        super().__init__(filepath, '+'.join(group_columns), chip_file_path=chip_file_path)
        self._group_columns = group_columns

    def _clr_normalize_per_gene(self, X):
        """Vectorised equivalent of Expression._normalize_sparse_matrix.

        The stock method transposes to genes x cells and applies `clr` to each
        gene row across all cells (CLR margin=2):
            denom = exp(sum(log1p(x)) / n_cells)   # zeros contribute log1p(0)=0
            out   = log1p(x / denom)               # zeros stay zero
        We compute the same thing column-wise on the cells x genes matrix using
        the CSC structure, so the sparsity pattern is preserved exactly.
        """
        n_cells = X.shape[0]
        Xcsc = X.tocsc()

        data = Xcsc.data.astype(np.float64)
        indptr = Xcsc.indptr

        # per-gene sum of log1p over its stored (nonzero) entries; zeros add 0
        log1p_data = np.log1p(data)
        cum = np.concatenate(([0.0], np.cumsum(log1p_data)))
        col_log_sum = cum[indptr[1:]] - cum[indptr[:-1]]
        del log1p_data, cum

        # divide by the FULL number of cells (matches clr's len(vec)), not nnz
        denom = np.exp(col_log_sum / n_cells)                 # one per gene
        denom_per_entry = np.repeat(denom, np.diff(indptr))

        new_data = np.log1p(data / denom_per_entry).astype(np.float32)
        del data, denom_per_entry

        Xcsc = Xcsc.astype(np.float32)
        Xcsc.data = new_data
        return Xcsc.tocsr()

    def _metacell_means(self, Xnorm, group_labels):
        """Vectorised equivalent of Expression._get_metacells.

        metacell[g, :] = mean over the cells in group g of the normalized
        expression. Returned as a genes x metacells DataFrame (the layout
        expected by run_ssgsea_parallel / _single_sample_gseas).
        """
        codes, groups = pd.factorize(group_labels, sort=True)
        sizes = np.bincount(codes)
        n_groups = len(groups)
        n_cells = Xnorm.shape[0]

        # membership matrix (n_groups x n_cells) with 1/|group| weights so the
        # matmul is a per-group mean
        M = csr_matrix(
            (1.0 / sizes[codes], (codes, np.arange(n_cells))),
            shape=(n_groups, n_cells),
        )
        means = (M @ Xnorm).toarray()                          # n_groups x n_genes

        metacells = pd.DataFrame(means.T, index=self._gene_names, columns=list(groups))
        # per-cell group label (used to build the metacell obs + vote on the split)
        cell_group = pd.Series(np.asarray(groups)[codes], index=group_labels.index)
        return metacells, cell_group

    def load(self):
        adata = sc.read_h5ad(self._filepath)

        X = adata.X.tocsr() if issparse(adata.X) else csr_matrix(adata.X)
        self._gene_names = adata.var_names.to_list()
        self._cell_names = adata.obs_names.to_list()

        # composite metacell key: {cell_type}_{target_pathway}_{Batch_info}_{sample_ID}
        composite = adata.obs[self._group_columns[0]].astype(str)
        for col in self._group_columns[1:]:
            composite = composite.str.cat(adata.obs[col].astype(str), sep='_')
        composite = pd.Series(composite.values, index=adata.obs_names, name='metacell')

        Xnorm = self._clr_normalize_per_gene(X)
        self._metacells, self._group_labels = self._metacell_means(Xnorm, composite)


def main():
    os.makedirs(output_dir, exist_ok=True)

    input_file = os.path.join(root_dir, 'data', 'Jiang.h5ad')
    gpdb = pd.read_csv(os.path.join(root_dir, 'gpdb_progeny_tnfa_tgfb.csv'))

    # write the gene programs out as a GMT and parse them into the CCAL-style
    # representation expected by sc_ssGSEA (name<TAB>description<TAB>genes...)
    gmt_path = os.path.join(output_dir, 'gpdb.gmt')
    with open(gmt_path, 'w') as f:
        for gp in gpdb.columns:
            genes = gpdb[gp].dropna().astype(str).tolist()
            f.write('\t'.join([gp, gp] + genes) + '\n')
    gene_sets, _ = read_gmt(gmt_path)

    # CLR-normalize + build metacells via the Expression class
    expr = JiangMetacellExpression(input_file, GROUP_COLUMNS)
    expr.load()

    # score each metacell (genes x metacells) -> gene_program x metacell
    scores = run_ssgsea_parallel(expr.metacells, gene_sets, n_job=N_JOBS, file_path=None)
    scores = scores.T                                          # metacell x gene_program
    scores = scores.loc[:, list(gpdb.columns)]

    # per-cell metacell label (index = cell barcode); constant within a metacell
    cell_group = expr.group_labels

    # build one obs row per metacell. Every GROUP_COLUMNS value is constant within
    # a metacell (they define the key), so .first() recovers the metacell metadata.
    obs = ad.read_h5ad(input_file, backed='r').obs
    cell_group = cell_group.reindex(obs.index)
    obs_meta = obs.groupby(cell_group, observed=True)[GROUP_COLUMNS].first()
    obs_meta = obs_meta.reindex(scores.index)

    adata_scores = ad.AnnData(
        X=np.array(scores.values, dtype=np.float32),
        obs=obs_meta,
        var=pd.DataFrame(index=list(gpdb.columns)),
    )

    # new metacell-level train/test split: assign each metacell to the split of the
    # majority of its cells, using the Tripso run_1 idx as the cell-level split.
    train_idx = set(load_from_disk(
        os.path.join(root_dir, 'run_1/output_global/embeddings/train_set'))['idx'])
    test_idx = set(load_from_disk(
        os.path.join(root_dir, 'run_1/output_global/embeddings/test_set'))['idx'])

    votes = pd.DataFrame({
        'metacell': cell_group.values,
        'train': obs.index.isin(train_idx),
        'test': obs.index.isin(test_idx),
    }).groupby('metacell', observed=True)[['train', 'test']].sum()
    # ties (and metacells whose cells are all in neither split) fall to train
    split = np.where(votes['test'] > votes['train'], 'test', 'train')
    split = pd.Series(split, index=votes.index).reindex(scores.index)

    print(f'{adata_scores.n_obs} metacells: '
          f'{(split == "train").sum()} train / {(split == "test").sum()} test')

    # save (named *_latent.h5ad so they plug into the expimap path of the eval)
    adata_scores[(split == 'train').values].write_h5ad(
        os.path.join(output_dir, 'train_latent.h5ad'))
    adata_scores[(split == 'test').values].write_h5ad(
        os.path.join(output_dir, 'test_latent.h5ad'))


if __name__ == '__main__':
    main()
