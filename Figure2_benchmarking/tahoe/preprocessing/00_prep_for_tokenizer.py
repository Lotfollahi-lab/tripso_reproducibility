"""Step 00 - Prepare the Tahoe subset for Geneformer/Tripso tokenization.

The prepared subset is NOT modified in place. This step reads it and writes a
tokenizer-ready copy (``*_prepped.h5ad``) with two changes that the installed
tripso tokenizer requires but the raw subset lacks:

  1. obs['n_counts'] = total raw counts per cell. The Geneformer tokenizer
     normalizes each cell by obs['n_counts'] (asserted present); the subset does
     not carry it and pp_and_tokenize does not compute it.
  2. var_names = gene_symbol (HGNC). The original index is Geneformer token_id;
     it is preserved as a var column 'token_id'. ensembl_id stays a column.
     var_names must be symbols so that pp_and_tokenize's save_gp_genes_object step
     (which intersects var_names with the GP symbols) and the Global model's NB
     reconstruction operate on the right gene set. Cell tokenization is unaffected
     because the tokenizer keys off the ensembl_id column, not var_names.

Raw counts in X are left untouched (no normalization / log) - pp_and_tokenize and
the tokenizer do any required normalization.
"""

import os

import numpy as np
import scanpy as sc

from tahoe_common import ORIG_H5AD, PREPPED_H5AD, prep_adata


def main():
    if os.path.exists(PREPPED_H5AD):
        print(f'Prepped file already exists, nothing to do: {PREPPED_H5AD}')
        return

    print(f'Reading {ORIG_H5AD}')
    adata = sc.read_h5ad(ORIG_H5AD)
    print('Loaded', adata.shape, '| X dtype', adata.X.dtype)

    prep_adata(adata)  # n_counts + cell_line rename + var_names=gene_symbol

    nc = adata.obs['n_counts'].values
    print('n_counts: min %.0f  median %.0f  max %.0f'
          % (nc.min(), float(np.median(nc)), nc.max()))
    assert (nc > 0).all(), 'Found cells with zero total counts'
    assert adata.var_names.is_unique and 'ensembl_id' in adata.var.columns

    print('Writing', PREPPED_H5AD)
    adata.write_h5ad(PREPPED_H5AD)
    print('Done. var_names now =', list(adata.var_names[:3]),
          '| obs cols:', list(adata.obs.columns))


if __name__ == '__main__':
    main()
