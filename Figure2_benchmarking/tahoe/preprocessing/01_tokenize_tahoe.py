"""Step 01 - Tokenize the Tahoe subset.

We keep genes that are either in the precomputed HVG set (3000 symbols) or in the
curated gene-program database (gpdb_tahoe.csv), intersected with genes actually
present in the subset. Tokenization uses Geneformer (gf-12L-95M-i4096, vocab
20275, input_size 4096) via tripso.pp_and_tokenize with the GPTokenizer.

Inputs (paths in tahoe_common.py):
    - tahoe/tahoe_subset_..._prepped.h5ad  (from step 00: n_counts + var_names=symbol)
    - <ROOT_DIR>/gpdb_tahoe.csv            (name_tag='tahoe')
    - tahoe/hvg_out/hvg_gene_symbols.txt

Outputs (under <ROOT_DIR>/data/processed/):
    - input_dataset/                       (tokenized cells ready for training)
    - input_h5ad/tahoe_gp_genes.h5ad       (raw counts for GP genes; Global model)
"""

import tripso

from tahoe_common import (
    BATCH_KEYS,
    COV_TO_ENCODE,
    NAME_TAG,
    PREPPED_H5AD,
    ROOT_DIR,
    TISSUE,
    VARS_TO_KEEP,
    build_all_genes,
)


def main():
    all_genes, stats = build_all_genes(verbose=True)
    print(f'\nNumber of genes in all_genes (gp_genes_union): {len(all_genes)}\n')

    tripso.pp_and_tokenize(
        root_dir=ROOT_DIR,
        adata_path=PREPPED_H5AD,
        vars_to_keep=VARS_TO_KEEP,
        cov_to_encode=COV_TO_ENCODE,
        batch_keys=BATCH_KEYS,
        subsample_by=None,            # already a deterministic 10% subsample
        # pp_and_tokenize splits the data into chunks of chunk_size, writes one
        # intermediate h5ad per chunk, tokenizes each, then concatenates + saves
        # ONCE (the repeated "Tokenizing subset i" lines are these chunks, NOT
        # repeated saves of the full set). Default 50k -> 76 chunks for 3.77M
        # cells; with 200 GB we use larger chunks to cut the intermediate
        # write/read overhead. (nproc for the tokenizer is hard-coded to 4 inside
        # the package, so it can't be raised here.)
        chunk_size=300_000,           # ~13 chunks instead of 76
        name_tag=NAME_TAG,            # -> reads gpdb_tahoe.csv
        save_gp_genes_object=True,    # writes tahoe_gp_genes.h5ad for Global model
        calculate_hvg=False,          # HVGs precomputed (highly_variable in var)
        input_size=4096,              # gf-12L-95M-i4096
        use_gp_tokenizer=True,
        gp_genes_union=all_genes,     # symbols; restricts tokenized genes to GP set
        do_ensembl_conversion=True,   # convert gp symbols -> ensembl -> token
        tissue=TISSUE,
    )

    print('\nTokenization complete.')


if __name__ == '__main__':
    main()
