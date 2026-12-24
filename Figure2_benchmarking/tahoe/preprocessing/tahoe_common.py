"""Shared paths and helpers for the Tahoe-100M MoA-subset Tripso pipeline.

Input: the prepared Tahoe-100M downsample

    tahoe/tahoe_subset_moa147_dmso_10pct.h5ad
        3,772,166 cells x 62,710 genes, X = RAW integer counts.
        obs: BARCODE_SUB_LIB_ID, drug, cell_line_id, moa_fine, sample, plate
        var: indexed by Geneformer token_id; columns include ensembl_id,
             gene_symbol, and merged HVG flags (highly_variable, ...).

Gene-ID strategy (as implemented in the installed tripso source):

  * The Geneformer tokenizer (TranscriptomeTokenizer / GPTokenizer) maps each cell
    using the ``adata.var['ensembl_id']`` COLUMN, not the var index. Our subset
    already carries a clean ensembl_id column, so cell tokenization works as-is.
  * The GP gene set (gpdb + HVG) is given as HGNC SYMBOLS. GPTokenizer with
    ``do_ensembl_conversion=True`` converts those symbols -> ensembl -> token via
    Geneformer's may2025 dictionaries (ENSEMBL_MAPPING_FILE is symbol->ensembl).
  * ``save_gp_genes_object`` intersects ``adata.var_names`` with the GP SYMBOLS,
    and the Global model's NB reconstruction reads that gp-genes AnnData. So the
    prep step sets ``var_names = gene_symbol`` (token_id and ensembl_id are kept
    as columns). var_names = symbol breaks nothing because the tokenizer keys off
    the ensembl_id column.

So we keep do_ensembl_conversion=True with gp genes as symbols, and set
var_names=gene_symbol in the prep step.
"""

import os

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/10_revisions_tahoe'
TAHOE_DIR = '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe'

# Prepared input (raw counts) and the prep step's tokenizer-ready output
ORIG_H5AD = os.path.join(TAHOE_DIR, 'tahoe_subset_moa147_dmso_10pct.h5ad')
PREPPED_H5AD = os.path.join(TAHOE_DIR, 'tahoe_subset_moa147_dmso_10pct_prepped.h5ad')

# Gene-program database (name_tag='tahoe' -> gpdb_tahoe.csv must live in ROOT_DIR)
NAME_TAG = 'tahoe'
TISSUE = 'tahoe'
GPDB_PATH = os.path.join(ROOT_DIR, f'gpdb_{NAME_TAG}.csv')

# Precomputed HVG symbols (3000, batch-aware by cell_line_id x plate)
HVG_SYMBOLS_TXT = os.path.join(TAHOE_DIR, 'hvg_out', 'hvg_gene_symbols.txt')

# pp_and_tokenize writes under ROOT_DIR/data/processed/...
DATA_DIR = os.path.join(ROOT_DIR, 'data/processed/input_dataset')
GP_GENES_H5AD = os.path.join(
    ROOT_DIR, f'data/processed/input_h5ad/{TISSUE}_gp_genes.h5ad'
)

OUTPUT_BASE = os.path.join(ROOT_DIR, 'output_base')
OUTPUT_GLOBAL = os.path.join(ROOT_DIR, 'output_global')
LOGS_DIR = os.path.join(ROOT_DIR, 'logs')

# --------------------------------------------------------------------------- #
# Covariate / batch / sampling choices for Tahoe (justified from tutorial intent)
# --------------------------------------------------------------------------- #
# Zeng used: batch_keys='Study' (technical batch the NB decoder conditions on),
#            cov_to_encode=['cell_type','age_group'] (biological covariates kept
#            as integer IDs for downstream analysis),
#            sample_by='Sorting' (weighted sampler balancing the covariate).
#
# Tahoe analogues:
#   * batch_keys = ['cell_line', 'plate']: the HVGs were computed batch-aware
#     by exactly this composite, and conditioning the NB reconstruction decoder on
#     cell_line x plate frees the GP latent to capture drug / MoA response rather
#     than cell-line identity or plate effects.
#   * cov_to_encode = ['cell_line', 'moa_fine']: biological covariates we will
#     analyse downstream (GP importance, embeddings); encode_labels turns these into
#     integer '<col>_id' columns. The batch_key column is appended automatically.
#   * sample_by = 'moa_fine': weighted sampler balances across mechanism-of-action
#     (the real obs column is moa_fine with an underscore; train_tripso.py's
#     'moa-fine' is naming drift).
#
# NOTE: the raw obs column is named 'cell_line_id' but holds STRING cell-line ids.
# The trainer's collate tensorizes any column ending in '_id' as integers, so
# prep_adata() renames it to 'cell_line' (encode_labels then re-creates an integer
# 'cell_line_id').
BATCH_KEYS = ['cell_line', 'plate']
COV_TO_ENCODE = ['cell_line', 'moa_fine']
SAMPLE_BY = 'moa_fine'
VARS_TO_KEEP = [
    'BARCODE_SUB_LIB_ID',
    'drug',
    'cell_line',
    'moa_fine',
    'sample',
    'plate',
]


def prep_adata(adata):
    """Make a raw Tahoe-subset AnnData ready for tokenization (in place + return).

    Shared by step 00 and the dry run so the prep is defined once:
      1. obs['n_counts'] = total raw counts per cell (the tokenizer requires it).
      2. rename obs 'cell_line_id' (string) -> 'cell_line' so it does not collide
         with the trainer's integer '_id' convention.
      3. var_names = gene_symbol (HGNC), keeping token_id (old index) and ensembl_id
         as columns. Tokenization keys off the ensembl_id column, so symbol
         var_names are fine, and save_gp_genes / NB reconstruction need symbols.
    """
    import numpy as np

    adata.obs['n_counts'] = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float32)
    if 'cell_line_id' in adata.obs.columns:
        adata.obs.rename(columns={'cell_line_id': 'cell_line'}, inplace=True)
    adata.var['token_id'] = np.asarray(adata.var_names).astype(str)
    adata.var_names = adata.var['gene_symbol'].astype(str).values
    adata.var.index.name = 'gene_symbol'
    return adata


def load_hvg_symbols():
    """Return the 3000 precomputed HVG HGNC symbols."""
    with open(HVG_SYMBOLS_TXT) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def load_gpdb_symbols():
    """Return the union of HGNC symbols across all gpdb_tahoe.csv columns."""
    gpdb = pd.read_csv(GPDB_PATH)
    syms = set()
    for col in gpdb.columns:
        syms.update(gpdb[col].dropna().astype(str).values)
    return syms


def present_symbols():
    """Gene symbols actually present in the subset (read cheaply via h5py)."""
    import h5py

    with h5py.File(ORIG_H5AD, 'r') as f:
        gs = f['var']['gene_symbol'][:]
    return {s.decode() if isinstance(s, bytes) else str(s) for s in gs}


def build_all_genes(verbose=True):
    """Build ``all_genes`` = (gpdb symbols U HVG symbols) intersected with the
    gene symbols present in the subset.

    Returns
    -------
    all_genes : list[str]
        Sorted list of symbols to use as gp_genes_union (tokenize) and all_genes
        (train); ``max_seq_len = len(all_genes)``.
    stats : dict
        Reporting counts (raw union, present-after-intersect, resolving-to-vocab).
    """
    gp_syms = load_gpdb_symbols()
    hvg_syms = set(load_hvg_symbols())
    raw_union = gp_syms | hvg_syms

    present = present_symbols()
    in_subset = raw_union & present
    all_genes = sorted(in_subset)

    stats = {
        'n_gpdb_symbols': len(gp_syms),
        'n_hvg_symbols': len(hvg_syms),
        'n_raw_union': len(raw_union),
        'n_present_in_subset': len(in_subset),
    }

    # How many resolve into the Geneformer vocab (gf-12L-95M-i4096, vocab 20275)?
    # Uses the same dicts the tokenizer/model use, located via the tripso package.
    import pickle

    import tripso

    tok = pickle.load(open(tripso.TOKEN_DICTIONARY_FILE, 'rb'))
    emap = pickle.load(open(tripso.ENSEMBL_MAPPING_FILE, 'rb'))
    emap_valid = {k: v for k, v in emap.items() if v in tok}
    resolved = {
        g for g in in_subset
        if (emap_valid.get(g) or emap_valid.get(g.upper())) is not None
    }
    stats['n_resolving_to_gf_vocab'] = len(resolved)

    if verbose:
        print('--- all_genes construction ---')
        for k, v in stats.items():
            print(f'  {k}: {v}')
        print(f'  -> len(all_genes) passed to model: {len(all_genes)}')

    return all_genes, stats


# Geneformer foundation-model config shared by Base / Global (from train_tripso.py).
# max_seq_len is filled in by callers as len(all_genes).
def make_config_dict(max_seq_len):
    return {
        'hidden_size': 512,
        'num_hidden_layers': 2,
        'num_attention_heads': 8,
        'tokenization_input_size': 4096,
        'mlm_masking_prob': 0.25,
        'use_pos_emb': 'sin_cos',
        'use_l2_norm': False,
        'tokenization_vocab_size': 20275,
        'torch_dtype': 'bf16',
        'use_flash': True,
        'max_seq_len': max_seq_len,
    }
