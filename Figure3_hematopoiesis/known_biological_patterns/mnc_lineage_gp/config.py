"""Shared configuration for the MNC lineage (gene, GP) importance-vs-DEG analysis.

Three lineage comparisons on the Isobe MNC dataset, each pairing Tripso's per-cell
(gene, GP) importance -- the cosine similarity between a cell's GP embedding and its
gene embeddings -- against pseudobulk DESeq2 log2 fold-change:

    GP_GATA2/TAL1/LMO2/FLI1   early Ery vs MK          (the MEP bifurcation)
    GP_RUNX1                  MK vs Mono / MK vs GMP / MEMP vs GMP
    GP_IRF1                   Mono vs cDC / pDC vs cDC / pDC vs Mono

Cell-type strings are the MNC vocabulary, which is *not* interchangeable with the CD34+
one used for the other HSC analyses (there is no `Early_Ery`, `Mono` or `cDC` label in MNC,
and the numeric prefixes mean different things between the two datasets).

This module is the single source of truth for the three scripts:
    generate_gene_cosim_mnc.py   (GPU, lightning2 venv)
    pseudobulk_deg_mnc.py        (CPU, spectra_env venv)
    plot_importance_vs_deg.py    (CPU, lightning2 venv)

It imports nothing beyond the standard library so it can be loaded from either venv.
"""

import os

# --------------------------------------------------------------------------- paths

HERE = os.path.dirname(os.path.abspath(__file__))
REVISIONS_DIR = os.path.dirname(HERE)
HSC_DIR = os.path.join(os.path.dirname(REVISIONS_DIR), '04.5_HSC_post_qc')

# `data`, `gpdb_tf.csv` and `gpdb_symbol.csv` in 04.6 are symlinks back into 04.5, so
# these resolve to the same files the trained models were built on.
MNC_TOKENIZED = os.path.join(REVISIONS_DIR, 'data', 'processed', 'mnc')
MNC_H5AD = os.path.join(REVISIONS_DIR, 'data', 'processed', 'mnc.h5ad')
GPDB_TF = os.path.join(REVISIONS_DIR, 'gpdb_tf.csv')          # Ensembl ids -> the model
GPDB_SYMBOL = os.path.join(REVISIONS_DIR, 'gpdb_symbol.csv')  # symbols -> plot labels

DEG_DIR = os.path.join(HERE, 'deg')
TABLE_DIR = os.path.join(HERE, 'tables')
PLOT_DIR = os.path.join(HERE, 'plots')

RUNS = ['run_1', 'run_2', 'run_3']
SPLITS = ['train', 'val', 'test']

OBS_CELLTYPE = 'cell_type'
OBS_DONOR = 'donor'

# --------------------------------------------------------------- cell-type groupings

# Merged groups. `calculate_gene_significance` and DESeq2 both operate on a
# collapsed two-level `group` column, never on these strings directly.
EARLY_ERY = ['5_Early_erythroblast']
# The erythroid progenitor one stage upstream of 5_Early_erythroblast, i.e. the direct
# MEMP-derived sibling of 3_MK. Note the '/' in the label -- see gene_dir_tag().
BFUE_CFUE = ['4_BFU-E/CFU-E']
MK = ['3_MK']
MEMP = ['2_MEMP']
GMP = ['21_GMP']
MONO = ['27_CD14_Mono', '28_CD16_Mono']
CDC = ['24_cDC1', '25_cDC2']
PDC = ['22_pDC']

# ------------------------------------------------------------------- cosim GPU passes

# One forward pass per GP over the *union* of the cell types its contrasts need; the
# pairwise differential analysis is then done on CPU by slicing the resulting h5ads.
# `n_cells` is the expected post-filter row count (train + val + test), asserted by
# generate_gene_cosim_mnc.py as a guard against a silently empty HF filter.
PASSES = {
    'ery_mk': {
        'gps': ['GP_GATA2', 'GP_TAL1', 'GP_LMO2', 'GP_FLI1'],
        'cell_types': EARLY_ERY + MK,
        'n_cells': 13418,
    },
    'runx1': {
        'gps': ['GP_RUNX1'],
        'cell_types': MEMP + MK + GMP + MONO,
        'n_cells': 9236,
    },
    'irf1': {
        'gps': ['GP_IRF1'],
        'cell_types': PDC + CDC + MONO,
        'n_cells': 9736,
    },
    # Same MEP bifurcation as ery_mk but one stage earlier on the erythroid side, and
    # with GP_GATA1 added. Needs its own pass: different cell-type union, extra GP.
    'bfue_mk': {
        'gps': ['GP_GATA1', 'GP_GATA2', 'GP_TAL1', 'GP_LMO2', 'GP_FLI1'],
        'cell_types': BFUE_CFUE + MK,
        'n_cells': 8062,
    },
}

# ----------------------------------------------------------------------- contrasts

# query - ref, so a gene high in `query` is positive on both the Delta-importance and
# the log2FC axis.
# `n_paired_donors` is the expected number of donors surviving the pseudobulk sample
# filter with both groups present -- printed and asserted by pseudobulk_deg_mnc.py.
CONTRASTS = {
    'ery_vs_mk': {
        'pass_tag': 'ery_mk',
        'gps': ['GP_GATA2', 'GP_TAL1', 'GP_LMO2', 'GP_FLI1'],
        'query': EARLY_ERY, 'ref': MK,
        'query_label': 'Early erythroblast', 'ref_label': 'MK',
        'n_paired_donors': 12,
    },
    'bfue_vs_mk': {
        'pass_tag': 'bfue_mk',
        'gps': ['GP_GATA1', 'GP_GATA2', 'GP_TAL1', 'GP_LMO2', 'GP_FLI1'],
        'query': BFUE_CFUE, 'ref': MK,
        'query_label': 'BFU-E/CFU-E', 'ref_label': 'MK',
        'n_paired_donors': 13,
    },
    'mk_vs_mono': {
        'pass_tag': 'runx1', 'gps': ['GP_RUNX1'],
        'query': MK, 'ref': MONO,
        'query_label': 'MK', 'ref_label': 'Mono',
        'n_paired_donors': 13,
    },
    'mk_vs_gmp': {
        'pass_tag': 'runx1', 'gps': ['GP_RUNX1'],
        'query': MK, 'ref': GMP,
        'query_label': 'MK', 'ref_label': 'GMP',
        'n_paired_donors': 9,
    },
    'memp_vs_gmp': {
        'pass_tag': 'runx1', 'gps': ['GP_RUNX1'],
        'query': MEMP, 'ref': GMP,
        'query_label': 'MEMP', 'ref_label': 'GMP',
        'n_paired_donors': 9,
    },
    'mono_vs_cdc': {
        'pass_tag': 'irf1', 'gps': ['GP_IRF1'],
        'query': MONO, 'ref': CDC,
        'query_label': 'Mono', 'ref_label': 'cDC',
        'n_paired_donors': 14,
    },
    'pdc_vs_cdc': {
        'pass_tag': 'irf1', 'gps': ['GP_IRF1'],
        'query': PDC, 'ref': CDC,
        'query_label': 'pDC', 'ref_label': 'cDC',
        'n_paired_donors': 13,
    },
    'pdc_vs_mono': {
        'pass_tag': 'irf1', 'gps': ['GP_IRF1'],
        'query': PDC, 'ref': MONO,
        'query_label': 'pDC', 'ref_label': 'Mono',
        'n_paired_donors': 14,
    },
    # The mirror of pdc_vs_cdc, defined with cDC as the query so the panel reads
    # "cDC vs pDC" natively rather than as a sign-flipped pDC-vs-cDC plot.
    'cdc_vs_pdc': {
        'pass_tag': 'irf1', 'gps': ['GP_IRF1'],
        'query': CDC, 'ref': PDC,
        'query_label': 'cDC', 'ref_label': 'pDC',
        'n_paired_donors': 13,
    },
    # Classical vs non-classical monocytes. Underpowered on the DEG side: 28_CD16_Mono
    # is only 142 cells and just 5 donors clear the 10-cell pseudobulk threshold (with
    # 10-47 CD16 cells each), four of them adult BM. The importance side is unaffected,
    # since that is a per-cell test over all 7125 monocytes.
    'cd14_vs_cd16': {
        'pass_tag': 'irf1', 'gps': ['GP_IRF1'],
        'query': ['27_CD14_Mono'], 'ref': ['28_CD16_Mono'],
        'query_label': 'CD14 Mono', 'ref_label': 'CD16 Mono',
        'n_paired_donors': 5,
    },
}

# (gp, contrast) pairs, in figure order. The four ery_vs_mk panels share one DEG table.
PANELS = [(gp, name) for name, c in CONTRASTS.items() for gp in c['gps']]

# Dot colour per GP. GATA2/TAL1/LMO2/FLI1 get a warm-to-cool erythroid-vs-MK ramp;
# RUNX1 and IRF1 reuse the palettes of the existing 04.6 DC figures.
GP_COLORS = {
    'GP_GATA1': '#8B0000',   # darkred -- matches GP_GATA1 in ablation_zeng
    'GP_GATA2': '#C1666B',   # dusty rose
    'GP_TAL1': '#E08E45',    # warm orange
    'GP_LMO2': '#4682B4',    # steelblue
    'GP_FLI1': '#008080',    # teal
    'GP_RUNX1': '#6A4C93',   # purple
    'GP_IRF1': '#B8860B',    # dark goldenrod
}

# ------------------------------------------------------------- DEG / stats parameters

# decoupler 2.x pseudobulk emits the full donor x group cartesian product, including
# all-zero rows; those must be filtered out or DESeq2's median-of-ratios silently
# yields NaN size factors. See pseudobulk_deg_mnc.py.
MIN_CELLS_PER_SAMPLE = 10
MIN_COUNTS_PER_SAMPLE = 1000
MIN_PAIRED_DONORS = 5

# Genes zero in more than this fraction of cells are dropped by
# calculate_gene_significance; 0.9 matches every other 04.6 / zeng analysis.
ADATA_GENE_THRESHOLD = 0.9

# ----------------------------------------------------------------------- path helpers


def gene_dir_tag(gp, cell_types):
    """The directory name tripso itself builds for the cosim output.

    Must mirror `generate_gene_embeddings` exactly: it is
    `f'{gp_for_downstream}_gene_embeddings'` with `'_'.join(obs_value)` appended
    unconditionally whenever obs_value is not None. `output_tag` only ever *lengthens*
    this, so there is no way to ask for a short name up front -- we take the long one
    and rename afterwards. Deriving both the produced path and the obs_value filter
    from this one helper is what stops them drifting apart.

    Careful with '4_BFU-E/CFU-E': the '/' makes this tag a two-segment *path*, so
    tripso's os.makedirs creates a nested directory and the h5ads land in
    `<gp>_gene_embeddings_4_BFU-E/CFU-E_3_MK/`. The path still resolves correctly, but
    renaming the leaf leaves an orphan `<gp>_gene_embeddings_4_BFU-E/` parent behind --
    generate_gene_cosim_mnc.py prunes it.
    """
    return f'{gp}_gene_embeddings_' + '_'.join(map(str, cell_types))


def output_global(run):
    """The per-seed model directory (checkpoints/ is symlinked into 04.5)."""
    return os.path.join(REVISIONS_DIR, f'{run}_by_study', 'output_global')


def produced_cosim_dir(run, gp, cell_types):
    """Where tripso writes the cosim h5ads before we rename them."""
    return os.path.join(output_global(run), gene_dir_tag(gp, cell_types))


def cosim_dir(run, gp, pass_tag):
    """Where the cosim h5ads live after renaming, following the 04.6 convention."""
    return os.path.join(output_global(run), 'gene_embedding_analysis',
                        f'{gp}_mnc_{pass_tag}')


def cosim_h5ad(run, gp, pass_tag, split):
    return os.path.join(cosim_dir(run, gp, pass_tag),
                        f'gene_to_{gp}_cosine_similarity_{split}_set.h5ad')


def deg_csv(contrast):
    return os.path.join(DEG_DIR, f'{contrast}_deg.csv')


def table_csv(gp, contrast):
    return os.path.join(TABLE_DIR, f'importance_vs_deg_{gp}_{contrast}.csv')


def plot_pdf(gp, contrast):
    return os.path.join(PLOT_DIR, f'importance_vs_deg_{gp}_{contrast}.pdf')


def contrast_title(contrast):
    c = CONTRASTS[contrast]
    return f'{c["query_label"]} vs {c["ref_label"]}'
