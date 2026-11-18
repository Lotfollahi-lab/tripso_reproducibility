"""Central configuration for the Zeng ablation study.

All scripts import from here so paths and run definitions stay consistent.
"""

import os
import numpy as np
import pandas as pd

ROOT_DIR = 'tripso_reproducibility/10_ablation_zeng'
GPDB_PATH = os.path.join(ROOT_DIR, 'gpdb_multi_tf.csv')
DATA_PATH = os.path.join(ROOT_DIR, 'data/processed/zeng.h5ad')

# ──────────────────────────────────────────────
# Gene program lists
# ──────────────────────────────────────────────

_gpdb = pd.read_csv(GPDB_PATH)
# gpdb_multi_tf.csv has one column per GP and no leading 'value' column; the
# filter is a harmless guard. This yields 38 GPs (confirmed against the wandb
# per-GP MGM losses). NOTE: the *other* file, gpdb_multi_tf_from_ciro.csv, has a
# 'value' column + 67 GPs.
ALL_GPS = [c for c in _gpdb.columns if c != 'value']  # 38 GPs

# GPs required for evaluation (must always be present in 20gp and 30gp selections)
GPS_5 = ['GP_TAL1', 'GP_HOXA9', 'GP_MEIS1', 'GP_GATA1', 'GP_IKZF1']

# Fixed random selection for 20-GP and 30-GP ablations.
# The 5 eval GPs are guaranteed to be included; the remaining slots are filled
# randomly from the non-eval GPs (seed 42 for reproducibility).
_pool = sorted(ALL_GPS)
_non_eval = [g for g in _pool if g not in GPS_5]
_rng = np.random.default_rng(42)
GPS_20 = sorted(GPS_5 + _rng.choice(_non_eval, size=15, replace=False).tolist())
GPS_30 = sorted(GPS_5 + np.random.default_rng(42).choice(_non_eval, size=25, replace=False).tolist())

# GPs used for linear probing evaluation
EVAL_GPS = ['GP_TAL1', 'GP_HOXA9', 'GP_MEIS1', 'GP_GATA1', 'GP_IKZF1']

# ──────────────────────────────────────────────
# GP subsets for removal runs (shared between tokenization and training)
# ──────────────────────────────────────────────
# Defining these once avoids duplication and keeps tokenization ↔ gp_inputs in sync.

_GPS_NO_GATA2_IRF1 = [g for g in ALL_GPS if g not in ('GP_GATA2', 'GP_IRF1')]
_GPS_NO_IRF2       = [g for g in ALL_GPS if g != 'GP_IRF2']
_GPS_NO_IRF1       = [g for g in ALL_GPS if g != 'GP_IRF1']
_GPS_NO_GATA2      = [g for g in ALL_GPS if g != 'GP_GATA2']

# ──────────────────────────────────────────────
# Tokenization variants
# ──────────────────────────────────────────────
# Each entry: {'gps': list_of_gp_names, 'include_hvg': bool}
# The tokenized dataset will contain genes from those GPs + HVG (if enabled).

TOKENIZATION_VARIANTS = {
    'main': {
        'gps': ALL_GPS,
        'include_hvg': True,
    },
    'no_hvg': {
        'gps': ALL_GPS,
        'include_hvg': False,
    },
    # HVG-only vocab: keep ONLY the highly-variable genes (no GP-specific genes
    # beyond those that are also HVG). GP structure still comes from the gpdb, so
    # each GP embedding is formed from its HVG-member genes. Mirror of 'no_hvg'.
    'hvg_only': {
        'gps': [],
        'include_hvg': True,
    },
    'no_gata2_irf1': {
        'gps': _GPS_NO_GATA2_IRF1,
        'include_hvg': True,
    },
    'no_irf2': {
        'gps': _GPS_NO_IRF2,
        'include_hvg': True,
    },
    'no_irf1': {
        'gps': _GPS_NO_IRF1,
        'include_hvg': True,
    },
    'no_gata2': {
        'gps': _GPS_NO_GATA2,
        'include_hvg': True,
    },
    '1gp_TAL1':  {'gps': ['GP_TAL1'],  'include_hvg': True},
    '1gp_HOXA9': {'gps': ['GP_HOXA9'], 'include_hvg': True},
    '1gp_MEIS1': {'gps': ['GP_MEIS1'], 'include_hvg': True},
    '1gp_GATA1': {'gps': ['GP_GATA1'], 'include_hvg': True},
    '1gp_IKZF1': {'gps': ['GP_IKZF1'], 'include_hvg': True},
    '5gp':  {'gps': GPS_5,  'include_hvg': True},
    # 5gp + GP_RUNX1 genes, so the hybrid GP_GATA1_RUNX1_IKZF1 (see below) is
    # complete: 141 of RUNX1's 197 genes are not in the 5gp vocab.
    '5gp_hybrid': {'gps': GPS_5 + ['GP_RUNX1'], 'include_hvg': True},
    '20gp': {'gps': GPS_20, 'include_hvg': True},
    '30gp': {'gps': GPS_30, 'include_hvg': True},
    # ── Cell holdout variants ──────────────────────────────────────────────
    # Same gene set as 'main' (all GPs + HVG); only cells are removed. These are
    # NOT produced by 01_tokenize.py — they are derived from the 'main' tokenized
    # dataset + adata by row-selection in 08_make_holdout_dataset.py.
    'no_hca_bm':     {'gps': ALL_GPS, 'include_hvg': True},
    'no_granja2019': {'gps': ALL_GPS, 'include_hvg': True},
    'no_mep':        {'gps': ALL_GPS, 'include_hvg': True},
}

# ──────────────────────────────────────────────
# Cell holdout definitions (used by 08_make_holdout_dataset.py)
# ──────────────────────────────────────────────
# Each holdout variant is built from the 'main' tokenized dataset + adata by
# dropping cells where `column == value`. Training runs on the remaining cells,
# while evaluation uses the full 'main' dataset (eval_tokenization='main').
HOLDOUT_CONFIGS = {
    'no_hca_bm':     {'source': 'main', 'column': 'Study',                'value': 'HCA_BM'},
    'no_granja2019': {'source': 'main', 'column': 'Study',                'value': 'Granja2019'},
    'no_mep':        {'source': 'main', 'column': 'AuthorCellType_Broad', 'value': 'MEP'},
}

# ──────────────────────────────────────────────
# Gene-embedding ablation — source lookup tables
# ──────────────────────────────────────────────
# Vocab-aligned .pt tables (indexed by Geneformer token ID over the shared 20275
# vocab) reused IN PLACE from the perturbseq gene-embedding ablation; they apply
# unchanged to the Zeng gene set. 'random' -> None (random init); 'geneformer'
# -> the built-in Geneformer word-embedding tag. The Base hidden_size is inferred
# from the tensor's second dim at train time (see scripts/02_train.py).
GENE_EMB_DIR = ('tripso_reproducibility'
                '/02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso')
GENE_EMB_SOURCES = {
    'geneformer':    'gf-12L-95M-i4096',
    'scgpt':         os.path.join(GENE_EMB_DIR, 'scgpt.pt'),
    'tahoe_70m':     os.path.join(GENE_EMB_DIR, 'tahoe_70m.pt'),
    'state_raw':     os.path.join(GENE_EMB_DIR, 'state_raw.pt'),
    'state_learned': os.path.join(GENE_EMB_DIR, 'state_learned.pt'),
    'random':        None,
}

# Shared settings for the 5-GP full-dim emb5_* grid (see TRAINING_RUNS below). Defined
# here so the run entries stay one line each.
_EMB5_COMMON = dict(
    tokenization='5gp', seeds=[0], gp_inputs=GPS_5,
    global_training='sequential', warmup=10, model_type='Base',
)

# ──────────────────────────────────────────────
# Large-GP ablation: merged GATA1 + TAL1 gene program
# ──────────────────────────────────────────────
# A single big GP (union of GATA1 and TAL1 genes) replaces the two originals in a
# dedicated gpdb (built by scripts/00_make_combined_gpdb.py). All other GPs are
# unchanged; the 'main' tokenization is reused. Origin membership for the plot is
# derived from the ORIGINAL gpdb via get_gp_genes on the two parent GPs.
COMBINED_GP         = 'GP_GATA1_TAL1'
COMBINED_GP_PARENTS = ['GP_GATA1', 'GP_TAL1']
COMBINED_GPDB_PATH  = os.path.join(ROOT_DIR, 'gpdb_combined_gata1_tal1.csv')
COMBINED_QUERY      = ['HSC MPP']          # effect_size = mean_query - mean_ref
COMBINED_REF        = ['Early Erythroid']

# ──────────────────────────────────────────────
# Hybrid-GP arm: 5gp + GATA1 ∪ RUNX1 ∪ IKZF1
# ──────────────────────────────────────────────
# The 5 eval GPs stay as they are and ONE extra GP (ordered union of three
# parents, 343 genes) is added, so the parents and the hybrid are learned by the
# same model. The gpdb (scripts/00c_make_gpdb_5gp_hybrid.py) is gpdb_multi_tf.csv
# with the hybrid column appended. Same design as the ikzf1_cardiac run in
# 10.2_ablation_noisy_gp.
HYBRID_RUN        = '5gp_hybrid'
HYBRID_GP         = 'GP_GATA1_RUNX1_IKZF1'
HYBRID_GP_PARENTS = ['GP_GATA1', 'GP_RUNX1', 'GP_IKZF1']
HYBRID_GPDB_PATH  = os.path.join(ROOT_DIR, 'gpdb_5gp_hybrid.csv')
GPS_5_HYBRID      = GPS_5 + [HYBRID_GP]
HYBRID_SEEDS      = [0, 1, 2]

# The 23 AuthorCellType_Broad classes (as in the linear-probing metrics.json).
CELL_TYPES = [
    'B', 'CD4 Memory T', 'CD8 Memory T', 'Cycling Progenitor', 'Early Erythroid',
    'Early GMP', 'Early Lymphoid', 'EoBasoMast Precursor', 'HSC MPP', 'LMPP',
    'Late Erythroid', 'Late GMP', 'MEP', 'Megakaryocyte Precursor', 'Monocyte', 'NK',
    'Naive T', 'Plasma_Cell', 'Pre-B', 'Pro-B', 'Pro-Monocyte', 'cDC', 'pDC',
]
_ERY_MK = ['Early Erythroid', 'Late Erythroid', 'MEP', 'Megakaryocyte Precursor']
# Gene-importance contrasts within HYBRID_GP (effect_size = mean_query - mean_ref).
# proB_vs_nonlymphoid uses the same ref as 10.2 (excludes HSC MPP, Cycling
# Progenitor, LMPP, pDC and all lymphoid types).
HYBRID_CONTRASTS = {
    'ery_vs_nonery': {
        'query': ['Early Erythroid'],
        'ref':   [c for c in CELL_TYPES if c not in _ERY_MK],
    },
    'hsc_vs_rest': {
        'query': ['HSC MPP'],
        'ref':   [c for c in CELL_TYPES if c != 'HSC MPP'],
    },
    'proB_vs_nonlymphoid': {
        'query': ['Pro-B'],
        'ref':   _ERY_MK + ['Early GMP', 'Late GMP', 'EoBasoMast Precursor',
                            'Pro-Monocyte', 'Monocyte', 'cDC'],
    },
}

# ──────────────────────────────────────────────
# Training run definitions
# ──────────────────────────────────────────────
# gp_inputs=None means use all GPs in the tokenization variant.

TRAINING_RUNS = {
    'main': {
        'tokenization': 'main',
        'seeds': [0, 1, 2],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
    },
    # 2-GPU run of 'main' (Base only, seed 0) for a head-to-head sec/epoch
    # comparison with tripso-lite (also 2 GPU, Base only). Same architecture and
    # data as 'main'; only the GPU allocation (set in the submit script) differs.
    'main_2gpu': {
        'tokenization': 'main',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
        'model_type': 'Base',
    },
    # 2-GPU sweep companions to main_2gpu (Base only, seed 0) so training time
    # can be plotted vs #GPs at matched 2-GPU hardware (1 / 5 / 20 / 38, where
    # 38 = main_2gpu). Same tokenization/gp_inputs as their 4-GPU counterparts;
    # 1-GP uses a single representative (GATA1).
    '1gp_GATA1_2gpu': {
        'tokenization': '1gp_GATA1', 'seeds': [0], 'gp_inputs': ['GP_GATA1'],
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
    },
    '5gp_2gpu': {
        'tokenization': '5gp', 'seeds': [0], 'gp_inputs': GPS_5,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
    },
    '20gp_2gpu': {
        'tokenization': '20gp', 'seeds': [0], 'gp_inputs': GPS_20,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
    },
    # Large-GP ablation: default all-GP training but with GATA1+TAL1 merged into
    # one big GP (via a dedicated gpdb). Reuses the 'main' tokenization; Base only.
    'combined_gata1_tal1': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'gpdb_path': COMBINED_GPDB_PATH,
    },
    # Hybrid-GP arm: 5 eval GPs + GP_GATA1_RUNX1_IKZF1. Base only, 3 seeds.
    # batch_size is per GPU: 512 on 1 GPU (farm22); submit_5gp_hybrid_tiger.sh
    # trains on 2 GPUs with --batch_size 256. Both = the 4 x 128 of '5gp'.
    HYBRID_RUN: {
        'tokenization': '5gp_hybrid', 'seeds': HYBRID_SEEDS, 'gp_inputs': GPS_5_HYBRID,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'batch_size': 512, 'gpdb_path': HYBRID_GPDB_PATH,
    },
    'no_hvg': {
        'tokenization': 'no_hvg',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
    },
    # HVG-only ablation (Base only, seed 0). Same default config as 'main' but the
    # tokenized vocab is HVG-only (see TOKENIZATION_VARIANTS['hvg_only']); all 38
    # GPs remain inputs. Base-only -> probing/embeddings use the Base checkpoint.
    'hvg_only': {
        'tokenization': 'hvg_only',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
        'model_type': 'Base',
    },
    'no_freeze': {
        'tokenization': 'main',
        'seeds': [0, 1, 2],
        'gp_inputs': None,
        'global_training': 'finetune',
        'warmup': 10,
    },
    'no_warmup': {
        'tokenization': 'main',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 0,
    },
    '1gp_TAL1':  {'tokenization': '1gp_TAL1',  'seeds': [0], 'gp_inputs': ['GP_TAL1'],  'global_training': 'sequential', 'warmup': 10},
    '1gp_HOXA9': {'tokenization': '1gp_HOXA9', 'seeds': [0], 'gp_inputs': ['GP_HOXA9'], 'global_training': 'sequential', 'warmup': 10},
    '1gp_MEIS1': {'tokenization': '1gp_MEIS1', 'seeds': [0], 'gp_inputs': ['GP_MEIS1'], 'global_training': 'sequential', 'warmup': 10},
    '1gp_GATA1': {'tokenization': '1gp_GATA1', 'seeds': [0], 'gp_inputs': ['GP_GATA1'], 'global_training': 'sequential', 'warmup': 10},
    '1gp_IKZF1': {'tokenization': '1gp_IKZF1', 'seeds': [0], 'gp_inputs': ['GP_IKZF1'], 'global_training': 'sequential', 'warmup': 10},
    '5gp':  {'tokenization': '5gp',  'seeds': [0], 'gp_inputs': GPS_5,  'global_training': 'sequential', 'warmup': 10},
    '20gp': {'tokenization': '20gp', 'seeds': [0], 'gp_inputs': GPS_20, 'global_training': 'sequential', 'warmup': 10},
    '30gp': {'tokenization': '30gp', 'seeds': [0], 'gp_inputs': GPS_30, 'global_training': 'sequential', 'warmup': 10},
    'no_gata2_irf1': {
        'tokenization': 'no_gata2_irf1',
        'seeds': [0, 1, 2],
        'gp_inputs': _GPS_NO_GATA2_IRF1,
        'global_training': 'sequential',
        'warmup': 10,
    },
    'no_irf2': {
        'tokenization': 'no_irf2',
        'seeds': [0, 1, 2],
        'gp_inputs': _GPS_NO_IRF2,
        'global_training': 'sequential',
        'warmup': 10,
    },
    'no_irf1': {
        'tokenization': 'no_irf1',
        'seeds': [0, 1, 2],
        'gp_inputs': _GPS_NO_IRF1,
        'global_training': 'sequential',
        'warmup': 10,
    },
    'no_gata2': {
        'tokenization': 'no_gata2',
        'seeds': [0, 1, 2],
        'gp_inputs': _GPS_NO_GATA2,
        'global_training': 'sequential',
        'warmup': 10,
    },
    # ── Cell holdout runs ──────────────────────────────────────────────────
    # Train on the holdout-filtered dataset, but evaluate on the FULL 'main'
    # dataset (eval_tokenization). Same gene set / gp_inputs as 'main'.
    # model_type='Base' — the Global stage is skipped for these runs, so
    # evaluation/probing use the Base model checkpoint + embeddings.
    'no_hca_bm': {
        'tokenization': 'no_hca_bm',
        'eval_tokenization': 'main',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
        'model_type': 'Base',
    },
    'no_granja2019': {
        'tokenization': 'no_granja2019',
        'eval_tokenization': 'main',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
        'model_type': 'Base',
    },
    'no_mep': {
        'tokenization': 'no_mep',
        'eval_tokenization': 'main',
        'seeds': [0],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
        'model_type': 'Base',
    },
    # ── Warmup-collapse demo (5 GP, Base only, 75 epochs) ───────────────────
    # Same 5-GP setup as '5gp' but trained 75 epochs so the no-warmup run has
    # room to diverge. Distinct run names so the existing 20-epoch '5gp' (used
    # in figures a/b/c) is untouched. n_epochs overrides BASE_KWARGS.
    '5gp_warmup75': {
        'tokenization': '5gp', 'seeds': [0], 'gp_inputs': GPS_5,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'n_epochs': 75,
    },
    '5gp_nowarmup75': {
        'tokenization': '5gp', 'seeds': [0], 'gp_inputs': GPS_5,
        'global_training': 'sequential', 'warmup': 0, 'model_type': 'Base',
        'n_epochs': 75,
    },
    # Completes the (epochs x warmup) 2x2 at 2 GPU, Base only, seed 0: the
    # warmup=0 twin of '5gp_2gpu' (20 ep, warmup 10). Deliberately carries NO
    # n_epochs key, so it inherits BASE_KWARGS n_epochs=20 -- exactly the code
    # path '5gp_2gpu' took. Every other key is identical to '5gp_2gpu' so that
    # warmup is the only difference between the two.
    '5gp_nowarmup20': {
        'tokenization': '5gp', 'seeds': [0], 'gp_inputs': GPS_5,
        'global_training': 'sequential', 'warmup': 0, 'model_type': 'Base',
    },
    # ── Gene-embedding lookup-table ablation (Base only, 1 seed) ────────────
    # Each run swaps the gene-embedding initialisation ('emb' block). By default
    # the lookup table is FROZEN and gp_latent_size=256; the Base hidden_size is
    # inferred from the embedding dim at train time. Extra variants: geneformer
    # at latent=512 (= its emb dim), geneformer with the table UNFROZEN, and
    # random at latent=512.
    'emb_geneformer': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['geneformer'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_geneformer_l512': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['geneformer'], 'gp_latent_size': 512, 'freeze': True},
    },
    'emb_geneformer_unfrozen': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['geneformer'], 'gp_latent_size': 256, 'freeze': False},
    },
    'emb_scgpt': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['scgpt'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_tahoe_70m': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['tahoe_70m'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_state_raw': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['state_raw'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_state_learned': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['state_learned'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_random': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['random'], 'gp_latent_size': 256, 'freeze': True},
    },
    'emb_random_l512': {
        'tokenization': 'main', 'seeds': [0], 'gp_inputs': None,
        'global_training': 'sequential', 'warmup': 10, 'model_type': 'Base',
        'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['random'], 'gp_latent_size': 512, 'freeze': True},
    },
    # ── Full-dim gene-embedding grid on 5 GPs (Base only, seed 0) ───────────
    # {geneformer 512, tahoe_70m 512, state_learned 2048} x {frozen, trainable}.
    # Unlike the 'emb_*' arms above (38 GPs, gp_latent_size=256, always
    # frozen) these train on GPS_5 only and set gp_latent_size == the table's
    # native dim, so tripso's ReduceDim collapses to Identity -- the GP latent
    # IS the embedding dim, with no projection. hidden_size is inferred from the
    # tensor at train time (02_train.py:get_emb_hidden_size).
    #
    # Naming follows 02.2_benchmark_gene_emb_ablation: '{emb}_h{dim}', with
    # '_update_emb' for the trainable table. The 'emb5_' prefix keeps them
    # distinct from the 38-GP 'emb_*' family -- the two are NOT comparable.
    # Reference arm is the existing '5gp' run (geneformer, latent 256, frozen).
    'emb5_geneformer_h512':                {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['geneformer'],    'gp_latent_size': 512,  'freeze': True}},
    'emb5_geneformer_h512_update_emb':     {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['geneformer'],    'gp_latent_size': 512,  'freeze': False}},
    'emb5_tahoe_70m_h512':                 {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['tahoe_70m'],     'gp_latent_size': 512,  'freeze': True}},
    'emb5_tahoe_70m_h512_update_emb':      {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['tahoe_70m'],     'gp_latent_size': 512,  'freeze': False}},
    'emb5_state_learned_h2048':            {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['state_learned'], 'gp_latent_size': 2048, 'freeze': True}},
    'emb5_state_learned_h2048_update_emb': {**_EMB5_COMMON, 'emb': {'use_gene_embeddings': GENE_EMB_SOURCES['state_learned'], 'gp_latent_size': 2048, 'freeze': False}},
}

# ──────────────────────────────────────────────
# emb5_* grid registry (job scripts, plots and scGraph all read these)
# ──────────────────────────────────────────────
# Reference: '5gp' is the default-config 5-GP run -- geneformer word embeddings,
# hidden_size 512, gp_latent_size 256, frozen (tripso's default). It carries a
# Global stage the Base-only arms below do not; the Global stage trains on top of
# a frozen Base, so the GP latents remain comparable despite that difference.
EMB5_REFERENCE = ('5gp', 0)
EMB5_SEED = 0

# (run, embedding label, native dim, frozen) in display order -- frozen/trainable
# adjacent so the pairs read together.
EMB5_ARMS = [
    ('emb5_geneformer_h512',                'Geneformer',    512,  True),
    ('emb5_geneformer_h512_update_emb',     'Geneformer',    512,  False),
    ('emb5_tahoe_70m_h512',                 'Tahoe-x1 70M',  512,  True),
    ('emb5_tahoe_70m_h512_update_emb',      'Tahoe-x1 70M',  512,  False),
    ('emb5_state_learned_h2048',            'STATE',         2048, True),
    ('emb5_state_learned_h2048_update_emb', 'STATE',         2048, False),
]
EMB5_RUNS = [run for run, _lab, _dim, _frozen in EMB5_ARMS]

# Runs that need GP importance (ablation eval)
GP_IMPORTANCE_RUNS = [
    ('main', 0), ('main', 1), ('main', 2),
    ('no_irf2', 0), ('no_irf2', 1), ('no_irf2', 2),
    ('no_irf1', 0), ('no_irf1', 1), ('no_irf1', 2),
    ('no_gata2', 0), ('no_gata2', 1), ('no_gata2', 2),
]

# Runs that need the GP-GP correlation matrix
GP_CORR_RUNS = [
    ('main', 0), ('main', 1), ('main', 2),
    ('no_freeze', 0), ('no_freeze', 1), ('no_freeze', 2),
]

# ──────────────────────────────────────────────
# Gene-importance vs. differential-expression scenarios
# ──────────────────────────────────────────────
# For a given GP, tripso assigns each gene a per-cell importance score
# (gene→GP cosine similarity). We ask whether the *difference* in importance
# between two cell-state groups tracks the *differential expression* (LFC)
# between the same two groups. Each scenario defines one such contrast within
# one GP. The cell-type column is always `AuthorCellType_Broad`; all labels
# below are verified present in data/processed/zeng.h5ad. `query` is the
# group of interest, `ref` the baseline; both importance effect_size and DESeq2
# LFC are computed as query-vs-ref, so their signs are comparable.
IMPORTANCE_DEG_CELLTYPE_COL = 'AuthorCellType_Broad'
IMPORTANCE_DEG_RUN = 'main'
IMPORTANCE_DEG_SEEDS = [0, 1, 2]  # averaged over seeds (see plot_importance_vs_deg.py)

SCENARIOS = {
    'hoxa9_hsc_vs_myeloid': {
        'gp': 'GP_HOXA9',
        'query': ['HSC MPP'],
        'ref':   ['MEP', 'Early GMP', 'LMPP'],
    },
    'gata1_early_vs_late_ery': {
        'gp': 'GP_GATA1',
        'query': ['Early Erythroid'],
        'ref':   ['Late Erythroid'],
    },
    'irf1_cdc_vs_pdc': {
        'gp': 'GP_IRF1',
        'query': ['cDC'],
        'ref':   ['pDC'],
    },
}

def get_gp_genes(gp: str) -> list:
    """Member genes of a GP from the gpdb CSV (gene symbols, NaNs dropped)."""
    return _gpdb[gp].dropna().tolist()

# ──────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────

def get_tokenized_dir(variant: str) -> str:
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_dataset', variant)

def get_input_h5ad_dir(variant: str) -> str:
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_h5ad', variant)

def get_run_dir(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}')

def get_base_model_dir(run: str, seed: int) -> str:
    return os.path.join(get_run_dir(run, seed), 'output_base')

def get_global_model_dir(run: str, seed: int) -> str:
    return os.path.join(get_run_dir(run, seed), 'output_global')

def get_model_dir(run: str, seed: int) -> str:
    """Model/output dir for a run, honoring its 'model_type' (default 'Global').

    Runs that skip the Global stage set model_type='Base' and resolve to the
    Base output dir; this is where their checkpoint and embeddings live.
    """
    model_type = TRAINING_RUNS[run].get('model_type', 'Global')
    if model_type == 'Base':
        return get_base_model_dir(run, seed)
    return get_global_model_dir(run, seed)

def get_eval_dir(eval_type: str, run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'evaluations', eval_type, run, f'seed_{seed}')
