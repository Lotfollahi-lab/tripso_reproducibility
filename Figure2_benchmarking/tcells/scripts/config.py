"""Central configuration for the Zhu/Marson CD4+ T-cell Perturb-seq study.

All scripts import from here so paths, the GP list and the obs-column names stay
consistent across tokenization, training and evaluation.

Key settings for the genome-scale CD4+ T-cell Perturb-seq dataset:
  - group label   = culture_condition (Rest/Stim8hr/Stim48hr) — the kNN eval axis
  - perturbation  = perturbed_gene_name (genome-scale)
  - batch         = donor_id (D1-D4)
  - NTC controls  identified via guide_type == 'non-targeting'
  - training uses UNIFORM sampling (sampler=None)
"""

import os
import pandas as pd

ROOT_DIR = 'tripso_reproducibility/11.2_zhu_tcells'
GPDB_PATH = os.path.join(ROOT_DIR, 'gpdb_zhu_tcells.csv')
DATA_PATH = os.path.join(ROOT_DIR, 'data', 'processed', 'zhu_tcells.h5ad')

# Filtered AnnData produced by 00_preprocessing.py (input to 01_prepare_data.py).
# The DE-quality-filtered file (controls + significant perturbations, ~2.9M cells) rather
# than the full 19.1M-cell concat — see 00_preprocessing.py `--filter-de`.
FILTERED_H5AD = os.path.join(ROOT_DIR, 'data', 'zhu_tcells_filtered_de.h5ad')

# ──────────────────────────────────────────────
# Gene programs
# ──────────────────────────────────────────────
# gpdb_zhu_tcells.csv columns ARE the gene programs (one gene-symbol list per column).

_gpdb = pd.read_csv(GPDB_PATH)
ALL_GPS = list(_gpdb.columns)  # 7 cytopus GPs

# ──────────────────────────────────────────────
# Obs columns used as labels / covariates throughout
# ──────────────────────────────────────────────
GROUP_COL = 'culture_condition'    # stimulation state: Rest / Stim8hr / Stim48hr (kNN eval axis)
PERT_COL = 'perturbed_gene_name'   # perturbed gene (genome-scale)
BATCH_KEY = 'donor_id'             # donor batch covariate (D1-D4)
NTC_COL = 'guide_type'             # targeting / non-targeting
NTC_LABEL = 'non-targeting'        # value of NTC_COL for non-targeting control cells

# The single GP used by the kNN condition evaluation (05_knn_condition.py).
EVAL_GP = 'T_tcr-activation'

# Obs columns carried through tokenization into the embedding datasets.
VARS_TO_KEEP = [GROUP_COL, PERT_COL, NTC_COL, 'guide_id', BATCH_KEY, 'n_counts']

# Whether the tokenization gene set includes HVGs (var['highly_variable']) on top of
# the GP gene union.
INCLUDE_HVG = True

# HVG computation (01_prepare_data.py): scanpy seurat_v3 on a stratified downsample.
HVG_N_TOP = 2000
HVG_SUBSAMPLE_FRAC = 0.2
HVG_STRATA = [BATCH_KEY, GROUP_COL]   # stratify the downsample by donor x condition

# ──────────────────────────────────────────────
# Training run definitions
# ──────────────────────────────────────────────
# gp_inputs=None means use all GPs in the gpdb.

TRAINING_RUNS = {
    'main': {
        'seeds': [0, 1, 2],
        'gp_inputs': None,
        'global_training': 'sequential',
        'warmup': 10,
    },
}

# ──────────────────────────────────────────────
# Gene-embedding ablation
# ──────────────────────────────────────────────
# Tripso trained from alternative gene-embedding initialisations, the analogue of the
# Tahoe (tahoe/train_tripso_with_gene_emb.py) and endometrium gene-embedding runs.
# Everything except the word-embedding table (and the batch size it forces) matches
# the `main` Base run, so the comparison isolates the initialisation.
#
# The .pt tables are token-id-indexed (20275, dim) tensors keyed on the Geneformer
# vocabulary — dataset-independent, so the files written by the perturbseq ablation
# are reused here as-is. Trained by scripts/03b_train_gene_emb.py.

GENE_EMB_PT_DIR = (
    'tripso_reproducibility'
    '/02.2_benchmark_gene_emb_ablation/gene_embeddings/tripso'
)

GENE_EMB_MAP = {
    'geneformer':    'gf-12L-95M-i4096',                            # 512-d, the `main` default
    # Geneformer-V2-104M — the newer V2 checkpoint of the 512-d default above, same
    # vocabulary and window, 768-d. Registered here but not in GENE_EMB_RUNS (no Zhu run).
    'geneformer_104m': os.path.join(GENE_EMB_PT_DIR, 'geneformer_104m.pt'),  # 768-d
    'state_learned': os.path.join(GENE_EMB_PT_DIR, 'state_learned.pt'),  # 2048-d
    'state_raw':     os.path.join(GENE_EMB_PT_DIR, 'state_raw.pt'),      # 5120-d
    'tahoe_70m':     os.path.join(GENE_EMB_PT_DIR, 'tahoe_70m.pt'),      # 512-d
    'tahoe_1b':      os.path.join(GENE_EMB_PT_DIR, 'tahoe_1b.pt'),       # 2048-d
    'scgpt':         os.path.join(GENE_EMB_PT_DIR, 'scgpt.pt'),          # 512-d
}

# Base batch size per embedding. 128 is the `main` value at 512-d; wider tables scale
# the activations (gp_latent_size = hidden_size), so the batch shrinks to compensate.
# Matches the Tahoe gene-embedding runs (geneformer 128 / state_learned 64).
GENE_EMB_BATCH_SIZE = {
    'geneformer':    128,
    # 768-d is only 1.5x the 512-d tables, so it starts at the full 128 (untested on Zhu).
    # Drop to 96 or 64 if it OOMs.
    'geneformer_104m': 128,
    'tahoe_70m':     128,
    'scgpt':         128,
    'state_learned': 64,
    'tahoe_1b':      64,
    'state_raw':     16,
}

# Ablation runs actually trained (drives the eval model registry below).
GENE_EMB_RUNS = ['state_learned']


# ──────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────

def get_tokenized_dir() -> str:
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_dataset')


def get_input_h5ad_dir() -> str:
    return os.path.join(ROOT_DIR, 'data', 'processed', 'input_h5ad')


def get_run_dir(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}')


def get_base_model_dir(run: str, seed: int) -> str:
    return os.path.join(get_run_dir(run, seed), 'output_base')


def get_global_model_dir(run: str, seed: int) -> str:
    return os.path.join(get_run_dir(run, seed), 'output_global')


def get_model_dir(run: str, seed: int) -> str:
    """Model/output dir for a run, honoring its 'model_type' (default 'Global')."""
    model_type = TRAINING_RUNS[run].get('model_type', 'Global')
    if model_type == 'Base':
        return get_base_model_dir(run, seed)
    return get_global_model_dir(run, seed)


def get_gene_emb_run_dir(emb_name: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs_gene_emb', emb_name, f'seed_{seed}')


def get_gene_emb_base_dir(emb_name: str, seed: int) -> str:
    """Base-model output dir for a gene-embedding ablation run (Base only, no Global)."""
    return os.path.join(get_gene_emb_run_dir(emb_name, seed), 'output_base')


def get_eval_dir(eval_type: str, model: str) -> str:
    return os.path.join(ROOT_DIR, 'evaluations', eval_type, model)


# ──────────────────────────────────────────────
# Model registry for (model-agnostic) evaluation
# ──────────────────────────────────────────────
# scFM gpMean baselines (AverageNonZero over each GP's genes). Their embeddings live in
# runs/{model}/embeddings and are produced by baselines/gpmean/ (geneformer via
# run_baseline.py; scgpt_gp/state_gp/tahoe_from_tuto via the custom extractors).

# 'geneformer' is the arm whose input dataset was tokenized by tripso's GPTokenizer
# (rank encoding filtered down to gpdb-or-HVG genes -- not Geneformer's tokenization).
# 'geneformer_gp' is the same checkpoint over the NATIVE full-transcriptome rank encoding,
# from shared/scfm_wrappers/geneformer_gp_cell_embeddings.py. Both are kept so the difference
# stays measurable; geneformer_gp is the primary Geneformer baseline.
BASELINE_MODELS = ['geneformer', 'geneformer_gp', 'scgpt_gp', 'state_gp', 'tahoe_from_tuto']
ALL_MODELS = ['tripso'] + BASELINE_MODELS

# Gene-embedding ablation runs, as evaluation model keys: 'tripso_{emb_name}'.
# Kept out of ALL_MODELS (the default model set); pass them
# explicitly, e.g. `--models tripso tripso_state_learned`.
GENE_EMB_MODELS = [f'tripso_{emb}' for emb in GENE_EMB_RUNS]
ALL_MODELS_WITH_GENE_EMB = ALL_MODELS + GENE_EMB_MODELS


def get_emb_dir(model: str, seed: int = 0) -> str:
    """Resolve the embeddings directory for a model (train/val/test subdirs inside)."""
    if model in ('tripso', 'main'):
        return os.path.join(get_global_model_dir('main', seed), 'embeddings')
    if model.startswith('tripso_'):
        # Gene-embedding ablation: Base only, so point straight at output_base.
        return os.path.join(
            get_gene_emb_base_dir(model[len('tripso_'):], seed), 'embeddings'
        )
    return os.path.join(ROOT_DIR, 'runs', model, 'embeddings')
