"""Configuration for the Tripso *Lite* base-model experiment.

Reuses the shared constants and path helpers from the main ablation config
(``scripts/config.py``) so paths, GP lists and tokenized data stay in sync,
and adds only the Lite-specific run definition and output-dir helper.

The Lite model is trained as a *base model only* (``model_type='Lite'``) using
the same ``main`` tokenization variant, seeds and warmup as the ``main`` run,
so its linear-probing / GP-correlation results are directly comparable.
"""

import importlib.util
import os

# Import shared constants + path helpers from the main ablation config.
# Loaded under a distinct module name to avoid colliding with this file, which
# is also named ``config`` (a plain ``from config import`` would re-import this
# partially-initialized module and raise a circular-import error).
_main_config_path = os.path.join(
    os.path.dirname(__file__), '..', 'scripts', 'config.py'
)
_spec = importlib.util.spec_from_file_location('_main_ablation_config', _main_config_path)
_main_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_main_config)

ROOT_DIR = _main_config.ROOT_DIR
GPDB_PATH = _main_config.GPDB_PATH
DATA_PATH = _main_config.DATA_PATH
ALL_GPS = _main_config.ALL_GPS
EVAL_GPS = _main_config.EVAL_GPS
GPS_5 = _main_config.GPS_5
GPS_20 = _main_config.GPS_20
TOKENIZATION_VARIANTS = _main_config.TOKENIZATION_VARIANTS
get_tokenized_dir = _main_config.get_tokenized_dir
get_input_h5ad_dir = _main_config.get_input_h5ad_dir
get_eval_dir = _main_config.get_eval_dir

# ──────────────────────────────────────────────
# Lite run definitions
# ──────────────────────────────────────────────
# Each Lite run trains a base-only Lite model. Runs mirror the corresponding
# entries in the main study's TRAINING_RUNS (same tokenization variant, seeds,
# gp_inputs and warmup) but are namespaced with a 'lite'/'lite_' prefix so their
# outputs never collide with the main runs under runs/ or evaluations/.
#
# The GP-count runs reuse the already-tokenized '1gp_*', '5gp' and '20gp'
# datasets produced for the main study — no re-tokenization is needed.
LITE_RUNS = {
    # Baseline: all 38 GPs, main tokenization, 3 seeds.
    'lite': {'tokenization': 'main', 'seeds': [0, 1, 2], 'gp_inputs': None, 'warmup': 10},

    # Single-GP runs (seed 0 only), mirroring main's 1gp_* runs — one per eval GP.
    'lite_1gp_TAL1':  {'tokenization': '1gp_TAL1',  'seeds': [0], 'gp_inputs': ['GP_TAL1'],  'warmup': 10},
    'lite_1gp_HOXA9': {'tokenization': '1gp_HOXA9', 'seeds': [0], 'gp_inputs': ['GP_HOXA9'], 'warmup': 10},
    'lite_1gp_MEIS1': {'tokenization': '1gp_MEIS1', 'seeds': [0], 'gp_inputs': ['GP_MEIS1'], 'warmup': 10},
    'lite_1gp_GATA1': {'tokenization': '1gp_GATA1', 'seeds': [0], 'gp_inputs': ['GP_GATA1'], 'warmup': 10},
    'lite_1gp_IKZF1': {'tokenization': '1gp_IKZF1', 'seeds': [0], 'gp_inputs': ['GP_IKZF1'], 'warmup': 10},

    # 5-GP and 20-GP runs (seed 0 only), mirroring main's 5gp / 20gp runs.
    'lite_5gp':  {'tokenization': '5gp',  'seeds': [0], 'gp_inputs': GPS_5,  'warmup': 10},
    'lite_20gp': {'tokenization': '20gp', 'seeds': [0], 'gp_inputs': GPS_20, 'warmup': 10},
}

# GP-count runs only (excludes the full-GP baseline) — convenience list for the
# job scripts that launch the 1/5/20-GP sweep.
LITE_GPCOUNT_RUNS = [r for r in LITE_RUNS if r != 'lite']

# Backward-compatible aliases for the full-GP baseline run.
LITE_RUN = LITE_RUNS['lite']
LITE_RUN_NAME = 'lite'


# ──────────────────────────────────────────────
# Path helper
# ──────────────────────────────────────────────

def get_lite_model_dir(run: str, seed: int) -> str:
    """Output dir for a Lite base model (embeddings land in <dir>/embeddings/)."""
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}', 'output_base')
