"""Base-model efficiency + global-model Pearson across the GP-count ablation.

For each GP-count configuration, in both the *default* and *lite* model variants,
this script extracts from the WandB run logs:

  1. Base model  : number of parameters (total / trainable) + time per epoch.
  2. Global model: validation Pearson correlation at the end of the last epoch.

Configurations: main (all 38 GPs), 1gp, 5gp, 20gp.

Notes / caveats:
  * Only the DEFAULT configs train a Global model — the lite variants have no
    output_global/, so val Pearson is reported for default configs only.
  * "1gp" is 5 single-TF runs (TAL1, HOXA9, MEIS1, GATA1, IKZF1) — aggregated as
    mean +/- std. main/lite aggregate over 3 seeds; 5gp/20gp are seed 0 only.
  * GPU count differs between variants: default runs used 4 GPUs, lite used 2.
    Raw sec/epoch is therefore NOT directly comparable across variants, so we also
    report GPU-seconds/epoch = sec/epoch * n_gpus for a hardware-normalised metric.

Sources:
  * params        <- wandb_logs/.../files/output.log  (PyTorch-Lightning ModelSummary,
                     rounded to 0.1 M by PL)
  * epoch time    <- output_base/training_metrics_full.csv  (_runtime vs epoch)
  * n_gpus        <- output.log  ("Starting with N processes")
  * val Pearson   <- output_global/training_metrics_full.csv (last-epoch val/pearson)

Both CSV readers prefer training_metrics_full.csv (complete wandb history, from
scripts/refetch_efficiency_metrics.py) and fall back to training_metrics.csv.
The fallback is the 500-row *sampled* history tripso writes, which understates
sec/epoch -- dropped rows lower each epoch's max `_runtime` and the median of
gappy consecutive-epoch differences -- and can omit the final epoch entirely,
making "last-epoch val/pearson" read an earlier epoch. Re-fetch before trusting
these numbers; the script reports how many dirs used which source.

Usage:
    python scripts/plots/plot_ablation_efficiency.py

Outputs:
    evaluations/ablation_efficiency_raw.csv
    evaluations/ablation_efficiency_summary.csv
    evaluations/plots/ablation_efficiency.pdf
    evaluations/plots/ablation_efficiency.png
"""

import glob
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import ROOT_DIR, get_base_model_dir, get_global_model_dir  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────
# Configuration groups
# ──────────────────────────────────────────────────────────────────────────
# Each entry: (config_label, n_gps, variant, [(run, seed), ...])
# variant is 'default' or 'lite'. Lite runs live under runs/lite* and only have
# an output_base (no global model).

_1GP_TFS = ['TAL1', 'HOXA9', 'MEIS1', 'GATA1', 'IKZF1']

CONFIG_GROUPS = [
    # ── default variant (4 GPUs, has base + global) ──
    ('main', 38, 'default', [('main', s) for s in (0, 1, 2)]),
    ('1gp',   1, 'default', [(f'1gp_{tf}', 0) for tf in _1GP_TFS]),
    ('5gp',   5, 'default', [('5gp', 0)]),
    ('20gp', 20, 'default', [('20gp', 0)]),
    # ── lite variant (2 GPUs, base only) ──
    ('main', 38, 'lite', [('lite', s) for s in (0, 1, 2)]),
    ('1gp',   1, 'lite', [(f'lite_1gp_{tf}', 0) for tf in _1GP_TFS]),
    ('5gp',   5, 'lite', [('lite_5gp', 0)]),
    ('20gp', 20, 'lite', [('lite_20gp', 0)]),
    # ── main on 2 GPUs — full sweep at matched 2-GPU hardware, Base
    #    only, for the training-time-vs-#GPs curve compared against lite (2 GPU).
    #    1-GP uses a single representative run (GATA1). ──
    ('1gp',   1, 'default_2gpu', [('1gp_GATA1_2gpu', 0)]),
    ('5gp',   5, 'default_2gpu', [('5gp_2gpu', 0)]),
    ('20gp', 20, 'default_2gpu', [('20gp_2gpu', 0)]),
    ('main', 38, 'default_2gpu', [('main_2gpu', 0)]),
]


def _base_dir(run: str, seed: int) -> str:
    """Base-model output dir. Lite runs (prefixed 'lite') just use output_base
    under their own run dir, which get_base_model_dir already resolves."""
    return get_base_model_dir(run, seed)


# ──────────────────────────────────────────────────────────────────────────
# Extraction helpers
# ──────────────────────────────────────────────────────────────────────────

_UNIT = {'K': 1e-3, 'M': 1.0, 'B': 1e3}  # -> millions

_CSV_SOURCES = {'full': 0, 'sampled': 0}


def _metrics_csv(model_dir: str):
    """training_metrics_full.csv if fetched, else the sampled training_metrics.csv.

    tripso writes training_metrics.csv from wandb's 500-row *sampled* history
    (`run.history()`), so any run logging >500 steps loses rows -- and even short
    runs can lose their FINAL epoch, which matters for both readers below.
    scripts/refetch_efficiency_metrics.py pulls the complete history with
    scan_history() into training_metrics_full.csv; prefer it when present.
    """
    full = os.path.join(model_dir, 'training_metrics_full.csv')
    if os.path.exists(full):
        _CSV_SOURCES['full'] += 1
        return full
    sampled = os.path.join(model_dir, 'training_metrics.csv')
    if os.path.exists(sampled):
        _CSV_SOURCES['sampled'] += 1
        return sampled
    return None


def _find_output_log(base_dir: str) -> str | None:
    hits = glob.glob(os.path.join(base_dir, 'wandb_logs', 'wandb', 'run-*', 'files', 'output.log'))
    return hits[0] if hits else None


def _find_wandb_datastore(base_dir: str) -> str | None:
    hits = glob.glob(os.path.join(base_dir, 'wandb_logs', 'wandb', 'run-*', 'run-*.wandb'))
    return hits[0] if hits else None


def peak_gpu_mem_gb(base_dir: str):
    """Peak GPU memory (GB) used during Base training, read offline from the wandb
    datastore's system stats (`system.gpu.{i}.memoryAllocatedBytes`).

    wandb logs one memoryAllocatedBytes series per device; we take the peak within
    each device (steady-state high-water mark) and then the max across devices —
    i.e. the busiest GPU's footprint. Returns None if the datastore/keys are absent.
    """
    path = _find_wandb_datastore(base_dir)
    if path is None:
        return None
    try:
        import json as _json

        from wandb.sdk.internal.datastore import DataStore
        from wandb.proto import wandb_internal_pb2 as pb
    except Exception:
        return None

    ds = DataStore()
    try:
        ds.open_for_scan(path)
    except Exception:
        return None

    per_device_peak = {}   # key -> max bytes
    while True:
        try:
            raw = ds.scan_data()
        except Exception:
            break
        if raw is None:
            break
        rec = pb.Record()
        try:
            rec.ParseFromString(raw)
        except Exception:
            continue
        if rec.WhichOneof('record_type') != 'stats':
            continue
        for item in rec.stats.item:
            if not item.key.endswith('memoryAllocatedBytes'):
                continue
            try:
                v = float(_json.loads(item.value_json))
            except Exception:
                continue
            cur = per_device_peak.get(item.key)
            if cur is None or v > cur:
                per_device_peak[item.key] = v

    if not per_device_peak:
        return None
    return max(per_device_peak.values()) / 1e9


def parse_params(base_dir: str):
    """Return (total_params_M, trainable_params_M) from the PL ModelSummary."""
    log = _find_output_log(base_dir)
    if log is None:
        return None, None
    with open(log) as fh:
        text = fh.read()

    def _grab(kind):
        m = re.search(r'([\d.]+)\s*([KMB])\s+' + kind + r'\s+params', text)
        if not m:
            return None
        return float(m.group(1)) * _UNIT[m.group(2)]

    return _grab('Total'), _grab('Trainable')


def parse_n_gpus(base_dir: str):
    """Actual number of devices used, from 'Starting with N processes'."""
    log = _find_output_log(base_dir)
    if log is None:
        return None
    with open(log) as fh:
        m = re.search(r'Starting with (\d+) processes', fh.read())
    return int(m.group(1)) if m else None


def epoch_seconds(base_dir: str):
    """Median steady-state seconds per epoch + number of epochs.

    Uses the max _runtime within each epoch as its boundary timestamp, then takes
    the median of consecutive-epoch differences (excludes one-time setup, which is
    folded into epoch 0's runtime)."""
    csv = _metrics_csv(base_dir)
    if csv is None:
        return None, None
    df = pd.read_csv(csv)
    if 'epoch' not in df.columns or '_runtime' not in df.columns:
        return None, None
    df = df.dropna(subset=['epoch', '_runtime'])
    if df.empty:
        return None, None
    df['epoch'] = df['epoch'].astype(int)
    boundary = df.groupby('epoch')['_runtime'].max().sort_index()
    n_epochs = int(boundary.index.max()) + 1
    if len(boundary) < 2:
        # fall back to total runtime / n_epochs
        return float(boundary.iloc[-1]) / max(n_epochs, 1), n_epochs
    diffs = boundary.diff().dropna()
    return float(np.median(diffs.values)), n_epochs


def _find_pearson_col(df: pd.DataFrame):
    for col in df.columns:
        c = col.lower()
        if 'pearson' in c and ('val' in c or 'valid' in c):
            return col
    for col in df.columns:
        if 'pearson' in col.lower():
            return col
    return None


def last_pearson(global_dir: str):
    """Last non-null validation Pearson (end of last epoch)."""
    csv = _metrics_csv(global_dir)
    if csv is None:
        return None
    df = pd.read_csv(csv)
    col = _find_pearson_col(df)
    if col is None:
        return None
    vals = df[col].dropna()
    return float(vals.iloc[-1]) if len(vals) else None


# ──────────────────────────────────────────────────────────────────────────
# Extract
# ──────────────────────────────────────────────────────────────────────────

records = []
for label, n_gps, variant, runs in CONFIG_GROUPS:
    for run, seed in runs:
        base_dir = _base_dir(run, seed)
        total_M, train_M = parse_params(base_dir)
        n_gpu = parse_n_gpus(base_dir)
        sec_ep, n_ep = epoch_seconds(base_dir)
        gpu_sec_ep = sec_ep * n_gpu if (sec_ep is not None and n_gpu) else None
        peak_mem = peak_gpu_mem_gb(base_dir)

        # Global model only exists for the default variant.
        pearson = None
        if variant == 'default':
            pearson = last_pearson(get_global_model_dir(run, seed))

        records.append({
            'config': label,
            'variant': variant,
            'n_gps': n_gps,
            'run': run,
            'seed': seed,
            'total_params_M': total_M,
            'trainable_params_M': train_M,
            'sec_per_epoch': sec_ep,
            'n_gpus': n_gpu,
            'gpu_sec_per_epoch': gpu_sec_ep,
            'peak_gpu_mem_GB': peak_mem,
            'n_epochs': n_ep,
            'val_pearson': pearson,
        })

raw = pd.DataFrame(records)

# ── log raw ──
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
print('\n' + '=' * 90)
print(f'CSV SOURCE: {_CSV_SOURCES["full"]} dirs used training_metrics_full.csv '
      f'(complete history), {_CSV_SOURCES["sampled"]} used the 500-row sampled '
      f'training_metrics.csv')
if _CSV_SOURCES['sampled']:
    print('  -> run: python scripts/refetch_efficiency_metrics.py --set efficiency')
print('=' * 90)
print('RAW PER-RUN METRICS')
print('=' * 90)
print(raw.to_string(index=False, float_format=lambda x: f'{x:.3f}'))

out_dir = os.path.join(ROOT_DIR, 'evaluations')
os.makedirs(out_dir, exist_ok=True)
raw_path = os.path.join(out_dir, 'ablation_efficiency_raw.csv')
raw.to_csv(raw_path, index=False)
print(f'\nSaved raw -> {raw_path}')

# ──────────────────────────────────────────────────────────────────────────
# Aggregate (mean +/- std over seeds / 1gp TF variants)
# ──────────────────────────────────────────────────────────────────────────

agg = (
    raw.groupby(['config', 'variant', 'n_gps'])
    .agg(
        n_runs=('run', 'count'),
        n_gpus=('n_gpus', 'first'),
        total_params_M_mean=('total_params_M', 'mean'),
        total_params_M_std=('total_params_M', 'std'),
        trainable_params_M_mean=('trainable_params_M', 'mean'),
        sec_per_epoch_mean=('sec_per_epoch', 'mean'),
        sec_per_epoch_std=('sec_per_epoch', 'std'),
        gpu_sec_per_epoch_mean=('gpu_sec_per_epoch', 'mean'),
        gpu_sec_per_epoch_std=('gpu_sec_per_epoch', 'std'),
        peak_gpu_mem_GB_mean=('peak_gpu_mem_GB', 'mean'),
        peak_gpu_mem_GB_std=('peak_gpu_mem_GB', 'std'),
        val_pearson_mean=('val_pearson', 'mean'),
        val_pearson_std=('val_pearson', 'std'),
    )
    .reset_index()
    .sort_values(['variant', 'n_gps'])
)

print('\n' + '=' * 90)
print('AGGREGATED (mean +/- std over seeds / 1gp TF variants)')
print('=' * 90)
print(agg.to_string(index=False, float_format=lambda x: f'{x:.3f}'))

summary_path = os.path.join(out_dir, 'ablation_efficiency_summary.csv')
agg.to_csv(summary_path, index=False)
print(f'\nSaved summary -> {summary_path}')

# ──────────────────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────────────────

COLORS = {'default': '#4C72B0', 'lite': '#DD8452'}
GPU_COUNT = {'default': 4, 'lite': 2}
XTICKS = [1, 5, 20, 38]


def _series(df, variant, ycol, yerr=None):
    d = df[df['variant'] == variant].sort_values('n_gps')
    y = d[ycol].values
    e = d[yerr].values if yerr else None
    if e is not None:
        e = np.nan_to_num(e, nan=0.0)  # single-sample groups -> std NaN -> 0
    return d['n_gps'].values, y, e


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# Panel A: total params
ax = axes[0]
for variant in ('default', 'lite'):
    x, y, e = _series(agg, variant, 'total_params_M_mean', 'total_params_M_std')
    ax.errorbar(x, y, yerr=e, marker='o', capsize=4, color=COLORS[variant],
                label=f'{variant} ({GPU_COUNT[variant]} GPU)')
ax.set_xlabel('Number of GPs')
ax.set_ylabel('Base model parameters (M)')
ax.set_title('Base model size vs #GPs')
ax.set_xscale('log')
ax.set_xticks(XTICKS)
ax.set_xticklabels(XTICKS)
ax.legend()

# Panel B: GPU-seconds per epoch (hardware-normalised)
ax = axes[1]
for variant in ('default', 'lite'):
    x, y, e = _series(agg, variant, 'gpu_sec_per_epoch_mean', 'gpu_sec_per_epoch_std')
    ax.errorbar(x, y, yerr=e, marker='o', capsize=4, color=COLORS[variant],
                label=f'{variant} ({GPU_COUNT[variant]} GPU)')
ax.set_xlabel('Number of GPs')
ax.set_ylabel('GPU-seconds per epoch\n(sec/epoch x #GPUs)')
ax.set_title('Base training cost per epoch vs #GPs')
ax.set_xscale('log')
ax.set_xticks(XTICKS)
ax.set_xticklabels(XTICKS)
ax.legend()
ax.text(0.02, 0.02,
        'Normalised for GPU count\n(default: 4 GPU, lite: 2 GPU).\nRaw sec/epoch in CSV.',
        transform=ax.transAxes, fontsize=7, va='bottom', ha='left',
        color='0.35')

# Panel C: validation Pearson (default only)
ax = axes[2]
x, y, e = _series(agg, 'default', 'val_pearson_mean', 'val_pearson_std')
ax.errorbar(x, y, yerr=e, marker='o', capsize=4, color=COLORS['default'],
            label='default (global model)')
ax.set_xlabel('Number of GPs')
ax.set_ylabel('Validation Pearson (last epoch)')
ax.set_title('Global model val Pearson vs #GPs')
ax.set_xscale('log')
ax.set_xticks(XTICKS)
ax.set_xticklabels(XTICKS)
ax.legend()
ax.text(0.02, 0.02, 'lite: no global model (N/A)',
        transform=ax.transAxes, fontsize=8, va='bottom', ha='left', color='0.35')

fig.suptitle('GP-count ablation: base-model efficiency & global-model accuracy', y=1.02)
plt.tight_layout()

plot_dir = os.path.join(out_dir, 'plots')
os.makedirs(plot_dir, exist_ok=True)
for ext in ('pdf', 'png'):
    p = os.path.join(plot_dir, f'ablation_efficiency.{ext}')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    print(f'Saved plot -> {p}')
plt.close(fig)
