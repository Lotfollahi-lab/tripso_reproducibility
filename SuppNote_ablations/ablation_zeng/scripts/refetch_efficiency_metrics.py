"""Re-fetch FULL wandb history for selected runs, into training_metrics_full.csv.

Background
----------
tripso writes `training_metrics.csv` with `wandb.Api().run(...).history()`
(tripso/Train/training.py), which returns wandb's **500-row sampled** history --
not the complete log. Any run that logged more than ~500 steps therefore has
rows silently dropped, and epoch-level metrics (logged once per epoch) get
thinned the worst: runs/5gp_warmup75/seed_0/output_base keeps only 11 of its 60
epochs. Even short runs can lose their FINAL epoch, which matters for any
"value at the last epoch" read.

This script pulls the complete history with `scan_history()` (no sampling) and
writes it next to the original as `training_metrics_full.csv`. The existing
`training_metrics.csv` files are never modified.

Target sets
-----------
`--set` selects which figure's runs to fetch (see TARGET_SETS below):

  efficiency : the 34 output dirs read by scripts/plots/plot_ablation_efficiency.py
               -- output_base for every (run, seed) in its CONFIG_GROUPS
               (-> sec/epoch from `_runtime`), plus output_global for the
               'default' variant (-> last-epoch val Pearson). Mirrors that
               script's CONFIG_GROUPS; keep the two in sync.
  warmup     : the 2 base runs read by output_plots/plot_j_warmup_collapse.py
               (-> `train/loss_epoch` vs epoch). Only 11 of 60 and 11 of 75
               epochs survive sampling in their training_metrics.csv.
  all        : everything above.

The wandb run id is recovered locally from the run's own log directory name
(`output_*/wandb_logs/wandb/run-<date>_<time>-<id>/`), so no bookkeeping of ids
is needed. Where a dir holds several run-* dirs (repeated runs), the most recent is
used -- that is the one the original CSV came from -- and a note is printed.

Usage
-----
    source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
    python scripts/refetch_efficiency_metrics.py --set warmup
    python scripts/refetch_efficiency_metrics.py --set all --dry-run
    python scripts/refetch_efficiency_metrics.py --set warmup --force

This is network I/O against the wandb API (small downloads), not compute.
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from config import get_base_model_dir, get_global_model_dir  # noqa: E402

WANDB_PROJECT = 'scGPL'
OUT_NAME = 'training_metrics_full.csv'

# ── Target sets: (run, seed, has_global) ────────────────────────────────────
# has_global is True only where a Global model was trained (the 'default'
# variant of the GP-count ablation); everything else is Base-only.
_1GP_TFS = ['TAL1', 'HOXA9', 'MEIS1', 'GATA1', 'IKZF1']

# Mirrors plot_ablation_efficiency.py's CONFIG_GROUPS.
_EFFICIENCY_RUNS = (
    # default variant (4 GPU, base + global)
    [('main', s, True) for s in (0, 1, 2)]
    + [(f'1gp_{tf}', 0, True) for tf in _1GP_TFS]
    + [('5gp', 0, True), ('20gp', 0, True)]
    # lite variant (2 GPU, base only)
    + [('lite', s, False) for s in (0, 1, 2)]
    + [(f'lite_1gp_{tf}', 0, False) for tf in _1GP_TFS]
    + [('lite_5gp', 0, False), ('lite_20gp', 0, False)]
    # main-on-2-GPU sweep (base only)
    + [('1gp_GATA1_2gpu', 0, False), ('5gp_2gpu', 0, False),
       ('20gp_2gpu', 0, False), ('main_2gpu', 0, False)]
)

# The two Base runs compared in output_plots/plot_j_warmup_collapse.py.
_WARMUP_RUNS = [
    ('5gp_warmup75', 0, False),
    ('5gp_nowarmup75', 0, False),
]

TARGET_SETS = {
    'efficiency': _EFFICIENCY_RUNS,
    'warmup': _WARMUP_RUNS,
    'all': _EFFICIENCY_RUNS + _WARMUP_RUNS,
}


def target_dirs(runs):
    """Every output dir the given runs contribute a training_metrics.csv from."""
    dirs = []
    for run, seed, has_global in runs:
        dirs.append(get_base_model_dir(run, seed))
        if has_global:
            dirs.append(get_global_model_dir(run, seed))
    return dirs


def wandb_run_id(out_dir):
    """Recover the wandb run id from the local log dir name.

    `wandb_logs/wandb/run-<YYYYMMDD>_<HHMMSS>-<id>` -> `<id>`. Returns
    (run_id, n_candidates) or (None, 0).
    """
    cands = glob.glob(os.path.join(out_dir, 'wandb_logs', 'wandb', 'run-*'))
    cands = [c for c in cands if os.path.isdir(c) and not c.endswith('latest-run')]
    if not cands:
        return None, 0
    newest = max(cands, key=os.path.getmtime)
    # split off the 'run-' prefix and the date_time field; the rest is the id
    return os.path.basename(newest).split('-', 2)[2], len(cands)


def epoch_coverage(df):
    """(unique epochs carrying train/loss_epoch, total epochs seen) for a report."""
    if 'epoch' not in df.columns:
        return None
    eps = df['epoch'].dropna()
    if eps.empty:
        return None
    total = int(eps.max()) + 1
    if 'train/loss_epoch' in df.columns:
        seen = df.dropna(subset=['epoch', 'train/loss_epoch'])['epoch'].nunique()
    else:
        seen = eps.nunique()
    return seen, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--set', dest='target_set', default='efficiency',
                    choices=sorted(TARGET_SETS),
                    help="which figure's runs to fetch (default: efficiency)")
    ap.add_argument('--dry-run', action='store_true',
                    help='list target dirs and their run ids, fetch nothing')
    ap.add_argument('--force', action='store_true',
                    help=f're-fetch even if {OUT_NAME} already exists')
    args = ap.parse_args()

    dirs = target_dirs(TARGET_SETS[args.target_set])
    print(f'set "{args.target_set}": {len(dirs)} target output dirs\n')

    if args.dry_run:
        for d in dirs:
            rid, n = wandb_run_id(d)
            note = f'  ({n} run dirs, using newest)' if n > 1 else ''
            print(f'  {"OK " if rid else "NO-ID"}  {rid or "-":48s}  '
                  f'{os.path.relpath(d)}{note}')
        return

    import wandb
    api = wandb.Api()

    done, skipped, failed = [], [], []
    for d in dirs:
        rel = os.path.relpath(d)
        out_path = os.path.join(d, OUT_NAME)
        if os.path.exists(out_path) and not args.force:
            print(f'[skip]  exists          {rel}')
            skipped.append(rel)
            continue

        rid, n_cands = wandb_run_id(d)
        if rid is None:
            print(f'[FAIL]  no wandb log dir {rel}')
            failed.append((rel, 'no wandb_logs/wandb/run-* dir'))
            continue
        if n_cands > 1:
            print(f'[note]  {n_cands} run dirs, using newest ({rid})  {rel}')

        try:
            run = api.run(f'{WANDB_PROJECT}/{rid}')
            full = pd.DataFrame(list(run.scan_history()))
        except Exception as exc:                                  # noqa: BLE001
            print(f'[FAIL]  {type(exc).__name__}: {exc}'[:120] + f'  {rel}')
            failed.append((rel, f'{type(exc).__name__}: {exc}'))
            continue

        if full.empty:
            print(f'[FAIL]  empty history   {rel}')
            failed.append((rel, 'scan_history returned no rows'))
            continue

        # Report what the sampled CSV had lost.
        old_path = os.path.join(d, 'training_metrics.csv')
        old_desc = 'no existing csv'
        if os.path.exists(old_path):
            old = pd.read_csv(old_path)
            oc, nc = epoch_coverage(old), epoch_coverage(full)
            old_desc = f'{len(old)} rows'
            if oc and nc:
                old_desc += f', epochs {oc[0]}/{oc[1]} -> {nc[0]}/{nc[1]}'

        full.to_csv(out_path, index=False)
        print(f'[ok]    {len(full):5d} rows  ({old_desc})  {rel}')
        done.append(rel)

    print(f'\nfetched {len(done)}   skipped {len(skipped)}   failed {len(failed)}')
    if failed:
        print('\nfailures:')
        for rel, why in failed:
            print(f'  {rel}: {why}')
        sys.exit(1)


if __name__ == '__main__':
    main()
