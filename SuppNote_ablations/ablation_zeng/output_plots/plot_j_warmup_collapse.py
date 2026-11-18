"""(j) Warmup ablation: training-loss collapse without warmup.

Overall Base training loss (train/loss_epoch) vs epoch for the 5-GP model trained
75 epochs WITH warmup (5gp_warmup75) and WITHOUT warmup (5gp_nowarmup75). The
no-warmup run is expected to diverge/collapse while the warmup run converges.

Reads: runs/{run}/seed_0/output_base/training_metrics_full.csv, falling back to
training_metrics.csv. Prefer the _full file: tripso writes training_metrics.csv
from wandb's 500-row *sampled* history, which leaves only 11 of 60 (warmup) and
11 of 75 (no-warmup) epochs -- the gaps hide the epoch-10 discontinuity below.
Regenerate the full files with:
    python scripts/refetch_efficiency_metrics.py --set warmup

Caveat on interpreting the curve: `train/loss_epoch` changes definition at the
warmup boundary. The GP masking losses are only added once
`current_epoch >= warmup` (tripso Trainers/trainer.py), so for 5gp_warmup75
epochs 0-9 log the gene-masking term alone (~6.3 -> 4.0) and epoch 10 jumps to
17.3 as the five GP terms switch on. The two curves are only comparable from
epoch 10 onward; the dashed line marks that boundary.

Output: output_plots/j_warmup_collapse.pdf
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from _plot_common import savefig
from config import get_base_model_dir

SEED = 0
LOSS_COL = 'train/loss_epoch'
EPOCH_COL = 'epoch'
WARMUP_EPOCHS = 10        # config.RUNS['5gp_warmup75']['warmup']

# (run, label, color)
CURVES = [
    ('5gp_warmup75',   'With warmup',    '#4682B4'),   # steelblue
    ('5gp_nowarmup75', 'Without warmup', '#C0392B'),   # firebrick (collapse)
]


def _metrics_csv(run):
    """Full (unsampled) history if it has been fetched, else the sampled CSV."""
    base = get_base_model_dir(run, SEED)
    full = os.path.join(base, 'training_metrics_full.csv')
    if os.path.exists(full):
        return full
    sampled = os.path.join(base, 'training_metrics.csv')
    print(f'[warn] {run}: no training_metrics_full.csv, using sampled history '
          f'(epochs will be missing) — see module docstring')
    return sampled


def load_loss_curve(run):
    csv = _metrics_csv(run)
    if not os.path.exists(csv):
        print(f'[skip] {csv} not found')
        return None
    df = pd.read_csv(csv)
    if LOSS_COL not in df.columns or EPOCH_COL not in df.columns:
        print(f'[skip] {run}: missing "{LOSS_COL}"/"{EPOCH_COL}"')
        return None
    df = df.dropna(subset=[LOSS_COL, EPOCH_COL])
    if df.empty:
        return None
    # One value per epoch (last logged train/loss_epoch within each epoch).
    df[EPOCH_COL] = df[EPOCH_COL].astype(int)
    per_epoch = df.groupby(EPOCH_COL)[LOSS_COL].last().sort_index()
    return per_epoch


def main():
    # Small canvas, large type: this panel is reproduced at a small size, so the
    # text has to survive the shrink. Keep FS_* in step if the figsize changes.
    FS_LABEL, FS_TICK, FS_LEGEND, FS_NOTE = 12, 11, 10.5, 9
    fig, ax = plt.subplots(figsize=(4.6, 3.5))

    plotted = False
    for run, label, color in CURVES:
        curve = load_loss_curve(run)
        if curve is None:
            continue
        # Markers only when the curve is sparse enough for them to read.
        ms = 3 if len(curve) <= 30 else 0
        ax.plot(curve.index.values, curve.values, marker='o', ms=ms, lw=2.0,
                color=color, label=f'{label} ({len(curve)} ep)')
        print(f'{run}: {len(curve)} epochs, '
              f'loss {curve.iloc[0]:.2f} -> {curve.iloc[-1]:.2f}')
        plotted = True

    if not plotted:
        print('No loss curves available yet — train the runs first.')
        return

    # The warmup run's loss excludes the GP terms before this epoch, so the two
    # curves are only comparable to the right of the line.
    ax.axvline(WARMUP_EPOCHS, color='0.45', ls='--', lw=1.2, zorder=1)
    # Annotation low and legend high: the curves leave the lower-middle and the
    # upper-right of the axes empty, and the two labels collide otherwise.
    ax.annotate(f'warmup ends (ep {WARMUP_EPOCHS}):\nGP losses switch on',
                xy=(WARMUP_EPOCHS, 0.20), xycoords=('data', 'axes fraction'),
                xytext=(5, 0), textcoords='offset points',
                fontsize=FS_NOTE, color='0.3', va='center', ha='left')

    # Factual title only: these curves do not show warmup stabilising Base
    # training. The no-warmup run ends lower on every loss term, and it is the
    # warmup run that stalls (its LR is floored to the 1e-6 minimum at epoch 15
    # by ReduceLROnPlateau, because the epoch-10 jump leaves the scheduler's
    # `best` at the warmup-only value, and EarlyStopping then halts it at 60 of
    # 75 epochs).
    ax.set_title('Base training loss (5-GP model)', fontsize=FS_LABEL)
    ax.set_xlabel('Epoch', fontsize=FS_LABEL)
    ax.set_ylabel('Training loss (overall)', fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.legend(frameon=False, fontsize=FS_LEGEND, loc='upper right',
              handlelength=1.4, borderaxespad=0.2)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'j_warmup_collapse.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
