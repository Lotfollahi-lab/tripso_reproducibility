"""(p) WARMUP ABLATION, DOWNSTREAM F1.

Grouped bars in the style of (a)/(o): the five (GP, cell-type) combos on the
x-axis, four bars per combo forming an (epoch budget x warmup) 2x2. All arms are
5-GP, Base-only, seed 0, 2 GPU, and share the same 80/10/10 split, so warmup and
epoch budget are the only differences.

Encoding, so the 2x2 reads without the legend:
  * hue        = the combo's GP colour (GP_BASE_COLORS), as in (a)/(b)
  * shade      = warmup 10 darker / no warmup lighter
  * fill style = 20 epochs solid / long budget outline only

Arms:
  5gp_2gpu        20 ep, warmup 10   solid, dark
  5gp_nowarmup20  20 ep, no warmup   solid, light
  5gp_warmup75    60 ep, warmup 10   outline, dark   (early-stopped at 60 of 75)
  5gp_nowarmup75  75 ep, no warmup   outline, light

Bars are the measured per-class F1, single run per bar -- no error bars. The
bootstrap 95% CIs are in the companion CSV. The paired-difference view with
intervals is the exploratory figure evaluations/plots/warmup_downstream_f1.pdf.

Deliberately EXCLUDED: the ' 5gp' default reference (evaluations/linear_probing/
5gp), which is 4 GPU with a Global stage on top -- it differs from these arms in
two ways at once, and the shade/fill encoding above has no slot for it. See
evaluations/plots/warmup_downstream_f1.pdf for the exploratory version that
includes it.

Relation to (j): j_warmup_collapse.pdf shows the training curves, but
`train/loss_epoch` changes definition at the warmup boundary (the GP masking
terms are only added once current_epoch >= warmup), so the arms are not
comparable there before epoch 10. This panel is the warmup-agnostic measurement.

Reads: evaluations/linear_probing_warmup/{run}/seed_0/{gp}/metrics.json
       (written by scripts/probe_warmup_arms.py, which is verified bitwise
       against scripts/05_linear_probing.py by scripts/check_probe_vs_published.py)
Output: output_plots/p_warmup_downstream_f1.pdf
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from _plot_common import COMBOS, GP_BASE_COLORS, gp_short, lighten, savefig
from config import get_eval_dir

SEED = 0
EVAL_TYPE = 'linear_probing_warmup'
LIGHT_FRAC = 0.42       # how much lighter the no-warmup arms are drawn

# (run, legend label, warmup?, filled)
ARMS = [
    ('5gp_2gpu',       '20 ep, warmup',                  True,  True),
    ('5gp_nowarmup20', '20 ep, no warmup',               False, True),
    ('5gp_warmup75',   '60 ep, warmup (early-stopped)',  True,  False),
    ('5gp_nowarmup75', '75 ep, no warmup',               False, False),
]


def arm_shades(gp):
    """(warmup_colour, nowarmup_colour) for a GP.

    Warmup is the GP's canonical GP_BASE_COLORS hue as-is; no-warmup is that hue
    lightened, the same idiom as (a)/(b) via _plot_common.lighten. Nothing is
    drawn darker than the palette default, so the bars stay within the canonical
    palette.
    Trade-off: GP_TAL1 is already pale (lightskyblue), so its pair has the least
    shade contrast; the solid/outline distinction still separates the budgets.
    """
    base = GP_BASE_COLORS[gp]
    return to_rgb(base), lighten(base, LIGHT_FRAC)


def load_f1_ci(run, gp, cell_type):
    """(f1, ci_lo, ci_hi) from the warmup eval tree, or None if absent.

    _plot_common.load_f1 hardcodes eval_type='linear_probing' and returns no CI,
    so this panel needs its own loader. The CIs are not drawn (see main) but
    are read, so they can be written to the companion CSV.
    """
    path = os.path.join(get_eval_dir(EVAL_TYPE, run, SEED), gp, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        m = json.load(fh)
    f1 = m['per_class_f1'].get(cell_type)
    if f1 is None:
        return None
    lo, hi = m.get('per_class_f1_ci', {}).get(cell_type, (f1, f1))
    return float(f1), float(lo), float(hi)


def main():
    n = len(ARMS)
    x = np.arange(len(COMBOS))
    group_w = 0.82
    bar_w = group_w / n

    fig, ax = plt.subplots(figsize=(11, 5))

    # Bars are the measured per-class F1 -- no error bars. The bootstrap CIs are
    # kept in the companion CSV instead: they are narrow enough here that the
    # caps would be unreadable, and the figure's job is the four-way comparison.
    # The paired-difference view with intervals lives in the exploratory figure
    # evaluations/plots/warmup_downstream_f1.pdf.
    missing, rows = [], []
    for i, (gp, ct, short) in enumerate(COMBOS):
        dark, light = arm_shades(gp)
        for j, (run, lbl, is_warmup, filled) in enumerate(ARMS):
            v = load_f1_ci(run, gp, ct)
            xpos = x[i] - group_w / 2 + bar_w * (j + 0.5)
            if v is None:
                missing.append(f'{run}/{gp}/{ct}')
                continue
            f1, lo, hi = v
            color = dark if is_warmup else light
            ax.bar(
                xpos, f1, bar_w,
                facecolor=color if filled else 'none',
                edgecolor='white' if filled else color,
                linewidth=0.6 if filled else 2.0,
                zorder=3,
            )
            rows.append({
                'combo': f'{gp_short(gp)}/{short}', 'gp': gp, 'cell_type': ct,
                'run': run, 'arm_label': lbl, 'warmup': 10 if is_warmup else 0,
                'epoch_budget': '20 ep' if filled else 'long (60/75 ep)',
                'seed': SEED, 'f1': f1,
                'boot_ci_lo': lo, 'boot_ci_hi': hi,
                'bar_x': xpos, 'bar_filled': filled,
            })

    if len(missing) == len(COMBOS) * n:
        print('No probing results found. Run scripts/probe_warmup_arms.py first '
              '(see job_scripts/submit_warmup_downstream_f1.sh).')
        plt.close(fig)
        return
    if missing:
        print(f'[warn] {len(missing)} missing (arm, GP, cell-type) combos left '
              f'blank: {", ".join(missing[:6])}' + (' ...' if len(missing) > 6 else ''))

    ax.set_xticks(x)
    ax.set_xticklabels([f'{gp_short(gp)}\n{short}' for gp, _ct, short in COMBOS],
                       fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')

    ax.set_title('Effect of Base-training warmup on cell-state classification\n'
                 '(5 GP, Base model, seed 0; single run per bar)', fontsize=11)

    # Neutral grey legend mirroring the shade/fill encoding, as in (a)/(b), and
    # placed outside the axes as in (k)/(o) -- the bars reach y=0, so an inside
    # legend lands on top of them.
    g_dark, g_light = '0.15', '0.62'
    legend = [
        Patch(facecolor=(g_dark if is_warmup else g_light) if filled else 'none',
              edgecolor='white' if filled else (g_dark if is_warmup else g_light),
              linewidth=0.6 if filled else 2.0, label=lbl)
        for _run, lbl, is_warmup, filled in ARMS
    ]
    ax.legend(handles=legend, fontsize=8, loc='center left',
              bbox_to_anchor=(1.01, 0.5), frameon=False,
              title='Base-training arm\n(bar hue = GP, as in a/b;\n'
                    'darker = warmup, outline = long run)',
              title_fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    path = savefig(fig, 'p_warmup_downstream_f1.pdf')
    plt.close(fig)

    # Companion CSV of exactly what was drawn, one row per bar, in bar order --
    # for cross-referencing the figure against the source metrics.json files.
    # The bootstrap CIs are carried here even though they are not plotted.
    csv_path = os.path.splitext(path)[0] + '.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'Saved -> {csv_path}  ({len(rows)} bars)')


if __name__ == '__main__':
    main()
