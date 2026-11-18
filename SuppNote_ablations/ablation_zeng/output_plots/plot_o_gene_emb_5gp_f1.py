"""(o) Full-dim gene-embedding grid, 5 GP: cell-state F1.

Grouped bars in the style of (a): the five (GP, cell-type) combos on the
x-axis, one bar per arm. Each arm is Base-only, 5 GP, seed 0, so bars are single
values (no per-seed dots).

Arms: {Geneformer 512, Tahoe-x1 70M 512, STATE 2048} x {frozen, trainable}, each
with gp_latent_size == the table's native dim (full dim, no projection), plus the
'5gp' reference (Geneformer, gp_latent_size 256, frozen).

Frozen/trainable are drawn as solid / tinted-and-hatched fill of the same
embedding colour so each pair reads together. The 'ref' arm is Geneformer too,
so it takes the Okabe-Ito sky blue rather than a neutral grey: the three
Geneformer bars then read as one family (sky -> deep blue -> pale hatched).

NOT comparable to 38-GP runs on the 'main' vocab at gp_latent_size 256 --
different training set and different latent width.

Reads: evaluations/linear_probing/{run}/seed_0/{gp}/metrics.json
Output: output_plots/o_gene_emb_5gp_f1.pdf
        output_plots/o_gene_emb_5gp_f1.csv  -- the plotted F1s at full precision,
        one row per bar group.
"""

import csv
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from _plot_common import COMBOS, OUT_DIR, gp_short, load_f1, savefig
from config import EMB5_ARMS, EMB5_REFERENCE, EMB5_SEED

# Okabe-Ito, one hue per embedding family. Validated all-pairs on a light
# surface: worst CVD dE 11.4 (protan) / 8.6 (tritan), worst normal-vision dE
# 18.4 -- all clear of the >=8 / >=15 floors.
EMB_COLORS = {
    'Geneformer':   '#0072B2',   # blue
    'Tahoe-x1 70M': '#E69F00',   # orange
    'STATE':        '#009E73',   # bluish green
}
# The ref arm is Geneformer at 256d, so it stays in the blue family (Okabe-Ito
# sky blue) instead of reading as a separate grey method.
REF_COLOR = '#56B4E9'
HATCH = '//'
TINT = 0.30      # trainable fill = colour at 30% strength over white

matplotlib.rcParams['hatch.linewidth'] = 0.8


def tint(color, frac=TINT):
    """`color` blended `frac` of the way from white -- the trainable fill."""
    return tuple(1 - (1 - v) * frac for v in to_rgb(color))


def build_bars():
    """(run, seed, legend label, facecolor, hatch, edgecolor) in display order.

    Frozen bars are a solid family colour with a white separator edge; trainable
    bars are a pale tint of the same colour with the hatch drawn in the colour
    itself, which reads far cleaner in print than white hatch on a saturated
    fill.
    """
    ref_run, ref_seed = EMB5_REFERENCE
    bars = [(ref_run, ref_seed, 'Geneformer 256d frozen (ref)',
             REF_COLOR, None, 'white')]
    for run, label, dim, frozen in EMB5_ARMS:
        color = EMB_COLORS[label]
        bars.append((
            run, EMB5_SEED,
            f"{label} {dim}d {'frozen' if frozen else 'trainable'}",
            color if frozen else tint(color),
            None if frozen else HATCH,
            'white' if frozen else color,
        ))
    return bars


def main():
    bars = build_bars()
    x = np.arange(len(COMBOS))
    group_w = 0.88
    bar_w = group_w / len(bars)

    fig, ax = plt.subplots(figsize=(12, 5))

    any_data = False
    missing = []
    rows = []
    for j, (run, seed, label, face, hatch, edge) in enumerate(bars):
        got = False
        row = {'run': run, 'seed': seed, 'arm': label}
        for i, (gp, ct, _short) in enumerate(COMBOS):
            val = load_f1(run, seed, gp, ct)
            row[f'{gp_short(gp)}_{ct}'] = val
            if val is None:
                continue
            any_data = got = True
            xpos = x[i] - group_w / 2 + bar_w * (j + 0.5)
            ax.bar(xpos, val, bar_w, facecolor=face, hatch=hatch,
                   edgecolor=edge, linewidth=0.4 if hatch is None else 0.8)
        rows.append(row)
        if not got:
            missing.append(run)

    if not any_data:
        print('No F1 data yet -- train + evaluate the emb5_* arms first '
              '(bash job_scripts/submit_emb5_grid.sh).')
        return
    if missing:
        print(f'No F1 yet for: {", ".join(missing)}')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{gp_short(gp)}\n{short}' for gp, _ct, short in COMBOS],
                       fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Linear-probing F1 score')
    ax.set_title('Gene-embedding lookup table at full dim, frozen vs trainable\n'
                 '(5 GP, Base model, seed 0)', fontsize=11)

    legend = [Patch(facecolor=f, hatch=h, edgecolor=e, label=lab)
              for _r, _s, lab, f, h, e in bars]
    ax.legend(handles=legend, fontsize=8, loc='center left',
              bbox_to_anchor=(1.01, 0.5), frameon=False, title='Arm')
    ax.spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'o_gene_emb_5gp_f1.pdf')
    plt.close(fig)

    # The plotted numbers, one row per bar group, at full precision -- so a
    # value can be quoted without re-deriving it from the figure.
    csv_path = os.path.join(OUT_DIR, 'o_gene_emb_5gp_f1.csv')
    cols = ['run', 'seed', 'arm'] + [f'{gp_short(gp)}_{ct}' for gp, ct, _s in COMBOS]
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved -> {csv_path}')


if __name__ == '__main__':
    main()
