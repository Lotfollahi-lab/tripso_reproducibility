"""Shared style + data loaders for the Zeng ablation figures.

All figures are saved as PDF with pdf.fonttype = 42 (editable text in Illustrator
/ Inkscape). Every plotting script imports from here so colours, the (GP, class)
evaluation combos, and the F1 loader stay consistent across panels a–h.
"""

import json
import os
import sys

import matplotlib

matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType -> editable text in PDF
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['svg.fonttype'] = 'none'

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))     # .../output_plots
ROOT_DIR = os.path.dirname(HERE)                        # .../10_ablation_zeng
OUT_DIR = HERE                                          # save PDFs here
sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts'))

from config import get_eval_dir, get_gp_genes  # noqa: E402  (config.ROOT_DIR == ROOT_DIR)

# ── Per-GP base colours (the DARKEST anchor; lighter shades are derived) ─────
GP_BASE_COLORS = {
    'GP_GATA1': '#8B0000',   # darkred
    'GP_TAL1':  '#87CEFA',   # lightskyblue
    'GP_HOXA9': '#4682B4',   # steelblue
    'GP_MEIS1': '#008080',   # teal
    # Hybrid-GP figures (q, r). IKZF1 = lymphoid; navy matches the IKZF1 colour
    # of the 10.2 Pro-B / cardiac figures. RUNX1 is pan-haematopoietic, so it
    # gets amber, which sits apart from the red (erythroid) and blue (HSC, lymphoid) families.
    'GP_IKZF1': '#1F4E9C',   # navy
    'GP_RUNX1': '#D4880F',   # amber
}

# Lineage (cell-type) colours, tied to the GP that marks each lineage.
LINEAGE_COLORS = {
    'Early Erythroid': GP_BASE_COLORS['GP_GATA1'],
    'HSC MPP':         GP_BASE_COLORS['GP_HOXA9'],
    'Pro-B':           GP_BASE_COLORS['GP_IKZF1'],
}

# ── (GP, cell-type, short class label) evaluation combos shared by a / b / c ─
# GATA1 -> Early & Late Erythroid;  TAL1 / HOXA9 / MEIS1 -> HSC MPP.
COMBOS = [
    ('GP_GATA1', 'Early Erythroid', 'Early Ery'),
    ('GP_GATA1', 'Late Erythroid',  'Late Ery'),
    ('GP_TAL1',  'HSC MPP',         'HSC/MPP'),
    ('GP_HOXA9', 'HSC MPP',         'HSC/MPP'),
    ('GP_MEIS1', 'HSC MPP',         'HSC/MPP'),
]


def gp_short(gp: str) -> str:
    """'GP_GATA1' -> 'GATA1'."""
    return gp.replace('GP_', '')


def n_genes(gp: str) -> int:
    """Number of member genes in a GP (from the gpdb CSV)."""
    return len(get_gp_genes(gp))


_HVG_GENES = None


def hvg_genes() -> set:
    """Set of highly-variable gene symbols (var['HVG_intersect3000']) from zeng.h5ad.

    Read once (via h5py, index-only) and cached; matches the HVG set used to
    build the 'main' tokenized vocab (scripts/02_train.py).
    """
    global _HVG_GENES
    if _HVG_GENES is None:
        import h5py
        from config import DATA_PATH
        with h5py.File(DATA_PATH, 'r') as fh:
            names = [n.decode() if isinstance(n, bytes) else n
                     for n in fh['var']['gene_symbols'][:]]
            mask = fh['var']['HVG_intersect3000'][:]
        _HVG_GENES = {n for n, m in zip(names, mask) if m}
    return _HVG_GENES


def n_genes_in_hvg(gp: str) -> int:
    """Number of a GP's member genes that are also highly-variable."""
    hvg = hvg_genes()
    return sum(1 for g in get_gp_genes(gp) if g in hvg)


def lighten(color, frac: float):
    """Blend `color` toward white. frac=0 -> unchanged, frac=1 -> white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)


def shade_gradient(base, n: int, max_light: float = 0.72):
    """`n` shades of `base` ordered lightest (index 0) -> darkest=base (index n-1)."""
    if n <= 1:
        return [to_rgb(base)]
    fracs = np.linspace(max_light, 0.0, n)
    return [lighten(base, f) for f in fracs]


# ── F1 loader ────────────────────────────────────────────────────────────────
def load_f1(run: str, seed: int, gp: str, cell_type: str):
    """per-class F1 for one (run, seed, GP, cell-type), or None if missing."""
    path = os.path.join(get_eval_dir('linear_probing', run, seed), gp, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)['per_class_f1'].get(cell_type)


def scatter_seeds(ax, xpos: float, values, color, rng, jitter=0.06, s=26):
    """Overlay per-seed dots on a bar centred at xpos."""
    values = [v for v in values if v is not None]
    if not values:
        return
    dx = rng.uniform(-jitter, jitter, size=len(values))
    ax.scatter([xpos + d for d in dx], values, color=color, s=s, zorder=6,
               edgecolors='white', linewidths=0.5)


def savefig(fig, name: str):
    """Save `fig` as a tight PDF in output_plots/ and report the path."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved -> {path}')
    return path
