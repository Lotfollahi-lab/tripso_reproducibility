"""(d) Link between (gene, GP) importance and differential expression.

Reuses scripts/plots/plot_importance_vs_deg.py, restricted to the two scenarios
of interest:
    gata1_early_vs_late_ery  (Erythroid, GP_GATA1)
    hoxa9_hsc_vs_myeloid     (HSC/MPP,   GP_HOXA9)

x = Δ gene importance (query − ref), averaged over main seeds 0/1/2;
y = pseudobulk DESeq2 log2FoldChange (query vs ref); one point per shared gene,
annotated with Pearson r.

Runs in the tripso venv (imports calculate_gene_significance via the reused module).

Output: output_plots/d_importance_vs_deg_{scenario}.pdf
        output_plots/d_importance_vs_deg.pdf   (combined 1×2 panel)
"""

import os
import sys
import textwrap

import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from _plot_common import ROOT_DIR, GP_BASE_COLORS, savefig

# Reuse the analysis helper from the canonical script.
sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts', 'plots'))
import plot_importance_vs_deg as ivd  # noqa: E402

SCENARIOS = ['gata1_early_vs_late_ery', 'hoxa9_hsc_vs_myeloid']

# Compact panels: the figure is meant to be shrunk in the final layout, so the
# per-panel box is small while text/markers are scaled up to survive it.
PANEL_W = 3.4
PANEL_H = 3.4
FS_TITLE = 11
FS_LABEL = 12
FS_TICK = 11
PT_SIZE = 34
TITLE_WRAP = 30    # chars; keeps the title inside the narrow panel


def panel_title(sc, r, p, n):
    """'GP_X: query vs ref' (wrapped) + a compact stats line."""
    q, rf = '+'.join(sc['query']), '+'.join(sc['ref'])
    head = textwrap.fill(f'{sc["gp"]}: {q} vs {rf}', TITLE_WRAP)
    return f'{head}\nr = {r:.2f}, p = {p:.1e}, n = {n}'


def scatter(ax, df, name):
    """Scatter of Δ importance vs log2FC, dots coloured by the scenario's GP
    to match the panel-(a) scheme (GATA1 -> darkred, HOXA9 -> steelblue)."""
    sc = ivd.SCENARIOS[name]
    color = GP_BASE_COLORS.get(sc['gp'], '#2b6cb0')
    r, p = pearsonr(df['importance_diff'], df['lfc'])
    ax.scatter(df['importance_diff'], df['lfc'], s=PT_SIZE, alpha=0.7,
               edgecolor='none', color=color)
    ax.axhline(0, color='grey', lw=0.8, ls='--')
    ax.axvline(0, color='grey', lw=0.8, ls='--')
    ax.set_xlabel('Δ gene importance (query − ref)', fontsize=FS_LABEL)
    ax.set_ylabel('log2 fold-change (query vs ref)', fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(panel_title(sc, r, p, len(df)), fontsize=FS_TITLE)
    return r, p


def main():
    tables = {}
    for name in SCENARIOS:
        print(f'=== {name} ===')
        try:
            df = ivd.build_table(name)
        except Exception as e:  # noqa: BLE001
            print(f'  [skip] {e}')
            df = None
        if df is None:
            continue
        tables[name] = df
        fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
        scatter(ax, df, name)
        fig.tight_layout()
        savefig(fig, f'd_importance_vs_deg_{name}.pdf')
        plt.close(fig)

    if not tables:
        print('No scenarios had complete results; nothing plotted.')
        return

    done = list(tables.keys())
    fig, axes = plt.subplots(1, len(done),
                             figsize=(PANEL_W * len(done), PANEL_H),
                             squeeze=False)
    for ax, name in zip(axes[0], done):
        scatter(ax, tables[name], name)
    fig.tight_layout()
    savefig(fig, 'd_importance_vs_deg.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
