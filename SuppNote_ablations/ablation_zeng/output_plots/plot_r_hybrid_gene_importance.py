"""(r) Gene importance within the hybrid GP_GATA1_RUNX1_IKZF1: top genes by Δ importance.

Two panels, one per cell-state contrast (config.HYBRID_CONTRASTS):
    Early Erythroid vs non-erythroid | Pro-B vs non-lymphoid
Each panel shows the TOP_N hybrid-GP genes with the largest positive Δ importance
(mean_query − mean_ref of the gene→GP cosine similarity), ranked top to bottom.
Bars are coloured by the gene's parent GP. A gene in more than one parent
(GATA1 / RUNX1 / IKZF1) gets a bar striped with the colours of all its parents.
Panel titles are coloured by lineage
(_plot_common.LINEAGE_COLORS), bars by GP (_plot_common.GP_BASE_COLORS).
Stars = BH-adjusted t-test (calculate_gene_significance, genes zero in >90% of
the contrast's cells dropped).

Seed averaging: each seed's train/val/test cosim h5ads are concatenated and indexed
by obs['idx']. Before .X is averaged over seeds 0-2, the script CHECKS:
  - idx is unique within and across splits (no silent de-duplication)
  - every seed has the identical idx set and gene set
  - after re-indexing to seed 0's order, AuthorCellType_Broad agrees per idx
Split membership is NOT checked for equality: gpEval(seed=s) redraws the split
per seed, which is irrelevant here because the splits are pooled (count reported).
It prints how many cells sit at a different row position in each seed before
re-indexing, i.e. what averaging by position would have mixed up.

Runs in the tripso env (calculate_gene_significance); ~3 x 110 MB input, use a
compute node (submit_plots.sh).

Reads:   evaluations/gene_cosim/5gp_hybrid/seed_{0,1,2}/all_cells/*.h5ad
Outputs: output_plots/r_hybrid_gene_importance.pdf
         output_plots/r_hybrid_gene_importance_top.csv    (plotted rows)
         output_plots/r_hybrid_gene_importance_all.csv    (all scored genes, all contrasts)
"""

import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon, Rectangle

from _plot_common import GP_BASE_COLORS, LINEAGE_COLORS, OUT_DIR, ROOT_DIR, lighten, savefig
from config import (
    GPDB_PATH, HYBRID_CONTRASTS, HYBRID_GP, HYBRID_GP_PARENTS, HYBRID_RUN, HYBRID_SEEDS,
    IMPORTANCE_DEG_CELLTYPE_COL, get_eval_dir,
)
from tripso.Evaluate.downstream import calculate_gene_significance

CT_COL = IMPORTANCE_DEG_CELLTYPE_COL
SPLITS = ['train', 'val', 'test']
TOP_N = 10
GENE_THRESHOLD = 0.9
BAR_LIGHTEN = 0.25
STRIPE_PX = 3.0        # stripe width in display pixels (at the figure dpi)

# (contrast key, query label, ref label, lineage key for the title colour)
PANELS = [
    ('ery_vs_nonery',       'Early Erythroid', 'non-erythroid', 'Early Erythroid'),
    ('proB_vs_nonlymphoid', 'Pro-B',           'non-lymphoid',  'Pro-B'),
]


# ── Loading + seed alignment ─────────────────────────────────────────────────
def load_seed(seed: int) -> ad.AnnData:
    """Concatenate one seed's split h5ads, indexed by the unique cell idx."""
    d = os.path.join(get_eval_dir('gene_cosim', HYBRID_RUN, seed), 'all_cells')
    parts = []
    for split in SPLITS:
        a = ad.read_h5ad(os.path.join(d, f'gene_to_{HYBRID_GP}_cosine_similarity_{split}_set.h5ad'))
        a.obs['split'] = split
        parts.append(a)
    adata = ad.concat(parts, join='outer')
    idx = adata.obs['idx'].astype(str).values
    n_dup = pd.Index(idx).duplicated().sum()
    if n_dup:
        raise ValueError(f'seed {seed}: {n_dup} duplicated idx across splits')
    adata.obs_names = idx
    return adata


def load_aligned():
    """Seed-average .X after aligning cells by idx and genes by symbol (with checks)."""
    runs = {s: load_seed(s) for s in HYBRID_SEEDS}
    ref_s = HYBRID_SEEDS[0]
    ref = runs[ref_s]
    cells, genes = ref.obs_names, ref.var_names
    print(f'seed {ref_s}: {ref.n_obs} cells x {ref.n_vars} genes')

    X = np.zeros((len(cells), len(genes)), dtype=np.float64)
    for s, a in runs.items():
        if set(a.obs_names) != set(cells):
            raise ValueError(f'seed {s}: idx set differs from seed {ref_s}')
        if set(a.var_names) != set(genes):
            raise ValueError(f'seed {s}: gene set differs from seed {ref_s}')
        n_moved = int((a.obs_names != cells).sum())
        a = a[cells, genes]
        if not (a.obs[CT_COL].astype(str).values == ref.obs[CT_COL].astype(str).values).all():
            raise ValueError(f'seed {s}: cell-type labels disagree with seed {ref_s} after idx alignment')
        # gpEval(seed=s) re-draws the train/val/test split per seed, so split
        # membership differs across seeds. Harmless here: all splits are pooled.
        n_split = int((a.obs['split'].values != ref.obs['split'].values).sum())
        print(f'seed {s}: idx/gene sets match; {n_moved} cells at a different row position '
              f'before re-indexing; labels agree after alignment; '
              f'{n_split} cells in a different split than seed {ref_s} (splits are pooled)')
        Xa = a.X
        X += Xa.toarray() if hasattr(Xa, 'toarray') else np.asarray(Xa)
    X /= len(runs)
    return ad.AnnData(X=X.astype(np.float32), obs=ref.obs[[CT_COL]].copy(),
                      var=pd.DataFrame(index=genes))


def gene_parents() -> dict:
    """gene -> tuple of parent GPs (GP_ prefix kept) it belongs to, in HYBRID_GP_PARENTS order."""
    gpdb = pd.read_csv(GPDB_PATH)
    sets = {p: set(gpdb[p].dropna()) for p in HYBRID_GP_PARENTS}
    return {g: tuple(p for p in HYBRID_GP_PARENTS if g in sets[p]) for g in set().union(*sets.values())}


def score_contrast(adata, key) -> pd.DataFrame:
    cfg = HYBRID_CONTRASTS[key]
    labels = adata.obs[CT_COL].astype(str)
    sub = adata[labels.isin(cfg['query'] + cfg['ref']).values].copy()
    sub.obs['group'] = np.where(sub.obs[CT_COL].astype(str).isin(cfg['query']), 'query', 'ref')
    print(f'\n{key}: ' + ', '.join(f'{k}={v}' for k, v in sub.obs['group'].value_counts().items()))
    res = calculate_gene_significance(sub, obs_col='group', obs_value_ref='ref',
                                      obs_value_query='query', adata_gene_threshold=GENE_THRESHOLD)
    return res.set_index('gene')


# ── Drawing ─────────────────────────────────────────────────────────────────
def striped_barh(ax, y, width, height, colors):
    """Horizontal bar from 0 to `width` with diagonal stripes cycling through `colors`.

    Stripes are built in display space (45 degrees on screen) and stored in data coords,
    so call this only after the axis limits and the layout are final.
    """
    rect = Rectangle((0, y - height / 2), width, height, facecolor=colors[0], edgecolor='none')
    ax.add_patch(rect)
    (x0, y0), (x1, y1) = ax.transData.transform([(0, y - height / 2), (width, y + height / 2)])
    xmin, xmax = sorted([x0, x1])
    ymin, ymax = sorted([y0, y1])
    h = ymax - ymin
    inv = ax.transData.inverted()
    start, k = xmin - h, 0
    while start < xmax:
        disp = [(start, ymin), (start + STRIPE_PX, ymin), (start + STRIPE_PX + h, ymax), (start + h, ymax)]
        poly = Polygon(inv.transform(disp), closed=True, facecolor=colors[k % len(colors)],
                       edgecolor='none')
        ax.add_patch(poly)
        poly.set_clip_path(rect)
        start += STRIPE_PX
        k += 1
    ax.add_patch(Rectangle((0, y - height / 2), width, height, facecolor='none',
                           edgecolor='black', linewidth=0.4))


def main():
    adata = load_aligned()
    parents = gene_parents()

    results, top_rows = [], []
    for key, _q, _r, _lin in PANELS:
        res = score_contrast(adata, key)
        res['parents'] = ['+'.join(p.removeprefix('GP_') for p in parents.get(g, ())) for g in res.index]
        res['contrast'] = key
        results.append(res.reset_index())

        # Cross-check against the pipeline CSV (scripts/plots/plot_gene_importance_hybrid.py).
        prev_path = os.path.join(ROOT_DIR, 'evaluations', 'gene_importance', f'{HYBRID_RUN}_{key}.csv')
        if os.path.exists(prev_path):
            prev = pd.read_csv(prev_path, index_col='gene')['effect_size']
            common = res.index.intersection(prev.index)
            diff = (res.loc[common, 'effect_size'] - prev.loc[common]).abs().max()
            print(f'  vs pipeline CSV: {len(common)}/{len(res)} genes in common, max |Δ effect| = {diff:.2e}')

        pos = res[res['effect_size'] > 0].sort_values('effect_size', ascending=False).head(TOP_N)
        if len(pos) < TOP_N:
            print(f'  only {len(pos)} genes with Δ > 0')
        for rank, (g, r) in enumerate(pos.iterrows(), 1):
            top_rows.append(dict(contrast=key, rank=rank, gene=g, parents=r['parents'],
                                 effect_size=r['effect_size'], p_adjusted=r['p_adjusted'],
                                 significance=r['significance']))

    all_df = pd.concat(results, ignore_index=True)
    all_df.to_csv(os.path.join(OUT_DIR, 'r_hybrid_gene_importance_all.csv'), index=False)
    top = pd.DataFrame(top_rows)
    top.to_csv(os.path.join(OUT_DIR, 'r_hybrid_gene_importance_top.csv'), index=False)
    print('\n' + top.to_string(index=False))

    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.4 * len(PANELS), 0.24 * TOP_N + 1.6))
    layouts = []
    for ax, (key, qlab, rlab, lin) in zip(axes, PANELS):
        t = top[top['contrast'] == key].sort_values('rank')
        rows = [(TOP_N - i, r) for i, (_, r) in enumerate(t.iterrows())]   # rank 1 at the top
        xmax = t['effect_size'].max()
        ax.set_xlim(0, xmax * 1.18)
        ax.set_ylim(TOP_N - len(rows) + 0.4, TOP_N + 0.6)
        ax.set_yticks([yy for yy, _ in rows])
        ax.set_yticklabels([r['gene'] for _, r in rows], fontsize=8)
        ax.set_title(f'{qlab} vs {rlab}', fontsize=9.5, color=LINEAGE_COLORS[lin], fontweight='bold')
        ax.set_xlabel('Δ gene→GP cosine similarity\n(mean of 3 seeds)', fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        layouts.append((ax, rows, xmax))

    fig.legend(handles=[Patch(facecolor=lighten(GP_BASE_COLORS[gp], BAR_LIGHTEN), edgecolor='black',
                              linewidth=0.4, label=f'{gp.removeprefix("GP_")} only')
                        for gp in HYBRID_GP_PARENTS]
               + [Patch(facecolor='white', edgecolor='0.35', hatch='////', linewidth=0.4,
                        label='shared (stripes = parent GPs)')],
               loc='lower center', ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'Gene importance within the hybrid GATA1+RUNX1+IKZF1 GP: top {TOP_N} genes',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))

    # Bars last: the stripes need the final axis limits and layout.
    for ax, rows, xmax in layouts:
        for yy, r in rows:
            gps = ['GP_' + p for p in r['parents'].split('+')]
            striped_barh(ax, yy, r['effect_size'], 0.72,
                         [lighten(GP_BASE_COLORS[g], BAR_LIGHTEN) for g in gps])
            if isinstance(r['significance'], str) and r['significance']:
                ax.text(r['effect_size'] + 0.015 * xmax, yy, r['significance'],
                        va='center', ha='left', fontsize=6.5)

    savefig(fig, 'r_hybrid_gene_importance.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
