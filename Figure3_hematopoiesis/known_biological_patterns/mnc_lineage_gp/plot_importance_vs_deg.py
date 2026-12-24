"""Link between (gene, GP) importance and differential expression on MNC lineage pairs.

CPU, lightning2 venv (needs tripso + geneformer). Same idea as
SuppNote_ablations/ablation_zeng/output_plots/plot_d_importance_vs_deg_labelled.py.

x = Delta gene importance (query - ref): the effect_size of the gene -> GP cosine
    similarity from calculate_gene_significance, on importances averaged over the three
    trained seeds (run_1/2/3).
y = pseudobulk DESeq2 log2FoldChange (query vs ref) from pseudobulk_deg_mnc.py.

One point per gene present in both tables, every gene labelled, annotated with Pearson r.

Usage:
    python plot_importance_vs_deg.py                        # all 10 panels
    python plot_importance_vs_deg.py GP_RUNX1 mk_vs_gmp     # one panel

Outputs:
    tables/importance_vs_deg_{GP}_{contrast}.csv   per-gene source table
    plots/importance_vs_deg_{GP}_{contrast}.pdf    labelled scatter
    plots/importance_vs_deg_overview.pdf           unlabelled multi-panel overview
"""

import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from tripso.Evaluate.downstream import calculate_gene_significance

import config

matplotlib.rcParams['pdf.fonttype'] = 42  # editable text in vector output
matplotlib.rcParams['ps.fonttype'] = 42

try:
    from adjustText import adjust_text
    HAVE_ADJUSTTEXT = True
except ImportError:  # labels are cosmetic; still emit the plot without them
    HAVE_ADJUSTTEXT = False

FIGSIZE = (10, 10)          # large, because every gene carries a label
LABEL_FONTSIZE = 5.5
ADJUST_TIME_LIM = 60        # seconds per panel spent placing labels

_ADATA_CACHE = {}
_SYMBOL_CACHE = {}


# --------------------------------------------------------------------- importance


def load_seed(run, gp, pass_tag):
    """Concatenate the three splits of one seed's cosim output.

    obs is written by tripso as a bare DataFrame, so obs_names come back as a
    positional RangeIndex -- reindex on `idx` (the unique barcode-sample string) so the
    cross-seed check below actually compares cells rather than row positions.
    """
    parts = [sc.read_h5ad(config.cosim_h5ad(run, gp, pass_tag, s)) for s in config.SPLITS]
    adata = ad.concat(parts)
    adata.obs_names = adata.obs['idx'].astype(str).values
    return adata


def load_importance(gp, pass_tag):
    """Per-cell gene -> GP cosine similarity, averaged over the three seeds.

    var_names stay Ensembl ids so they join straight onto the DEG tables.

    The plain mean of X is safe here: gpEval defaults to seed=0 and we never override it,
    so all three runs apply the same deterministic random_split to the same tokenized
    dataset and differ only in checkpoint. The assert on `idx` fails loudly if that ever
    stops being true (e.g. if the `data` symlink is repointed).
    """
    key = (gp, pass_tag)
    if key in _ADATA_CACHE:
        return _ADATA_CACHE[key]

    runs = [load_seed(r, gp, pass_tag) for r in config.RUNS]
    ref = runs[0]
    for r, name in zip(runs[1:], config.RUNS[1:]):
        assert (r.obs['idx'].values == ref.obs['idx'].values).all(), \
            f'{gp}/{pass_tag}: cells differ in {name}'
        assert (r.var_names == ref.var_names).all(), \
            f'{gp}/{pass_tag}: genes differ in {name}'

    X = sum(np.asarray(r.X.todense()) if hasattr(r.X, 'todense') else np.asarray(r.X)
            for r in runs) / len(runs)
    adata = sc.AnnData(X=X, obs=ref.obs.copy(), var=ref.var.copy())

    print(f'  {gp}/{pass_tag}: {adata.shape[0]} cells x {adata.shape[1]} genes')
    print(adata.obs[config.OBS_CELLTYPE].value_counts().to_string())

    _ADATA_CACHE[key] = adata
    return adata


def differential_importance(gp, contrast):
    """Delta importance (query - ref) per gene, for one contrast."""
    c = config.CONTRASTS[contrast]
    adata = load_importance(gp, c['pass_tag'])

    cell_types = adata.obs[config.OBS_CELLTYPE].astype(str)
    # Subset to the two groups *before* scoring, so adata_gene_threshold filters genes
    # per contrast rather than across all cell types of a multi-contrast pass.
    sub = adata[cell_types.isin(c['query'] + c['ref'])].copy()

    # calculate_gene_significance compares scalars (labels == obs_value_ref), not isin,
    # so merged groups have to be collapsed first. This also makes the sign convention
    # identical to the DESeq2 contrast.
    sub.obs['group'] = np.where(
        sub.obs[config.OBS_CELLTYPE].astype(str).isin(c['query']), 'query', 'ref')

    return calculate_gene_significance(
        sub,
        obs_col='group',
        obs_value_ref='ref',
        obs_value_query='query',
        adata_gene_threshold=config.ADATA_GENE_THRESHOLD,
    ).set_index('gene')


# ------------------------------------------------------------------------- labels


def ensembl_to_symbol(gp):
    """Ensembl -> gene symbol map for one GP.

    The geneformer dictionary maps many aliases onto the same Ensembl id, so restrict it
    to the GP's member symbols to get the canonical name rather than an obsolete synonym.
    """
    if gp in _SYMBOL_CACHE:
        return _SYMBOL_CACHE[gp]
    try:
        from geneformer import ENSEMBL_DICTIONARY_FILE
        name_to_ens = pd.read_pickle(ENSEMBL_DICTIONARY_FILE)
    except Exception as e:  # noqa: BLE001 - labels are cosmetic
        print(f'[warn] no symbol map ({e}); points stay labelled by Ensembl id')
        _SYMBOL_CACHE[gp] = {}
        return {}

    gp_symbols = set(pd.read_csv(config.GPDB_SYMBOL)[gp].dropna())
    mapping = {ens: name for name, ens in name_to_ens.items() if name in gp_symbols}
    _SYMBOL_CACHE[gp] = mapping
    return mapping


# -------------------------------------------------------------------------- table


def missing_inputs(gp, contrast):
    """List the inputs this panel needs that are not on disk yet, for a clean skip."""
    c = config.CONTRASTS[contrast]
    missing = [config.cosim_h5ad(run, gp, c['pass_tag'], split)
               for run in config.RUNS for split in config.SPLITS
               if not os.path.exists(config.cosim_h5ad(run, gp, c['pass_tag'], split))]
    if missing:
        return [f'{len(missing)} cosim h5ad(s), e.g. {missing[0]}']
    if not os.path.exists(config.deg_csv(contrast)):
        return [f'DEG table {config.deg_csv(contrast)}']
    return []


def build_table(gp, contrast):
    """Join Delta importance and log2FC on Ensembl id, one row per shared gene."""
    res = differential_importance(gp, contrast)
    deg = pd.read_csv(config.deg_csv(contrast), index_col='ensembl_id')

    df = pd.DataFrame({
        'importance_diff': res['effect_size'],
        'importance_padj': res['p_adjusted'],
        'lfc': deg['log2FoldChange'],
        'lfc_padj': deg['padj'],
    }).dropna(subset=['importance_diff', 'lfc'])
    df.index.name = 'ensembl_id'

    symbols = ensembl_to_symbol(gp)
    df['gene'] = [symbols.get(e, e) for e in df.index]
    return df


# --------------------------------------------------------------------------- plot


def scatter(ax, df, gp, contrast, label_genes=True):
    c = config.CONTRASTS[contrast]
    color = config.GP_COLORS.get(gp, '#2b6cb0')
    r, p = pearsonr(df['importance_diff'], df['lfc'])

    ax.scatter(df['importance_diff'], df['lfc'], s=20, alpha=0.75,
               edgecolor='none', color=color, zorder=3)
    ax.axhline(0, color='grey', lw=0.6, ls='--', zorder=1)
    ax.axvline(0, color='grey', lw=0.6, ls='--', zorder=1)

    if label_genes:
        texts = [ax.text(row['importance_diff'], row['lfc'], str(row['gene']),
                         fontsize=LABEL_FONTSIZE, color='black', zorder=5)
                 for _, row in df.iterrows()]
        if texts and HAVE_ADJUSTTEXT:
            adjust_text(
                texts, ax=ax,
                arrowprops=dict(arrowstyle='-', color='grey', lw=0.35, alpha=0.7),
                expand=(1.15, 1.3),
                force_text=(0.3, 0.4),
                force_static=(0.2, 0.3),
                time_lim=ADJUST_TIME_LIM,
            )

    ax.set_xlabel(f'Δ gene importance ({c["query_label"]} − {c["ref_label"]})')
    ax.set_ylabel(f'log2 fold-change ({c["query_label"]} vs {c["ref_label"]})')
    ax.set_title(f'{gp}: {config.contrast_title(contrast)}\n'
                 f'Pearson r = {r:.2f}  (p = {p:.1e}, n = {len(df)})', fontsize=10)
    return r, p


def main():
    panels = config.PANELS
    if len(sys.argv) > 2:
        panels = [(sys.argv[1], sys.argv[2])]

    os.makedirs(config.TABLE_DIR, exist_ok=True)
    os.makedirs(config.PLOT_DIR, exist_ok=True)

    tables = {}
    skipped = []
    for gp, contrast in panels:
        print(f'=== {gp} | {contrast} ===', flush=True)
        gaps = missing_inputs(gp, contrast)
        if gaps:
            # Not an error: passes are generated on GPU and DEG on CPU, so it is normal
            # to plot whatever is ready and re-run once the rest lands.
            print(f'  [skip] waiting on {"; ".join(gaps)}', flush=True)
            skipped.append((gp, contrast))
            continue
        df = build_table(gp, contrast)
        tables[(gp, contrast)] = df

        out_csv = config.table_csv(gp, contrast)
        df.to_csv(out_csv)

        fig, ax = plt.subplots(figsize=FIGSIZE)
        r, p = scatter(ax, df, gp, contrast)
        fig.tight_layout()
        out_pdf = config.plot_pdf(gp, contrast)
        fig.savefig(out_pdf, bbox_inches='tight')
        plt.close(fig)
        print(f'  n={len(df)}  Pearson r={r:.3f}  p={p:.2e}\n  -> {out_csv}\n  -> {out_pdf}',
              flush=True)

    if len(tables) > 1:
        ncol = 4
        nrow = int(np.ceil(len(tables) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.5 * nrow),
                                 squeeze=False)
        flat = axes.ravel()
        for ax, ((gp, contrast), df) in zip(flat, tables.items()):
            scatter(ax, df, gp, contrast, label_genes=False)
        for ax in flat[len(tables):]:
            ax.set_visible(False)
        fig.tight_layout()
        out = os.path.join(config.PLOT_DIR, 'importance_vs_deg_overview.pdf')
        fig.savefig(out, bbox_inches='tight')
        plt.close(fig)
        print(f'overview panel -> {out}', flush=True)

    print(f'\nplotted {len(tables)} panel(s), skipped {len(skipped)}', flush=True)
    for gp, contrast in skipped:
        print(f'  not ready: {gp} {contrast}', flush=True)


if __name__ == '__main__':
    main()
