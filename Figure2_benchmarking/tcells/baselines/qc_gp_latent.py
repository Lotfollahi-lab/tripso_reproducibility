"""QC plots for one expiMap / SPECTRA baseline run on the Zhu T-cell data.

Shared by both baselines. Produces, per run:

  a) UMAP of the GP latent, coloured by culture_condition, donor_id and guide_type.
  b) Per-GP boxplots of the latent score in NON-TARGETING CONTROL cells,
     Rest vs Stimulated, so a GP latent that carries the stimulation signal should separate the two boxes (Mann-Whitney U p in the title).

Latents scored:
  expimap  seed_<N>/test_latent.h5ad     (test split only — expiMap is trained on train)
  spectra  seed_<N>/spectra_latent.h5ad  (all cells — SPECTRA is fitted on everything;
                                          the split is applied at evaluation time)

Usage:
    python qc_gp_latent.py --method expimap --seed 0
    python qc_gp_latent.py --method spectra --seed 1

Plots are written to <method>/seed_<N>/qc_plots/.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ZHU_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ZHU_ROOT, 'scripts'))
from config import (  # noqa: E402
    ALL_GPS, GROUP_COL, BATCH_KEY, NTC_COL, NTC_LABEL,
)

LATENT_FILE = {'expimap': 'test_latent.h5ad', 'spectra': 'spectra_latent.h5ad'}
REST_LABEL = 'Rest'
UMAP_SUBSAMPLE = 200_000   # cells used for the (expensive) UMAP; None = all
PLOT_SEED = 0              # fixed, so every run's UMAP uses the same cells


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', required=True, choices=sorted(LATENT_FILE))
    p.add_argument('--seed', type=int, default=0, help='Run seed to plot (default: 0).')
    p.add_argument('--out_dir', default=None,
                   help='Run directory (default: <method>/seed_<seed>).')
    p.add_argument('--umap-subsample', type=int, default=UMAP_SUBSAMPLE)
    return p.parse_args()


def gp_columns(var_names, gps):
    """Map each GP to its latent column.

    expiMap names its dimensions after the GPs directly; SPECTRA labels its factors
    '<i>-X-global-X-<gene set>'. A case-insensitive substring match covers both.
    """
    upper = [str(v).upper() for v in var_names]
    out = []
    for gp in gps:
        hits = [i for i, v in enumerate(upper) if gp.upper() in v]
        if not hits:
            print(f'  [skip] no latent column matches GP {gp!r}')
            continue
        if len(hits) > 1:
            print(f'  [note] GP {gp!r} matches {len(hits)} columns '
                  f'{[var_names[i] for i in hits]}; using the first')
        out.append((gp, hits[0]))
    return out


def boxplot(ax, X, col, gp, rest_mask, stim_mask):
    rest, stim = X[rest_mask, col], X[stim_mask, col]
    ax.boxplot(
        [rest, stim], showfliers=False,
        labels=[f'Rest\n(n={rest.size})', f'Stimulated\n(n={stim.size})'],
        patch_artist=True,
        boxprops=dict(facecolor='#cfd8e3'),
        medianprops=dict(color='#1f4e79'),
    )
    title = gp
    if rest.size and stim.size:
        try:
            _, p = mannwhitneyu(stim, rest, alternative='two-sided')
            title = f'{gp}\nMWU p={p:.1e}'
        except ValueError:
            pass
    ax.set_title(title, fontsize=9)
    ax.set_ylabel('latent score')
    ax.tick_params(axis='x', labelsize=7)


def main():
    args = parse_args()
    run_dir = args.out_dir or os.path.join(HERE, args.method, f'seed_{args.seed}')
    latent_path = os.path.join(run_dir, LATENT_FILE[args.method])
    plot_dir = os.path.join(run_dir, 'qc_plots')
    os.makedirs(plot_dir, exist_ok=True)

    print('Loading', latent_path)
    adata = sc.read_h5ad(latent_path)
    print('Latent:', adata.shape)
    X = np.asarray(adata.X)

    # ── a) UMAP ──────────────────────────────────────────────────────────────
    adata_u = adata
    if args.umap_subsample and adata.n_obs > args.umap_subsample:
        rng = np.random.default_rng(PLOT_SEED)
        sel = np.sort(rng.choice(adata.n_obs, size=args.umap_subsample, replace=False))
        adata_u = adata[sel].copy()
        print(f'UMAP on subsample of {adata_u.n_obs} cells')
    else:
        print(f'UMAP on all {adata_u.n_obs} cells')

    adata_u.obsm['X_latent'] = np.asarray(adata_u.X)
    sc.pp.neighbors(adata_u, use_rep='X_latent', random_state=PLOT_SEED)
    sc.tl.umap(adata_u, random_state=PLOT_SEED)

    for color in [GROUP_COL, BATCH_KEY, NTC_COL]:
        if color not in adata_u.obs:
            print('skip umap color (missing):', color)
            continue
        adata_u.obs[color] = pd.Categorical(adata_u.obs[color].astype(str))
        fig = sc.pl.umap(adata_u, color=color, show=False, return_fig=True,
                         legend_fontsize=6, size=3, frameon=False, title=color)
        fname = f'umap_{color}.png'
        fig.savefig(os.path.join(plot_dir, fname), dpi=200, bbox_inches='tight')
        plt.close(fig)
        print('wrote', fname)

    # ── b) Per-GP boxplots, NTC cells, Rest vs Stimulated ────────────────────
    if NTC_COL not in adata.obs or GROUP_COL not in adata.obs:
        print(f'[skip] boxplots: need obs {NTC_COL!r} and {GROUP_COL!r}')
        return

    ntc = adata.obs[NTC_COL].astype(str).values == NTC_LABEL
    cond = adata.obs[GROUP_COL].astype(str).values
    rest_mask = ntc & (cond == REST_LABEL)
    stim_mask = ntc & (cond != REST_LABEL)
    print(f'NTC cells: Rest={rest_mask.sum():,}  Stimulated={stim_mask.sum():,}')

    entries = gp_columns(list(adata.var_names), ALL_GPS)
    print(f'{len(entries)} GP latent dimensions')

    for gp, col in entries:
        fig, ax = plt.subplots(figsize=(4, 4))
        boxplot(ax, X, col, gp, rest_mask, stim_mask)
        fname = f"box_{gp.replace('/', '-').replace(' ', '_')}.png"
        fig.savefig(os.path.join(plot_dir, fname), dpi=200, bbox_inches='tight')
        plt.close(fig)
        print('wrote', fname)

    if entries:
        ncol = 4
        nrow = int(np.ceil(len(entries) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
        axes = np.atleast_1d(axes).ravel()
        for ax, (gp, col) in zip(axes, entries):
            boxplot(ax, X, col, gp, rest_mask, stim_mask)
        for ax in axes[len(entries):]:
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'box_all_programs.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('wrote box_all_programs.png')

    print('Done. Plots in', plot_dir)


if __name__ == '__main__':
    main()
