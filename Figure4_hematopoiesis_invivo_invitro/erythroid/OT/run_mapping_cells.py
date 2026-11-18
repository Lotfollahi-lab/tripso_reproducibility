"""Cell-level entropic OT, aggregated back to cell-type labels.

The centroid version (run_mapping_viz.py) solves OT between 9 in vivo centroids
and 6 in vitro centroids, so its plan has at most 9 x 6 = 54 entries and each point
is a single mean over a whole cell type.

Here the OT runs over all sampled cells instead (thousands of points a side), and
the plan is aggregated back to a 9 x 6 label-mass matrix *exactly*:

    M = R^T P T        R, T = one-hot label indicators

No threshold is involved in building M -- all transported mass is counted and
attributed to a (in vivo label, in vitro label) pair. The threshold is purely a
display choice: which centroid-to-centroid lines to draw on the UMAP.

Why the mapping need not be 1:1
-------------------------------
`tau_a`/`tau_b` control this, and the default of 0.999 is very nearly
*balanced*: each of the 9 in vivo labels must export exactly 1/9 of the mass and
each of the 6 in vitro labels must import exactly 1/6. Since 9 != 6, a balanced
plan is mathematically forbidden from being a matching -- it is obliged to
spread, regardless of the biology. Lowering tau lets mass be created/destroyed,
so an in vivo stage with no in vitro counterpart (HBE+ embryonic erythrocyte,
say) can simply drop out. `marginals.csv` reports, per label, transported over
requested mass, which is the direct readout of that: well below 1 means the
stage has no good counterpart on the other side.

Solver is ott-jax, as in tripso: `pointcloud.PointCloud` +
`linear_problem.LinearProblem(tau_a, tau_b)` + `sinkhorn.Sinkhorn`.
"""

import argparse
import os

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from ott.geometry import pointcloud
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn
from scipy.spatial.distance import cdist

from tripso.Evaluate.optimal_transport import (
    make_contingency_table,
    plot_umap_with_centroids,
)

from ery_data import build_adata

matplotlib.rcParams['pdf.fonttype'] = 42

COL = 'source'
REF = 'in vivo'
TARGET = 'in vitro'
LABEL = 'mapping_label'


def solve_ot(x, y, epsilon, tau, scale_cost):
    """Entropic OT between two point clouds, via ott-jax."""
    geom = pointcloud.PointCloud(
        jnp.asarray(x), jnp.asarray(y), epsilon=epsilon, scale_cost=scale_cost
    )
    prob = linear_problem.LinearProblem(geom, tau_a=tau, tau_b=tau)
    out = sinkhorn.Sinkhorn()(prob)

    divisor = 1.0 / float(geom.inv_scale_cost)
    print(f'OT: {x.shape[0]} in vivo x {y.shape[0]} in vitro cells, '
          f'epsilon={epsilon:g}, tau={tau:g}, scale_cost={scale_cost!r} '
          f'(cost divided by {divisor:.4g})')
    print('Sinkhorn algorithm converged?', out.converged)

    return out


def indicator(labels, order):
    """One-hot (n_cells x n_labels) over `order`, restricted to labels present."""
    present = [lab for lab in order if (labels == lab).any()]
    ind = np.zeros((len(labels), len(present)), dtype=np.float64)
    for j, lab in enumerate(present):
        ind[labels == lab, j] = 1.0
    return ind, present


def label_medoids(X, labels, present):
    """Index (within this subset) of the cell closest to each label's mean.

    Same convention as `compute_centroid_mapping(cluster_algo='precomputed')`:
    the representative is a real cell, not the mean itself.
    """
    out = {}
    for lab in present:
        members = np.where(labels == lab)[0]
        centre = X[members].mean(axis=0, keepdims=True)
        out[lab] = int(members[np.argmin(cdist(X[members], centre).ravel())])
    return out


def save_heatmap(mat, title, save_to, fmt='.3f', cmap='viridis'):
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(mat, annot=True, fmt=fmt, cmap=cmap, ax=ax,
                cbar_kws={'shrink': 0.6}, linewidths=0.5, linecolor='white')
    ax.set_title(title)
    ax.set_xlabel('in vitro')
    ax.set_ylabel('in vivo')
    plt.tight_layout()
    fig.savefig(save_to, bbox_inches='tight')
    plt.close(fig)


def run(gp, args, output_dir):
    pdata, order_source, order_target = build_adata(
        gp, load_train=args.load_train, num_cells=args.num_cells,
        verbose=(gp == 'GP_GATA1'),
    )

    ref_mask = (pdata.obs[COL] == REF).values
    tgt_mask = (pdata.obs[COL] == TARGET).values

    X = np.asarray(pdata.X)[ref_mask]
    Y = np.asarray(pdata.X)[tgt_mask]

    ref_labels = pdata.obs[LABEL].values[ref_mask]
    tgt_labels = pdata.obs[LABEL].values[tgt_mask]

    R, src_present = indicator(ref_labels, order_source)
    T, tgt_present = indicator(tgt_labels, order_target)

    out = solve_ot(X, Y, args.epsilon, args.tau, args.scale_cost)
    P = np.asarray(out.matrix, dtype=np.float64)

    # ------------------------------------------------------------------ mass
    # Exact aggregation of the cell-level plan onto labels. No threshold.
    M = R.T @ P @ T
    mass = pd.DataFrame(M, index=src_present, columns=tgt_present)

    # Per in vitro type, the distribution over in vivo stages. This is the
    # "what is this in vitro population most like" readout.
    col_norm = mass / mass.sum(axis=0).replace(0, np.nan)

    mass.to_csv(os.path.join(output_dir, 'label_mass.csv'))
    col_norm.to_csv(os.path.join(output_dir, 'label_mass_colnorm.csv'))

    # ------------------------------------------------------------- marginals
    # Under tau < 1 mass is destroyed; this is where "less than 1:1" shows up.
    # `a`/`b` are ott's uniform defaults over cells, aggregated to labels.
    ref_kept = R.T @ P.sum(axis=1)
    tgt_kept = T.T @ P.sum(axis=0)
    ref_asked = R.T @ np.full(len(X), 1.0 / len(X))
    tgt_asked = T.T @ np.full(len(Y), 1.0 / len(Y))

    # `mass_ratio` is transported / requested. Under a KL marginal penalty this
    # is NOT bounded by 1: the solver may down-weight a label (ratio < 1, no good
    # counterpart on the other side) or up-weight it (ratio > 1, the other side
    # looks more like this stage than the uniform prior assumed).
    marginals = pd.concat([
        pd.DataFrame({
            'side': REF, 'label': src_present,
            'mass_requested': ref_asked, 'mass_transported': ref_kept,
            'mass_ratio': ref_kept / ref_asked,
        }),
        pd.DataFrame({
            'side': TARGET, 'label': tgt_present,
            'mass_requested': tgt_asked, 'mass_transported': tgt_kept,
            'mass_ratio': tgt_kept / tgt_asked,
        }),
    ], ignore_index=True)
    marginals.to_csv(os.path.join(output_dir, 'marginals.csv'), index=False)

    print('\nTotal transported mass: '
          f'{P.sum():.4f} (1.0 would be fully balanced)')
    print('\nTransported / requested mass per label:')
    print(marginals.to_string(index=False))

    # ------------------------------------------- argmax partner per in vitro cell
    # One row per in vitro cell, paired with the single in vivo cell it couples
    # to most strongly -- the cell-level analogue of the centroid-level contingency
    # table, but over thousands of cells rather than 6 centroids.
    best_ref = P.argmax(axis=0)
    argmax_df = pd.DataFrame({
        'idx1': pdata.obs['idx'].values[ref_mask][best_ref],
        'source': ref_labels[best_ref],
        'idx2': pdata.obs['idx'].values[tgt_mask],
        'target': tgt_labels,
        'coupling': P[best_ref, np.arange(P.shape[1])],
    })
    argmax_df['normalized_strength'] = (
        argmax_df['coupling'] / argmax_df['coupling'].max()
    )
    argmax_df.to_csv(os.path.join(output_dir, 'argmax_per_cell.csv'), index=False)

    pd.crosstab(argmax_df['source'], argmax_df['target']).to_csv(
        os.path.join(output_dir, 'argmax_contingency.csv')
    )

    # ----------------------------------------------------------------- figures
    save_heatmap(
        col_norm.fillna(0),
        f'{gp}: transported mass, column-normalised\n'
        f'(epsilon={args.epsilon:g}, tau={args.tau:g})',
        os.path.join(output_dir, f'{gp}_mass_colnorm.pdf'),
    )
    save_heatmap(
        mass,
        f'{gp}: transported mass (total {P.sum():.3f})\n'
        f'(epsilon={args.epsilon:g}, tau={args.tau:g})',
        os.path.join(output_dir, f'{gp}_mass.pdf'),
        fmt='.4f',
    )

    make_contingency_table(
        argmax_df,
        labels_source=src_present,
        labels_target=tgt_present,
        by='target',
        fig_size=(8, 8),
        save_to=os.path.join(output_dir, f'{gp}_argmax_contingency.pdf'),
    )

    # ------------------------------------------------- centroid lines on the UMAP
    # The OT was over cells; the lines are drawn between label medoids, one per
    # label, for the strongest label pairs only.
    ref_medoid = label_medoids(X, ref_labels, src_present)
    tgt_medoid = label_medoids(Y, tgt_labels, tgt_present)

    ref_umap = pdata.obsm['X_umap'][ref_mask]
    tgt_umap = pdata.obsm['X_umap'][tgt_mask]

    pairs = mass.stack().reset_index()
    pairs.columns = ['source', 'target', 'mass']
    pairs['column_fraction'] = col_norm.stack().reset_index(drop=True)
    pairs = pairs.sort_values('mass', ascending=False)

    # Two ways to pick which lines to draw; whichever is stricter wins.
    keep = pairs[pairs['column_fraction'] >= args.mass_threshold]
    keep = keep.head(args.top_pairs)
    keep.to_csv(os.path.join(output_dir, 'drawn_pairs.csv'), index=False)

    print(f'\nDrawing {len(keep)} of {len(pairs)} possible label pairs '
          f'(column_fraction >= {args.mass_threshold}, top {args.top_pairs}):')
    print(keep.to_string(index=False))

    max_mass = pairs['mass'].max()
    point_map = []
    for _, row in keep.iterrows():
        i = ref_medoid[row['source']]
        j = tgt_medoid[row['target']]
        start = np.array([ref_umap[i, 0], tgt_umap[j, 0]])
        end = np.array([ref_umap[i, 1], tgt_umap[j, 1]])
        alpha = float(np.clip(0.9 * row['mass'] / max_mass, 0.05, 1.0))
        point_map.append((start, end, row['mass'], alpha))

    closest_ref_idx = np.array([ref_medoid[lab] for lab in src_present], dtype=int)
    closest_query_idx = np.array([tgt_medoid[lab] for lab in tgt_present], dtype=int)

    plot_umap_with_centroids(
        adata=pdata,
        col=COL,
        ref=REF,
        target=TARGET,
        ref_label=LABEL,
        ref_label_order=src_present,
        target_label=LABEL,
        target_label_order=tgt_present,
        point_map=point_map,
        closest_ref_idx=closest_ref_idx,
        closest_query_idx=closest_query_idx,
        show_legend=False,
        set_alpha=True,
        fig_size=(9, 7),
        save_path=os.path.join(output_dir, f'{gp}_umap.pdf'),
    )


def main():
    parser = argparse.ArgumentParser(
        description='Cell-level entropic OT, aggregated to cell-type labels.')
    parser.add_argument('--epsilon', type=float, required=True)
    parser.add_argument('--tau', type=float, default=0.999,
                        help='tau_a = tau_b. 1.0 is balanced, which forces the '
                             '9 in vivo stages to spread over 6 in vitro ones; '
                             'lower values let mass be destroyed.')
    parser.add_argument('--scale_cost', type=str, default='mean',
                        help="Passed to ott's PointCloud ('mean', 'max_cost', "
                             "'median', a float, or 'None').")
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--load_train', type=bool, default=False)
    parser.add_argument('--num_cells', type=int, default=200,
                        help='Cells sampled per label. Unlike the centroid '
                             'version, this genuinely changes the problem size.')
    parser.add_argument('--top_pairs', type=int, default=12,
                        help='Maximum number of centroid lines to draw.')
    parser.add_argument('--mass_threshold', type=float, default=0.05,
                        help='Minimum share of an in vitro label\'s incoming '
                             'mass for its line to be drawn.')
    parser.add_argument('--gps', type=str, nargs='+', default=['GP_GATA1'])

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    pd.DataFrame({
        'argument': ['epsilon', 'tau', 'scale_cost', 'load_train', 'num_cells',
                     'top_pairs', 'mass_threshold', 'level'],
        'value': [args.epsilon, args.tau, args.scale_cost, args.load_train,
                  args.num_cells, args.top_pairs, args.mass_threshold, 'cells'],
    }).to_csv(os.path.join(args.output_dir, 'hyperparameters.csv'), index=False)

    args.load_train = True if (args.load_train == 'True') or (args.load_train is True) else False

    scale_cost = None if args.scale_cost in ('None', 'none') else args.scale_cost
    if scale_cost is not None:
        try:
            scale_cost = float(scale_cost)
        except ValueError:
            pass
    args.scale_cost = scale_cost

    for gp in args.gps:
        out_gp = os.path.join(args.output_dir, gp) if len(args.gps) > 1 else args.output_dir
        os.makedirs(out_gp, exist_ok=True)

        if os.path.exists(os.path.join(out_gp, f'{gp}_umap.pdf')):
            print(f'Skipping {gp}, already computed.')
            continue

        print(f'\n===== Running GP: {gp} =====')
        run(gp, args, out_gp)


if __name__ == '__main__':
    main()
