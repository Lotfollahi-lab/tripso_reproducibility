"""LT-HSC vs in vitro / other-tissue Sinkhorn divergence, with convergence reported.

Bootstrapped, bidirectional Sinkhorn divergence between cell populations in GP
embedding space. For every comparison the script reports whether Sinkhorn
converged: `tripso.Metrics.metrics.compute_sinkhorn` calls
`sinkhorn_divergence(...)[0]`, which keeps the divergence value and discards the
`SinkhornDivergenceOutput` whose `.converged` field holds that information, so the
divergence is computed here directly.

Cost-scaling arms (`--scale_cost`):

  none         the unscaled cost; epsilon is an absolute value.

  mean         `scale_cost='mean'`, i.e. each cost matrix divided by its own mean,
               so epsilon becomes a fraction of the typical cost instead of an
               absolute value. See the caveat below.

  shared_mean  the mean cost of the x-vs-y geometry, applied as a single float
               divisor to all three geometries. D is then scaled by one constant,
               so it stays a Sinkhorn divergence and stays comparable across GPs,
               while epsilon is still relative to the data rather than absolute.
               Its three `cost_divisor_*` columns are equal by construction.

Caveat on `mean`
----------------
A Sinkhorn divergence is

    D(x, y) = OT(x, y) - 0.5 * OT(x, x) - 0.5 * OT(y, y)

built from three separate geometries. `scale_cost='mean'` is applied to each of
them independently, and the mean *between*-population cost is generally larger
than either *within*-population cost, so the three terms get divided by three
different constants. The subtraction is then no longer taken between
commensurable quantities, and the result is not a rescaling of the original
divergence -- it is a different functional, which can even go negative.

Measured on PI3K / 1_LT-HSC_FL the divisors are xy 71.5, xx 62.5, yy 61.8, i.e.
the cross term is discounted ~15% more than the within terms. The columns
`cost_divisor_xy/xx/yy` report this per comparison.

All arms run on the same bootstrap draws, so any difference between them is the
rescaling and not the resampling; `--seed` makes the draws reproducible.

`--epsilons` sweeps the regularisation within a single process, which is free:
epsilon goes into PointCloud's children and is traced, so extra values cost no
extra compilation. Each sweep needs its own `--output_root`, because the resume
check keys on the per-comparison filename and that carries no epsilon.

One comparison per process
--------------------------
Running all comparisons in one process exhausts XLA's CPU JIT: each new pair of
array shapes triggers a fresh compilation whose executable pages are mmap'd and
never released, and after a few comparisons

    simple_orc_jit.cc: allocateMappedMemory failed with error: Cannot allocate
    memory ... Failed to satisfy suballocation request for 637

fails on requests of a few hundred bytes. That is mapping space, not data RAM,
so raising -M does not help. Hence `--condition_index`: one (gp, comparison) per
process, driven by an LSF job array, so each process compiles for one pair of
shapes and then exits. `--list_conditions` prints the ordering the index refers
to, and `--compile_only` concatenates the per-comparison files afterwards.
`jax.clear_caches()` between arms keeps even a single task's footprint flat.
"""

import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scanpy as sc
from datasets import concatenate_datasets, load_from_disk
from ott.geometry import pointcloud
from ott.tools.sinkhorn_divergence import sinkhorn_divergence

HERE = os.path.dirname(os.path.abspath(__file__))
REVISIONS_DIR = os.path.dirname(HERE)
REPRO_DIR = os.path.dirname(REVISIONS_DIR)

# run_1 embeddings (the same files as '../../../embeddings').
EMBEDDINGS_DIR = os.path.join(
    REPRO_DIR, '04.5_HSC_post_qc', 'run_1_by_study', 'output_global', 'embeddings'
)

OUTPUT_ROOT = 'output_bidir_reported'

# Bootstrap settings.
N_BOOTSTRAP = 50
N_SAMPLE = 750
MIN_QUERY_CELLS = 200
BOOTSTRAP_ABOVE = 500


def _divisor(x, y, epsilon, scale_cost):
    """The constant `scale_cost` divides this geometry's cost matrix by."""
    geom = pointcloud.PointCloud(x, y, epsilon=epsilon, scale_cost=scale_cost)
    return 1.0 / float(geom.inv_scale_cost)


def resolve_scale_cost(x, y, epsilon, scale_cost):
    """The value actually handed to PointCloud, fixed for a whole comparison.

    Only 'shared_mean' needs resolving: it becomes the mean cost of the x-vs-y
    geometry, as a float, which is then applied to all three geometries.

    This is resolved once per comparison rather than once per bootstrap draw for
    two reasons. `scale_cost` lives in `PointCloud.tree_flatten`'s aux_data,
    i.e. the *static* half of the pytree, so every distinct float value is a
    distinct jit cache key -- a divisor recomputed per draw would mean 50
    compilations per comparison and walk straight back into the
    allocateMappedMemory failure. (`epsilon` sits in the children, so it is
    traced and costs nothing.) It is also the more defensible choice: a divisor
    that jittered with each resample would leave the 50 bootstrap values on 50
    slightly different scales. The mean cost over 750 x 750 pairs is stable, so
    taking it from the first draw is not a meaningful approximation.
    """
    if scale_cost is None or scale_cost != 'shared_mean':
        return scale_cost
    return _divisor(x, y, epsilon, 'mean')


def divisors_for(x, y, epsilon, effective):
    """The three divisors (xy, xx, yy) actually applied, given a resolved arm.

    For 'mean' these come out different from each other -- that is the caveat in
    the module docstring. For 'shared_mean' they are equal by construction.
    """
    if effective is None:
        return (1.0, 1.0, 1.0)
    return (
        _divisor(x, y, epsilon, effective),
        _divisor(x, x, epsilon, effective),
        _divisor(y, y, epsilon, effective),
    )


def divergence_once(x, y, epsilon, effective, relative_epsilon=None,
                    max_iterations=None):
    """Sinkhorn divergence plus the convergence flags it normally discards.

    `effective` is an already-resolved scale_cost. Returns
    (divergence, (conv_xy, conv_xx, conv_yy)).

    `relative_epsilon` ('mean' or 'std') reinterprets `epsilon` as a *fraction*
    of the cost scale instead of an absolute value, which is the better tool for
    this job than `scale_cost`:

      * `scale_cost` divides the cost matrix, so it changes D's units, and
        because `prepare_divergences` hands the same kwargs to all three
        geometries each one gets its own divisor (measured spread up to 5.7x on
        cell_token). That is what the 'shared_mean' arm exists to patch.
      * `relative_epsilon` leaves the cost alone and only rescales the
        regularisation, so D stays in the original units and remains directly
        comparable to the unscaled ('none') values. And `share_epsilon=True`, the
        default in `sinkhorn_divergence`, copies the x-vs-y geometry's epsilon
        onto the x-x and y-y terms, so one epsilon governs all three.

    Both live in PointCloud's static aux_data, but each is a single fixed value
    per run, so neither costs extra compilations.

    `max_iterations` goes to the solver (ott's default is 2000). ott's own
    non-convergence message says to raise this or the threshold, and epsilon is
    a modelling choice rather than a solver setting -- so the iteration budget
    is the knob to open before giving up on a small epsilon.
    """
    geom_kwargs = {}
    if effective is not None:
        geom_kwargs['scale_cost'] = effective
    if relative_epsilon is not None:
        geom_kwargs['relative_epsilon'] = relative_epsilon

    solve_kwargs = ({} if max_iterations is None
                    else {'max_iterations': max_iterations})

    div, out = sinkhorn_divergence(
        pointcloud.PointCloud, x=x, y=y, epsilon=epsilon,
        solve_kwargs=solve_kwargs, **geom_kwargs
    )

    converged = tuple(
        bool(c) for c in np.atleast_1d(np.asarray(out.converged)).ravel()
    )

    return float(div), converged


def summarise(records, divisors, epsilon, scale_cost):
    """Collapse per-bootstrap records into one row."""
    divs = np.array([r[0] for r in records], dtype=float)
    conv = [r[1] for r in records]

    n_terms = max(len(c) for c in conv)
    row = {
        'epsilon': epsilon,
        'scale_cost': 'none' if scale_cost is None else str(scale_cost),
        'sinkhorn_divergence': float(divs.mean()),
        'sinkhorn_divergence_std': float(divs.std(ddof=1)) if len(divs) > 1 else 0.0,
        'frac_converged_all': float(np.mean([all(c) for c in conv])),
        'cost_divisor_xy': float(divisors[0]),
        'cost_divisor_xx': float(divisors[1]),
        'cost_divisor_yy': float(divisors[2]),
    }
    for t, name in zip(range(n_terms), ['xy', 'xx', 'yy']):
        row[f'frac_converged_{name}'] = float(
            np.mean([c[t] for c in conv if len(c) > t])
        )

    return row


def prepare(gp, emb):
    '''
    Build the 50-PC AnnData and the list of query conditions.

    The condition list depends only on obs, not
    on `gp`, so the index an array task is given means the same comparison for
    every gene program.
    '''
    adata = sc.AnnData(
        X=np.array(emb[gp]),
        obs=emb.select_columns([
            'idx', 'source', 'cell_type', 'tissue', 'study',
            'condition',  # media condition
            'age_general', 'age'
        ]).to_pandas()
    )

    order_source = [
        '1_LT-HSC',
        '2_ST-HSC',
        # '3_MPP'
    ]

    order_target = [
        'HSPC-HLF', 'HSPC',  # 'HSPC-Cycling', 'CD34+GATA2+ Prog',
    ]

    adata = adata[adata.obs['study'].isin(['Isobe_CD34', 'Sakurai_HSC'])]
    adata = adata[adata.obs['cell_type'].isin(order_source + order_target)]

    # only keep ST HSC in young adult
    adata = adata[~((adata.obs['cell_type'] == '2_ST-HSC')
                    & (adata.obs['tissue'] != 'ABM_29-50y'))]

    adata.obs['mapping_category'] = np.where(
        adata.obs['source'] == 'in vitro',
        adata.obs['condition'],
        adata.obs['tissue'],
    )

    adata.obs['cell_type_by_tissue'] = (
        adata.obs['cell_type'].astype(str) + '_'
        + adata.obs['mapping_category'].astype(str)
    )

    adata.obs['cell_type_by_tissue'] = (
        adata.obs['cell_type_by_tissue'].str.rstrip('_')
    )

    # convert to pca
    sc.tl.pca(adata, n_comps=50)
    pdata = sc.AnnData(
        X=adata.obsm['X_pca'],
        obs=adata.obs
    )

    # now we've done the sampling, group together HSC and HSC-HLF
    pdata.obs['cell_type_by_tissue'] = (
        pdata.obs['cell_type_by_tissue'].str.replace(
            'HSPC-HLF', 'HSPC', regex=False)
    )

    cond2 = (
        pdata[pdata.obs['tissue'] != 'ABM_29-50y']
        .obs['cell_type_by_tissue'].unique().tolist()
        + ['2_ST-HSC_ABM_29-50y']
    )

    return pdata, cond2


def run_one(gp, pdata, c2, scale_costs, seed, epsilons, output_root,
             relative_epsilon=None, max_iterations=None):
    """One (gp, query condition) comparison; writes its own CSV.

    All of `epsilons` are done in the same process on purpose: `epsilon` goes
    into PointCloud's *children* (as `_epsilon_init`), not its aux_data, so it
    is traced and varying it costs no extra XLA compilation. Only `scale_cost`
    is static. So sweeping epsilon is free where sweeping scale_cost is not.
    """
    individual_dir = os.path.join(output_root, f'individual_{gp}')
    os.makedirs(individual_dir, exist_ok=True)

    c2_safe = c2.replace('/', '_').replace('\\', '_').replace(':', '_')
    individual_csv = os.path.join(individual_dir, f'{c2_safe}.csv')

    if os.path.exists(individual_csv):
        print(f'Skipping {c2}: already computed')
        return

    adata1 = pdata[(pdata.obs['tissue'] == 'ABM_29-50y')
                   & (pdata.obs['cell_type'] == '1_LT-HSC')]
    adata2 = pdata[pdata.obs['cell_type_by_tissue'] == c2]

    n_ref_cells = adata1.shape[0]
    n_query_cells = adata2.shape[0]

    if n_query_cells < MIN_QUERY_CELLS:
        print(f'Skipping {c2}: only {n_query_cells} cells (< {MIN_QUERY_CELLS})')
        return

    bootstrap_ref = n_ref_cells >= BOOTSTRAP_ABOVE
    bootstrap_query = n_query_cells >= BOOTSTRAP_ABOVE
    bootstrap = bootstrap_ref or bootstrap_query
    n_bootstrap = N_BOOTSTRAP if bootstrap else 1

    if bootstrap:
        print(f'Bootstrap sampling - Reference: {n_ref_cells} cells '
              f'(bootstrap={bootstrap_ref}), Query {c2}: '
              f'{n_query_cells} cells (bootstrap={bootstrap_query})')

    ref_X = np.asarray(adata1.X)
    query_X = np.asarray(adata2.X)

    rows = []
    for sc_ in scale_costs:
        # The rng is re-seeded per arm, so both arms see identical draws and the
        # result for one comparison is the same whether it runs alone or in a
        # loop over all of them.
        rng = np.random.default_rng(seed)
        # Keyed by epsilon: a single flat list would average the epsilons
        # together, since `summarise` takes the mean over whatever it is given.
        records = {eps: [] for eps in epsilons}
        divisors = None
        effective = None
        resolved = False

        for _ in range(n_bootstrap):
            if bootstrap_ref:
                idx = rng.choice(ref_X.shape[0], size=N_SAMPLE, replace=False)
                x = jnp.asarray(ref_X[idx])
            else:
                x = jnp.asarray(ref_X)

            if bootstrap_query:
                idx = rng.choice(query_X.shape[0], size=N_SAMPLE, replace=False)
                y = jnp.asarray(query_X[idx])
            else:
                y = jnp.asarray(query_X)

            if not resolved:
                # The divisors are the cost matrix's mean, which does not
                # depend on epsilon, so resolving at the first epsilon is exact
                # rather than approximate.
                effective = resolve_scale_cost(x, y, epsilons[0], sc_)
                divisors = divisors_for(x, y, epsilons[0], effective)
                resolved = True

            for eps in epsilons:
                records[eps].append(divergence_once(
                    x, y, eps, effective,
                    relative_epsilon=relative_epsilon,
                    max_iterations=max_iterations))

        for eps in epsilons:
            row = summarise(records[eps], divisors, eps, sc_)
            row['scale_cost_effective'] = (
                'none' if effective is None else str(effective)
            )
            row.update({
                'reference cells': 'ABM_29-50y',
                'query cells': c2,
                'n reference cells': n_ref_cells,
                'n query cells': n_query_cells,
                'bootstrap': bootstrap,
                'bootstrap_ref': bootstrap_ref,
                'bootstrap_query': bootstrap_query,
                'n_bootstrap_samples': n_bootstrap,
                'seed': seed,
                'relative_epsilon': ('none' if relative_epsilon is None
                                     else relative_epsilon),
                'max_iterations': (2000 if max_iterations is None
                                   else max_iterations),
            })
            rows.append(row)

        # Drop compiled executables before the next arm; XLA's CPU JIT mmaps
        # them and does not release them on its own.
        jax.clear_caches()

    sink = pd.DataFrame(rows)
    sink.to_csv(individual_csv, index=False)

    print(f'\n{c2}:')
    print(sink[['scale_cost', 'sinkhorn_divergence', 'sinkhorn_divergence_std',
                'frac_converged_all', 'frac_converged_xy',
                'cost_divisor_xy', 'cost_divisor_xx',
                'cost_divisor_yy']].to_string(index=False))
    print(f'Saved {c2} to {individual_csv}\n')


def compile_gp(gp, output_root):
    """Concatenate the per-comparison CSVs into {gp}_sinkhorn.csv."""
    individual_dir = os.path.join(output_root, f'individual_{gp}')
    if not os.path.isdir(individual_dir):
        print(f'No individual directory for {gp}')
        return

    holder = [
        pd.read_csv(os.path.join(individual_dir, f))
        for f in sorted(os.listdir(individual_dir)) if f.endswith('.csv')
    ]

    if not holder:
        print(f'No valid conditions for {gp}')
        return

    output = pd.concat(holder, ignore_index=True)
    output['gp'] = gp

    final = os.path.join(output_root, f'{gp}_sinkhorn.csv')
    output.to_csv(final, index=False)
    print(f'Final compiled output saved to {final} ({len(holder)} comparisons)')

    print(f'\n===== {gp}: convergence by arm and epsilon =====')
    print(output.groupby(['epsilon', 'scale_cost'])[
        ['frac_converged_all', 'frac_converged_xy']].mean().to_string())


def load_embeddings():
    emb1 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'test_set'))
    emb2 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'train_set'))
    emb3 = load_from_disk(os.path.join(EMBEDDINGS_DIR, 'val_set'))
    return concatenate_datasets([emb1, emb2, emb3])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Sinkhorn divergence with convergence reporting.')
    parser.add_argument('--gp', type=str, required=True,
                        help='Gene program to analyze (e.g. WNT, GP_ZBTB7A, '
                             'GP_JUNB, GP_ATF3, cell_token, PI3K, Hypoxia)')
    parser.add_argument('--scale_cost', type=str, nargs='+',
                        default=['none', 'mean'],
                        help="Arms to compute: 'none' (as is), 'mean', "
                             "'shared_mean', or a float divisor.")
    parser.add_argument('--seed', type=int, default=0,
                        help='Seed for the bootstrap draws, shared across arms.')
    parser.add_argument('--condition_index', type=int, default=None,
                        help='1-based index into the condition list; runs only '
                             'that comparison. Out-of-range exits cleanly, so '
                             'one array size can cover every gene program.')
    parser.add_argument('--list_conditions', action='store_true',
                        help='Print the condition ordering and exit.')
    parser.add_argument('--compile_only', action='store_true',
                        help='Concatenate existing per-comparison CSVs and exit.')
    parser.add_argument('--epsilons', type=float, nargs='+', default=[1e-3],
                        help='Entropic regularisation values. Swept inside one '
                             'process, which is free: epsilon is traced, only '
                             'scale_cost is static.')
    parser.add_argument('--relative_epsilon', type=str, default=None,
                        choices=['mean', 'std'],
                        help="Read --epsilons as a fraction of the cost matrix "
                             "mean (or std) instead of as an absolute value. "
                             "ott's own default is 0.05 of the std. Preferred "
                             "over --scale_cost: it leaves the cost matrix, and "
                             "so D's units, untouched, and share_epsilon=True "
                             "makes one epsilon govern all three terms.")
    parser.add_argument('--max_iterations', type=int, default=None,
                        help="Solver iteration cap; ott's default is 2000. "
                             "Raise this before settling for a larger epsilon.")
    parser.add_argument('--output_root', type=str, default=OUTPUT_ROOT,
                        help='Where the per-comparison CSVs go. Use a separate '
                             'root per sweep -- the resume check keys on the '
                             'filename, which carries no epsilon, so writing a '
                             'sweep into an existing root would skip every '
                             'comparison instead of recomputing it.')
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)

    if args.compile_only:
        compile_gp(args.gp, args.output_root)
        raise SystemExit(0)

    scale_costs = []
    for raw in args.scale_cost:
        if raw in ('none', 'None'):
            scale_costs.append(None)
        else:
            try:
                scale_costs.append(float(raw))
            except ValueError:
                scale_costs.append(raw)

    emb = load_embeddings()
    pdata, cond2 = prepare(args.gp, emb)

    if args.list_conditions:
        for i, c2 in enumerate(cond2, start=1):
            n = int((pdata.obs['cell_type_by_tissue'] == c2).sum())
            print(f'{i}\t{c2}\t{n}')
        raise SystemExit(0)

    if args.condition_index is None:
        conditions = cond2
    elif 1 <= args.condition_index <= len(cond2):
        conditions = [cond2[args.condition_index - 1]]
    else:
        print(f'condition_index {args.condition_index} out of range '
              f'(1..{len(cond2)}) for {args.gp}; nothing to do.')
        raise SystemExit(0)

    print(f'Running Sinkhorn experiment for gene program: {args.gp}')
    print(f'Arms: {[("none" if s is None else s) for s in scale_costs]}')
    print(f'Epsilons: {args.epsilons} '
          f'(relative_epsilon={args.relative_epsilon})')
    print(f'max_iterations: {args.max_iterations or 2000}')

    for c2 in conditions:
        run_one(args.gp, pdata, c2, scale_costs, args.seed,
                args.epsilons, args.output_root,
                relative_epsilon=args.relative_epsilon,
                max_iterations=args.max_iterations)
