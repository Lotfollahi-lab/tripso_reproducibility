"""Run tripso's centroid OT with a rescaled cost matrix.

`tripso.Evaluate.optimal_transport.compute_sinkhorn` builds its geometry as

    pointcloud.PointCloud(x, y, epsilon=epsilon)

with no `scale_cost`, so the squared-Euclidean cost is used at whatever absolute
scale the embedding happens to have. `epsilon` is therefore only interpretable
relative to that scale, and the same `--epsilon 1e-3` means something different
for every GP (and for PCA of a different rank). Passing `scale_cost='mean'` makes
ott divide the cost matrix by its mean, so epsilon becomes a fraction of the
typical centroid-to-centroid cost and is comparable across GPs.

`compute_sinkhorn` takes no `scale_cost` argument, and `compute_centroid_mapping`
calls it as a module-level global, so this module replaces that one function in the
imported module. Everything upstream and downstream of the geometry (centroid
selection, the unbalanced problem, the solver, `compute_point_cloud_mapping`) is
tripso's own code, so `scale_cost` is the only change.

Call `install(scale_cost)` once, before `compute_centroid_mapping`.
"""

import jax.numpy as jnp
from tripso.Evaluate import optimal_transport as _ot
from ott.geometry import pointcloud
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn
from scipy.sparse import issparse

# The unpatched function, kept so `install` is idempotent under a module reload.
_original_compute_sinkhorn = _ot.compute_sinkhorn


def make(scale_cost):
    """Build a `scale_cost`-aware drop-in for tripso's `compute_sinkhorn`.

    `scale_cost` is passed straight to `ott.geometry.pointcloud.PointCloud`:
    'mean', 'max_cost', 'median', 'max_norm', 'max_bound', or a float divisor.
    Passing None returns tripso's own (unscaled) implementation.
    """
    if scale_cost is None:
        return _original_compute_sinkhorn

    def compute_sinkhorn(adata, col, ref, target, epsilon=1e-3,
                         tau_a=0.999, tau_b=0.999):
        # Body copied from tripso.Evaluate.optimal_transport.compute_sinkhorn,
        # with `scale_cost` added to the PointCloud constructor.
        ref_adata_ = adata[adata.obs[col] == ref]
        query_adata_ = adata[adata.obs[col] == target]

        if issparse(ref_adata_.X):
            ref_adata_.X = ref_adata_.X.A
        if issparse(query_adata_.X):
            query_adata_.X = query_adata_.X.A

        x = jnp.array(ref_adata_.X)
        y = jnp.array(query_adata_.X)

        geom = pointcloud.PointCloud(x, y, epsilon=epsilon, scale_cost=scale_cost)
        solver = sinkhorn.Sinkhorn()

        ot_prob = linear_problem.LinearProblem(geom, tau_a=tau_a, tau_b=tau_b)
        ot = solver(ot_prob)

        # The mean cost before rescaling, so the logs record what epsilon is now
        # relative to. `inv_scale_cost` is 1 / that divisor.
        print(f'OT geometry: scale_cost={scale_cost!r}, '
              f'cost divided by {1.0 / float(geom.inv_scale_cost):.4g}, '
              f'epsilon={epsilon:g}')

        return ot

    return compute_sinkhorn


def install(scale_cost):
    """Point `optimal_transport.compute_sinkhorn` at the `make(scale_cost)` version.

    Needed by run_mapping_viz.py, which reaches Sinkhorn indirectly through
    `compute_centroid_mapping` and so has no way to pass `scale_cost` itself.
    """
    _ot.compute_sinkhorn = make(scale_cost)
    if scale_cost is None:
        print('OT geometry: gplearner default (no cost rescaling)')
