"""Run the scIB benchmark on the Perturb-seq GP embeddings (publication panel).

Benchmarks every ``obsm`` entry of ``gp_emb_obsm_test_set.h5ad`` (written by
``build_scib_h5ad.py``): Tripso ``geneformer_h512_update_emb`` seeds 0/1/2 x {TGFb, TNFa}
against the log_expr baseline x {TGFb, TNFa}. Batch key ``Batch_info``; one run per label
key (``target_pathway`` and ``cell_type``). Paths are absolute and the label keys are a CLI
argument.

The benchmark call is that of ``02.1_benchmarking_repeat/perturbseq/evaluation_metrics/run_scib.py``,
including two quirks that keep the numbers comparable with it:

- the ``jax.numpy.clip`` shim, which scib-metrics needs against this jax version;
- ``bdata.X`` is random noise. scIB wants an "unintegrated" space to compare against, and
  no real one is supplied. The consequence is that ``PCR comparison`` is 0 for every
  method; ``make_scib_table.py`` drops that column, as the endometrium table does.

GPU job (scib-metrics is jax-based) in the scib_metrics venv.
"""

# Fix error with jax.numpy.clip -- patch before importing anything else.
import jax.numpy as jnp

_original_clip = jnp.clip


def fixed_clip(a, *args, **kwargs):
    if "min" in kwargs:
        kwargs["a_min"] = kwargs.pop("min")
    if "max" in kwargs:
        kwargs["a_max"] = kwargs.pop("max")
    return _original_clip(a, *args, **kwargs)


jnp.clip = fixed_clip

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import scanpy as sc  # noqa: E402
from scib_metrics.benchmark import (  # noqa: E402
    BatchCorrection,
    Benchmarker,
    BioConservation,
)

HERE = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(HERE, "gp_emb_obsm_test_set.h5ad")

BATCH_KEY = "Batch_info"
N_JOBS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", default=["target_pathway", "cell_type"])
    parser.add_argument("--input", default=IN_PATH)
    parser.add_argument("--out-dir", default=HERE)
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(
            f"{args.input} not found -- run build_scib_h5ad.py first."
        )

    print(f"reading {args.input}")
    adata = sc.read_h5ad(args.input)
    print(f"{adata.n_obs} cells, {len(adata.obsm)} embeddings: {list(adata.obsm)}")

    # See the module docstring: the unintegrated space is deliberately random noise, as in
    # the 02.1 run_scib.py, so 'PCR comparison' is 0 for every method.
    bdata = sc.AnnData(
        X=np.random.rand(adata.shape[0], 256),
        obs=adata.obs.copy(),
    )
    for key in adata.obsm.keys():
        bdata.obsm[key] = adata.obsm[key]

    os.makedirs(args.out_dir, exist_ok=True)
    for col in args.labels:
        print(f"\n=== scIB | label_key={col} | batch_key={BATCH_KEY} ===")
        bm = Benchmarker(
            bdata,
            batch_key=BATCH_KEY,
            label_key=col,
            bio_conservation_metrics=BioConservation(),
            batch_correction_metrics=BatchCorrection(),
            embedding_obsm_keys=list(adata.obsm.keys()),
            n_jobs=N_JOBS,
        )
        bm.benchmark()

        df = bm.get_results(min_max_scale=False)
        out = os.path.join(args.out_dir, f"scib_results_{col}.csv")
        df.to_csv(out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
