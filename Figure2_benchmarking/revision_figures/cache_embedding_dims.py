"""Cache the embedding width of every scored model, per dataset.

``plot_scgraph_bars.py`` puts the embedding dimensionality on the x axis --
``Tripso_S_train\n(2048)`` -- because dimensionality is a live confounder in this
benchmark (256 to 2048 across methods). But no scGraph CSV stores it: the HuggingFace
embedding datasets declare a variable-length ``Sequence`` feature, so the width has to be
read from an actual row.

This script does that once and writes a tiny CSV that the plot script reads instead, so
plotting needs nothing but pandas + matplotlib (no mounted embeddings, no ``datasets``).

The width is read with ``load_embedding_dims`` from
``02.2_benchmark_scFM/evaluation_metrics/scgraph/plot_combined.py``, which is imported
rather than reimplemented. The only difference is that a *per-seed* path is preferred over
the registry default: the registry entry hardcodes ``seed_0``, and for an arm whose seed 0
is missing (endometrium ``Tripso_Tahoe_*``) that would report no dimension at all.

Re-run this after new embeddings are added; it is cheap and idempotent.

Environment: /software/cellgen/team292/mm58/venvs/state_2026/bin/activate
             (needs `datasets`; the same venv the scGraph runners use)

Usage:
    python cache_embedding_dims.py                  # both datasets
    python cache_embedding_dims.py --dataset endom
"""

import argparse
import importlib
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(HERE)

# Where each dataset's scGraph runner (and its MODEL_PATHS registry) lives.
SCGRAPH_DIRS = {
    "jiang": os.path.join(REPRO_ROOT, "02.2_benchmark_scFM",
                          "evaluation_metrics", "scgraph"),
    "endom": os.path.join(REPRO_ROOT, "02.2_benchmark_scFM_endom",
                          "evaluation_metrics", "scgraph"),
    "tahoe": os.path.join(REPRO_ROOT, "10_revisions_tahoe",
                          "evaluation_metrics", "scgraph"),
    # zhu keys its registry per ARM with no seeds at all (run_scgraph_null_zhu.py is
    # seed-0 only), and defines no SEEDED_MODELS -- so candidate_paths() falls straight
    # through to MODEL_PATHS, which is exactly right here.
    "zhu": os.path.join(REPRO_ROOT, "11.2_zhu_tcells", "evaluations", "scgraph"),
}

_SEED_RE = re.compile(r"__seed\d+$")


def _load_runner(dataset):
    """Import ``run_scgraph_<dataset>`` from that dataset's scgraph directory."""
    d = SCGRAPH_DIRS[dataset]
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(f"run_scgraph_{dataset}")


def dims_for(dataset):
    """{method: n_dims} for every model the dataset's runner registers.

    Walks the seeded Tripso arms seed by seed (the registry path is hardcoded to seed 0,
    which is absent for some arms) and falls back to the registry path for the
    single-run scFM baselines.
    """
    from datasets import load_from_disk

    base = _load_runner(dataset)
    is_complete = getattr(base, "is_complete_split", os.path.isdir)
    gps = list(getattr(base, "GPS", []) or getattr(base, "KEYS", []))
    # The endometrium runner keys comparisons (WNT_lineage) but the embedding COLUMN is
    # the GP name (WNT), so ask the comparison table for the real column names too.
    for cfg in getattr(base, "COMPARISONS", {}).values():
        gp = cfg.get("gp") if isinstance(cfg, dict) else None
        if gp and gp not in gps:
            gps.append(gp)

    seeded = getattr(base, "SEEDED_MODELS", {})
    seeds = getattr(base, "SEEDS", [0, 1, 2])
    seed_paths = (getattr(base, "_ablation_seed_paths", None)
                  or getattr(base, "_tripso_seed_paths", None))

    def candidate_paths(name):
        """Every split path worth trying for ``name``, most-likely-present first."""
        if name in seeded and seed_paths is not None:
            run_dir, output_sub = seeded[name]
            out = []
            for s in seeds:
                out.extend(seed_paths(run_dir, s, output_sub))
            return out
        return list(base.MODEL_PATHS[name])

    dims = {}
    for name in base.MODEL_PATHS:
        # The tahoe runner discovers arms from disk and keys MODEL_PATHS per SEED
        # (``Tripso_GF_train__seed0``), where jiang/endom key it per ARM and resolve seeds
        # via SEEDED_MODELS. The plot script looks dims up AFTER strip_seed(), so the CSV
        # has to be keyed by the arm either way -- take the first seed that resolves and
        # skip the rest, since every seed of an arm has the same width by construction.
        arm = _SEED_RE.sub("", name)
        if arm in dims:
            continue
        path = next((p for p in candidate_paths(name) if is_complete(p)), None)
        if path is None:
            print(f"  [skip] {name}: no complete embedding split on disk")
            continue
        try:
            ds = load_from_disk(path)
            col = next((g for g in gps if g in ds.column_names), None)
            if col is None:
                print(f"  [skip] {name}: none of {gps} is a column of {path}")
                continue
            dims[arm] = len(ds[0][col])
            print(f"  [ok]   {arm}: {dims[arm]} dims  ({col} @ {path})")
        except Exception as exc:                                    # noqa: BLE001
            print(f"  [warn] {name}: {exc}")

    # X_scVI and any other atlas obsm are not in MODEL_PATHS (build() adds them from the
    # h5ad), and they are excluded from these figures anyway -- no lookup needed.
    return dims


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=sorted(SCGRAPH_DIRS),
                    choices=sorted(SCGRAPH_DIRS))
    args = ap.parse_args()

    for dataset in args.dataset:
        print(f"=== embedding dims | {dataset} ===")
        dims = dims_for(dataset)
        if not dims:
            print(f"  [warn] nothing found for {dataset}; not writing a CSV")
            continue
        out = os.path.join(HERE, f"embedding_dims_{dataset}.csv")
        (pd.Series(dims, name="n_dims").rename_axis("method")
           .sort_index().to_frame().to_csv(out))
        print(f"wrote {len(dims)} methods -> {out}")


if __name__ == "__main__":
    sys.exit(main())
