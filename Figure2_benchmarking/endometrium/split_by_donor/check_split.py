"""
Assert that the generated embeddings really honour the held-out-donor split.

tripso's default behaviour is to re-draw a random 80/10/10 split at embedding time, so a
mis-wired --split_indices would produce embeddings that look perfectly normal while
leaking held-out donors into the train set. This checks the barcodes that actually came
out of the model against the split file, and additionally confirms no donor appears on
both sides. Run it before eval_split.py, not after.

Usage
-----
    python check_split.py                 # all seeds of the donor-split arm
    python check_split.py --seeds 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

ROOT_DIR = Path(__file__).parent.resolve()

ENDOM_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/endometrium"
)
DATA_DIR = ENDOM_DIR / "data/processed/input_dataset"

SPLIT_PATH = ROOT_DIR / "splits" / "donor_holdout.npz"
ASSIGN_PATH = ROOT_DIR / "splits" / "donor_holdout_assignment.csv"
RUN_ROOT = ROOT_DIR / "runs" / "geneformer_donor_holdout"

SEEDS = [0, 1, 2]


def main():
    p = argparse.ArgumentParser(description="Verify the donor split survived training.")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()

    split = np.load(str(SPLIT_PATH))
    assign = pd.read_csv(ASSIGN_PATH)
    ds = load_from_disk(str(DATA_DIR))
    tok_idx = np.asarray(ds["idx"], dtype=object)

    expected = {name: set(tok_idx[split[name]]) for name in ("train", "val", "test")}
    print(f"Split file: {SPLIT_PATH}")
    print(f"  expected train {len(expected['train'])}, val {len(expected['val'])}, "
          f"test {len(expected['test'])} cells")

    # Donor disjointness is a property of the split file, independent of any run.
    by_split = assign.groupby("split")["genotype"].apply(set)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = by_split.get(a, set()) & by_split.get(b, set())
        assert not shared, f"donors in both {a} and {b}: {sorted(shared)}"
    print(f"  donors are disjoint across splits "
          f"({', '.join(f'{k}={len(v)}' for k, v in by_split.items())})")

    failures = []
    for seed in args.seeds:
        emb_dir = RUN_ROOT / f"seed_{seed}" / "output_base" / "embeddings"
        print(f"\nseed {seed}: {emb_dir}")
        if not emb_dir.exists():
            print("  [SKIP] embeddings not generated yet")
            continue

        for name in ("train", "test"):
            path = emb_dir / f"{name}_set"
            if not path.exists():
                failures.append(f"seed {seed}: {path} missing")
                print(f"  [FAIL] {name}_set missing")
                continue

            got = set(load_from_disk(str(path))["idx"])
            want = expected[name]
            if got != want:
                failures.append(
                    f"seed {seed} {name}_set: {len(got)} cells, "
                    f"{len(got - want)} not in the split's {name}, "
                    f"{len(want - got)} missing from it"
                )
                print(f"  [FAIL] {name}_set does not match the split "
                      f"({len(got)} vs {len(want)} cells)")
            else:
                print(f"  [OK]   {name}_set matches the split exactly ({len(got)} cells)")

    if failures:
        print("\nFAILED:")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)
    print("\nAll checked embeddings honour the held-out-donor split.")


if __name__ == "__main__":
    main()
