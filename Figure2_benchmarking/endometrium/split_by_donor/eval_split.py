"""
Score the held-out-donor arm and the random-split arm with identical code.

Both arms are run through `run_evaluation` from the parent eval.py -- the same kNN +
logistic-regression pipeline used for the endometrium tripso runs -- so the only
difference between the two sets of numbers is which cells the model trained on:

    WNT  -> epithelial cell type (celltype, and Ciliated vs Secretory)
    TGFb -> menstrual stage (Proliferative vs Secretory) in Mesenchymal cells

The granular 6-class stage task is not scored: `Stage` is a study-level annotation
convention concentrated in one or two donors per class (Secretory Late exists in a single
donor), so it has no test support under a donor holdout. See split_by_donor/make_splits.py
for the full argument.

The random arm is scored here for all three seeds, so both arms have all three seeds in
one directory tree with one layout for the plotting script.

Outputs
-------
evaluation_metrics/{arm}/seed_{n}/knn/                   celltype, ct_broad, stage
evaluation_metrics/{arm}/seed_{n}/logistic_regression/    "

Usage
-----
    python eval_split.py                       # both arms, seeds 0 1 2
    python eval_split.py --arms donor_split
    python eval_split.py --arms random_split --seeds 0
    python eval_split.py --lr-only --out-suffix _fixciliated   # LR only, into
                                                # evaluation_metrics_fixciliated/
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
PARENT_DIR = ROOT_DIR.parent

# The metric pipeline itself is imported, never re-implemented, so the two arms cannot
# drift from each other or from the rest of the benchmark.
sys.path.insert(0, str(PARENT_DIR))
from eval import run_evaluation  # noqa: E402

OUTPUT_BASE = ROOT_DIR / "evaluation_metrics"
SEEDS = [0, 1, 2]

# arm -> directory holding seed_{n}/output_base/embeddings/
ARM_RUN_ROOT = {
    "donor_split": ROOT_DIR / "runs" / "geneformer_donor_holdout",
    "random_split": PARENT_DIR / "runs_tripso" / "geneformer",
}


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the donor-split and random-split arms.")
    p.add_argument("--arms", nargs="+", default=list(ARM_RUN_ROOT),
                   choices=list(ARM_RUN_ROOT), help="Arms to evaluate (default: both).")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                   help="Seeds to evaluate (default: 0 1 2).")
    p.add_argument("--out-suffix", default="",
                   help="Append to the output dir name: evaluation_metrics{suffix}/.")
    p.add_argument("--lr-only", action="store_true",
                   help="Skip the kNN head; score logistic regression only.")
    return p.parse_args()


def main():
    args = parse_args()
    out_base = OUTPUT_BASE.with_name(OUTPUT_BASE.name + args.out_suffix)
    out_base.mkdir(parents=True, exist_ok=True)

    for arm in args.arms:
        for seed in args.seeds:
            emb_path = ARM_RUN_ROOT[arm] / f"seed_{seed}" / "output_base" / "embeddings"
            if not emb_path.exists():
                print(f"  [SKIP] {arm} seed {seed}: {emb_path} does not exist")
                continue
            run_evaluation(
                "geneformer", out_base,
                emb_path=emb_path, out_label=f"{arm}/seed_{seed}",
                knn=not args.lr_only,
            )

    print("\nAll evaluations complete.")


if __name__ == "__main__":
    main()
