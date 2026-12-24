"""Score named runs_tripso gene-embedding arms with the endometrium kNN + LR probe, per seed.

Scores any named ``runs_tripso`` arm across seeds, under the labels used by the scGraph
benchmark, so the probe and scGraph results describe the same models:

    scGraph label        runs_tripso dir              scored here as
    Tripso_GF_train      geneformer_update_emb        Tripso_GF_train/seed_{0,1,2}
    Tripso_GF_frozen     geneformer                   Tripso_GF_frozen/seed_{0,1,2}
    Tripso_STATE_train   state_learned_update_emb     Tripso_STATE_train/seed_{0,1,2}
    Tripso_STATE_frozen  state_learned                Tripso_STATE_frozen/seed_{0,1,2}

The metric pipeline is ``run_evaluation`` imported from ``eval.py`` -- the same function the
scFM baselines and the split_by_donor arms go through -- so the numbers are computed
identically to the rest of the benchmark. Only the embedding path and the output label
change. Both tasks it scores are kept:

    WNT  -> epithelial cell type (``celltype``, and the broad Ciliated vs Secretory
            ``ct_broad``), over cells whose celltype matches Glandular|Luminal|Ciliated
    TGFb -> menstrual stage (Proliferative vs Secretory) in Mesenchymal cells

Split note
----------
Every arm here reads its own run's ``output_base/embeddings/{train,test}_set``, which is
tripso's random 80/10/10 pinned by ``train_tripso.DATA_SEED = 0``. That is the SAME
partition for every arm and seed (data_seed is deliberately not the model seed), so the
seeds differ only in model initialisation. ``eval_baselines_splits.py`` scores the
Expimap/Spectra baselines on the same partition.

Outputs
-------
    evaluation_metrics/linear_probing_seeds/{label}/seed_{n}/knn/
    evaluation_metrics/linear_probing_seeds/{label}/seed_{n}/logistic_regression/
        celltype_id_from_WNT.csv, ct_broad_id_from_WNT.csv, stage_id_from_TGFb.csv

Usage
-----
    python eval_tripso_arms.py --list                    # what is on disk, score nothing
    python eval_tripso_arms.py                           # Tripso_GF_train, seeds 0 1 2
    python eval_tripso_arms.py --arms Tripso_GF_train Tripso_GF_frozen
    python eval_tripso_arms.py --arms Tripso_STATE_train --seeds 0
    python eval_tripso_arms.py --lr-only --out-suffix _fixciliated   # LR head only, into
                                                  # linear_probing_seeds_fixciliated/
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()

# The metric pipeline is imported, never re-implemented -- see the module docstring.
sys.path.insert(0, str(ROOT_DIR))
from eval import run_evaluation  # noqa: E402

OUTPUT_BASE = ROOT_DIR / "evaluation_metrics" / "linear_probing_seeds"
TRIPSO_RUNS = ROOT_DIR / "runs_tripso"

# Label -> runs_tripso subdirectory. Labels are the scGraph registry names
# (evaluation_metrics/scgraph/run_scgraph_endom.py), so a figure can join the two by name.
ARMS = {
    "Tripso_GF_train": "geneformer_update_emb",
    "Tripso_GF_frozen": "geneformer",
    "Tripso_STATE_train": "state_learned_update_emb",
    "Tripso_STATE_frozen": "state_learned",
}
DEFAULT_ARMS = ["Tripso_GF_train"]
SEEDS = [0, 1, 2]


def emb_path(arm, seed):
    return TRIPSO_RUNS / ARMS[arm] / f"seed_{seed}" / "output_base" / "embeddings"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--list", action="store_true",
                   help="Print every arm/seed and whether its embeddings are on disk, "
                        "then exit without scoring anything.")
    p.add_argument("--out-suffix", default="",
                   help="Append to the output dir name: linear_probing_seeds{suffix}/.")
    p.add_argument("--lr-only", action="store_true",
                   help="Skip the kNN head; score logistic regression only.")
    args = p.parse_args()
    out_base = OUTPUT_BASE.with_name(OUTPUT_BASE.name + args.out_suffix)

    if args.list:
        for arm in ARMS:
            for seed in SEEDS:
                path = emb_path(arm, seed)
                have = [s for s in ("train_set", "test_set") if (path / s).is_dir()]
                print(f"  {arm:<20} seed {seed}  "
                      f"{'+'.join(have) if have else 'MISSING':<20} {path}")
        return 0

    out_base.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        for seed in args.seeds:
            path = emb_path(arm, seed)
            # run_evaluation skips with a message when a split is absent, but saying which
            # arm was asked for is more useful than its generic "Embeddings not found".
            if not (path / "train_set").is_dir() or not (path / "test_set").is_dir():
                print(f"  [SKIP] {arm} seed {seed}: no train/test split at {path}")
                continue
            print(f"\n### {arm} | seed {seed} | {path}")
            run_evaluation(model_name=ARMS[arm], output_dir=out_base,
                           emb_path=path, out_label=f"{arm}/seed_{seed}",
                           knn=not args.lr_only)

    print(f"\nDone -> {out_base}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
