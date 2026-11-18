"""Generate cell + GP embeddings for a trained base model.

Usage:
    python scripts/04_eval_embeddings.py --run main --seed 0
    python scripts/04_eval_embeddings.py --run main --seed 1 --splits test

Outputs (inside the run's output_base/):
    runs/{run}/seed_{s}/output_base/embeddings/{train,val,test}_set/

The seed-0 embeddings of the `main` run define the canonical train/val/test split —
and every seed reproduces exactly that split, because gpEval is always constructed
with seed=DATA_SEED (0), never the model seed. See DATA_SEED below.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, TRAINING_RUNS,
    get_tokenized_dir, get_base_model_dir,
)

import tripso


# The train/val/test partition seed, passed to gpEval INSTEAD of the model seed.
# gpEval has a single `seed` and hands it straight to txDataModule
# (Evaluate/downstream.py -> txDataModule(seed=self.seed)), where it seeds the generator
# of the train/val/test `random_split`. 03_train.py pins the training split with
# data_seed=0 while varying the model seed, so passing the model seed here would embed a
# DIFFERENT split than the model was trained on. It is a no-op at seed 0 and is what makes
# the seed grid (0/1/2) comparable. The checkpoint is located as
# output_dir/checkpoints/last.ckpt, independent of seed, so this cannot change which
# model is loaded.
DATA_SEED = 0

SPLITS = ['train', 'val', 'test']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--splits', nargs='+', default=SPLITS, choices=SPLITS,
                        help='Splits to embed (default: all three). The evaluations that '
                             'run across seeds (06_cosine_condition, scgraph) are '
                             'test-only, so `--splits test` is enough for seeds 1/2.')
    args = parser.parse_args()

    run_name, seed = args.run, args.seed

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid: {run_cfg['seeds']}")

    dataset_path = get_tokenized_dir()

    model_type = 'Base'
    output_dir = get_base_model_dir(run_name, seed)

    ckpt = os.path.join(output_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{model_type} model checkpoint not found: {ckpt}")

    print(f'\n=== Generating embeddings | run={run_name} | seed={seed} '
          f'| data_seed={DATA_SEED} ===')
    print(f'  model_type: {model_type}  splits: {args.splits}')

    gp_eval = tripso.gpEval(
        dataset_path=dataset_path,
        gpdb_path=GPDB_PATH,
        output_dir=output_dir,
        tissue='zhu_tcells',
        model_type=model_type,
        seed=DATA_SEED,   # NOT the model seed — see DATA_SEED above.
    )

    for split in args.splits:
        print(f'  Generating {split} embeddings...')
        gp_eval.generate_embeddings(split=split, precision='16-mixed')

    print(f'\nDone. Embeddings -> {output_dir}/embeddings/')


if __name__ == '__main__':
    main()
