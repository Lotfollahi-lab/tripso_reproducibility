"""Generate cell + GP embeddings from the trained Lite *base* model.

Mirrors ``scripts/03_eval_embeddings.py`` but loads the Lite base checkpoint
(``model_type='Lite'``). The per-GP ``GP_*`` embedding columns produced here are
the base GP-encoder outputs — identical in form to those extracted from the
Global model — so downstream linear probing / GP-correlation work unchanged.

Usage:
    python scripts_lite/03_eval_embeddings_lite.py --run lite     --seed 0
    python scripts_lite/03_eval_embeddings_lite.py --run lite_5gp --seed 0

Outputs (inside the run's output_base/):
    runs/{run}/seed_{s}/output_base/embeddings/{train,val,test}_set/
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, LITE_RUNS,
    get_tokenized_dir, get_lite_model_dir,
)

import tripso


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='lite', choices=list(LITE_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed

    run_cfg = LITE_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid: {run_cfg['seeds']}")

    dataset_path = get_tokenized_dir(run_cfg['tokenization'])
    output_dir = get_lite_model_dir(run_name, seed)

    ckpt = os.path.join(output_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Lite base model checkpoint not found: {ckpt}")

    print(f'\n=== Generating embeddings | Lite | run={run_name} | seed={seed} ===')

    gp_eval = tripso.gpEval(
        dataset_path=dataset_path,
        gpdb_path=GPDB_PATH,
        output_dir=output_dir,
        tissue='zeng',
        model_type='Lite',
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Generating {split} embeddings...')
        gp_eval.generate_embeddings(split=split, precision='16-mixed')

    print(f'\nDone. Embeddings -> {output_dir}/embeddings/')


if __name__ == '__main__':
    main()
