"""Compute GP importance scores via ablation 
Set GP emb to random noise (gpAblationRandEval).

For each GP, the model is run with that GP masked; importance = 1 - cosine_similarity
between the ablated and full embeddings. Results are saved as h5ad files per split.

Intended for: main(seeds 0-2), no_irf2(seed 0), no_irf1(seed 0), no_gata2(seed 0).

Usage:
    python scripts/04_gp_importance.py --run main  --seed 0
    python scripts/04_gp_importance.py --run no_irf2 --seed 0

Outputs:
    evaluations/gp_importance/{run}/seed_{s}/{train,val,test}_set.h5ad
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, TRAINING_RUNS, GP_IMPORTANCE_RUNS,
    get_tokenized_dir, get_global_model_dir, get_eval_dir,
)

from tripso.Evaluate.downstream import gpAblationRandEval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid: {run_cfg['seeds']}")

    dataset_path = get_tokenized_dir(run_cfg['tokenization'])
    global_model_dir = get_global_model_dir(run_name, seed)
    output_dir = get_eval_dir('gp_importance', run_name, seed)
    os.makedirs(output_dir, exist_ok=True)

    ckpt = os.path.join(global_model_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Global model checkpoint not found: {ckpt}")

    print(f'\n=== GP importance (ablation) | run={run_name} | seed={seed} ===')

    gp_ablation = gpAblationRandEval(
        dataset_path=dataset_path,
        gpdb_path=GPDB_PATH,
        output_dir=output_dir,
        model_type='Global',
        tissue='zeng',
        main_ckpt_dir=global_model_dir,
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Processing {split}...')
        gp_ablation.generate_embeddings(split=split, precision='16-mixed')

    print(f'\nDone. GP importance h5ads -> {output_dir}')


if __name__ == '__main__':
    main()
