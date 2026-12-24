"""Generate cell + GP embeddings from a trained Base model.

Usage:
    python scripts/03_eval_embeddings.py --seed 0
    python scripts/03_eval_embeddings.py --run ikzf1_cardiac --seed 0

Outputs (inside the run's output_base/):
    runs/{run}/seed_{s}/output_base/embeddings/{train,val,test}_set/
"""

import argparse
import os

import tripso

ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(ROOT_DIR, 'data', 'processed', 'input_dataset', 'noisy_gp')

# run name -> gpdb file prefix (both runs share the noisy_gp tokenization)
RUNS = {
    'noisy_gp':      'gpdb_noisy',
    'ikzf1_cardiac': 'gpdb_ikzf1_cardiac',
}


def gpdb_path(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, f'{RUNS[run]}_seed{seed}.csv')

def base_model_dir(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}', 'output_base')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int, choices=[0, 1, 2])
    parser.add_argument('--run', default='noisy_gp', choices=list(RUNS))
    args = parser.parse_args()

    seed       = args.seed
    run        = args.run
    output_dir = base_model_dir(run, seed)
    this_gpdb  = gpdb_path(run, seed)

    ckpt = os.path.join(output_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f'Base model checkpoint not found: {ckpt}. '
            'Run scripts/02_train.py first.'
        )

    print(f'\n=== Generating embeddings | run={run} | seed={seed} ===')

    gp_eval = tripso.gpEval(
        dataset_path=DATASET_PATH,
        gpdb_path=this_gpdb,
        output_dir=output_dir,
        tissue='zeng',
        model_type='Base',
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Generating {split} embeddings...')
        gp_eval.generate_embeddings(split=split, precision='16-mixed')

    print(f'\nDone. Embeddings -> {output_dir}/embeddings/')


if __name__ == '__main__':
    main()
