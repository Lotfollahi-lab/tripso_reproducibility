"""Generate cell + GP embeddings for a trained model.

Usage:
    python scripts/03_eval_embeddings.py --run main --seed 0
    python scripts/03_eval_embeddings.py --run main --seed 0 \
        --gp_aggregation mean --stage base

Outputs (inside the run's output_global/ or output_base/):
    runs/{run}/seed_{s}/output_global/embeddings/{train,val,test}_set/

gp_aggregation='cls' (default) is the normal path: each GP is the <GP> token of
its trained per-GP transformer.

gp_aggregation='mean' is the nonlinearity ablation: the SAME checkpoint and the
SAME trained gene encoder, but every per-GP transformer is replaced by a masked
mean over that GP's genes (tripso's gpMeanEval / TripsoMeanWrapper). Nothing is
retrained -- a fresh forward pass through the trained gene encoder produces the
per-gene output embeddings, and the mean over each GP's genes replaces the <GP>
token. Written to a sibling output_{stage}_gpmean/ so the originals are untouched.

Why no retraining is needed: GeneWrapper.forward returns gene_emb as
.clone().detach() (tripso Models/gp_model.py), so the GP-level loss never
back-propagates into the gene encoder. The gene embeddings pooled here are
therefore bit-identical to the ones the trained per-GP transformer sees -- the
aggregator is the only difference. This holds for these runs because they use
fm_encoder_pkg='from_scratch', i.e. GeneWrapper.

Dimensionality: dim_red lives inside the GENE encoder, not the per-GP encoder,
so the pooled vectors are already gp_latent_size-dimensional. gpMean embeddings
therefore have the same width as the standard <GP> token (256 for 'main').
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, TRAINING_RUNS,
    get_tokenized_dir, get_model_dir, get_base_model_dir, get_global_model_dir,
)

import tripso
from tripso.Evaluate.downstream import gpMeanEval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--gp_aggregation', default='cls', choices=['cls', 'mean'],
                        help="How each GP is pooled. 'cls' (default) is the per-GP "
                             "transformer's <GP> token -> output_{stage}/embeddings/. "
                             "'mean' replaces the per-GP transformers with a masked "
                             "mean over the GP's genes, reusing the same checkpoint "
                             "-> output_{stage}_gpmean/embeddings/.")
    parser.add_argument('--stage', default=None, choices=['base', 'global'],
                        help="Which trained stage to read. Defaults to the run's "
                             "model_type. gpMean is normally run on 'base', so the "
                             "aggregator is the only thing that changes.")
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not defined for run '{run_name}'. "
                         f"Valid: {run_cfg['seeds']}")

    # Evaluate on `eval_tokenization` if defined (e.g. holdout runs evaluate on
    # the full 'main' dataset); otherwise fall back to the training tokenization.
    eval_tokenization = run_cfg.get('eval_tokenization', run_cfg['tokenization'])
    dataset_path = get_tokenized_dir(eval_tokenization)

    # Use the run's model_type (default 'Global'); Base-only runs (e.g. the
    # cell-holdout runs that skip the Global stage) resolve to the Base dir.
    # --stage overrides it, which is how gpMean reads the Base checkpoint of a
    # run whose default stage is Global (e.g. 'main').
    if args.stage is None:
        model_type = run_cfg.get('model_type', 'Global')
        ckpt_dir = get_model_dir(run_name, seed)
    else:
        model_type = args.stage.capitalize()
        ckpt_dir = (get_base_model_dir(run_name, seed) if args.stage == 'base'
                    else get_global_model_dir(run_name, seed))

    # The checkpoint is always read from ckpt_dir; only the WRITE location moves
    # for the mean arm, so the trained run's own embeddings are never touched.
    if args.gp_aggregation == 'mean':
        evaluator_cls = gpMeanEval
        output_dir = ckpt_dir + '_gpmean'
    else:
        evaluator_cls = tripso.gpEval
        output_dir = ckpt_dir

    # Per-run gpdb (e.g. the GATA1+TAL1-merged run) must match what the model was
    # trained with, so the reconstructed GP buffers/embedding columns line up.
    gpdb_path = run_cfg.get('gpdb_path', GPDB_PATH)

    ckpt = os.path.join(ckpt_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{model_type} model checkpoint not found: {ckpt}")

    print(f'\n=== Generating embeddings | run={run_name} | seed={seed} ===')
    print(f'  model_type: {model_type}  |  eval dataset: {eval_tokenization}')
    print(f'  gp_aggregation: {args.gp_aggregation}')
    print(f'  checkpoint from: {ckpt_dir}')
    print(f'  writing to:      {output_dir}')

    gp_eval = evaluator_cls(
        dataset_path=dataset_path,
        gpdb_path=gpdb_path,
        # Checkpoint is read from path_to_trained_model/checkpoints/last.ckpt while
        # embeddings go under output_dir, so the mean arm shares the trained run's
        # checkpoint without writing into its directory.
        path_to_trained_model=ckpt_dir,
        output_dir=output_dir,
        tissue='zeng',
        model_type=model_type,
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Generating {split} embeddings...')
        gp_eval.generate_embeddings(split=split, precision='16-mixed')

    print(f'\nDone. Embeddings -> {output_dir}/embeddings/')


if __name__ == '__main__':
    main()
