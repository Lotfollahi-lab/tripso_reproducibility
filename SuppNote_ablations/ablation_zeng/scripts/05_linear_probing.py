"""Linear probing: classify AuthorCellType_Broad using a single GP embedding.

Loads val-set GP embeddings from a trained Global model, trains a logistic
regression on the train set, and reports per-class and weighted F1 on the
val set.

Usage:
    python scripts/05_linear_probing.py --run main --seed 0 --gp GP_TAL1
    python scripts/05_linear_probing.py --run 5gp  --seed 0 --gp GP_GATA1

Outputs:
    evaluations/linear_probing/{run}/seed_{s}/{gp}/metrics.json
        {
          "per_class_f1": {"HSC MPP": 0.82, ...},
          "weighted_f1":  0.79,
          "macro_f1":     0.75
        }
"""

import argparse
import json
import os
import sys

import numpy as np
from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    TRAINING_RUNS, EVAL_GPS,
    get_model_dir, get_eval_dir, get_base_model_dir, get_global_model_dir,
)


def load_gp_embedding(hf_dataset, gp_name: str) -> np.ndarray:
    """Extract the embedding matrix for one GP from a HuggingFace dataset."""
    if gp_name not in hf_dataset.column_names:
        raise KeyError(
            f"GP '{gp_name}' not found in embeddings. "
            f"Available: {[c for c in hf_dataset.column_names if c.startswith('GP_')]}"
        )
    return np.array(hf_dataset[gp_name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, choices=list(TRAINING_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--gp', required=True,
                        help='GP name, e.g. GP_TAL1. Must exist in this run\'s embeddings.')
    parser.add_argument('--gp_aggregation', default='cls', choices=['cls', 'mean'],
                        help="Which GP embeddings to probe. 'cls' (default) reads the "
                             "run's normal output_{stage}/embeddings/. 'mean' reads the "
                             "nonlinearity-ablation embeddings written by "
                             "03_eval_embeddings.py --gp_aggregation mean, and writes "
                             "its metrics under the run label '{run}_gpmean' so the two "
                             "never collide.")
    parser.add_argument('--stage', default=None, choices=['base', 'global'],
                        help="Which stage's embeddings to read. Defaults to the run's "
                             "model_type. gpMean arms are normally 'base'.")
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed
    gp_name = args.gp

    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not valid for run '{run_name}'. Valid: {run_cfg['seeds']}")

    # get_model_dir honours the run's model_type: Global runs -> output_global,
    # Base-only runs (holdouts, gene-emb ablation) -> output_base. --stage overrides
    # it, which is how the gpMean arm reads the Base stage of a Global run.
    if args.stage is None:
        model_dir = get_model_dir(run_name, seed)
    else:
        model_dir = (get_base_model_dir(run_name, seed) if args.stage == 'base'
                     else get_global_model_dir(run_name, seed))

    # The mean arm lives in a sibling dir and is reported under its own run label,
    # so '{run}' and '{run}_gpmean' can be loaded independently by the figures.
    eval_label = run_name
    if args.gp_aggregation == 'mean':
        model_dir = model_dir + '_gpmean'
        eval_label = f'{run_name}_gpmean'

    emb_dir = os.path.join(model_dir, 'embeddings')

    train_ds = load_from_disk(os.path.join(emb_dir, 'train_set'))
    test_ds   = load_from_disk(os.path.join(emb_dir, 'test_set'))

    print(f'\n=== Linear probing | run={run_name} | seed={seed} | GP={gp_name} ===')

    X_train = load_gp_embedding(train_ds, gp_name)
    X_test   = load_gp_embedding(test_ds,   gp_name)

    label_col = 'AuthorCellType_Broad'
    if label_col not in train_ds.column_names:
        # try alternative capitalisation
        for col in train_ds.column_names:
            if col.lower() == label_col.lower():
                label_col = col
                break
        else:
            raise KeyError(f"Column '{label_col}' not found. "
                           f"Available: {train_ds.column_names}")

    y_train_raw = train_ds[label_col]
    y_test_raw   = test_ds[label_col]

    le = LabelEncoder()
    le.fit(y_train_raw)
    y_train = le.transform(y_train_raw)
    y_test   = le.transform(y_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test   = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    macro_f1    = f1_score(y_test, y_pred, average='macro')

    per_class_f1 = {cls: report[cls]['f1-score'] for cls in le.classes_}

    metrics = {
        'per_class_f1': per_class_f1,
        'weighted_f1': weighted_f1,
        'macro_f1': macro_f1,
        'gp': gp_name,
        'run': run_name,
        'gp_aggregation': args.gp_aggregation,
        'emb_dir': emb_dir,
        'seed': seed,
        'n_train': len(y_train),
        'n_test': len(y_test),
        'n_classes': len(le.classes_),
        'classes': list(le.classes_),
    }

    out_dir = os.path.join(get_eval_dir('linear_probing', eval_label, seed), gp_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'  Weighted F1: {weighted_f1:.4f}  |  Macro F1: {macro_f1:.4f}')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
