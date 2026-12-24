"""Linear probing (Lite): classify AuthorCellType_Broad using a single GP embedding.

Same logic as ``scripts/05_linear_probing.py`` but reads the per-GP embeddings
from the Lite *base* model (``output_base/embeddings/``) and writes metrics under
``evaluations/linear_probing/{run}/``.

Trains a logistic regression on the train set and reports per-class / weighted /
macro F1 on the test set.

Usage:
    python scripts_lite/05_linear_probing_lite.py --run lite     --seed 0 --gp GP_TAL1
    python scripts_lite/05_linear_probing_lite.py --run lite_5gp --seed 0 --gp GP_GATA1

Outputs:
    evaluations/linear_probing/{run}/seed_{s}/{gp}/metrics.json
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
    LITE_RUNS, EVAL_GPS,
    get_lite_model_dir, get_eval_dir,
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
    parser.add_argument('--run', default='lite', choices=list(LITE_RUNS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--gp', required=True,
                        help='GP name, e.g. GP_TAL1. Must exist in the Lite embeddings.')
    args = parser.parse_args()

    run_name = args.run
    seed = args.seed
    gp_name = args.gp

    if seed not in LITE_RUNS[run_name]['seeds']:
        raise ValueError(f"Seed {seed} not valid for run '{run_name}'. "
                         f"Valid: {LITE_RUNS[run_name]['seeds']}")

    emb_dir = os.path.join(get_lite_model_dir(run_name, seed), 'embeddings')

    train_ds = load_from_disk(os.path.join(emb_dir, 'train_set'))
    test_ds  = load_from_disk(os.path.join(emb_dir, 'test_set'))

    print(f'\n=== Linear probing | Lite | run={run_name} | seed={seed} | GP={gp_name} ===')

    X_train = load_gp_embedding(train_ds, gp_name)
    X_test  = load_gp_embedding(test_ds,  gp_name)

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
    y_test_raw  = test_ds[label_col]

    le = LabelEncoder()
    le.fit(y_train_raw)
    y_train = le.transform(y_train_raw)
    y_test  = le.transform(y_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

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
        'seed': seed,
        'n_train': len(y_train),
        'n_test': len(y_test),
        'n_classes': len(le.classes_),
        'classes': list(le.classes_),
    }

    out_dir = os.path.join(get_eval_dir('linear_probing', run_name, seed), gp_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'  Weighted F1: {weighted_f1:.4f}  |  Macro F1: {macro_f1:.4f}')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
