"""Linear probing: classify AuthorCellType_Broad using a single GP embedding.

Loads GP embeddings from a trained Base model, trains a logistic regression on
the train split, and reports per-class and weighted F1 on the test split.

Usage:
    python scripts/05_linear_probing.py --seed 0 --gp GP_IKZF1
    python scripts/05_linear_probing.py --seed 0 --gp GP_IKZF1_50
    python scripts/05_linear_probing.py --seed 0 --gp REACTOME_CARDIAC_CONDUCTION
    python scripts/05_linear_probing.py --run ikzf1_cardiac --seed 0 --gp GP_IKZF1_CARDIAC

Outputs:
    evaluations/linear_probing/{run}/seed_{s}/{gp}/metrics.json
"""

import argparse
import json
import os

import numpy as np
from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS     = ['noisy_gp', 'ikzf1_cardiac']


def base_model_dir(run: str, seed: int) -> str:
    return os.path.join(ROOT_DIR, 'runs', run, f'seed_{seed}', 'output_base')

def eval_dir(run: str, seed: int, gp: str) -> str:
    return os.path.join(ROOT_DIR, 'evaluations', 'linear_probing', run, f'seed_{seed}', gp)


def load_gp_embedding(hf_dataset, gp_name: str) -> np.ndarray:
    if gp_name not in hf_dataset.column_names:
        raise KeyError(
            f"GP '{gp_name}' not found in embeddings. "
            f"Available GP columns: {[c for c in hf_dataset.column_names if c.startswith('GP_') or c.startswith('REACTOME_')]}"
        )
    return np.array(hf_dataset[gp_name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int, choices=[0, 1, 2])
    parser.add_argument('--gp', required=True,
                        help='GP column name, e.g. GP_IKZF1, GP_IKZF1_50, REACTOME_CARDIAC_CONDUCTION')
    parser.add_argument('--run', default='noisy_gp', choices=RUNS)
    args = parser.parse_args()

    seed    = args.seed
    gp_name = args.gp
    run     = args.run

    emb_dir = os.path.join(base_model_dir(run, seed), 'embeddings')
    train_ds = load_from_disk(os.path.join(emb_dir, 'train_set'))
    test_ds  = load_from_disk(os.path.join(emb_dir, 'test_set'))

    print(f'\n=== Linear probing | run={run} | seed={seed} | GP={gp_name} ===')

    X_train = load_gp_embedding(train_ds, gp_name)
    X_test  = load_gp_embedding(test_ds,  gp_name)

    label_col = 'AuthorCellType_Broad'
    if label_col not in train_ds.column_names:
        for col in train_ds.column_names:
            if col.lower() == label_col.lower():
                label_col = col
                break
        else:
            raise KeyError(f"Column '{label_col}' not found. Available: {train_ds.column_names}")

    y_train_raw = train_ds[label_col]
    y_test_raw  = test_ds[label_col]

    le = LabelEncoder()
    le.fit(y_train_raw)
    y_train = le.transform(y_train_raw)
    y_test  = le.transform(y_test_raw)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    report      = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    macro_f1    = f1_score(y_test, y_pred, average='macro')
    per_class_f1 = {cls: report[cls]['f1-score'] for cls in le.classes_}

    metrics = {
        'per_class_f1': per_class_f1,
        'weighted_f1':  weighted_f1,
        'macro_f1':     macro_f1,
        'gp':           gp_name,
        'run':          run,
        'seed':         seed,
        'n_train':      len(y_train),
        'n_test':       len(y_test),
        'n_classes':    len(le.classes_),
        'classes':      list(le.classes_),
    }

    out_dir = eval_dir(run, seed, gp_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'  Weighted F1: {weighted_f1:.4f}  |  Macro F1: {macro_f1:.4f}')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
