"""Standalone linear probe for the Base-training warmup ablation (exploratory).

Background
----------
The training-loss curve (output_plots/plot_j_warmup_collapse.py) cannot compare
the arms before epoch 10: `train/loss_epoch` changes definition at the warmup
boundary (the GP masking terms are only added once `current_epoch >= warmup`,
tripso Trainers/trainer.py). This measures the *downstream* effect instead --
linear-probing F1, which is warmup-agnostic.

It is a standalone script so that it does not overwrite
evaluations/linear_probing/5gp/seed_0/, whose metrics feed figures a/b/c.

Faithfulness to 05_linear_probing.py
------------------------------------
The probe below is a line-for-line replica of scripts/05_linear_probing.py, so
the reference arm '5gp' stays comparable to its 05_linear_probing.py numbers.
Details that matter and MUST NOT be "improved":

  * embeddings dir comes from get_model_dir() -- output_base for the Base-only
    arms, output_global for '5gp'. Never hardcoded.
  * fit on train_set, evaluate on test_set. val_set is not used. Splits are NOT
    concatenated.
  * np.array(ds[gp]) yields float64. Do not use .with_format('numpy') or cast to
    float32: lbfgs is truncated at max_iter, so dtype changes the trajectory.
  * LabelEncoder is fit on TRAIN ONLY.
  * StandardScaler is fit on TRAIN ONLY.
  * LogisticRegression(max_iter=1000, C=1.0, random_state=seed, n_jobs=-1), all
    else sklearn default. lbfgs does NOT converge in 1000 iterations -- the
    reference values *are* the 1000-iteration state, so do not raise max_iter or
    loosen tol.
  * classification_report(..., target_names=le.classes_, output_dict=True) with
    no labels= and no zero_division=; f1_score without zero_division.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 -- the
05_linear_probing.py job was effectively single-threaded, so this removes BLAS
thread count as a source of drift.

What it adds on top
-------------------
Everything below is computed AFTER y_pred, so the fitted model is untouched:

  * loud assertions on the split size, embedding width and dtype, so a wrong
    arm or a mis-set model_type fails instead of quietly producing a bar;
  * a test-set bootstrap 95% CI. Seed 0 is the only seed for every arm, so
    without this a 0.01 F1 gap is uninterpretable. Resampling uses a fixed
    boot_seed that is IDENTICAL across arms, so the plot can form *paired*
    differences from the same resample indices. No refitting -- seconds, not
    minutes.

Usage
-----
    source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
    python scripts/probe_warmup_arms.py --run 5gp_2gpu --seed 0 --gp GP_TAL1
    python scripts/probe_warmup_arms.py --collect     # tidy CSV over all arms

Outputs
-------
    evaluations/linear_probing_warmup/{run}/seed_{s}/{gp}/metrics.json
    evaluations/linear_probing_warmup/warmup_downstream_f1.csv   (--collect)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT_DIR, TRAINING_RUNS, get_eval_dir, get_model_dir  # noqa: E402

# ── Arm registry: single source of truth, imported by the checker and the plot ─
# (run, arm_label, n_epochs_actual, warmup, n_gpu, stage, matched_2x2)
ARMS = [
    ('5gp_2gpu',       '20 ep, warmup 10',                  20, 10, 2, 'Base',        True),
    ('5gp_nowarmup20', '20 ep, no warmup',                  20,  0, 2, 'Base',        True),
    ('5gp_warmup75',   '60 ep, warmup 10 (early-stopped)',  60, 10, 2, 'Base',        True),
    ('5gp_nowarmup75', '75 ep, no warmup',                  75,  0, 2, 'Base',        True),
    ('5gp',            '20 ep, warmup 10 - 4 GPU + Global', 20, 10, 4, 'Base+Global', False),
]
ARM_BY_RUN = {a[0]: a for a in ARMS}

GPS = ['GP_TAL1', 'GP_HOXA9', 'GP_MEIS1', 'GP_GATA1', 'GP_IKZF1']
SEED = 0
EVAL_TYPE = 'linear_probing_warmup'
PUBLISHED_EVAL_TYPE = 'linear_probing'
REF_ARM = '5gp'

# All arms share data_seed=0 (02_train.py) and gpEval(seed=0) (03_eval_embeddings.py),
# so the 80/10/10 split must be byte-identical across arms. These are the '5gp'
# values from 05_linear_probing.py; a mismatch means the wrong embeddings or a different split.
EXPECTED_N_TRAIN = 210356
EXPECTED_N_TEST = 26296
EXPECTED_EMB_DIM = 256

N_BOOT = 1000
BOOT_SEED = 12345          # identical for every arm -> paired deltas in the plot
LABEL_COL = 'AuthorCellType_Broad'


def load_gp_embedding(hf_dataset, gp_name: str) -> np.ndarray:
    """Extract the embedding matrix for one GP. Verbatim from 05_linear_probing.py."""
    if gp_name not in hf_dataset.column_names:
        raise KeyError(
            f"GP '{gp_name}' not found in embeddings. "
            f"Available: {[c for c in hf_dataset.column_names if c.startswith('GP_')]}"
        )
    return np.array(hf_dataset[gp_name])


def bootstrap_f1(y_test, y_pred, class_index, n_boot, boot_seed):
    """Test-set bootstrap percentile CIs for per-class / weighted / macro F1.

    Resamples test rows only and recomputes F1 from the existing predictions --
    the model is never refit. `class_index` fixes the label set so every
    resample returns the same-length per-class vector even when a rare class
    drops out of a draw.

    Returns (per_class_ci, weighted_ci, macro_ci, per_class_draws) where each ci
    is a (lo, hi) tuple of 2.5/97.5 percentiles and per_class_draws is the
    (n_boot, n_classes) matrix, kept so callers can form paired differences.
    """
    rng = np.random.default_rng(boot_seed)
    n = len(y_test)
    per_class = np.empty((n_boot, len(class_index)), dtype=float)
    weighted = np.empty(n_boot, dtype=float)
    macro = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_test[idx], y_pred[idx]
        per_class[b] = f1_score(yt, yp, labels=class_index, average=None, zero_division=0)
        weighted[b] = f1_score(yt, yp, average='weighted', zero_division=0)
        macro[b] = f1_score(yt, yp, labels=class_index, average='macro', zero_division=0)

    def ci(a, axis=0):
        lo, hi = np.percentile(a, [2.5, 97.5], axis=axis)
        return lo, hi

    pc_lo, pc_hi = ci(per_class)
    w_lo, w_hi = ci(weighted)
    m_lo, m_hi = ci(macro)
    return (
        list(zip(pc_lo.tolist(), pc_hi.tolist())),
        (float(w_lo), float(w_hi)),
        (float(m_lo), float(m_hi)),
        per_class,
    )


def probe(run_name, seed, gp_name, n_boot=N_BOOT, boot_seed=BOOT_SEED):
    """Fit the probe for one (arm, GP) and write metrics.json. Returns the dict."""
    run_cfg = TRAINING_RUNS[run_name]
    if seed not in run_cfg['seeds']:
        raise ValueError(f"Seed {seed} not valid for run '{run_name}'. Valid: {run_cfg['seeds']}")

    model_dir = get_model_dir(run_name, seed)
    emb_dir = os.path.join(model_dir, 'embeddings')
    for split in ('train_set', 'test_set'):
        marker = os.path.join(emb_dir, split, 'state.json')
        if not os.path.exists(marker):
            raise FileNotFoundError(
                f'{run_name}: embeddings missing or incomplete ({marker}). '
                f'Run scripts/03_eval_embeddings.py --run {run_name} --seed {seed} first.'
            )

    train_ds = load_from_disk(os.path.join(emb_dir, 'train_set'))
    test_ds = load_from_disk(os.path.join(emb_dir, 'test_set'))

    arm = ARM_BY_RUN[run_name]
    print(f'\n=== warmup probe | run={run_name} ({arm[1]}) | seed={seed} | GP={gp_name} ===')
    print(f'  embeddings: {emb_dir}')

    X_train = load_gp_embedding(train_ds, gp_name)
    X_test = load_gp_embedding(test_ds, gp_name)

    label_col = LABEL_COL
    if label_col not in train_ds.column_names:
        for col in train_ds.column_names:
            if col.lower() == label_col.lower():
                label_col = col
                break
        else:
            raise KeyError(f"Column '{label_col}' not found. "
                           f"Available: {train_ds.column_names}")

    y_train_raw = train_ds[label_col]
    y_test_raw = test_ds[label_col]

    le = LabelEncoder()
    le.fit(y_train_raw)
    y_train = le.transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    # ── Guards. These fire before the expensive fit, and a failure here means a
    #    misrouted arm rather than a real result.
    if X_train.dtype != np.float64 or X_test.dtype != np.float64:
        raise AssertionError(
            f'{run_name}/{gp_name}: expected float64 embeddings (matching '
            f'05_linear_probing.py), got {X_train.dtype}/{X_test.dtype}'
        )
    if X_train.shape[1] != EXPECTED_EMB_DIM:
        raise AssertionError(
            f'{run_name}/{gp_name}: embedding width {X_train.shape[1]} != '
            f'{EXPECTED_EMB_DIM} (gp_latent_size); arms would not be comparable'
        )
    if len(y_train) != EXPECTED_N_TRAIN or len(y_test) != EXPECTED_N_TEST:
        raise AssertionError(
            f'{run_name}/{gp_name}: split is n_train={len(y_train)}, n_test={len(y_test)} '
            f'but every arm must share {EXPECTED_N_TRAIN}/{EXPECTED_N_TEST} '
            f'(data_seed=0, gpEval seed=0). F1 would not be comparable.'
        )
    if not (np.isfinite(X_train).all() and np.isfinite(X_test).all()):
        raise AssertionError(
            f'{run_name}/{gp_name}: non-finite embeddings -- the model may have diverged'
        )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    per_class_f1 = {cls: report[cls]['f1-score'] for cls in le.classes_}

    # ── Additions (post-prediction only) ──
    n_iter = int(np.max(clf.n_iter_))
    class_index = np.arange(len(le.classes_))
    pc_ci, w_ci, m_ci, _ = bootstrap_f1(y_test, y_pred, class_index, n_boot, boot_seed)

    metrics = {
        # ── identical key set to 05_linear_probing.py ──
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
        # ── arm provenance ──
        'arm_label': arm[1],
        'n_epochs_actual': arm[2],
        'warmup': arm[3],
        'n_gpu': arm[4],
        'stage': arm[5],
        'matched_2x2': arm[6],
        'emb_dir': emb_dir,
        'emb_dim': int(EXPECTED_EMB_DIM),
        # ── probe diagnostics ──
        'lbfgs_n_iter': n_iter,
        'converged': bool(n_iter < 1000),
        # ── bootstrap ──
        'per_class_f1_ci': {cls: list(pc_ci[i]) for i, cls in enumerate(le.classes_)},
        'weighted_f1_ci': list(w_ci),
        'macro_f1_ci': list(m_ci),
        'n_boot': n_boot,
        'boot_seed': boot_seed,
    }

    out_dir = os.path.join(get_eval_dir(EVAL_TYPE, run_name, seed), gp_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Persist the test-set predictions (~50 KB) so a PAIRED bootstrap can be
    # formed later without refitting: the delta between two arms must be
    # resampled on the SAME test rows, which needs both arms' predictions
    # side by side. Label codes index `classes` in metrics.json.
    np.save(os.path.join(out_dir, 'y_pred.npy'), y_pred.astype(np.int16))
    np.save(os.path.join(out_dir, 'y_test.npy'), y_test.astype(np.int16))

    print(f'  Weighted F1: {weighted_f1:.4f} [{w_ci[0]:.4f}, {w_ci[1]:.4f}]  |  '
          f'Macro F1: {macro_f1:.4f} [{m_ci[0]:.4f}, {m_ci[1]:.4f}]')
    print(f'  lbfgs n_iter={n_iter} converged={n_iter < 1000}')
    print(f'  Saved -> {out_path}')
    return metrics


def load_metrics(run_name, seed, gp_name, eval_type=EVAL_TYPE):
    """Read one metrics.json, or None if absent. Shared with the checker/plot."""
    path = os.path.join(get_eval_dir(eval_type, run_name, seed), gp_name, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def collect(seed=SEED):
    """Write the tidy long table over every (arm, GP) probed so far."""
    import pandas as pd

    rows, missing = [], []
    for run, label, n_ep, warm, n_gpu, stage, matched in ARMS:
        for gp in GPS:
            m = load_metrics(run, seed, gp)
            if m is None:
                missing.append(f'{run}/{gp}')
                continue
            for cell_type, f1 in m['per_class_f1'].items():
                lo, hi = m.get('per_class_f1_ci', {}).get(cell_type, (None, None))
                rows.append({
                    'run': run, 'arm_label': label, 'n_epochs_actual': n_ep,
                    'warmup': warm, 'n_gpu': n_gpu, 'stage': stage,
                    'matched_2x2': matched, 'seed': seed, 'gp': gp,
                    'cell_type': cell_type, 'f1': f1, 'f1_ci_lo': lo, 'f1_ci_hi': hi,
                    'weighted_f1': m['weighted_f1'], 'macro_f1': m['macro_f1'],
                    'n_train': m['n_train'], 'n_test': m['n_test'],
                    'lbfgs_n_iter': m.get('lbfgs_n_iter'),
                    'converged': m.get('converged'),
                })

    if not rows:
        print('No metrics found yet -- run the probe first.')
        return None

    df = pd.DataFrame(rows)
    out_dir = os.path.join(ROOT_DIR, 'evaluations', EVAL_TYPE)
    out_path = os.path.join(out_dir, 'warmup_downstream_f1.csv')
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f'Collected {len(df)} rows over {df["run"].nunique()} arms -> {out_path}')
    if missing:
        print(f'[warn] {len(missing)} (arm, GP) combos still missing: {", ".join(missing)}')
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', choices=[a[0] for a in ARMS],
                    help='arm to probe (omit with --collect)')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--gp', choices=GPS, help='GP to probe (omit with --collect)')
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    ap.add_argument('--boot-seed', type=int, default=BOOT_SEED,
                    help='keep identical across arms so plot deltas stay paired')
    ap.add_argument('--collect', action='store_true',
                    help='write the tidy CSV over all arms/GPs instead of probing')
    args = ap.parse_args()

    if args.collect:
        collect(args.seed)
        return
    if not args.run or not args.gp:
        ap.error('--run and --gp are required unless --collect is given')
    probe(args.run, args.seed, args.gp, args.n_boot, args.boot_seed)


if __name__ == '__main__':
    main()
