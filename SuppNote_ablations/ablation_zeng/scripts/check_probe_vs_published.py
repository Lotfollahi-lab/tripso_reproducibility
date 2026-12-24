"""Validate probe_warmup_arms.py against the 05_linear_probing.py metrics for '5gp'.

The warmup comparison puts four Base-only arms next to the '5gp' default, which
requires the standalone probe to reproduce scripts/05_linear_probing.py. This
re-probes '5gp' (from the SAME Global embeddings on disk) with the standalone probe
and diffs the two metrics.json files.

Verdicts, per GP:
  PASS  max|delta| < 1e-9   bitwise-equivalent
  WARN  max|delta| < 1e-4   BLAS/CPU drift across 1000 unconverged lbfgs
                            iterations; acceptable, but recorded
  FAIL  otherwise           something real differs -- do not trust the figure

Split identity (n_train / n_test / n_classes / classes) must match EXACTLY
regardless of verdict; a mismatch there means the wrong embeddings or a
different split, and the F1 comparison is meaningless, so it aborts.

If a GP FAILs, check in this order:
  1. OMP_NUM_THREADS=1 (and OPENBLAS_/MKL_) -- the 05_linear_probing.py job was
     effectively single-threaded.
  2. np.array(ds[gp]).dtype must be float64, not float32.
  3. pip freeze | grep -E 'scikit-learn|scipy|numpy'  (reference env:
     sklearn 1.6.1, numpy 1.25.0, scipy 1.15.3).

Usage
-----
    source /software/cellgen/team292/mm58/venvs/tripso_env_2026/bin/activate
    python scripts/check_probe_vs_published.py

Outputs
-------
    evaluations/linear_probing_warmup/selfcheck_5gp_vs_published.csv
    exit code 1 if any GP FAILs or a split mismatches
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT_DIR  # noqa: E402
from probe_warmup_arms import (  # noqa: E402
    EVAL_TYPE, GPS, PUBLISHED_EVAL_TYPE, REF_ARM, SEED, load_metrics,
)

PASS_TOL = 1e-9
WARN_TOL = 1e-4


def main():
    rows, verdicts, aborts = [], [], []

    for gp in GPS:
        pub = load_metrics(REF_ARM, SEED, gp, eval_type=PUBLISHED_EVAL_TYPE)
        new = load_metrics(REF_ARM, SEED, gp, eval_type=EVAL_TYPE)
        if pub is None:
            aborts.append(f'{gp}: reference metrics missing '
                          f'(evaluations/{PUBLISHED_EVAL_TYPE}/{REF_ARM}/seed_{SEED}/{gp})')
            continue
        if new is None:
            aborts.append(f'{gp}: re-probe missing -- run '
                          f'probe_warmup_arms.py --run {REF_ARM} --seed {SEED} --gp {gp}')
            continue

        # Split identity is a precondition, not a tolerance.
        split_ok = (
            pub['n_train'] == new['n_train']
            and pub['n_test'] == new['n_test']
            and pub['n_classes'] == new['n_classes']
            and list(pub['classes']) == list(new['classes'])
        )

        d_w = new['weighted_f1'] - pub['weighted_f1']
        d_m = new['macro_f1'] - pub['macro_f1']
        shared = set(pub['per_class_f1']) & set(new['per_class_f1'])
        max_d_pc = max((abs(new['per_class_f1'][c] - pub['per_class_f1'][c])
                        for c in shared), default=float('nan'))
        worst = max(abs(d_w), abs(d_m), max_d_pc)

        if not split_ok:
            verdict = 'ABORT-SPLIT'
        elif worst < PASS_TOL:
            verdict = 'PASS'
        elif worst < WARN_TOL:
            verdict = 'WARN'
        else:
            verdict = 'FAIL'
        verdicts.append(verdict)

        rows.append({
            'gp': gp,
            'weighted_f1_published': pub['weighted_f1'],
            'weighted_f1_refit': new['weighted_f1'],
            'd_weighted': d_w,
            'macro_f1_published': pub['macro_f1'],
            'macro_f1_refit': new['macro_f1'],
            'd_macro': d_m,
            'max_abs_d_per_class': max_d_pc,
            'n_train_match': pub['n_train'] == new['n_train'],
            'n_test_match': pub['n_test'] == new['n_test'],
            'classes_match': list(pub['classes']) == list(new['classes']),
            'lbfgs_n_iter_refit': new.get('lbfgs_n_iter'),
            'converged_refit': new.get('converged'),
            'verdict': verdict,
        })

    if aborts:
        print('Cannot run the self-check:')
        for a in aborts:
            print(f'  {a}')
        sys.exit(1)

    df = pd.DataFrame(rows)
    out_dir = os.path.join(ROOT_DIR, 'evaluations', EVAL_TYPE)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'selfcheck_5gp_vs_published.csv')
    df.to_csv(out_path, index=False)

    pd.set_option('display.width', 200)
    print(f'\nSelf-check: standalone probe vs 05_linear_probing.py '
          f'({REF_ARM}, seed {SEED}, Global embeddings)\n')
    print(df[['gp', 'weighted_f1_published', 'weighted_f1_refit', 'd_weighted',
              'max_abs_d_per_class', 'lbfgs_n_iter_refit', 'verdict']]
          .to_string(index=False, float_format=lambda x: f'{x:.8f}'))
    print(f'\nSaved -> {out_path}')

    if 'ABORT-SPLIT' in verdicts:
        print('\nABORT: split mismatch -- wrong embeddings or a different data split. '
              'The F1 comparison is meaningless until this is resolved.')
        sys.exit(1)
    if 'FAIL' in verdicts:
        print(f'\nFAIL: {verdicts.count("FAIL")} GP(s) differ by >= {WARN_TOL}. '
              'See the docstring for the diagnosis order. Not safe to plot.')
        sys.exit(1)
    if 'WARN' in verdicts:
        print(f'\nWARN: {verdicts.count("WARN")} GP(s) differ by < {WARN_TOL} '
              '(BLAS drift over truncated lbfgs). Acceptable; recorded in the CSV.')
    else:
        print('\nPASS: standalone probe is bitwise-equivalent to 05_linear_probing.py.')


if __name__ == '__main__':
    main()
