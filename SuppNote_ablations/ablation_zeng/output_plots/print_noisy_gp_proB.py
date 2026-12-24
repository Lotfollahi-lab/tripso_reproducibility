"""Quick terminal report: Pro-B F1 across seeds for the noisy-GP (IKZF1) ablation.

Prints:
  - mean Pro-B F1 (± std) across seeds 0/1/2 for GP_IKZF1 (full, 100%) vs GP_IKZF1_30
  - the three raw per-seed Pro-B F1 values for GP_IKZF1_10

Data: ../10.2_ablation_noisy_gp/evaluations/linear_probing/noisy_gp/seed_{s}/{gp}/metrics.json
"""

import json
import os

import numpy as np

NOISY_ROOT = 'tripso_reproducibility/10.2_ablation_noisy_gp'
RUN_NAME = 'noisy_gp'
SEEDS = [0, 1, 2]
CELL_TYPE = 'Pro-B'


def f1(seed, gp):
    path = os.path.join(NOISY_ROOT, 'evaluations', 'linear_probing', RUN_NAME,
                        f'seed_{seed}', gp, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)['per_class_f1'].get(CELL_TYPE)


def main():
    print(f'Pro-B classification F1 — IKZF1 noise ablation (seeds {SEEDS})\n')

    print('Mean F1 across 3 seeds:')
    for gp, label in [('GP_IKZF1', 'IKZF1 (full, 100%)'), ('GP_IKZF1_30', 'IKZF1_30 (30%)')]:
        vals = [f1(s, gp) for s in SEEDS]
        present = [v for v in vals if v is not None]
        if present:
            print(f'  {label:<20} {np.mean(present):.4f} ± {np.std(present):.4f}  '
                  f'(n={len(present)})')
        else:
            print(f'  {label:<20} [no data]')

    print('\nIKZF1_10 (10%) — raw per-seed F1:')
    for s in SEEDS:
        v = f1(s, 'GP_IKZF1_10')
        print(f'  seed {s}: {v:.4f}' if v is not None else f'  seed {s}: [no data]')


if __name__ == '__main__':
    main()
