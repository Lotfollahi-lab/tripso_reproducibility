"""Gene-embedding grid (emb5_*) summary: one row per arm, F1 + scGraph + freeze QC.

Joins the three result sources for the emb5_* runs:
  * evaluations/linear_probing/{run}/seed_0/{gp}/metrics.json  (05_linear_probing.py)
  * evaluations/scgraph/gene_emb_lookup/scgraph_results_zeng_{key}.csv         (run_scgraph_zeng.py)
  * evaluations/emb5_freeze_qc.csv                             (06_emb5_freeze_qc.py)

Writes evaluations/emb5_summary.csv and prints a markdown table.

Usage:
    python scripts/07_emb5_report.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'output_plots'))

from config import (EMB5_ARMS, EMB5_REFERENCE, EMB5_SEED,  # noqa: E402
                    ROOT_DIR, get_eval_dir)
from _plot_common import COMBOS, gp_short, load_f1  # noqa: E402

SCGRAPH_DIR = os.path.join(ROOT_DIR, 'evaluations', 'scgraph', 'gene_emb_lookup')
SCGRAPH_KEYS = ['gata1_fine', 'gata1_broad']
QC_CSV = os.path.join(ROOT_DIR, 'evaluations', 'emb5_freeze_qc.csv')
OUT_CSV = os.path.join(ROOT_DIR, 'evaluations', 'emb5_summary.csv')


def scgraph_name(label, dim, frozen):
    """Display name used as the obsm key in run_scgraph_zeng.py."""
    return f"Tripso_{label} {dim}d {'frozen' if frozen else 'trainable'}"


def macro_f1(run, seed, gp):
    import json
    path = os.path.join(get_eval_dir('linear_probing', run, seed), gp, 'metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)['macro_f1']


def main():
    arms = [(EMB5_REFERENCE[0], EMB5_REFERENCE[1], 'Geneformer (ref)', 256, True,
             'Tripso_Geneformer256 (ref)')]
    for run, label, dim, frozen in EMB5_ARMS:
        arms.append((run, EMB5_SEED, label, dim, frozen,
                     scgraph_name(label, dim, frozen)))

    scg = {}
    for key in SCGRAPH_KEYS:
        p = os.path.join(SCGRAPH_DIR, f'scgraph_results_zeng_{key}.csv')
        if os.path.exists(p):
            scg[key] = pd.read_csv(p, index_col=0)
        else:
            print(f'[note] no scGraph results for {key} yet ({p})')

    qc = None
    if os.path.exists(QC_CSV):
        qc = pd.read_csv(QC_CSV).set_index('run')
    else:
        print(f'[note] no freeze QC yet ({QC_CSV})')

    rows = []
    for run, seed, label, dim, frozen, sg_name in arms:
        row = {
            'run': run, 'embedding': label, 'emb_dim': dim,
            'table': 'frozen' if frozen else 'trainable',
        }
        # Per-class F1 for the five plotted (GP, cell-type) combos.
        for gp, ct, short in COMBOS:
            row[f'F1_{gp_short(gp)}_{short.replace("/", "")}'] = load_f1(run, seed, gp, ct)
        row['macro_F1_GATA1'] = macro_f1(run, seed, 'GP_GATA1')

        for key, df in scg.items():
            suffix = key.replace('gata1_', '')
            if sg_name in df.index:
                for m in ['Corr-Weighted', 'Corr-PCA', 'Rank-PCA']:
                    row[f'{m}_{suffix}'] = df.loc[sg_name, m]
            else:
                for m in ['Corr-Weighted', 'Corr-PCA', 'Rank-PCA']:
                    row[f'{m}_{suffix}'] = None

        if qc is not None and run in qc.index:
            row['freeze_qc'] = qc.loc[run, 'verdict']
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved -> {OUT_CSV}\n')

    with pd.option_context('display.max_columns', None, 'display.width', 250):
        print(df.round(4).to_string(index=False))

    try:
        print('\n' + df.round(3).to_markdown(index=False))
    except ImportError:
        pass


if __name__ == '__main__':
    main()
