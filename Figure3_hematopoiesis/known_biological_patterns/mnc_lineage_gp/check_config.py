"""Sanity-check the mnc_lineage_gp config against the real data (metadata only).

Run this before submitting anything else -- it catches typos in the MNC cell-type
strings, missing checkpoints and GP name drift in seconds, whereas the GPU pass would
otherwise fail (or worse, silently produce empty h5ads) an hour in.

Reads only .obs metadata via h5py, never X. Runs in either venv.

    bsub -I -q normal -G team292 -M 20G -R 'select[mem>20G] rusage[mem=20G]' -n 2 \
      /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/python check_config.py
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

ok = True


def check(cond, msg):
    global ok
    print(('  OK   ' if cond else '  FAIL ') + msg)
    if not cond:
        ok = False


print('--- paths ---')
for name in ['MNC_TOKENIZED', 'MNC_H5AD', 'GPDB_TF', 'GPDB_SYMBOL']:
    p = getattr(config, name)
    check(os.path.exists(p), f'{name} -> {p}')
for run in config.RUNS:
    ckpt = os.path.join(config.output_global(run), 'checkpoints', 'last.ckpt')
    check(os.path.exists(ckpt), f'{run} checkpoint -> {ckpt}')

print('--- cell_type strings vs mnc.h5ad ---')
f = h5py.File(config.MNC_H5AD, 'r')
g = f['obs']['cell_type']
cats = [x.decode() for x in g['categories'][:]]
counts = dict(zip(cats, np.bincount(g['codes'][:], minlength=len(cats))))

for tag, spec in config.PASSES.items():
    for ct in spec['cell_types']:
        check(ct in counts, f'{tag}: {ct!r} present (n={counts.get(ct)})')
    total = sum(counts.get(ct, 0) for ct in spec['cell_types'])
    check(total == spec['n_cells'],
          f'{tag}: union n_cells {total} == declared {spec["n_cells"]}')

print('--- contrasts ---')
for name, c in config.CONTRASTS.items():
    union = set(c['query'] + c['ref'])
    check(union <= set(config.PASSES[c['pass_tag']]['cell_types']),
          f'{name}: query+ref within pass {c["pass_tag"]}')
    check(not set(c['query']) & set(c['ref']), f'{name}: query and ref disjoint')
    nq = sum(counts.get(ct, 0) for ct in c['query'])
    nr = sum(counts.get(ct, 0) for ct in c['ref'])
    print(f'         {name}: query n={nq}, ref n={nr}')

print('--- GPs in gpdb ---')
tf = pd.read_csv(config.GPDB_TF)
sym = pd.read_csv(config.GPDB_SYMBOL)
gps = sorted({gp for s in config.PASSES.values() for gp in s['gps']})
for gp in gps:
    in_tf = gp in tf.columns
    in_sym = gp in sym.columns
    n = int(tf[gp].notna().sum()) if in_tf else -1
    check(in_tf and in_sym, f'{gp}: in gpdb_tf ({n} genes) and gpdb_symbol')
    if in_tf:
        vals = tf[gp].dropna().astype(str)
        check(vals.str.startswith('ENSG').all(), f'{gp}: gpdb_tf entries are Ensembl ids')

print('--- panels ---')
print(f'  {len(config.PANELS)} panels, {len(config.CONTRASTS)} DEG contrasts')
for gp, contrast in config.PANELS:
    print(f'         {gp:10s} {contrast}')

print('\nRESULT:', 'ALL OK' if ok else 'FAILURES ABOVE')
sys.exit(0 if ok else 1)
