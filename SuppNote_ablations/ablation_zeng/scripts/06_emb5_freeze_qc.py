"""QC: did `freeze` actually bite on each emb5_* (gene-embedding grid) arm?

For every emb5_* run, compare the gene-embedding table stored in its Base
checkpoint against the table it was initialised from, restricted to the rows the
run actually trains on (`model.gf_wrapper.gene_tokens` -- the sorted Geneformer
token ids of the run's `all_genes`, ~2595 of 20275 here). Rows outside that set
never receive a gradient even in the trainable arm.

Asserted:
  * frozen arm    -> max |trained - init| == 0 EXACTLY on the used rows, and the
    stored table is float16. The dtype check is the real test that the run took
    tripso's `nn.Embedding.from_pretrained(..., freeze=...)` branch: the freeze
    flag is only read there (gp_model.py), so a config that misses that branch
    silently trains the table while still printing "Freeze word embeddings: True".
    The init is cast to the checkpoint's dtype before differencing, because the
    frozen table is stored float16 (the .half() in gp_model.py) and comparing
    against the float32 init would show rounding noise rather than nothing.
  * trainable arm -> max |trained - init| > 0 on the used rows.

All six emb5_* arms pass a string path/tag, so freeze should bite on all of them --
this verifies it did rather than assuming.

Usage:
    python scripts/06_emb5_freeze_qc.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (EMB5_ARMS, EMB5_SEED, ROOT_DIR, TRAINING_RUNS,  # noqa: E402
                    get_base_model_dir)

EMB_KEY = 'model.gf_wrapper.gene_embeddings.weight'
TOKENS_KEY = 'model.gf_wrapper.gene_tokens'
GF_EMB = ('/nfs/team361/mm58/RENAMING/tripso/tripso/Utils/'
          'gf-12L-95M-i4096_word_embeddings_may2025.pt')

OUT_CSV = os.path.join(ROOT_DIR, 'evaluations', 'emb5_freeze_qc.csv')


def init_table(source):
    """The table the run started from. `source` is config's use_gene_embeddings."""
    path = GF_EMB if source == 'gf-12L-95M-i4096' else source
    # weights_only=True: these are bare tensors, unlike the Lightning checkpoints.
    return torch.load(path, map_location='cpu', weights_only=True)


def read_ckpt(run, seed):
    """(table, used token ids, path, status) from a run's Base last.ckpt.

    A checkpoint that exists but cannot be unzipped is almost always one Lightning
    is writing right now, which happens whenever this is run while training is
    still going. Report that as IN_PROGRESS rather than crashing the whole table --
    the other arms' verdicts are still worth having.
    """
    path = os.path.join(get_base_model_dir(run, seed), 'checkpoints', 'last.ckpt')
    if not os.path.exists(path):
        return None, None, path, 'MISSING'
    try:
        sd = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    except (RuntimeError, EOFError, KeyError) as exc:
        print(f'[in-progress] {run}: {path} is unreadable ({exc.__class__.__name__}: '
              f'{exc}) -- still being written?')
        return None, None, path, 'IN_PROGRESS'
    tokens = sd[TOKENS_KEY].long() if TOKENS_KEY in sd else None
    return sd[EMB_KEY], tokens, path, 'OK'


def main():
    rows = []
    for run, label, dim, frozen in EMB5_ARMS:
        source = TRAINING_RUNS[run]['emb']['use_gene_embeddings']
        w, tokens, path, status = read_ckpt(run, EMB5_SEED)
        if w is None:
            if status == 'MISSING':
                print(f'[missing] {run}: no checkpoint at {path}')
            rows.append(dict(run=run, embedding=label, dim=dim, frozen=frozen,
                             status=status, dtype='', n_used=0,
                             max_abs_delta_used=np.nan,
                             max_abs_delta_unused=np.nan, verdict=status))
            continue

        w0 = init_table(source)
        if w0.shape != w.shape:
            raise RuntimeError(f'{run}: init {tuple(w0.shape)} != ckpt {tuple(w.shape)}')
        w0 = w0.to(w.dtype)

        used = torch.zeros(w.shape[0], dtype=torch.bool)
        if tokens is not None:
            used[tokens] = True
        delta = (w.float() - w0.float()).abs()
        d_used = float(delta[used].max()) if used.any() else float('nan')
        d_unused = float(delta[~used].max()) if (~used).any() else float('nan')

        if frozen:
            ok = (d_used == 0.0) and (w.dtype == torch.float16)
            verdict = 'OK' if ok else 'FROZEN TABLE MOVED'
        else:
            ok = d_used > 0.0
            verdict = 'OK' if ok else 'TRAINABLE TABLE DID NOT MOVE'

        rows.append(dict(
            run=run, embedding=label, dim=dim, frozen=frozen, status='OK' if ok else 'FAIL',
            dtype=str(w.dtype).replace('torch.', ''), n_used=int(used.sum()),
            max_abs_delta_used=d_used, max_abs_delta_unused=d_unused, verdict=verdict))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(df.to_string(index=False))
    print(f'\nSaved -> {OUT_CSV}')

    bad = df[df.status == 'FAIL']
    if len(bad):
        print(f'\n*** {len(bad)} arm(s) FAILED the freeze check ***')
        return 1
    pending = df[df.status.isin(['MISSING', 'IN_PROGRESS'])]
    if len(pending):
        print(f'\n{len(pending)} arm(s) not ready ('
              f'{", ".join(pending.run)}) -- rerun once their jobs finish.')
    else:
        print('\nAll arms pass: frozen tables are bit-identical to init, '
              'trainable tables moved.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
