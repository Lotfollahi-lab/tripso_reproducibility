"""Extract expiMap GP latents for a split, from an already-trained model.

`run_expimap.py` writes latents for the train and test cells only. The linear
probing evaluation (scripts/09_linear_probing.py) trains its probe on the
**val** cells of the same canonical partition, so those latents have to be produced
separately — from the saved model, without retraining.

The data preparation is a verbatim copy of `run_expimap.py`'s (same gpdb -> GMT transpose, same
`add_annotations(min_genes=1)`, same `varm['I'].sum(1) > 0` gene filter), so the
loaded model sees exactly the feature space it was trained on. Only the cell subset
and the absence of `.train()` differ.

The canonical val split is materialised
(`runs/main/seed_0/output_base/embeddings/val_set`), so the val idx is read
directly rather than derived as a complement.

Usage
-----
    python extract_latent.py --seed 0 --splits val
    python extract_latent.py --seed 0 --splits val test   # + integrity check

Outputs
-------
    baselines/expimap/seed_{N}/val_latent.h5ad
    baselines/expimap/seed_{N}/<--test-out>   (default test_latent_regen.h5ad;
                                               never overwrites test_latent.h5ad)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import scarches as sca

HERE = os.path.dirname(os.path.abspath(__file__))
ZHU_ROOT = os.path.dirname(os.path.dirname(HERE))          # .../11.2_zhu_tcells
sys.path.insert(0, os.path.join(ZHU_ROOT, 'scripts'))
from config import (  # noqa: E402
    GPDB_PATH, BATCH_KEY, get_input_h5ad_dir, get_base_model_dir,
)

DATA_PATH = os.path.join(get_input_h5ad_dir(), 'zhu_tcells_gp_genes.h5ad')
EMB_DIR = os.path.join(get_base_model_dir('main', 0), 'embeddings')


def prepare_adata(out_dir):
    """Backed AnnData with GP annotations, plus the gene subset the model was fit on."""
    gpdb = pd.read_csv(GPDB_PATH)
    gpdb.columns = [c.replace(' ', '_') for c in gpdb.columns]

    gmt_path = os.path.join(out_dir, 'gpdb_zhu_tcells_T.txt')
    if not os.path.exists(gmt_path):
        gpdb.T.to_csv(gmt_path, sep='\t')

    adata_full = sc.read_h5ad(DATA_PATH, backed='r')
    sca.utils.add_annotations(adata_full, gmt_path, min_genes=1, clean=False)
    genes_to_keep = adata_full.var_names[adata_full.varm['I'].sum(1) > 0]
    return adata_full, genes_to_keep


def latent_for(model, adata_full, genes_to_keep, keep_idx, terms, label):
    """Run get_latent over one cell subset and wrap it as an AnnData."""
    obs_in = adata_full.obs_names[adata_full.obs_names.isin(keep_idx)]
    adata = adata_full[obs_in, genes_to_keep].to_memory()
    adata.X = adata.X.astype(np.float32)
    print(f'  {label}: {adata.shape}')

    conditions = set(adata.obs[BATCH_KEY].astype(str).unique())
    known = set(map(str, model.conditions_))
    if not conditions.issubset(known):
        raise ValueError(
            f'{label} carries conditions unseen in training: {sorted(conditions - known)}'
        )

    x = model.get_latent(adata.X, adata.obs[BATCH_KEY], mean=False, only_active=False)
    out = sc.AnnData(X=x, obs=adata.obs)
    out.var.index = terms
    return out


def compare_to_reference(fresh, ref_path):
    """Report how closely a regenerated latent reproduces the stored one.

    get_latent(mean=False) samples from the posterior, so exact equality is not
    expected. Matching per-GP mean/sd and r close to 1 is what confirms the saved
    weights reloaded correctly.
    """
    if not os.path.exists(ref_path):
        print(f'  [skip check] no reference at {ref_path}')
        return
    ref = sc.read_h5ad(ref_path)
    print(f'\n  checkpoint-integrity check vs {os.path.basename(ref_path)}')
    print(f'    shapes: fresh {fresh.shape} vs ref {ref.shape}')
    if list(fresh.var.index) != list(ref.var.index):
        print('    [FAIL] var index differs')
        return
    common = fresh.obs_names.intersection(ref.obs_names)
    print(f'    cells in common: {len(common)} (fresh {fresh.n_obs}, ref {ref.n_obs})')
    a = np.asarray(fresh[common].X, dtype=np.float64)
    b = np.asarray(ref[common].X, dtype=np.float64)
    rows = []
    for j, gp in enumerate(fresh.var.index):
        rows.append({
            'gp': gp,
            'pearson_r': np.corrcoef(a[:, j], b[:, j])[0, 1],
            'max_abs_diff': float(np.max(np.abs(a[:, j] - b[:, j]))),
            'mean_fresh': float(a[:, j].mean()), 'mean_ref': float(b[:, j].mean()),
            'sd_fresh': float(a[:, j].std()), 'sd_ref': float(b[:, j].std()),
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f'{v: .4f}'))
    print(f'    min per-GP r = {df["pearson_r"].min():.4f}  (pass criterion: close to 1)')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--splits', nargs='+', default=['val'], choices=['val', 'test'],
                   help="Splits to extract. 'test' regenerates the test latent under "
                        '--test-out for the checkpoint-integrity check; it never '
                        'overwrites test_latent.h5ad.')
    p.add_argument('--test-out', default='test_latent_regen.h5ad')
    p.add_argument('--out_dir', default=None)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(HERE, f'seed_{args.seed}')
    model_dir = os.path.join(out_dir, 'model')
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f'no trained model at {model_dir}')
    print(f'seed={args.seed}  out_dir={out_dir}  splits={args.splits}')

    if args.test_out == 'test_latent.h5ad':
        raise ValueError('--test-out must not overwrite test_latent.h5ad')

    from datasets import load_from_disk

    idx_sets = {
        s: set(load_from_disk(os.path.join(EMB_DIR, f'{s}_set'))['idx'])
        for s in ('train', 'val', 'test')
    }
    adata_full, genes_to_keep = prepare_adata(out_dir)
    n_total = adata_full.n_obs
    sizes = {s: len(v) for s, v in idx_sets.items()}
    print(f'cells: total {n_total}  ' + '  '.join(f'{s} {n}' for s, n in sizes.items()))
    if sum(sizes.values()) != n_total:
        raise ValueError('train/val/test do not partition the dataset')
    if (idx_sets['train'] & idx_sets['val']) or (idx_sets['val'] & idx_sets['test']) \
            or (idx_sets['train'] & idx_sets['test']):
        raise ValueError('train/val/test idx sets overlap')

    # _validate_var_names reorders adata to the saved var_names, so hand load() the
    # same gene subset the model was trained on.
    template = adata_full[adata_full.obs_names[:1], genes_to_keep].to_memory()
    template.X = template.X.astype(np.float32)
    model = sca.models.EXPIMAP.load(model_dir, template)
    terms = list(adata_full.uns['terms'])
    print(f'model loaded: {len(terms)} terms, {len(genes_to_keep)} genes, '
          f'{len(model.conditions_)} conditions')

    targets = []
    if 'val' in args.splits:
        targets.append(('val', idx_sets['val'], os.path.join(out_dir, 'val_latent.h5ad')))
    if 'test' in args.splits:
        targets.append(('test', idx_sets['test'], os.path.join(out_dir, args.test_out)))

    for label, keep_idx, dest in targets:
        if os.path.exists(dest) and not args.force:
            print(f'  {label}: {dest} exists — skipping (use --force)')
            continue
        latent = latent_for(model, adata_full, genes_to_keep, keep_idx, terms, label)
        latent.write_h5ad(dest)
        print(f'  {label}: wrote {dest}')
        if label == 'test':
            compare_to_reference(latent, os.path.join(out_dir, 'test_latent.h5ad'))

    print('Done.')


if __name__ == '__main__':
    main()
