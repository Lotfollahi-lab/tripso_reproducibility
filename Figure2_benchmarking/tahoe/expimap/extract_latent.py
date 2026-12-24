"""Extract EXPIMAP GP latents for a split, from an already-trained model.

`run_expimap.py` writes latents for the train and test cells only, because those
are the only two splits `TAHOE_global_model/embeddings/` contains. The linear
probing evaluation trains its probe on the **val** cells of the same canonical
partition, so those latents have to be produced separately — from the saved model,
without retraining.

The data preparation here is a verbatim copy of `run_expimap.py`'s GP-database and
data-loading sections (same
gpdb -> GMT transpose, same `add_annotations(min_genes=1)`, same
`varm['I'].sum(1) > 0` gene filter), so the loaded model sees exactly the feature
space it was trained on. Only the cell subset and the absence of `.train()` differ.

The val cells are taken as the **complement** of the train and test idx sets rather
than read from a `val_set` embedding directory: `TAHOE_global_model/embeddings/` has
no `val_set`, and the complement is exact (gpEval's `random_split` partitions every
cell). `--check-val-against` verifies it against a generated val_set once one exists.

Usage
-----
    # val latents for one seed
    python extract_latent.py --seed 0 --splits val

    # val latents + a non-destructive test regeneration, checked against the
    # existing test_latent.h5ad (model-checkpoint integrity check)
    python extract_latent.py --seed 0 --splits val test

Outputs
-------
    <out_dir>/val_latent.h5ad
    <out_dir>/<--test-out>        (default test_latent_regen.h5ad; never overwrites
                                   test_latent.h5ad)
"""

import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scarches as sca

ROOT_DIR = (
    'tripso_reproducibility'
    '/10_revisions_tahoe/expimap'
)
DATA_PATH = (
    '/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/10_revisions_tahoe'
    '/data/processed/input_h5ad/tahoe_gp_genes.h5ad'
)
GPDB_PATH = (
    'tripso_reproducibility'
    '/10_revisions_tahoe/gpdb_tahoe.csv'
)
EMB_DIR = (
    'tripso_reproducibility'
    '/10_revisions_tahoe/TAHOE_global_model/embeddings'
)
CONDITION_KEY = 'plate'


def run_dir(seed):
    """Seed 0 lives flat, matching run_expimap.py's --out_dir default."""
    return ROOT_DIR if seed == 0 else os.path.join(ROOT_DIR, f'seed_{seed}')


def split_idx():
    """Return (train, val, test) idx sets for the canonical seed-0 partition.

    val is the complement of train and test over every cell in the h5ad.
    """
    from datasets import load_from_disk

    train = set(load_from_disk(os.path.join(EMB_DIR, 'train_set'))['idx'])
    test = set(load_from_disk(os.path.join(EMB_DIR, 'test_set'))['idx'])
    if train & test:
        raise ValueError(f'train and test idx overlap by {len(train & test)} cells')
    return train, test


def prepare_adata(out_dir):
    """Backed AnnData with GP annotations, plus the gene subset the model was fit on.

    Verbatim the preparation in run_expimap.py, so the feature space matches the
    saved model exactly.
    """
    gpdb = pd.read_csv(GPDB_PATH)
    gpdb.columns = [c.replace(' ', '_') for c in gpdb.columns]

    gmt_path = os.path.join(out_dir, 'gpdb_tahoe_T.txt')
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

    conditions = set(adata.obs[CONDITION_KEY].astype(str).unique())
    known = set(map(str, model.conditions_))
    if not conditions.issubset(known):
        raise ValueError(
            f'{label} carries conditions unseen in training: {sorted(conditions - known)}'
        )

    x = model.get_latent(
        adata.X, adata.obs[CONDITION_KEY], mean=False, only_active=False
    )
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
    print(f'    cells in common: {len(common)} '
          f'(fresh {fresh.n_obs}, ref {ref.n_obs})')
    a = np.asarray(fresh[common].X, dtype=np.float64)
    b = np.asarray(ref[common].X, dtype=np.float64)
    rows = []
    for j, gp in enumerate(fresh.var.index):
        r = np.corrcoef(a[:, j], b[:, j])[0, 1]
        rows.append({
            'gp': gp,
            'pearson_r': r,
            'max_abs_diff': float(np.max(np.abs(a[:, j] - b[:, j]))),
            'mean_fresh': float(a[:, j].mean()), 'mean_ref': float(b[:, j].mean()),
            'sd_fresh': float(a[:, j].std()), 'sd_ref': float(b[:, j].std()),
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f'{v: .4f}'))
    print(f'    min per-GP r = {df["pearson_r"].min():.4f}  '
          f'(pass criterion: close to 1)')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--splits', nargs='+', default=['val'], choices=['val', 'test'],
                   help="Splits to extract. 'test' regenerates the test latent under "
                        '--test-out for the checkpoint-integrity check; it never '
                        'overwrites test_latent.h5ad.')
    p.add_argument('--test-out', default='test_latent_regen.h5ad',
                   help='Filename for the regenerated test latent.')
    p.add_argument('--out_dir', default=None)
    p.add_argument('--check-val-against', default=None,
                   help='Optional HF val_set dir; asserts the complement-derived val '
                        'idx matches it.')
    p.add_argument('--force', action='store_true',
                   help='Recompute even if the output already exists.')
    args = p.parse_args()

    out_dir = args.out_dir or run_dir(args.seed)
    model_dir = os.path.join(out_dir, 'model')
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f'no trained model at {model_dir}')
    print(f'seed={args.seed}  out_dir={out_dir}  splits={args.splits}')

    if args.test_out == 'test_latent.h5ad':
        raise ValueError('--test-out must not overwrite test_latent.h5ad')

    train_idx, test_idx = split_idx()
    adata_full, genes_to_keep = prepare_adata(out_dir)
    all_idx = set(adata_full.obs_names)
    val_idx = all_idx - train_idx - test_idx
    print(f'cells: total {len(all_idx)}  train {len(train_idx)}  '
          f'val {len(val_idx)}  test {len(test_idx)}')
    if len(train_idx) + len(val_idx) + len(test_idx) != len(all_idx):
        raise ValueError('train/val/test do not partition the dataset')

    if args.check_val_against:
        from datasets import load_from_disk
        gen = set(load_from_disk(args.check_val_against)['idx'])
        if gen != val_idx:
            raise ValueError(
                f'complement-derived val idx differs from {args.check_val_against}: '
                f'{len(val_idx - gen)} only in complement, {len(gen - val_idx)} only '
                'in the generated val_set'
            )
        print('val idx matches the generated val_set')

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
        targets.append(('val', val_idx, os.path.join(out_dir, 'val_latent.h5ad')))
    if 'test' in args.splits:
        targets.append(('test', test_idx, os.path.join(out_dir, args.test_out)))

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
