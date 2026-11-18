##############################################
# score_genes baseline x 3 seeds, probed per seed
#
# sc.tl.score_genes' random_state drives the control-gene sampling. Here genes are scored
# with random_state 0, 1, 2 on the SAME Tripso run_1 cell split and each seed is probed
# with the exact logic of 02.1 .../evaluation_metrics/simple_baseline.py (copied, via
# ssgsea_rerun_2509/rescore_ssgsea_metacell_split.py: importing simple_baseline.py
# would execute its module-level baseline block).
#
# Seed 0 is checked against the single-run baseline
# (02.1_benchmarking_repeat/perturbseq/baselines/scanpy_score_genes.py, default
# random_state=0). Nothing upstream is overwritten. Every output here carries _RERUN_2509.
##############################################

import os

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from datasets import load_from_disk
from sklearn import preprocessing

from tripso.Evaluate.downstream import calc_eval_metrics
from tripso.Utils.utils import encode_labels_h5ad

SUFFIX = '_RERUN_2509'
SEEDS = [0, 1, 2]

REPRO_ROOT = 'tripso_reproducibility'
PSEQ_021 = os.path.join(REPRO_ROOT, '02.1_benchmarking_repeat', 'perturbseq')
OLD_LATENT_DIR = os.path.join(PSEQ_021, 'baselines', 'score_genes')
OLD_EVAL_DIR = os.path.join(PSEQ_021, 'evaluation_metrics', 'score_genes')
OUT_DIR = os.path.join(REPRO_ROOT, '02_benchmarking_revision_figures', 'perturbseq',
                       'score_genes_rerun_2509')

topk_genes = pd.read_pickle(os.path.join(PSEQ_021, 'top_k_genes.pkl'))


##############################################
# 1. score genes, one AnnData per seed (logic of scanpy_score_genes.py)
##############################################

def score_all_seeds():
    adata = sc.read_h5ad(os.path.join(PSEQ_021, 'data', 'Jiang.h5ad'))
    gpdb = pd.read_csv(os.path.join(PSEQ_021, 'gpdb_progeny_tnfa_tgfb.csv'))

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    train_idx = load_from_disk(os.path.join(PSEQ_021, 'run_1/output_global/embeddings/train_set'))['idx']
    test_idx = load_from_disk(os.path.join(PSEQ_021, 'run_1/output_global/embeddings/test_set'))['idx']

    obs = adata.obs.drop(columns=[c for c in gpdb.columns if c in adata.obs.columns])
    out = {}
    for seed in SEEDS:
        scores = {}
        for gp in gpdb.columns:
            sc.tl.score_genes(adata, gene_list=gpdb[gp].dropna().tolist(), score_name=gp,
                              use_raw=False, random_state=seed)
            scores[gp] = adata.obs[gp].to_numpy(dtype=np.float32)

        obs_seed = obs.copy()
        for gp in gpdb.columns:
            obs_seed[gp] = scores[gp]
        adata_scores = sc.AnnData(
            X=np.column_stack([scores[gp] for gp in gpdb.columns]).astype(np.float32),
            obs=obs_seed,
            var=pd.DataFrame(index=gpdb.columns),
        )

        seed_dir = os.path.join(OUT_DIR, f'seed_{seed}')
        os.makedirs(seed_dir, exist_ok=True)
        train = adata_scores[train_idx].copy()
        test = adata_scores[test_idx].copy()
        train.write_h5ad(os.path.join(seed_dir, f'train_latent{SUFFIX}.h5ad'))
        test.write_h5ad(os.path.join(seed_dir, f'test_latent{SUFFIX}.h5ad'))
        out[seed] = (train, test)
        print(f'seed {seed}: wrote {train.n_obs} train / {test.n_obs} test cells')
    return out


##############################################
# 2. probe (logic copied from simple_baseline.py)
##############################################

def pp_scalar(adata, gp):
    adata = adata[:, adata.var.index.str.contains(gp, case=False)].copy()
    n0 = adata.shape[0]
    adata = adata[~np.isnan(adata.X).any(axis=1)]
    print(f'Filtered {n0 - adata.shape[0]} cells with NaNs from {gp} data')
    return adata


def _eval(eval_dir, train, test, gp, label, subdir, **kw):
    """calc_eval_metrics writes {label}_from_{gp}.csv; tag it with SUFFIX."""
    out = os.path.join(eval_dir, subdir)
    calc_eval_metrics(train, test, gp, label, output_dir=out, data_type='h5ad', **kw)
    src = os.path.join(out, f'{label}_from_{gp}.csv')
    os.replace(src, src.replace('.csv', f'{SUFFIX}.csv'))


def do_gene_eval(eval_dir, genes, train_in, test_in, gp, k):
    train = train_in[train_in.obs['gene'].isin(genes)].copy()
    train = train[train.obs['target_pathway'] == gp].copy()
    test = test_in[test_in.obs['gene'].isin(genes)]
    test = test[test.obs['target_pathway'] == gp].copy()

    train = encode_labels_h5ad(train, 'gene', 'gene_id')
    enc = train.obs[['gene', 'gene_id']].drop_duplicates()
    test.obs['gene_id'] = test.obs['gene'].map(dict(zip(enc['gene'], enc['gene_id'])))

    _eval(eval_dir, train, test, gp, 'gene_id', f'knn_top_{k}', k=30)
    scaler = preprocessing.StandardScaler().fit(train.X)
    train.X = scaler.transform(train.X)
    test.X = scaler.transform(test.X)
    _eval(eval_dir, train, test, gp, 'gene_id', f'logistic_regression_top_{k}',
          model_type='logistic')


def probe(eval_dir, latent_train, latent_test):
    for gp in ['TNFa', 'TGFb']:
        print(f'=== Predicting target pathway from {gp} ===')
        train = pp_scalar(latent_train, gp)
        train = encode_labels_h5ad(train, 'target_pathway', 'target_pathway_id')
        conv = train.obs[['target_pathway', 'target_pathway_id']].drop_duplicates()
        test = pp_scalar(latent_test, gp)
        test.obs['target_pathway_id'] = test.obs['target_pathway'].map(
            dict(zip(conv['target_pathway'], conv['target_pathway_id'])))

        _eval(eval_dir, train, test, gp, 'target_pathway_id', 'knn', k=30)
        for k in [1, 2, 3, 4, 5, 10]:
            do_gene_eval(eval_dir, topk_genes[f'{gp}_top_{k}'], train, test, gp, k)

        scaler = preprocessing.StandardScaler().fit(train.X)
        train.X = scaler.transform(train.X)
        test.X = scaler.transform(test.X)
        _eval(eval_dir, train, test, gp, 'target_pathway_id', 'logistic_regression',
              model_type='logistic')


##############################################
# 3. load eval trees, seed-0 check, summary
##############################################

TASKS = ['', '_top_1', '_top_2', '_top_3', '_top_4', '_top_5', '_top_10']


def load_tree(base, suffix=''):
    frames = []
    for e in ['knn', 'logistic_regression']:
        for t in TASKS:
            d = os.path.join(base, f'{e}{t}')
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith(f'{suffix}.csv') or (not suffix and SUFFIX in fn):
                    continue
                stem = fn[:-len(f'{suffix}.csv')]
                label_type, gp = stem.replace('from_', '').split('id_')
                df = pd.read_csv(os.path.join(d, fn))
                df['eval_type'] = e
                df['task'] = 'target_pathway' if t == '' else f'gene{t}'
                df['label_type'] = label_type
                df['gp'] = gp
                frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No CSVs found under {base}')
    return pd.concat(frames, ignore_index=True)


KEYS = ['eval_type', 'task', 'gp', 'output_class', 'metric']


def seed0_check(latents):
    lines = []
    for split in ['train', 'test']:
        old = ad.read_h5ad(os.path.join(OLD_LATENT_DIR, f'{split}_latent.h5ad'))
        new = latents[0][0 if split == 'train' else 1]
        same_obs = old.n_obs == new.n_obs and bool((old.obs_names == new.obs_names).all())
        same_var = list(old.var_names) == list(new.var_names)
        if same_obs and same_var:
            diff = float(np.nanmax(np.abs(np.asarray(old.X) - np.asarray(new.X))))
            ok = np.allclose(np.asarray(old.X), np.asarray(new.X), atol=1e-5, equal_nan=True)
            lines.append(f'latent {split}: obs+var match, max|diff|={diff:.3g}, allclose={ok}')
        else:
            lines.append(f'latent {split}: MISMATCH obs_match={same_obs} var_match={same_var}')

    old_f1 = load_tree(OLD_EVAL_DIR).set_index(KEYS)['value']
    new_f1 = load_tree(os.path.join(OUT_DIR, 'seed_0', 'eval'), SUFFIX).set_index(KEYS)['value']
    both = pd.concat([old_f1.rename('old'), new_f1.rename('new')], axis=1, join='inner')
    diff = (both['old'] - both['new']).abs()
    lines.append(f'eval CSVs: {len(both)} shared rows, max|diff|={diff.max():.3g}, '
                 f'n rows |diff|>1e-6: {(diff > 1e-6).sum()}')
    lines.append(f'old-only rows: {len(old_f1.index.difference(new_f1.index))}, '
                 f'new-only rows: {len(new_f1.index.difference(old_f1.index))}')

    # seeds 1/2 must differ from seed 0, else random_state was not applied
    for s in SEEDS[1:]:
        for i, split in enumerate(['train', 'test']):
            d = float(np.nanmax(np.abs(latents[s][i].X - latents[0][i].X)))
            lines.append(f'seed {s} vs seed 0 latent {split}: max|diff|={d:.3g}')

    txt = '\n'.join(lines)
    print('=== seed-0 check ===\n' + txt)
    with open(os.path.join(OUT_DIR, f'seed0_check{SUFFIX}.txt'), 'w') as f:
        f.write(txt + '\n')


def summarise():
    frames = []
    for s in SEEDS:
        df = load_tree(os.path.join(OUT_DIR, f'seed_{s}', 'eval'), SUFFIX)
        df['seed'] = s
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    f1 = res[res['metric'] == 'f1-score']

    keys = ['eval_type', 'task', 'gp', 'output_class']
    per_seed = f1.pivot_table(index=keys, columns='seed', values='value')
    per_seed.columns = [f'f1_seed_{c}' for c in per_seed.columns]
    agg = f1.groupby(keys)['value'].agg(n_reps='count', f1_mean='mean', f1_sd='std')
    summary = agg.join(per_seed).reset_index()
    summary.to_csv(os.path.join(OUT_DIR, f'score_genes_f1_summary{SUFFIX}.csv'), index=False)

    own = summary[(summary['task'] == 'target_pathway')
                  & (summary['output_class'] == summary['gp'])]
    print('=== pathway task, own-class F1 (mean +- SD over seeds 0/1/2) ===')
    print(own.round(3).to_string(index=False))


if __name__ == '__main__':
    latents = score_all_seeds()
    for s in SEEDS:
        print(f'############ probing seed {s} ############')
        probe(os.path.join(OUT_DIR, f'seed_{s}', 'eval'), *latents[s])
    seed0_check(latents)
    summarise()
    print('Finished score_genes seeds')
