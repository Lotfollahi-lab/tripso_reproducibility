##############################################
# ssGSEA baseline, probed on a random 80/10/10 METACELL split
#
# 02.1_benchmarking_repeat/perturbseq/baselines/ssgsea.py (l.193-207) assigns each
# metacell to test only if the MAJORITY of its cells are in the ~10% cell-level test
# split, which almost never happens -> 19,942 train vs 65 test metacells, and the probe
# collapses to "everything is TGFb".
#
# This script keeps the pseudobulk (per the ssGSEA authors) and the SAME per-metacell
# ssGSEA scores (they do not depend on the split: CLR is label-free over all cells and
# each metacell is scored on its own), randomly splits the metacells 80/10/10
# (train/val/test, rng seed 0) and probes train -> test with the exact logic of
# 02.1 .../evaluation_metrics/simple_baseline.py (copied below: importing that file
# would execute its module-level baseline block).
#
# The figure (section 3) also carries score_genes over random_state 0/1/2
# (../score_genes_rerun_2509), AUCell over set.seed 0/1/2 (../aucell_rerun_2509)
# and VIPER probed on this same metacell split
# (02.1 .../baselines/viper_probe.py -> evaluation_metrics/viper_rerun_2509).
#
# Nothing upstream is overwritten. Every output here carries _RERUN_2509.
##############################################

import os

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import preprocessing

from tripso.Evaluate.downstream import calc_eval_metrics
from tripso.Utils.utils import encode_labels_h5ad

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams.update({'font.size': 13})

SUFFIX = '_RERUN_2509'
SEED = 0

REPRO_ROOT = 'tripso_reproducibility'
PSEQ_021 = os.path.join(REPRO_ROOT, '02.1_benchmarking_repeat', 'perturbseq')
SSGSEA_DIR = os.path.join(PSEQ_021, 'baselines', 'ssgsea')
BASELINE_ROOT = os.path.join(PSEQ_021, 'evaluation_metrics')
TRIPSO_ROOT = os.path.join(REPRO_ROOT, '02.2_benchmark_gene_emb_ablation',
                           'evaluation_metrics', 'geneformer_h512_update_emb')
FIG_ROOT = os.path.join(REPRO_ROOT, '02_benchmarking_revision_figures', 'perturbseq')
OUT_DIR = os.path.join(FIG_ROOT, 'ssgsea_rerun_2509')
EVAL_DIR = os.path.join(OUT_DIR, 'eval')
SCORE_GENES_DIR = os.path.join(FIG_ROOT, 'score_genes_rerun_2509')
AUCELL_DIR = os.path.join(FIG_ROOT, 'aucell_rerun_2509')
VIPER_EVAL_DIR = os.path.join(BASELINE_ROOT, 'viper_rerun_2509')
FIG_DIR = os.path.join(FIG_ROOT, 'figures')

topk_genes = pd.read_pickle(os.path.join(PSEQ_021, 'top_k_genes.pkl'))


##############################################
# 1. random 80/10/10 metacell split
##############################################

def make_split():
    train = ad.read_h5ad(os.path.join(SSGSEA_DIR, 'train_latent.h5ad'))
    test = ad.read_h5ad(os.path.join(SSGSEA_DIR, 'test_latent.h5ad'))
    print(f'original split: {train.n_obs} train / {test.n_obs} test metacells')
    full = ad.concat([train, test])
    full.obs_names_make_unique()
    assert full.obs_names.is_unique

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(full.n_obs)
    n_train = int(round(0.8 * full.n_obs))
    n_val = int(round(0.1 * full.n_obs))
    split = np.empty(full.n_obs, dtype=object)
    split[perm[:n_train]] = 'train'
    split[perm[n_train:n_train + n_val]] = 'val'
    split[perm[n_train + n_val:]] = 'test'
    full.obs['split'] = pd.Categorical(split, categories=['train', 'val', 'test'])

    split_df = full.obs[['split', 'target_pathway', 'gene', 'cell_type']].copy()
    split_df.index.name = 'metacell'
    split_df.to_csv(os.path.join(OUT_DIR, f'metacell_split{SUFFIX}.csv'))

    parts = {}
    for s in ['train', 'val', 'test']:
        a = full[full.obs['split'] == s].copy()
        a.write_h5ad(os.path.join(OUT_DIR, f'{s}_latent{SUFFIX}.h5ad'))
        parts[s] = a

    counts = pd.crosstab(full.obs['split'], full.obs['target_pathway'])
    counts.to_csv(os.path.join(OUT_DIR, f'split_class_counts{SUFFIX}.csv'))
    print(counts)
    return parts['train'], parts['test']


##############################################
# 2. probe (logic copied from simple_baseline.py)
##############################################

def pp_scalar(adata, gp):
    adata = adata[:, adata.var.index.str.contains(gp, case=False)].copy()
    n0 = adata.shape[0]
    adata = adata[~np.isnan(adata.X).any(axis=1)]
    print(f'Filtered {n0 - adata.shape[0]} metacells with NaNs from {gp} data')
    return adata


def _eval(train, test, gp, label, subdir, **kw):
    """calc_eval_metrics writes {label}_from_{gp}.csv; tag it with SUFFIX."""
    out = os.path.join(EVAL_DIR, subdir)
    calc_eval_metrics(train, test, gp, label, output_dir=out, data_type='h5ad', **kw)
    src = os.path.join(out, f'{label}_from_{gp}.csv')
    os.replace(src, src.replace('.csv', f'{SUFFIX}.csv'))


def do_gene_eval(genes, train_in, test_in, gp, k):
    train = train_in[train_in.obs['gene'].isin(genes)].copy()
    train = train[train.obs['target_pathway'] == gp].copy()
    test = test_in[test_in.obs['gene'].isin(genes)]
    test = test[test.obs['target_pathway'] == gp].copy()

    train = encode_labels_h5ad(train, 'gene', 'gene_id')
    enc = train.obs[['gene', 'gene_id']].drop_duplicates()
    test.obs['gene_id'] = test.obs['gene'].map(dict(zip(enc['gene'], enc['gene_id'])))

    _eval(train, test, gp, 'gene_id', f'knn_top_{k}', k=30)
    scaler = preprocessing.StandardScaler().fit(train.X)
    train.X = scaler.transform(train.X)
    test.X = scaler.transform(test.X)
    _eval(train, test, gp, 'gene_id', f'logistic_regression_top_{k}', model_type='logistic')


def probe(latent_train, latent_test):
    for gp in ['TNFa', 'TGFb']:
        print(f'=== Predicting target pathway from {gp} ===')
        train = pp_scalar(latent_train, gp)
        train = encode_labels_h5ad(train, 'target_pathway', 'target_pathway_id')
        conv = train.obs[['target_pathway', 'target_pathway_id']].drop_duplicates()
        test = pp_scalar(latent_test, gp)
        test.obs['target_pathway_id'] = test.obs['target_pathway'].map(
            dict(zip(conv['target_pathway'], conv['target_pathway_id'])))

        _eval(train, test, gp, 'target_pathway_id', 'knn', k=30)
        for k in [1, 2, 3, 4, 5, 10]:
            do_gene_eval(topk_genes[f'{gp}_top_{k}'], train, test, gp, k)

        scaler = preprocessing.StandardScaler().fit(train.X)
        train.X = scaler.transform(train.X)
        test.X = scaler.transform(test.X)
        _eval(train, test, gp, 'target_pathway_id', 'logistic_regression',
              model_type='logistic')


##############################################
# 3. Tripso vs all non-ML baselines (plot_baselines.ipynb, ssGSEA swapped in)
##############################################

def load_tree(model_label, rep_dirs, rep_base, suffix='', eval_type='logistic_regression'):
    tasks = ['', '_top_1', '_top_2', '_top_3', '_top_4', '_top_5']
    frames = []
    for rep in rep_dirs:
        for t in tasks:
            d = os.path.join(rep_base(rep), f'{eval_type}{t}')
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.endswith(f'{suffix}.csv'):
                    continue
                stem = fn[:-len(f'{suffix}.csv')]
                label_type, gp = stem.replace('from_', '').split('id_')
                df = pd.read_csv(os.path.join(d, fn))
                df['model'] = model_label
                df['task'] = 'target_pathway' if t == '' else f'gene{t}'
                df['label_type'] = label_type
                df['gp'] = gp
                df['rep'] = rep
                frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No CSVs found for {model_label}')
    return pd.concat(frames, ignore_index=True)


def baselines_table_and_figure():
    results = pd.concat(
        [load_tree('Tripso', ['seed_0', 'seed_1', 'seed_2'],
                   lambda r: os.path.join(TRIPSO_ROOT, r))]
        + [load_tree(m, [''], lambda r, m=m: os.path.join(BASELINE_ROOT, m))
           for m in ['log_expr']]
        + [load_tree('score_genes', ['seed_0', 'seed_1', 'seed_2'],
                     lambda r: os.path.join(SCORE_GENES_DIR, r, 'eval'), suffix=SUFFIX)]
        + [load_tree('aucell', ['seed_0', 'seed_1', 'seed_2'],
                     lambda r: os.path.join(AUCELL_DIR, r, 'eval'), suffix=SUFFIX)]
        + [load_tree('ssgsea', [''], lambda r: os.path.join(OUT_DIR, 'eval'), suffix=SUFFIX)]
        + [load_tree('viper', [''], lambda r: VIPER_EVAL_DIR, suffix=SUFFIX)],
        ignore_index=True,
    )

    f1 = results[results['metric'] == 'f1-score']
    values = (f1.groupby(['task', 'gp', 'output_class', 'model'])['value']
                .agg(n_reps='count', f1_mean='mean', f1_sd='std')
                .reset_index())
    support = (results[results['metric'] == 'support']
               .groupby(['task', 'gp', 'output_class', 'model'])['value'].first()
               .rename('test_support').reset_index())
    values = values.merge(support, on=['task', 'gp', 'output_class', 'model'], how='left')
    values.to_csv(os.path.join(FIG_DIR, f'baselines_values{SUFFIX}.csv'), index=False)

    model_order = ['Tripso', 'log_expr', 'score_genes', 'aucell', 'ssgsea', 'viper']
    palette = {'Tripso': '#25527c', 'log_expr': 'rosybrown', 'score_genes': 'lightgray',
               'aucell': 'thistle', 'ssgsea': 'sienna', 'viper': 'darkseagreen'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, gp in zip(axes, ['TNFa', 'TGFb']):
        sub = f1[(f1['gp'] == gp) & (f1['task'] == 'target_pathway')
                 & (f1['output_class'] == gp)]
        sns.barplot(data=sub, x='model', y='value', order=model_order, palette=palette,
                    errorbar='sd', capsize=0.1, ax=ax)
        ax.set_title(f'Mean F1 score for {gp} stimulation\n from {gp} representation',
                     fontsize=12)
        ax.set_xlabel('')
        ax.set_ylabel('F1-score')
        ax.tick_params(axis='x', rotation=90)
        for p in ax.patches:
            h = p.get_height()
            if not pd.isna(h):
                ax.annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2, h), ha='center',
                            va='bottom', fontsize=8, xytext=(0, 3), textcoords='offset points')
        heights = [p.get_height() for p in ax.patches if not pd.isna(p.get_height())]
        ax.set_ylim(0, max(heights) * 1.15)
    fig.text(0.5, -0.02,
             'ssgsea, viper: pseudobulk metacells, random 80/10/10 metacell split. '
             'Error bars: SD over 3 seeds (Tripso, score_genes, aucell); others deterministic, single run.',
             ha='center', fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f'baselines{SUFFIX}.pdf')
    plt.savefig(out, bbox_inches='tight')
    print('wrote', out)

    pw = values[(values['task'] == 'target_pathway')]
    print(pw.round(3).to_string(index=False))


if __name__ == '__main__':
    os.makedirs(EVAL_DIR, exist_ok=True)
    latent_train, latent_test = make_split()
    probe(latent_train, latent_test)
    baselines_table_and_figure()
