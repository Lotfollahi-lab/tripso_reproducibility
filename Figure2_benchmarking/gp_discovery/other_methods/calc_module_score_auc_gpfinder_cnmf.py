"""
Module-score AUC benchmark for GPfinder vs cNMF (TNFa / TGFb recovery).

  * Within EACH method it picks the gene program (GP) that MAXIMISES the
    module-score AUC for separating the target pathway from the other
    (positive class = the pathway we are trying to recover), and records it.
  * For cNMF it first selects, per (holdout, seed), the K (number of programs)
    that maximises the consensus stability (silhouette) reported by cNMF.
  * It produces a bar plot of the mean best-AUC (+/- std across seeds) for TNFa
    and TGFb recovery, one bar per method.

Outputs (written to --out-dir, default: this script's directory):
  module_score_auc_gpfinder_cnmf.csv    one row per (method, target, seed)
  cnmf_selected_programs.csv             tracking file consumed by the ranked-gene
                                         notebook: which cNMF (K, program) was chosen
  cnmf_selected_k.csv                    per (holdout, seed) selected K + silhouette
  module_score_auc_gpfinder_cnmf.pdf     bar plot

Run on a compute node (loads the ~19 GB log-normalised AnnData), e.g. via
  bsub < submit_module_score_auc.sh
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# paths / config
# ---------------------------------------------------------------------------
REPO = 'tripso_reproducibility'
GPFINDER_ROOT = f'{REPO}/05_gpfinder/benchmark_retrain'
CNMF_ROOT = f'{REPO}/05_gpfinder/REVISIONS_additional_methods/cnmf'
EXPR_FN = f'{REPO}/05_gpfinder/benchmark_repeat/Jiang_log_norm.h5ad'

TARGET_LABEL = 'target_pathway'            # obs column with TNFa / TGFb labels
TARGETS = ['tnfa', 'tgfb']                 # pathways to recover
TARGET_DISPLAY = {'tnfa': 'TNFa', 'tgfb': 'TGFb'}
CNMF_TOP_N = 100                           # genes per cNMF program (from top_genes_k{K}.csv)

COLORS = {'gpfinder': '#25527c', 'cnmf': '#8c564b'}

np.random.seed(0)


# ---------------------------------------------------------------------------
# AUC helper (same semantics as 04_calc_module_score_auc.py)
# ---------------------------------------------------------------------------
def module_auc(adata, score_col, label_col, positive_class):
    scores = adata.obs[score_col].to_numpy(dtype=float)
    labels = adata.obs[label_col].to_numpy()
    uniq = np.unique(labels)
    if len(uniq) != 2:
        raise ValueError(f"{label_col!r} must have exactly 2 classes; found {list(uniq)}")
    if positive_class not in uniq:
        raise ValueError(f"positive_class={positive_class!r} not in {list(uniq)}")
    y = (labels == positive_class).astype(int)
    return roc_auc_score(y, scores)


def best_gp_by_auc(adata, gene_sets, label_col, positive_class, score_prefix):
    """Score every candidate program, return (best_name, best_auc, best_n_genes, all_aucs).

    gene_sets: dict {gp_name: [genes]}. The program with the highest AUC (module
    score high in the positive/target class) is selected.
    """
    aucs = {}
    n_genes = {}
    for name, genes in gene_sets.items():
        genes = [g for g in genes if g in adata.var_names]
        if len(genes) == 0:
            continue
        score_col = f'{score_prefix}_{name}'
        sc.tl.score_genes(adata, gene_list=genes, score_name=score_col)
        aucs[name] = module_auc(adata, score_col, label_col, positive_class)
        n_genes[name] = len(genes)
    if not aucs:
        raise ValueError(f"No scorable programs for {score_prefix}")
    best = max(aucs, key=aucs.get)
    return best, aucs[best], n_genes[best], aucs


# ---------------------------------------------------------------------------
# cNMF K selection (step 1): pick K maximising consensus stability (silhouette)
# ---------------------------------------------------------------------------
def load_k_selection_stats(cnmf_internal_dir):
    """Read cnmf.k_selection_stats.df.npz -> DataFrame indexed by K."""
    fn = glob.glob(os.path.join(cnmf_internal_dir, '*k_selection_stats.df.npz'))
    if not fn:
        raise FileNotFoundError(f'no k_selection_stats in {cnmf_internal_dir}')
    npz = np.load(fn[0], allow_pickle=True)
    df = pd.DataFrame(npz['data'], index=npz['index'], columns=npz['columns'])
    return df


def select_best_k(cnmf_seed_dir):
    """Return (best_k, silhouette) for a cNMF holdout/seed directory.

    The k_selection_stats DataFrame has a RangeIndex and columns
    ['k', 'local_density_threshold', 'silhouette', 'prediction_error'];
    K is a column (not the index). We pick the K with the highest silhouette
    (consensus stability), among the K whose consensus outputs exist here.
    """
    internal = os.path.join(cnmf_seed_dir, 'cnmf')
    stats = load_k_selection_stats(internal).copy()
    stab_col = 'silhouette' if 'silhouette' in stats.columns else 'stability'
    kcol = 'k' if 'k' in stats.columns else stats.columns[0]
    stats[kcol] = stats[kcol].astype(int)
    stats[stab_col] = stats[stab_col].astype(float)
    # restrict to the K values whose consensus outputs actually exist here
    available_k = sorted(
        int(os.path.basename(f).split('spectra_scores_k')[1].split('.csv')[0])
        for f in glob.glob(os.path.join(cnmf_seed_dir, 'spectra_scores_k*.csv'))
    )
    stats = stats[stats[kcol].isin(available_k)]
    best_row = stats.loc[stats[stab_col].idxmax()]
    return int(best_row[kcol]), float(best_row[stab_col])


# ---------------------------------------------------------------------------
# program gene sets per method
# ---------------------------------------------------------------------------
def gpfinder_gene_sets(target, seed):
    """{gp_x: [genes]} from gpdb_clusters_corr.csv."""
    fn = os.path.join(GPFINDER_ROOT, target, f'output_gpfinder_{seed}',
                      'attention_simple', 'gpdb_clusters_corr.csv')
    corr = pd.read_csv(fn)
    return {col: corr[col].dropna().tolist() for col in corr.columns}


def cnmf_gene_sets(holdout, seed, k):
    """{program_id: [top genes]} from top_genes_k{K}.csv at the selected K."""
    fn = os.path.join(CNMF_ROOT, f'holdout_{holdout}', f'seed_{seed}', f'top_genes_k{k}.csv')
    top = pd.read_csv(fn)
    return {col: top[col].dropna().tolist()[:CNMF_TOP_N] for col in top.columns}


def gpfinder_seeds(target):
    return sorted(int(os.path.basename(d).split('output_gpfinder_')[1])
                  for d in glob.glob(os.path.join(GPFINDER_ROOT, target, 'output_gpfinder_*')))


def cnmf_seeds(holdout):
    dirs = glob.glob(os.path.join(CNMF_ROOT, f'holdout_{holdout}', 'seed_*'))
    # only seeds that actually produced consensus spectra
    return sorted(int(os.path.basename(d).split('seed_')[1]) for d in dirs
                  if glob.glob(os.path.join(d, 'spectra_scores_k*.csv')))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print('Loading expression:', EXPR_FN)
    expr_full = sc.read_h5ad(EXPR_FN)
    print('expr_full:', expr_full.shape)

    rows = []                 # per (method, target, seed) best-AUC records
    cnmf_selected = []        # tracking for the ranked-gene notebook
    cnmf_k_records = []       # per (holdout, seed) selected K

    for target in TARGETS:
        pos = TARGET_DISPLAY[target]        # positive class = pathway being recovered
        holdout = pos                        # cNMF/expiMap use holdout_<GP>

        # Single evaluation cell set per target (the test split is data-defined,
        # fixed across seeds), so GPfinder and cNMF are scored on identical cells.
        gpf_seeds = gpfinder_seeds(target)
        attn = sc.read_h5ad(os.path.join(
            GPFINDER_ROOT, target, f'output_gpfinder_{min(gpf_seeds)}',
            'attention', 'HVG_attention_test_set.h5ad'))
        expr = expr_full[attn.obs['idx'].values, :].copy()
        print(f'\n=== target={pos}: {expr.shape[0]} eval cells '
              f'({dict(expr.obs[TARGET_LABEL].value_counts())}) ===')

        # -------- GPfinder --------
        for seed in gpf_seeds:
            gsets = gpfinder_gene_sets(target, seed)
            best, auc, ng, all_aucs = best_gp_by_auc(
                expr, gsets, TARGET_LABEL, pos, score_prefix=f'gpf_{target}_{seed}')
            print(f'[GPfinder] target={pos} seed={seed}: best={best} auc={auc:.4f} '
                  f'(all: {", ".join(f"{k}={v:.3f}" for k, v in all_aucs.items())})')
            rows.append({'method': 'gpfinder', 'target': pos, 'seed': seed,
                         'best_gp': best, 'auc': auc, 'n_genes': ng})

        # -------- cNMF --------
        for seed in cnmf_seeds(holdout):
            seed_dir = os.path.join(CNMF_ROOT, f'holdout_{holdout}', f'seed_{seed}')
            best_k, sil = select_best_k(seed_dir)
            cnmf_k_records.append({'holdout': holdout, 'seed': seed,
                                   'selected_k': best_k, 'silhouette': sil})
            print(f'[cNMF] holdout={holdout} seed={seed}: selected K={best_k} '
                  f'(silhouette={sil:.4f})')

            gsets = cnmf_gene_sets(holdout, seed, best_k)
            best, auc, ng, all_aucs = best_gp_by_auc(
                expr, gsets, TARGET_LABEL, pos, score_prefix=f'cnmf_{target}_{seed}')
            print(f'[cNMF] target={pos} seed={seed}: best=program {best} auc={auc:.4f} '
                  f'(all: {", ".join(f"{k}={v:.3f}" for k, v in all_aucs.items())})')
            rows.append({'method': 'cnmf', 'target': pos, 'seed': seed,
                         'best_gp': best, 'auc': auc, 'n_genes': ng, 'k': best_k})
            cnmf_selected.append({'holdout': holdout, 'seed': seed, 'k': best_k,
                                  'program': best, 'auc': auc})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out_dir, 'module_score_auc_gpfinder_cnmf.csv'), index=False)
    pd.DataFrame(cnmf_selected).to_csv(
        os.path.join(args.out_dir, 'cnmf_selected_programs.csv'), index=False)
    pd.DataFrame(cnmf_k_records).to_csv(
        os.path.join(args.out_dir, 'cnmf_selected_k.csv'), index=False)

    print('\n=== best-AUC summary (mean +/- std across seeds) ===')
    summary = (results.groupby(['method', 'target'])['auc']
               .agg(['mean', 'std', 'count']).reset_index())
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(args.out_dir,
                   'module_score_auc_gpfinder_cnmf_summary.csv'), index=False)

    # -------- bar plot --------
    methods = ['gpfinder', 'cnmf']
    method_labels = {'gpfinder': 'GPfinder', 'cnmf': 'cNMF'}
    groups = ['TNFa', 'TGFb']
    x = np.arange(len(groups))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(5, 4))
    for m_i, method in enumerate(methods):
        means, stds = [], []
        for g in groups:
            sub = results[(results['method'] == method) & (results['target'] == g)]['auc']
            means.append(sub.mean())
            stds.append(sub.std() if len(sub) > 1 else 0.0)
        offset = (m_i - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=4,
               label=method_labels[method], color=COLORS[method], alpha=0.9)

    ax.axhline(0.5, ls='--', color='grey', lw=1, label='Random (0.5)')
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel('Best module-score AUC')
    ax.set_xlabel('Recovered pathway')
    ax.set_ylim(0.4, 1.0)
    ax.set_title('Pathway recovery: GPfinder vs cNMF')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_pdf = os.path.join(args.out_dir, 'module_score_auc_gpfinder_cnmf.pdf')
    fig.savefig(out_pdf, bbox_inches='tight')
    print('Saved bar plot to', out_pdf)


if __name__ == '__main__':
    main()
