##############################################
# GP-discovery gene recovery incl. top-15, GF-trainable Tripso arm
#
# Counts ground-truth pathway genes among the top-N ranked genes of the discovered
# program (Tripso GPfinder, Spectra, expiMap, MOFA+), with topN including 15 and an
# 'all' (both tasks) row. Tripso = the GPfinder runs in
# REVISIONS_tripso_hparam/gene_emb/geneformer_trainable.
#
# GPFINDER_REV=REVISIONS_2blocks (env var) reads the GPfinder runs with n_blocks=2
# instead and appends _2blocks to the output filenames.
##############################################

import os

import numpy as np
import pandas as pd

# Which GPfinder tree to read; see the header.
GPFINDER_REV = os.environ.get('GPFINDER_REV', 'REVISIONS_tripso_hparam')
REV_TAG = '' if GPFINDER_REV == 'REVISIONS_tripso_hparam' else '_' + GPFINDER_REV.removeprefix('REVISIONS_')

SUFFIX = f'_RERUN_2509{REV_TAG}'
N = 30
GPS = ['tnfa', 'tgfb']
GP_UPPER = ['TNFa', 'TGFb']
RUNS_TO_USE = [0, 1, 2]
TOPN = [1, 5, 10, 15, 20, 30]

GPF = 'tripso_reproducibility/05_gpfinder'
REV = f'{GPF}/REVISIONS_additional_methods'
FIG_DIR = ('tripso_reproducibility/'
           '02_benchmarking_revision_figures/perturbseq/figures')

SPECTRA_FNS = [f'{GPF}/spectra_repeat/recover_{gp.lower()}/seed_{i}/{gp}_gene_weights.csv'
               for gp in GP_UPPER for i in RUNS_TO_USE]
GPFINDER_FNS = [f'{GPF}/{GPFINDER_REV}/gene_emb/geneformer_trainable/{gp}/output_gpfinder_{i}/attention_simple/genes_ranked_by_attention.csv'
                for gp in GPS for i in RUNS_TO_USE]
EXPIMAP_FNS = [f'{REV}/expimap/holdout_{gp}/seed_{i}/unconstrained_0_genes.csv'
               for gp in GP_UPPER for i in RUNS_TO_USE]
MOFA_FNS = [f'{REV}/mofax/holdout_{gp}/seed_{i}/selected_factor_ranked_loadings.csv'
            for gp in GP_UPPER for i in RUNS_TO_USE]
CNMF_ROOT = f'{REV}/cnmf'
CNMF_SELECTED_FN = f'{REV}/cnmf_selected_programs.csv'
GROUND_TRUTH_PATH = f'{GPF}/benchmark_repeat/pathways_extended.csv'

gt_genes = pd.read_csv(GROUND_TRUTH_PATH)


def _load_expimap_ranked(fn):
    df = pd.read_csv(fn)
    df = df.loc[df['weights'].abs().sort_values(ascending=False).index]
    return df['genes'].tolist()


def hits_curve(genes, gp_name):
    gt = set(gt_genes[gp_name].dropna().tolist())
    return np.array([len(set(genes[:n]).intersection(gt)) for n in range(1, N + 1)])


def per_run_hits(genes_per_run):
    """-> {task: [curve per seed]}, ordered as the *_FNS lists (tnfa seeds, tgfb seeds)."""
    out = {'TNFa': [], 'TGFb': []}
    for gp_i, gp_name in enumerate(GP_UPPER):
        for run_idx in range(len(RUNS_TO_USE)):
            genes = genes_per_run[run_idx + len(RUNS_TO_USE) * gp_i]
            out[gp_name].append(hits_curve(genes, gp_name))
    return out


def cnmf_hits():
    sel = pd.read_csv(CNMF_SELECTED_FN)
    out = {'TNFa': [], 'TGFb': []}
    for _, r in sel.iterrows():
        holdout, seed, k, program = r['holdout'], int(r['seed']), int(r['k']), str(r['program'])
        scores = pd.read_csv(f'{CNMF_ROOT}/holdout_{holdout}/seed_{seed}/spectra_scores_k{k}.csv',
                             index_col=0)
        genes = scores[program].sort_values(ascending=False).index.tolist()
        out[holdout].append(hits_curve(genes, holdout))
    return out


methods = {
    'tripso': per_run_hits([pd.read_csv(fn)['gene'].tolist() for fn in GPFINDER_FNS]),
    'spectra': per_run_hits([pd.read_csv(fn)['gene'].tolist() for fn in SPECTRA_FNS]),
    'expimap': per_run_hits([_load_expimap_ranked(fn) for fn in EXPIMAP_FNS]),
    'mofa': per_run_hits([pd.read_csv(fn)['gene'].tolist() for fn in MOFA_FNS]),
    'cnmf': cnmf_hits(),
}

rows = []
for model, by_task in methods.items():
    for task, curves in list(by_task.items()) + [('all', by_task['TNFa'] + by_task['TGFb'])]:
        if not curves:
            continue
        a = np.vstack(curves)
        for n in TOPN:
            rows.append({'task': task, 'model': model, 'topN': n, 'n_runs': a.shape[0],
                         'mean_correct': a[:, n - 1].mean(), 'std': a[:, n - 1].std(),
                         'per_run': ';'.join(str(int(v)) for v in a[:, n - 1])})
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(FIG_DIR, f'gene_recovery_summary{SUFFIX}.csv'), index=False)

# Tripso minus each baseline, per task and topN
piv = summary.pivot_table(index=['task', 'topN'], columns='model', values='mean_correct')
delta = pd.DataFrame({f'tripso_minus_{m}': piv['tripso'] - piv[m]
                      for m in ['spectra', 'expimap', 'mofa', 'cnmf']}).reset_index()
delta.to_csv(os.path.join(FIG_DIR, f'gene_recovery_delta{SUFFIX}.csv'), index=False)

print(summary[summary['topN'] == 15].round(2).to_string(index=False))
print(delta[delta['topN'] == 15].round(2).to_string(index=False))
