##############################################
# Supplementary Table t1 (perturb-seq linear probing)
#
# Port of 02.1 .../evaluation_metrics/save_suppl_table.py. Identical filters and
# layout (LR only; pathway task = F1 of the stimulated class from its own GP; gene
# tasks = F1 of the NT class), with Tripso = geneformer_h512_update_emb seeds 0/1/2
# (02.2 ablation tree) and Expimap / Spectra from 02.1 run_1/2/3.
#
# A second file adds the perturbed-gene F1 (mean over non-NT classes) for the gene
# tasks.
##############################################

import os

import pandas as pd

SUFFIX = '_RERUN_2509'
REPRO_ROOT = 'tripso_reproducibility'
EVAL_021 = os.path.join(REPRO_ROOT, '02.1_benchmarking_repeat', 'perturbseq', 'evaluation_metrics')
TRIPSO_ROOT = os.path.join(REPRO_ROOT, '02.2_benchmark_gene_emb_ablation', 'evaluation_metrics',
                           'geneformer_h512_update_emb')
FIG_DIR = os.path.join(REPRO_ROOT, '02_benchmarking_revision_figures', 'perturbseq', 'figures')

TASKS = ['', '_top_1', '_top_2', '_top_3', '_top_4', '_top_5']
SOURCES = {
    'Tripso': [os.path.join(TRIPSO_ROOT, f'seed_{s}') for s in [0, 1, 2]],
    'Expimap': [os.path.join(EVAL_021, 'expimap', f'run_{r}') for r in [1, 2, 3]],
    'Spectra': [os.path.join(EVAL_021, 'spectra', f'run_{r}') for r in [1, 2, 3]],
}

frames = []
for model, reps in SOURCES.items():
    for rep in reps:
        for t in TASKS:
            d = os.path.join(rep, f'logistic_regression{t}')
            for fn in os.listdir(d):
                if not fn.endswith('.csv'):
                    continue
                label_type, gp = fn.replace('.csv', '').replace('from_', '').split('id_')
                df = pd.read_csv(os.path.join(d, fn))
                df['model'] = model
                df['task'] = 'target_pathway' if t == '' else f'gene{t}'
                df['label_type'] = label_type
                df['gp'] = gp
                df['rep'] = rep
                frames.append(df)
results = pd.concat(frames, ignore_index=True)
f1 = results[results['metric'] == 'f1-score']

n_reps = f1.groupby(['model', 'task', 'gp'])['rep'].nunique()
assert (n_reps == 3).all(), n_reps[n_reps != 3]

grouped = (f1.groupby(['output_class', 'model', 'task', 'label_type', 'gp'])['value']
             .agg(['mean', 'std']).reset_index().dropna(subset=['mean', 'std']))
grouped[['mean', 'std']] = grouped[['mean', 'std']].round(3)

is_path = grouped['task'] == 'target_pathway'
keep = ((is_path & (grouped['output_class'] == grouped['gp']))
        | (~is_path & (grouped['output_class'] == 'NT')))
t1 = grouped[keep][['task', 'output_class', 'model', 'gp', 'mean', 'std']]
t1['model'] = pd.Categorical(t1['model'], categories=['Tripso', 'Expimap', 'Spectra'], ordered=True)
t1 = t1.sort_values(['task', 'output_class', 'model', 'gp'])
t1.to_csv(os.path.join(FIG_DIR, f'perturbseq_suppl_table_tripso{SUFFIX}.csv'), index=False)

# perturbed-gene F1: per replicate, mean F1 over the non-NT classes, then mean/sd over reps
gene = f1[(f1['task'] != 'target_pathway') & (f1['output_class'] != 'NT')]
per_rep = gene.groupby(['model', 'task', 'gp', 'rep'])['value'].mean().reset_index()
pert = (per_rep.groupby(['task', 'model', 'gp'])['value'].agg(['mean', 'std']).round(3)
               .reset_index())
pert.insert(1, 'output_class', 'perturbed_genes_mean')
pert.to_csv(os.path.join(FIG_DIR, f'perturbseq_suppl_table_tripso_perturbedF1{SUFFIX}.csv'),
            index=False)

print(t1.to_string(index=False))
print(pert.to_string(index=False))
