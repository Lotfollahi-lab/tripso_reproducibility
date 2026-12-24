##############################################
# AUCell baseline x 3 seeds, probed per seed
#
# AUCell_buildRankings breaks rank ties at random, so aucell.R
# (02.1_benchmarking_repeat/perturbseq/baselines/aucell.R) is run with set.seed(0/1/2)
# (submit_aucell_seeds_RERUN_2509.sh). This script builds the per-seed AnnData on the
# SAME Tripso run_1 cell split as aucell_split.py and probes each seed with probe() from
# ../score_genes_rerun_2509 (identical logic to the score_genes seeds).
#
# It also checks that the seeds differ and compares seed 0 with the single unseeded
# AUCell run; seed 0 is NOT expected to match it exactly. Nothing upstream is
# overwritten. Every output here carries _RERUN_2509.
##############################################

import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from datasets import load_from_disk

REPRO_ROOT = 'tripso_reproducibility'
sys.path.insert(0, os.path.join(REPRO_ROOT, '02_benchmarking_revision_figures', 'perturbseq',
                                'score_genes_rerun_2509'))
import score_genes_seeds_RERUN_2509 as sg

SUFFIX = sg.SUFFIX
SEEDS = [0, 1, 2]
PROGRAMS = ['TNFa', 'TGFb']

PSEQ_021 = os.path.join(REPRO_ROOT, '02.1_benchmarking_repeat', 'perturbseq')
OLD_LATENT_DIR = os.path.join(PSEQ_021, 'baselines', 'aucell')
OLD_EVAL_DIR = os.path.join(PSEQ_021, 'evaluation_metrics', 'aucell')
OUT_DIR = os.path.join(REPRO_ROOT, '02_benchmarking_revision_figures', 'perturbseq',
                       'aucell_rerun_2509')


##############################################
# 1. AnnData + run_1 split per seed (logic of aucell_split.py)
##############################################

def build_all_seeds():
    obs = ad.read_h5ad(os.path.join(PSEQ_021, 'data', 'Jiang.h5ad'), backed='r').obs.copy()
    train_idx = load_from_disk(os.path.join(PSEQ_021, 'run_1/output_global/embeddings/train_set'))['idx']
    test_idx = load_from_disk(os.path.join(PSEQ_021, 'run_1/output_global/embeddings/test_set'))['idx']

    out = {}
    for seed in SEEDS:
        seed_dir = os.path.join(OUT_DIR, f'seed_{seed}')
        auc = pd.read_csv(os.path.join(seed_dir, f'auc_scores{SUFFIX}.csv'), index_col=0)
        assert list(auc.index) == list(obs.index), f'seed {seed}: AUC cell order != Jiang obs'

        adata_scores = ad.AnnData(
            X=np.array(auc[PROGRAMS].values, dtype=np.float32),
            obs=obs,
            var=pd.DataFrame(index=PROGRAMS),
        )
        train = adata_scores[train_idx].copy()
        test = adata_scores[test_idx].copy()
        train.write_h5ad(os.path.join(seed_dir, f'train_latent{SUFFIX}.h5ad'))
        test.write_h5ad(os.path.join(seed_dir, f'test_latent{SUFFIX}.h5ad'))
        out[seed] = (train, test)
        print(f'seed {seed}: wrote {train.n_obs} train / {test.n_obs} test cells')
    return out


##############################################
# 2. checks: seeds differ; seed 0 vs the single unseeded run
##############################################

def seed_check(latents):
    lines = []
    for s in SEEDS[1:]:
        for i, split in enumerate(['train', 'test']):
            d = float(np.abs(latents[s][i].X - latents[0][i].X).max())
            lines.append(f'seed {s} vs seed 0 latent {split}: max|diff|={d:.3g}')

    for i, split in enumerate(['train', 'test']):
        old = ad.read_h5ad(os.path.join(OLD_LATENT_DIR, f'{split}_latent.h5ad'))
        new = latents[0][i]
        assert (old.obs_names == new.obs_names).all() and list(old.var_names) == PROGRAMS
        diff = np.abs(np.asarray(old.X) - new.X)
        cors = [np.corrcoef(np.asarray(old.X)[:, j], new.X[:, j])[0, 1] for j in range(len(PROGRAMS))]
        lines.append(f'seed 0 vs unseeded run latent {split}: max|diff|={diff.max():.3g}, '
                     f'mean|diff|={diff.mean():.3g}, '
                     + ', '.join(f'cor {p}={c:.5f}' for p, c in zip(PROGRAMS, cors)))

    old_f1 = sg.load_tree(OLD_EVAL_DIR).set_index(sg.KEYS)['value']
    new_f1 = sg.load_tree(os.path.join(OUT_DIR, 'seed_0', 'eval'), SUFFIX).set_index(sg.KEYS)['value']
    both = pd.concat([old_f1.rename('old'), new_f1.rename('new')], axis=1, join='inner')
    is_f1 = both.index.get_level_values('metric') == 'f1-score'
    d = (both['old'] - both['new']).abs()[is_f1]
    lines.append(f'seed 0 vs unseeded run eval: {is_f1.sum()} shared F1 rows, max|diff|={d.max():.3g}, '
                 f'mean|diff|={d.mean():.3g}')

    txt = '\n'.join(lines)
    print('=== seed check ===\n' + txt)
    with open(os.path.join(OUT_DIR, f'seed_check_probe{SUFFIX}.txt'), 'w') as f:
        f.write(txt + '\n')


##############################################
# 3. summary over seeds
##############################################

def summarise():
    frames = []
    for s in SEEDS:
        df = sg.load_tree(os.path.join(OUT_DIR, f'seed_{s}', 'eval'), SUFFIX)
        df['seed'] = s
        frames.append(df)
    f1 = pd.concat(frames, ignore_index=True)
    f1 = f1[f1['metric'] == 'f1-score']

    keys = ['eval_type', 'task', 'gp', 'output_class']
    per_seed = f1.pivot_table(index=keys, columns='seed', values='value')
    per_seed.columns = [f'f1_seed_{c}' for c in per_seed.columns]
    agg = f1.groupby(keys)['value'].agg(n_reps='count', f1_mean='mean', f1_sd='std')
    summary = agg.join(per_seed).reset_index()
    summary.to_csv(os.path.join(OUT_DIR, f'aucell_f1_summary{SUFFIX}.csv'), index=False)

    own = summary[(summary['task'] == 'target_pathway')
                  & (summary['output_class'] == summary['gp'])]
    print('=== pathway task, own-class F1 (mean +- SD over seeds 0/1/2) ===')
    print(own.round(3).to_string(index=False))


if __name__ == '__main__':
    latents = build_all_seeds()
    for s in SEEDS:
        print(f'############ probing seed {s} ############')
        sg.probe(os.path.join(OUT_DIR, f'seed_{s}', 'eval'), *latents[s])
    seed_check(latents)
    summarise()
    print('Finished aucell seeds')
