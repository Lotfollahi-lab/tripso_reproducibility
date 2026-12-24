"""Per-gene importance (gene→GP cosine similarity) for GP_GATA1_RUNX1_IKZF1.

Scores every gene of the hybrid GP in EVERY cell (all 23 cell types, all
splits), using the Base model of the '5gp_hybrid' run. The three contrasts in
config.HYBRID_CONTRASTS are computed from these h5ads (see
output_plots/plot_r_hybrid_gene_importance.py). HSC-vs-rest needs every class
anyway, so there is no cell filter (obs_value=None). This also keeps the tripso
output dir name short; a 23-label name would exceed 255 chars.

Usage:
    python scripts/14_gene_cosim_hybrid.py --seed 0

Outputs:
    evaluations/gene_cosim/5gp_hybrid/seed_{s}/all_cells/
        gene_to_GP_GATA1_RUNX1_IKZF1_cosine_similarity_{train,val,test}_set.h5ad
    (cells x genes; .X = cosine similarity, .obs['AuthorCellType_Broad'], .obs['idx'])
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    HYBRID_RUN, HYBRID_GP, HYBRID_GPDB_PATH, HYBRID_SEEDS, IMPORTANCE_DEG_CELLTYPE_COL,
    TRAINING_RUNS, get_tokenized_dir, get_base_model_dir, get_eval_dir,
)

import anndata as ad
import pandas as pd
import tripso

ANALYSIS = 'all_cells'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int, choices=HYBRID_SEEDS)
    args = parser.parse_args()
    seed = args.seed

    gp_genes = pd.read_csv(HYBRID_GPDB_PATH)[HYBRID_GP].dropna().tolist()
    dataset_path = get_tokenized_dir(TRAINING_RUNS[HYBRID_RUN]['tokenization'])
    model_dir = get_base_model_dir(HYBRID_RUN, seed)
    ckpt = os.path.join(model_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f'Base model checkpoint not found: {ckpt}')

    dest = os.path.join(get_eval_dir('gene_cosim', HYBRID_RUN, seed), ANALYSIS)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    print(f'\n=== gene→GP cosim | GP={HYBRID_GP} | run={HYBRID_RUN} | seed={seed} ===')
    print(f'  {len(gp_genes)} genes in {HYBRID_GP}; all cells')

    ev = tripso.gpEval(
        dataset_path=dataset_path,
        gpdb_path=HYBRID_GPDB_PATH,   # defines GP_GATA1_RUNX1_IKZF1
        output_dir=model_dir,         # discovers <output_dir>/checkpoints/last.ckpt
        tissue='zeng',
        model_type='Base',
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Processing {split}...')
        ev.generate_gene_embeddings(
            gp_for_forward=HYBRID_GP,
            gp_for_downstream=HYBRID_GP,
            split=split,
            obs_key=None,
            obs_value=None,
            genes_to_keep=gp_genes,
            return_gene_cosim='gene_to_gp',
            precision='16-mixed',
        )

    # With obs_value=None tripso writes to <model_dir>/{gp}_gene_embeddings/.
    produced = os.path.join(model_dir, f'{HYBRID_GP}_gene_embeddings')
    if not os.path.isdir(produced):
        raise FileNotFoundError(f'Expected output folder not found: {produced}')
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.move(produced, dest)

    # The plot script needs the cell-type label and the cell idx in .obs.
    for split in ['train', 'val', 'test']:
        f = os.path.join(dest, f'gene_to_{HYBRID_GP}_cosine_similarity_{split}_set.h5ad')
        obs = ad.read_h5ad(f, backed='r').obs
        missing = [c for c in (IMPORTANCE_DEG_CELLTYPE_COL, 'idx') if c not in obs.columns]
        if missing:
            raise KeyError(f'{f}: obs lacks {missing}; has {list(obs.columns)}')
        print(f'  {split}: {len(obs)} cells, '
              f'{obs[IMPORTANCE_DEG_CELLTYPE_COL].nunique()} cell types')

    print(f'\nDone. gene cosim h5ads -> {dest}')


if __name__ == '__main__':
    main()
