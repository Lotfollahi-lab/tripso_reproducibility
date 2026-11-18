import argparse
import os
import random

import numpy as np
import pandas as pd
import scanpy as sc
from cnmf import cNMF

######################################
# CLI
######################################
# Run this script once per (holdout, seed) combination so the replicates are
# kept in separate output folders, e.g.:
#   python run_cnmf.py --holdout TGFb --seed 0
#   python run_cnmf.py --holdout TNFa --seed 0
#
# cNMF is fully unsupervised: it is NOT given any known gene program. To keep the
# input comparable to the expiMap runs, the two flavors differ only in the input
# gene set: when recovering TGFb we factorize the TNFa-GP + HVG genes, and vice
# versa (same "retained GP or HVG" set as expiMap, just without the annotation).

parser = argparse.ArgumentParser(
    description="Run cNMF (unsupervised) on the perturbseq data using the same "
                "input genes as the expiMap holdout configs, for a given seed."
)
parser.add_argument('--seed', type=int, required=True,
                    help='Random seed for cNMF. Also names the output sub-folder (seed_<seed>).')
parser.add_argument('--holdout', required=True, choices=['TGFb', 'TNFa'],
                    help='Program to (try to) recover. Selects the input gene set: '
                         'the OTHER program\'s GP genes plus HVGs are used as input.')
parser.add_argument(
    '--root-dir',
    default='tripso_reproducibility/'
            '05_gpfinder/REVISIONS_additional_methods/cnmf',
    help='Base directory. Outputs go to <root_dir>/holdout_<holdout>/seed_<seed>/.'
)
parser.add_argument('--k-min', type=int, default=5, help='Smallest number of programs K.')
parser.add_argument('--k-max', type=int, default=10, help='Largest number of programs K (inclusive).')
parser.add_argument('--n-iter', type=int, default=20, help='Number of NMF replicates per K.')
parser.add_argument('--density-threshold', type=float, default=0.1,
                    help='Local density threshold for the consensus step (outlier filtering).')
parser.add_argument('--total-workers', type=int, default=1,
                    help='Number of factorize workers to split over (kept serial by default).')
args = parser.parse_args()

SEED = args.seed
HOLDOUT = args.holdout
root_dir = args.root_dir
K_RANGE = np.arange(args.k_min, args.k_max + 1)
DENSITY_THRESHOLD = args.density_threshold

# per-holdout, per-seed output directory keeps replicates separate
out_dir = os.path.join(root_dir, f'holdout_{HOLDOUT}', f'seed_{SEED}')
os.makedirs(out_dir, exist_ok=True)

# set seed
random.seed(SEED)
np.random.seed(SEED)

######################################
# Select input genes (same set as the matching expiMap config)
######################################
# NB: cNMF takes RAW counts and computes per-cell TPM internally over whatever
# genes are in counts_fn, so it must see the FULL transcriptome for that
# normalization to be correct (restricting the matrix would divide by zero for
# cells with no counts in the panel). We therefore point cNMF at the full
# transcriptome Jiang.h5ad (raw counts, same 623k cells in the same order as the
# perturbseq file) and use genes_file to restrict FACTORIZATION to the config's
# input gene set -- mirroring the spectra recover_* scripts.
COUNTS_FN = 'tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad'

gpdb = pd.read_csv('tripso_reproducibility/02.1_benchmarking_repeat/perturbseq/gpdb_progeny_tnfa_tgfb.csv')
gpdb.columns = [c.replace(" ", "_") for c in gpdb.columns]
assert HOLDOUT in gpdb.columns, f'{HOLDOUT} not in gpdb columns {list(gpdb.columns)}'

# the program whose genes we keep as input (the other one, HOLDOUT, is what we
# hope cNMF rediscovers de novo from the HVGs)
RETAINED = [c for c in gpdb.columns if c != HOLDOUT][0]
print(f'Recovering "{HOLDOUT}"; input genes = {RETAINED} GP or HVG.')

# read only .var (backed mode, no X in memory) to pick the input genes
adata_var = sc.read_h5ad(COUNTS_FN, backed='r')
keep = adata_var.var_names.isin(gpdb[RETAINED]) | adata_var.var['highly_variable'].values
input_genes = list(adata_var.var_names[keep])
adata_var.file.close()
print('Input genes (retained GP or HVG):', len(input_genes))

# explicit gene list passed to cNMF as the factorization genes
genes_file = os.path.join(out_dir, 'input_genes.txt')
with open(genes_file, 'w') as f:
    f.write('\n'.join(input_genes))

counts_fn = COUNTS_FN  # full matrix; genes_file restricts the factorization genes

######################################
# Run cNMF pipeline
######################################

cnmf_obj = cNMF(output_dir=out_dir, name='cnmf')

# 1. prepare: normalize, set up the K values / replicates / seed / input genes
cnmf_obj.prepare(
    counts_fn=counts_fn,
    components=K_RANGE,
    n_iter=args.n_iter,
    seed=SEED,
    genes_file=genes_file,
)

# 2. factorize: run all the NMF replicates (serial by default)
for worker_i in range(args.total_workers):
    cnmf_obj.factorize(worker_i=worker_i, total_workers=args.total_workers)

# 3. combine the replicates and plot the K-selection diagnostic
cnmf_obj.combine()
cnmf_obj.k_selection_plot(close_fig=True)

# 4. consensus for each K, and save the gene spectra / top genes for recovery analysis
for k in K_RANGE:
    k = int(k)
    cnmf_obj.consensus(
        k=k,
        density_threshold=DENSITY_THRESHOLD,
        show_clustering=True,
        close_clustergram_fig=True,
    )

    usage, spectra_scores, spectra_tpm, top_genes = cnmf_obj.load_results(
        K=k, density_threshold=DENSITY_THRESHOLD
    )
    # spectra_scores: genes x programs (z-scored gene loadings) -- used to check
    # whether any program recovers the held-out program's genes.
    spectra_scores.to_csv(os.path.join(out_dir, f'spectra_scores_k{k}.csv'))
    top_genes.to_csv(os.path.join(out_dir, f'top_genes_k{k}.csv'), index=False)

print(f'Done. Outputs written to {out_dir}')
