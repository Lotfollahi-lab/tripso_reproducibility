"""Step 02 - Train Base then Global Tripso models on the Tahoe subset.

  * Base model: masked gene modeling over the GP/HVG token set. Geneformer
    gene-embedding init (gf-12L-95M-i4096), sin/cos positions, 2 blocks, 8 heads,
    mgm=0.25, lr=1e-4 + ReduceLROnPlateau, bf16-mixed, flash attention, warmup=10,
    weighted sampling by moa_fine.
  * Global model: initialized from Base (sequential; GP blocks frozen), learns a
    cell-level representation via negative-binomial count reconstruction of the
    gp-genes AnnData, conditioned on the batch_key (cell_line_id x plate).

Run:  python 02_train_tahoe.py --stage both   (default; base then global)
      python 02_train_tahoe.py --stage base
      python 02_train_tahoe.py --stage global
"""

import argparse

from tahoe_common import build_all_genes, make_config_dict
from train_lib import train_base, train_global


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['base', 'global', 'both'], default='both')
    args = ap.parse_args()

    all_genes, _ = build_all_genes(verbose=True)
    config_dict = make_config_dict(max_seq_len=len(all_genes))
    print(f'\nmax_seq_len = {config_dict["max_seq_len"]}\n')

    if args.stage in ('base', 'both'):
        train_base(all_genes, config_dict)
    if args.stage in ('global', 'both'):
        train_global(all_genes, config_dict)


if __name__ == '__main__':
    main()
