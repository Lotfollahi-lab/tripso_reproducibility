"""Generate one arm's tokenized dataset and gene-subset h5ad.

Uses the perturb-seq benchmark's tokenization recipe (tripso's pp_and_tokenize),
with gp_genes_union set to this arm's genes_to_keep (HVG | known pathway, written
by build_inputs.py).

Source data is 02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad — raw counts with
ensembl_id and highly_variable already set, i.e. the same object the 1722-gene HVG
column was computed from. Cells keep their input order, which the data_seed=0
splits depend on.

Outputs (root_dir = inputs/{arm}, so tissue defaults to the arm name):
    inputs/{arm}/data/processed/input_dataset
    inputs/{arm}/data/processed/input_h5ad/{arm}_gp_genes.h5ad

Usage
-----
    python tokenize_arm.py --arm tgfb
"""

import argparse
from pathlib import Path

import pandas as pd

REPRO = Path("tripso_reproducibility")
REBUILD = REPRO / "05_gpfinder/REVISIONS_tripso_hparam/rebuild"
INPUTS = REBUILD / "inputs"

ADATA = REPRO / "02.1_benchmarking_repeat/perturbseq/data/Jiang.h5ad"

# arm (gp_of_interest) -> known pathway, expected genes_to_keep length
ARMS = {"tgfb": ("tnfa", 1861), "tnfa": ("tgfb", 1855)}


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(ARMS),
                   help="gp_of_interest — the pathway being discovered.")
    return p.parse_args()


def main():
    args = parse_arguments()
    known, n_expected = ARMS[args.arm]

    root_dir = INPUTS / args.arm
    genes_fn = root_dir / "genes_to_keep.csv"
    if not genes_fn.exists():
        raise FileNotFoundError(f"{genes_fn} missing — run build_inputs.py first.")

    genes_to_keep = pd.read_csv(genes_fn)["genes_to_keep"].tolist()
    if len(genes_to_keep) != n_expected:
        raise ValueError(
            f"{args.arm}: genes_to_keep has {len(genes_to_keep)} genes, "
            f"expected {n_expected}"
        )

    # pp_and_tokenize requires gpdb_{name_tag}.csv to sit in root_dir; name_tag is
    # the known pathway, which is exactly the Base GPDB the training script reads.
    gpdb_fn = root_dir / f"gpdb_{known}.csv"
    if not gpdb_fn.exists():
        raise FileNotFoundError(f"{gpdb_fn} missing — run build_inputs.py first.")

    print(f"arm={args.arm}  known={known}  genes_to_keep={len(genes_to_keep)}")
    print(f"root_dir={root_dir}")
    print(f"adata={ADATA}")

    import tripso

    tripso.pp_and_tokenize(
        root_dir=str(root_dir),
        adata_path=str(ADATA),
        vars_to_keep=['target_pathway', 'cell_type', 'gene', 'guide',
                      'Batch_info', 'mixscale_score', 'sample_ID'],
        batch_keys='Batch_info',
        calculate_hvg=False,
        subsample_by=None,
        cov_to_encode=['target_pathway', 'cell_type', 'gene'],
        save_gp_genes_object=True,
        name_tag=known,
        input_size=4096,
        gp_genes_union=genes_to_keep,
        use_gp_tokenizer=True,
    )

    dataset_dir = root_dir / "data/processed/input_dataset"
    h5ad_fn = root_dir / f"data/processed/input_h5ad/{args.arm}_gp_genes.h5ad"

    print("\n=== outputs ===")
    for p in (dataset_dir, h5ad_fn):
        print(f"  {'OK  ' if p.exists() else 'MISSING '} {p}")

    if not dataset_dir.exists() or not h5ad_fn.exists():
        raise RuntimeError("pp_and_tokenize did not produce the expected outputs")

    print(f"\nDone: arm={args.arm}")


if __name__ == "__main__":
    main()
