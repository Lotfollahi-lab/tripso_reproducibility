#!/usr/bin/env python3
"""
Test enrichment of a specific gene list in MSigDB Hallmarks using GSEApy/Enrichr.

Output: CSV file with enrichment results.

Usage:
  pip install pandas gseapy
  python run_gsea.py
"""

import sys
import pandas as pd
import gseapy as gp


# Gene list to test
GENE_LIST = [
    'IFI6',
    'EIF2AK2',
    'PSMB8',
    'ADAR',
    'CD47',
    'TNFSF13B',
    'B2M',
    'GNB4',
    'TRIM56',
    'LY6E'
]


def run_enrichr(gene_list: list[str], library: str, organism: str) -> pd.DataFrame:
    """Run GSEApy Enrichr for a single library."""
    try:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=[library],
            organism=organism,
            outdir=None,
            cutoff=1.0,  # Get all results
            no_plot=True,
            verbose=False,
        )
        res = enr.results
        if res is None or isinstance(res, list) or len(res) == 0:
            if isinstance(res, list) and len(res) > 0 and isinstance(res[0], pd.DataFrame):
                res = res[0].copy()
            else:
                return pd.DataFrame()
        else:
            res = res.copy()
        return res
    except Exception as e:
        print(f"Error running Enrichr: {e}", file=sys.stderr)
        return pd.DataFrame()


def main():
    output_csv = "hallmark_enrichment_results.csv"
    library = "MSigDB_Hallmark_2020"
    organism = "human"
    
    print(f"Testing enrichment for {len(GENE_LIST)} genes in {library}...")
    
    results = run_enrichr(GENE_LIST, library, organism)
    
    if results.empty:
        print("No enrichment results found.", file=sys.stderr)
        sys.exit(1)
    
    results.to_csv(output_csv, index=False)
    print(f"Results saved to: {output_csv}")
    print(f"Found {len(results)} enriched terms.")


if __name__ == "__main__":
    main()
