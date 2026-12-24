#!/usr/bin/env python
"""Count DEGs (padj < 0.05, |log2FoldChange| > lfc_threshold) in each DEG csv."""
import argparse
import glob
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lfc", type=float, default=0.5,
        help="absolute log2FoldChange threshold (default: 0.5)",
    )
    parser.add_argument(
        "--padj", type=float, default=0.05,
        help="adjusted p-value threshold (default: 0.05)",
    )
    parser.add_argument(
        "--dir", default=os.path.dirname(os.path.abspath(__file__)),
        help="directory containing deg_*.csv files (default: script directory)",
    )
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "deg_*.csv")))
    if not files:
        print(f"No deg_*.csv files found in {args.dir}")
        return

    for path in files:
        df = pd.read_csv(path)
        mask = (df["padj"] < args.padj) & (df["log2FoldChange"].abs() > args.lfc)
        n = int(mask.sum())
        print(f"{os.path.basename(path)}\t{n}")


if __name__ == "__main__":
    main()
