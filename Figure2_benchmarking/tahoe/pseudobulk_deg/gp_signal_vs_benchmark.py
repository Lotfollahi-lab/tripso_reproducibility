#!/usr/bin/env python
"""Which Tahoe GP carries real transcriptional signal, and does the scGraph benchmark see it?

Two questions, one table:

1. **Per (GP, MoA), how strongly did the drugs perturb the transcriptome at all?**
   Straight DEG counts from the pseudobulk DESeq2 contrasts in this directory
   (``deg_{GP}__{MoA}_vs_DMSO_TF.csv``, MoA class vs DMSO_TF, blocked on cell_line_id).

2. **Did they perturb *that GP's own genes*?** This is the question that matters for
   scGraph, and it is not the same as (1). The scGraph reference class graph is built from
   the GP's gene set (``../gpdb_tahoe.csv``), so a GP whose drugs move 8,000 genes none of
   which are its own has no more usable reference signal than one that moves nothing. We
   therefore report, per contrast, the DEG rate *inside* the GP's gene set against the
   genome-wide DEG rate for the same contrast, as a fold-enrichment plus a one-sided
   hypergeometric p-value.

The DEG tables are indexed by ``token_id`` (the h5ad's numeric var_names), while the gpdb is
written in gene symbols, so ``var['gene_symbol']`` from the expression h5ad is read (backed,
var only) to join them. Genes whose symbol was dropped before the DESeq2 run (missing, empty,
or ENSG-prefixed -- see run_deseq_tahoe.py) simply do not appear in the tables.

GP-level aggregation: a GP with several MoAs (MAPK has 3, G2M_checkpoint / UPR /
epigenetic_modification have 2) is scored by scGraph on the *pooled* cell subset, so the
GP-level DEG set here is the **union** over its MoAs -- a gene that responds to any of the
GP's drug classes is signal that subset contains. Per-MoA rows are kept so a GP carried by
one MoA is visible.

Finally the table is joined to the 17-GP scGraph null run
(``../evaluation_metrics/scgraph/results_allgp/``) on ``Corr-Weighted-Fixed`` -- the metric
whose true and null scores share a weighting and whose delta is therefore comparable across
GPs -- and the rank correlation between transcriptional signal and benchmark delta is
reported. That is the "impact on the benchmark" half: it says whether the GPs the benchmark
scores near zero are GPs where nothing happened, or GPs where something happened and the
embeddings missed it.

Usage:
    python gp_signal_vs_benchmark.py
    python gp_signal_vs_benchmark.py --lfc 1.0 --padj 0.01

Output:
    gp_signal_vs_benchmark_moa.csv    one row per (GP, MoA) contrast
    gp_signal_vs_benchmark_gp.csv     one row per GP, DEGs unioned over its MoAs
"""

import argparse
import glob
import os
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
TAHOE_ROOT = os.path.dirname(HERE)
GPDB_CSV = os.path.join(TAHOE_ROOT, "gpdb_tahoe.csv")
NULL_DIR = os.path.join(TAHOE_ROOT, "evaluation_metrics", "scgraph", "results_allgp")
EXPR_H5AD = (
    "/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/"
    "tahoe_subset_moa147_dmso_10pct.h5ad"
)
METRIC = "Corr-Weighted-Fixed"
# Tripso arm reported on its own, alongside the all-model mean so the conclusion does not
# rest on one arm.
FOCUS_MODEL = "Tripso_S_train"

_FNAME = re.compile(r"^deg_(?P<gp>.+?)__(?P<moa>.+)_vs_DMSO_TF\.csv$")


def token_to_symbol():
    """token_id (h5ad var_name) -> gene symbol. Reads var only, not the matrix."""
    a = ad.read_h5ad(EXPR_H5AD, backed="r")
    s = pd.Series(a.var["gene_symbol"].astype(str).to_numpy(),
                  index=a.var_names.astype(str))
    a.file.close()
    print(f"[map] {len(s)} token_id -> gene_symbol from {os.path.basename(EXPR_H5AD)}")
    return s


def load_gpdb():
    gpdb = pd.read_csv(GPDB_CSV)
    return {c: set(pd.unique(gpdb[c].dropna().astype(str))) for c in gpdb.columns}


def contrast_stats(path, sym, gp_genes, padj, lfc):
    """DEG counts for one contrast, genome-wide and restricted to the GP's own genes."""
    df = pd.read_csv(path)
    df["symbol"] = df["token_id"].astype(str).map(sym)
    df = df.dropna(subset=["symbol", "padj"])

    sig = (df["padj"] < padj) & (df["log2FoldChange"].abs() > lfc)
    in_gp = df["symbol"].isin(gp_genes)

    n_tested, n_deg = len(df), int(sig.sum())
    n_gp_tested, n_gp_deg = int(in_gp.sum()), int((sig & in_gp).sum())

    # Fold-enrichment of DEGs inside the GP set over the genome-wide rate for the SAME
    # contrast, so it is not confounded by how strong the perturbation was overall.
    rate = n_deg / n_tested if n_tested else np.nan
    gp_rate = n_gp_deg / n_gp_tested if n_gp_tested else np.nan
    fold = gp_rate / rate if rate else np.nan
    # One-sided: are the GP's genes hit MORE than a random gene set of the same size?
    p = (hypergeom.sf(n_gp_deg - 1, n_tested, n_deg, n_gp_tested)
         if n_gp_tested and n_deg else np.nan)

    return {
        "n_tested": n_tested, "n_deg": n_deg, "deg_rate": rate,
        "n_up": int((sig & (df["log2FoldChange"] > 0)).sum()),
        "n_down": int((sig & (df["log2FoldChange"] < 0)).sum()),
        "median_abs_lfc_sig": float(df.loc[sig, "log2FoldChange"].abs().median())
                              if n_deg else np.nan,
        "n_gp_tested": n_gp_tested, "n_gp_deg": n_gp_deg, "gp_deg_rate": gp_rate,
        "gp_fold_enrich": fold, "gp_hypergeom_p": p,
        # Kept so the GP-level union can be formed without re-reading the CSVs.
        "_deg_symbols": set(df.loc[sig, "symbol"]),
        "_gp_deg_symbols": set(df.loc[sig & in_gp, "symbol"]),
        "_tested_symbols": set(df["symbol"]),
    }


def load_benchmark():
    """Per-GP Corr-Weighted-Fixed delta from the 17-GP null run (seeds averaged)."""
    csvs = sorted(glob.glob(os.path.join(NULL_DIR, "scgraph_null_results_*.csv")))
    if not csvs:
        print(f"[warn] no null results in {NULL_DIR}; benchmark columns will be NaN")
        return pd.DataFrame(columns=["gp"])
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    df = df[df["metric"] == METRIC].copy()
    df["model"] = df["obsm"].astype(str).str.replace(r"__seed\d+$", "", regex=True)
    per = df.groupby(["gp", "model"]).agg(delta=("delta", "mean"),
                                          true=("true", "mean"),
                                          pct=("percentile", "mean")).reset_index()
    tripso = per[per["model"].str.startswith("Tripso")]
    out = per.groupby("gp").agg(delta_all_models=("delta", "mean")).reset_index()
    out = out.merge(
        tripso.groupby("gp").agg(delta_tripso_mean=("delta", "mean")).reset_index(),
        on="gp", how="left")
    focus = per[per["model"] == FOCUS_MODEL][["gp", "delta", "true", "pct"]]
    focus = focus.rename(columns={"delta": f"delta_{FOCUS_MODEL}",
                                  "true": f"true_{FOCUS_MODEL}",
                                  "pct": f"pct_{FOCUS_MODEL}"})
    return out.merge(focus, on="gp", how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--padj", type=float, default=0.05)
    ap.add_argument("--lfc", type=float, default=0.5,
                    help="|log2FoldChange| threshold (default 0.5, as count_degs.py)")
    args = ap.parse_args()

    sym = token_to_symbol()
    gpdb = load_gpdb()

    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "deg_*.csv"))):
        m = _FNAME.match(os.path.basename(path))
        if not m:
            print(f"[warn] unparseable filename, skipped: {os.path.basename(path)}")
            continue
        gp, moa = m.group("gp"), m.group("moa").replace("_", " ")
        if gp not in gpdb:
            print(f"[warn] {gp} is not a gpdb column; skipped")
            continue
        st = contrast_stats(path, sym, gpdb[gp], args.padj, args.lfc)
        st.update(gp=gp, moa=moa, n_gp_genes=len(gpdb[gp]))
        rows.append(st)

    moa_df = pd.DataFrame(rows)
    keep = [c for c in moa_df.columns if not c.startswith("_")]
    front = ["gp", "moa", "n_gp_genes", "n_tested", "n_deg", "deg_rate", "n_up", "n_down",
             "median_abs_lfc_sig", "n_gp_tested", "n_gp_deg", "gp_deg_rate",
             "gp_fold_enrich", "gp_hypergeom_p"]
    moa_out = moa_df[[c for c in front if c in keep]]
    moa_out.to_csv(os.path.join(HERE, "gp_signal_vs_benchmark_moa.csv"), index=False)

    # ---- GP level: union the DEGs over the GP's MoAs (scGraph pools those cells) --------
    gp_rows = []
    for gp, g in moa_df.groupby("gp"):
        deg = set().union(*g["_deg_symbols"])
        gp_deg = set().union(*g["_gp_deg_symbols"])
        tested = set().union(*g["_tested_symbols"])
        gp_tested = tested & gpdb[gp]
        rate = len(deg) / len(tested) if tested else np.nan
        gp_rate = len(gp_deg) / len(gp_tested) if gp_tested else np.nan
        gp_rows.append({
            "gp": gp, "n_moas": len(g), "moas": "; ".join(sorted(g["moa"])),
            "n_gp_genes": len(gpdb[gp]), "n_gp_tested": len(gp_tested),
            "n_deg_union": len(deg), "deg_rate": rate,
            "n_gp_deg_union": len(gp_deg), "gp_deg_rate": gp_rate,
            "gp_fold_enrich": gp_rate / rate if rate else np.nan,
            "gp_hypergeom_p": (hypergeom.sf(len(gp_deg) - 1, len(tested), len(deg),
                                            len(gp_tested))
                               if gp_tested and deg else np.nan),
            "max_moa_n_deg": int(g["n_deg"].max()),
            "min_moa_n_deg": int(g["n_deg"].min()),
        })
    gp_df = pd.DataFrame(gp_rows)

    bench = load_benchmark()
    gp_df = gp_df.merge(bench, on="gp", how="left")
    gp_df = gp_df.sort_values("n_gp_deg_union", ascending=False)
    gp_df.to_csv(os.path.join(HERE, "gp_signal_vs_benchmark_gp.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print(f"PER-GP  (padj<{args.padj}, |lfc|>{args.lfc}; DEGs unioned over each GP's MoAs)")
    print("=" * 100)
    cols = ["gp", "n_moas", "n_gp_genes", "n_gp_tested", "n_deg_union", "n_gp_deg_union",
            "gp_deg_rate", "gp_fold_enrich", "gp_hypergeom_p",
            f"delta_{FOCUS_MODEL}", "delta_tripso_mean", "delta_all_models"]
    print(gp_df[[c for c in cols if c in gp_df.columns]].to_string(index=False,
          float_format=lambda v: f"{v:.4g}"))

    print("\n" + "=" * 100)
    print("PER-MoA")
    print("=" * 100)
    print(moa_out.sort_values("n_deg", ascending=False)
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---- does transcriptional signal predict what the benchmark sees? ------------------
    print("\n" + "=" * 100)
    print(f"Spearman: transcriptional signal vs scGraph {METRIC} delta (n GPs = "
          f"{gp_df[f'delta_{FOCUS_MODEL}'].notna().sum()})")
    print("=" * 100)
    for x in ("n_deg_union", "n_gp_deg_union", "gp_deg_rate", "gp_fold_enrich"):
        for y in (f"delta_{FOCUS_MODEL}", "delta_tripso_mean", "delta_all_models"):
            sub = gp_df[[x, y]].dropna()
            if len(sub) < 4:
                continue
            r, p = spearmanr(sub[x], sub[y])
            print(f"  {x:18s} vs {y:22s}  rho = {r:+.3f}   p = {p:.3g}   n = {len(sub)}")

    print(f"\n[out] gp_signal_vs_benchmark_gp.csv / _moa.csv in {HERE}")


if __name__ == "__main__":
    main()
