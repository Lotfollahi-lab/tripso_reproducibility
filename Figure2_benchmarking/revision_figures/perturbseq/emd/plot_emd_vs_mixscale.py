"""Correlate per-gene 1-Wasserstein (EMD) against mixscale, per model config.

Reads the combined CSV written by the sibling ``distribution_metrics.py``. For each model
it draws an EMD-vs-mixscale scatter over all perturbed genes (both pathways pooled,
coloured by pathway) with a Spearman rho.

Spearman is computed the same way as the sibling ``plot_emd_mixscale_spearman.py``:
one rho per (seed, gene programme) over that GP's genes, averaged over the model's
seeds (3 for the Tripso arms, 1 for the scFM baselines) and then across the two GPs.
The subtitle reports that GP-averaged rho plus the two per-GP values. The plotted
points stay seed-averaged, so a Tripso scatter shows the mean EMD of its 3 seeds.

Blues & yellows pathway palette; output under ``../figures/emd_vs_mixscale.pdf``.

Run with the ``tahoe_2026`` venv (same as distribution_metrics.py).
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams.update({"font.size": 13})  # larger, legible fonts

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(HERE), "figures")  # perturbseq/figures
REPRO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
JIANG_PATH = os.path.join(
    REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq", "data", "Jiang.h5ad"
)
MIXSCALE_CACHE = os.path.join(HERE, "mixscale_per_gene.csv")

# --------------------------------------------------------------------------------------
# Config / styling
# --------------------------------------------------------------------------------------
PATHWAYS = ["TNFa", "TGFb"]
NT_LABEL = "NT"
EMD_METRIC = "1-Wasserstein"

# This figure is pinned to a fixed model set -- the combined CSV also carries the full
# Tripso freeze grid (see distribution_metrics.py), and those extra arms are summarised by
# the sibling ``plot_emd_mixscale_spearman.py`` rather than added as more scatter panels here.
#
# Geneformer gets TWO panels: two native-tokenization checkpoints that differ only in
# weights (Geneformer-95M = gf-12L-95M-i4096 / 512-d, Geneformer-104M = Geneformer-V2-104M /
# 768-d). Comparing them is the point of having both; dropping either is a one-line edit
# here.
MODEL_ORDER = ["Tripso_GF_train", "Tripso_S_train", "Geneformer-95M", "Geneformer-104M",
               "scGPT", "Tahoe_70M", "STATE", "scFoundation"]
# Match UMAP
PATHWAY_PALETTE = {"TGFb": "#3A68AE", "TNFa": "#E07F80"}
MIN_GENES = 3  # below this a per-(seed, GP) rho is meaningless and is dropped


def _tag_suffix(method, reg):
    return f"_sinkhorn_reg{reg:g}" if method == "sinkhorn" else ""


def mixscale_per_gene():
    """Mean mixscale_score per (target_pathway, gene), cached to CSV."""
    if os.path.isfile(MIXSCALE_CACHE):
        print(f"Loading cached mixscale table: {MIXSCALE_CACHE}")
        return pd.read_csv(MIXSCALE_CACHE)
    import scanpy as sc

    print(f"Reading {JIANG_PATH} in backed mode (.obs only)...")
    adata = sc.read_h5ad(JIANG_PATH, backed="r")
    obs = adata.obs[["target_pathway", "gene", "mixscale_score"]].copy()
    avg = (obs.groupby(["target_pathway", "gene"], observed=True)["mixscale_score"]
              .mean().reset_index())
    avg = avg[avg["gene"] != NT_LABEL]
    avg.to_csv(MIXSCALE_CACHE, index=False)
    print(f"Wrote {MIXSCALE_CACHE} ({len(avg)} gene x pathway rows)")
    return avg


def emd_per_gene_seed(suffix):
    """Per-(model, seed, GP, gene) EMD -- cell lines averaged, seeds kept apart."""
    combined = os.path.join(HERE, f"distribution_metrics_nt_vs_perturbed{suffix}.csv")
    if not os.path.isfile(combined):
        raise FileNotFoundError(
            f"{combined} not found. Run distribution_metrics.py --plot first."
        )
    df = pd.read_csv(combined)
    df = df[df["which"] == "all"]
    return (df.groupby(["emb_name", "model", "seed", "gp", "gene"], as_index=False)
              [EMD_METRIC].mean())


def emd_per_gene(per_seed):
    """Collapse the per-seed table to one point per (model, GP, gene) for the scatter."""
    return (per_seed.groupby(["emb_name", "model", "gp", "gene"], as_index=False)
                    [EMD_METRIC].mean())


def spearman_per_model(merged_seed):
    """{model: {"gp": {gp: rho}, "mean": rho, "n_seeds": k, "n_genes": {gp: n}}}.

    rho for a (model, GP) is the mean over the model's seeds of the per-seed Spearman
    between mixscale and EMD across that GP's genes; "mean" averages the two GPs.
    """
    stats = {}
    for model, sub in merged_seed.groupby("model"):
        per_gp, n_genes = {}, {}
        for gp in PATHWAYS:
            rhos = []
            for _, s in sub[sub["gp"] == gp].groupby("seed"):
                valid = s.dropna(subset=["mixscale_score", EMD_METRIC])
                if len(valid) < MIN_GENES:
                    continue
                rhos.append(spearmanr(valid["mixscale_score"], valid[EMD_METRIC])[0])
                n_genes[gp] = len(valid)
            if rhos:
                per_gp[gp] = float(np.mean(rhos))
        stats[model] = {
            "gp": per_gp,
            "mean": float(np.mean(list(per_gp.values()))) if per_gp else np.nan,
            "n_seeds": sub["seed"].nunique(),
            "n_genes": n_genes,
        }
    return stats


def _subtitle(st):
    if not st or not st["gp"]:
        return "too few points"
    per_gp = ", ".join(f"{gp} {st['gp'][gp]:.2f}" for gp in PATHWAYS if gp in st["gp"])
    n_genes = " + ".join(str(st["n_genes"][gp]) for gp in PATHWAYS if gp in st["n_genes"])
    seeds = f"{st['n_seeds']} seed" + ("s" if st["n_seeds"] != 1 else "")
    return (f"Spearman rho = {st['mean']:.2f} (mean of GPs)\n"
            f"{per_gp} | {seeds}, n = {n_genes} genes")


def make_figure(merged, stats, out_path):
    models = [m for m in MODEL_ORDER if m in set(merged["model"])]

    n = len(models)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.4 * nrows),
                             squeeze=False)

    for i, model in enumerate(models):
        ax = axes[i // ncols][i % ncols]
        sub = merged[merged["model"] == model]
        for gp in PATHWAYS:
            g = sub[sub["gp"] == gp]
            ax.scatter(g["mixscale_score"], g[EMD_METRIC], s=32, alpha=0.75,
                       color=PATHWAY_PALETTE.get(gp, "grey"), label=gp,
                       edgecolor="none")
        ax.set_title(f"{model}\n{_subtitle(stats.get(model))}", fontsize=12)
        ax.set_xlabel("mean mixscale score")
        ax.set_ylabel(EMD_METRIC)
        ax.legend(title="pathway", fontsize=10, title_fontsize=10)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(out_path)
    print(f"Wrote {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["exact", "sinkhorn"], default="exact")
    parser.add_argument("--reg", type=float, default=1e-4)
    args = parser.parse_args()

    suffix = _tag_suffix(args.method, args.reg)

    mix = mixscale_per_gene()
    # Drop genes whose mean mixscale is exactly 1: Mixscale's default for an undetected
    # perturbation rather than a measured effect.
    mix = mix[mix["mixscale_score"] != 1]
    per_seed = emd_per_gene_seed(suffix)

    merged_seed = per_seed.merge(mix, left_on=["gp", "gene"],
                                 right_on=["target_pathway", "gene"], how="left")
    n_missing = merged_seed["mixscale_score"].isna().sum()
    if n_missing:
        print(f"  [warn] {n_missing} (model,seed,gp,gene) rows had no mixscale match")

    stats = spearman_per_model(merged_seed)
    for model in [m for m in MODEL_ORDER if m in stats]:
        st = stats[model]
        per_gp = ", ".join(f"{gp}={st['gp'][gp]:.3f}" for gp in PATHWAYS if gp in st["gp"])
        print(f"  {model}: rho={st['mean']:.3f} ({per_gp}) over {st['n_seeds']} seed(s)")

    merged = emd_per_gene(merged_seed)  # seed-averaged points for the scatter
    merged = merged.merge(mix, left_on=["gp", "gene"],
                          right_on=["target_pathway", "gene"], how="left")
    make_figure(merged, stats, os.path.join(FIG_DIR, "emd_vs_mixscale.pdf"))


if __name__ == "__main__":
    main()
