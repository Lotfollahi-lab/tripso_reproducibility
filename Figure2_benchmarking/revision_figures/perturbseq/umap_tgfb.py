"""Perturb-seq TGFb gene-program UMAP (publication panel).

Computes a UMAP of the per-cell TGFb GP embedding produced by the Tripso model
``geneformer_h512_update_emb`` (02.2 gene-embedding ablation; ``output_base`` layout, one
dir per seed) and colours cells by ``target_pathway`` (TGFb vs TNFa). One PDF/PNG per
seed; the seeds are run as separate jobs. Plotting follows
``02.1_benchmarking_repeat/perturbseq/run_1/output_global/visualize_pca.ipynb``, with text
enlarged for print.

Compute-heavy (neighbours + UMAP on ~62k x 256) -> run on LSF, not the login node.
"""

import argparse
import os

import numpy as np
import matplotlib
import scanpy as sc
from datasets import load_from_disk

matplotlib.rcParams["pdf.fonttype"] = 42  # editable text in the PDF

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
REPRO_ROOT = os.path.dirname(os.path.dirname(HERE))  # .../gplearner_reproducibility
ABLATION_RUNS = os.path.join(
    REPRO_ROOT, "02.2_benchmark_gene_emb_ablation", "runs", "geneformer_h512_update_emb"
)

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
GP = "TGFb"
PATHWAY_PALETTE = {"TGFb": "#3A68AE", "TNFa": "#E07F80"}
# Larger, legible fonts for a publication panel.
sc.set_figure_params(dpi=300, fontsize=16, frameon=False)


def embeddings_path(seed):
    return os.path.join(
        ABLATION_RUNS, f"seed_{seed}", "output_base", "embeddings", "test_set"
    )


def build_umap(seed):
    """Load the TGFb GP embedding for one seed and compute its UMAP."""
    path = embeddings_path(seed)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"embeddings not found: {path}")
    print(f"[seed {seed}] loading {path}")
    emb = load_from_disk(path)
    print(f"[seed {seed}] {emb.num_rows} cells")

    adata = sc.AnnData(
        X=np.array(emb[GP]),
        obs=emb.select_columns(
            ["idx", "cell_type", "gene", "target_pathway", f"{GP}_prop_genes"]
        ).to_pandas(),
    )
    # UMAP directly on the 256-dim GP embedding (no PCA/scaling first), matching
    # the source notebook.
    sc.pp.neighbors(adata, use_rep="X")
    sc.tl.umap(adata)
    return adata


def plot(adata, seed):
    os.makedirs(FIG_DIR, exist_ok=True)
    sc.settings.figdir = FIG_DIR  # scanpy prefixes saved files with "umap"
    for ext in ("pdf", "png"):
        sc.pl.umap(
            adata,
            color="target_pathway",
            palette=PATHWAY_PALETTE,
            size=5,
            frameon=False,
            title="TGFb",
            show=False,
            save=f"_tgfb_seed{seed}.{ext}",
        )
    print(f"[seed {seed}] wrote {FIG_DIR}/umap_tgfb_seed{seed}.{{pdf,png}}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    args = parser.parse_args()

    adata = build_umap(args.seed)
    plot(adata, args.seed)


if __name__ == "__main__":
    main()
