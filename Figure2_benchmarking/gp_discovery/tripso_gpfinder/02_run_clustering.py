import argparse
import os
import pandas as pd
import tripso


import numpy as np
import pandas as pd
import scanpy as sc
from tqdm import tqdm

from tripso.Discovery.clustering import cluster


def run_clustering(
    gpfinder_dir: str,
    target_class: str,
    target_label: str = "target_pathway",
    min_nonzero_frac: float = 0.10,
    min_attn_var: float = 1e-6,
    alpha_expr_attn: float = 0.5,  # weight for expression vs attention in gene ranking
):
    """
    Cluster genes based on attention patterns, compute gene program (GP) metrics,
    and rank GPs by their ability to separate target_class from other classes.

    Metrics:
      - class-specific weighted GP means
      - dominance (proportion of activity in each class)
      - specificity = (target - mean(others))_+
      - separation_score = average of normalized specificity and dominance

    Details:
      - genes are filtered on attention sparsity/variance before computing similarity
      - cell-type weighting of the class means
      - standardized module scores for comparability
      - separation_score is based on normalized metrics
      - gene ranking uses both expression and attention
    """

    # ============ SETUP AND DATA LOADING ============
    output_dir = gpfinder_dir
    target_class = 'TNFa' if target_class.lower() == 'tnfa' else 'TGFb'
    
    # Extract seed from directory name for reproducibility
    seed_str = gpfinder_dir.split('_')[-1]
    np.random.seed(int(seed_str))

    os.makedirs(os.path.join(output_dir, "attention_simple"), exist_ok=True)
    print("Output dir:", output_dir)

    # clean up - remove any existing output files to avoid confusion
    attn_out_dir = os.path.join(output_dir, "attention_simple")
    for f in os.listdir(attn_out_dir):
        file_path = os.path.join(attn_out_dir, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # Load attention weights (from GPFinder model)
    attn = sc.read_h5ad(os.path.join(gpfinder_dir, "attention/HVG_attention_test_set.h5ad"))
    # Drop CLS token if present
    attn = attn[:, attn.var.index != "cls"]
    print("Initial attention shape:", attn.shape)

    # Work with a dense copy for correlation/clustering
    X_dense = attn.X.todense()  # cells x genes
    n_cells = attn.n_obs

    # Filter genes by attention sparsity and variance
    gene_nonzero_frac = np.array((X_dense > 0).sum(axis=0)).ravel() / n_cells
    gene_var = np.array(np.var(X_dense, axis=0)).ravel()

    keep_mask = (gene_nonzero_frac > min_nonzero_frac) & (gene_var > min_attn_var)
    genes_to_keep = np.array(attn.var.index)[keep_mask]

    attn = attn[:, genes_to_keep]
    X_dense = X_dense[:, keep_mask]
    genes = np.array(attn.var.index)
    print("Attention shape after filtering:", attn.shape)
    
    # check number of ground truth genes that were dropped
    dropped_genes = [g for g in attn.var_names if g not in genes_to_keep]
    gt_genes = pd.read_csv('tripso_reproducibility/05_gpfinder/benchmark_repeat/pathways_extended.csv')[target_class].tolist()
    print(f"Dropped {len(set(dropped_genes) & set(gt_genes))} ground truth genes out of {len(gt_genes)} for {target_class}")

    # Load expression data with cell annotations
    expr = sc.read_h5ad(
        'tripso_reproducibility/05_gpfinder/benchmark_repeat/Jiang_log_norm.h5ad'
    )
    # Subset expression data to match cells in attention data
    expr = expr[attn.obs["idx"].values, :]

    print("expr shape:", expr.shape)
    print(expr.obs[target_label].value_counts())
    print("\n\n")

    # ============ GENE CLUSTERING BASED ON ATTENTION PATTERNS ============
    MIN_AVG_CLUSTER_SIZE = 30  # still configurable

    # Gene-gene correlation from attention (genes as features across cells)
    corr_matrix = np.corrcoef(np.asarray(X_dense), rowvar=False)  # genes x genes
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    np.fill_diagonal(corr_matrix, 1.0)

    # Map correlation [-1, 1] -> similarity [0, 1] (preserve sign info in scale)
    similarity_corr = (corr_matrix + 1.0) / 2.0

    # Candidate cluster numbers
    max_k = max(2, len(genes) // MIN_AVG_CLUSTER_SIZE)
    num_cluster_candidates = list(range(2, max_k + 1))

    labels_corr = cluster(
        similarity_corr,
        num_cluster_candidates=num_cluster_candidates,
        seed=int(seed_str),
    )

    # Build gene program database: each cluster = one gene program
    gpdb_cluster = {}
    unique_clusters = np.unique(labels_corr)
    for c in unique_clusters:
        gpdb_cluster[f"gp_{c}"] = pd.Series(genes[labels_corr == c])

    cluster_df = pd.DataFrame(gpdb_cluster)
    cluster_df.to_csv(
        os.path.join(output_dir, "attention_simple", "gpdb_clusters_corr.csv"),
        index=False,
    )

    gp_cols = cluster_df.columns

    # ============ COMPUTE MODULE SCORES FOR EACH GENE PROGRAM ============
    # Use scanpy's score_genes, then z-score each module score across cells
    for c in tqdm(cluster_df.columns, desc="Computing module scores"):
        sc.tl.score_genes(
            expr,
            gene_list=cluster_df[c].dropna().tolist(),
            score_name=f"{c}_module_score",
        )

    module_score_cols = [c for c in expr.obs.columns if c.endswith("_module_score")]

    # Standardize module scores (per GP) across cells for comparability
    for col in module_score_cols:
        vals = expr.obs[col].values.astype(float)
        mean = np.nanmean(vals)
        std = np.nanstd(vals)
        if std == 0 or np.isnan(std):
            expr.obs[col] = 0.0
        else:
            expr.obs[col] = (vals - mean) / std

    # ============ COMPUTE MEAN MODULE SCORES PER CELL TYPE AND CLASS ============
    mean_scores_by_ct_per_class = {}
    overall_mean_scores = {}

    for p in expr.obs[target_label].unique():
        mask_p = expr.obs[target_label] == p
        expr_subset_obs = expr.obs.loc[mask_p, ["cell_type"] + module_score_cols]

        # Mean module scores per cell type
        mean_scores_by_ct = expr_subset_obs.groupby("cell_type")[module_score_cols].mean()
        mean_scores_by_ct_per_class[p] = mean_scores_by_ct

        # Strip suffix for saved CSV
        mean_scores_by_ct_out = mean_scores_by_ct.copy()
        mean_scores_by_ct_out.columns = [
            col.replace("_module_score", "") for col in mean_scores_by_ct_out.columns
        ]
        mean_scores_by_ct_out.to_csv(
            os.path.join(output_dir, "attention_simple", f"mean_module_scores_{p}.csv")
        )

        # Overall mean per class
        overall_mean = expr_subset_obs[module_score_cols].mean()
        overall_mean.index = [col.replace("_module_score", "") for col in overall_mean.index]
        overall_mean_scores[p] = overall_mean

    overall_mean_scores_df = pd.DataFrame(overall_mean_scores)
    overall_mean_scores_df.to_csv(
        os.path.join(output_dir, "attention_simple", "overall_mean_module_scores.csv")
    )

    # ============ RANK GENE PROGRAMS BY MEAN MODULE SCORE FOR TARGET CLASS ============
    all_classes = list(expr.obs[target_label].unique())

    # Get mean module scores for target class
    target_class_scores = overall_mean_scores[target_class]
    
    cluster_metrics = pd.DataFrame(
        {
            "cluster": gp_cols,
            "mean_module_score": target_class_scores.values,
        }
    )

    # Rank GPs by mean module score (higher is better)
    cluster_metrics = cluster_metrics.sort_values("mean_module_score", ascending=False).reset_index(drop=True)
    cluster_metrics.to_csv(
        os.path.join(output_dir, "attention_simple", "gpdb_clusters_ranked.csv"),
        index=False,
    )

    # ============ RANK GENES WITHIN EACH CLUSTER ============
    # Combine expression and attention differences for gene-level ranking.

    perturbation_classes = expr.obs[target_label].unique()
    ranked_genes_per_cluster = {}

    for c in tqdm(cluster_df.columns, desc="Ranking genes within clusters"):
        genes_in_cluster = cluster_df[c].dropna().tolist()
        if len(genes_in_cluster) == 0:
            continue

        mean_expr = {}
        mean_attn = {}

        for p in perturbation_classes:
            mask_p = expr.obs[target_label] == p

            # Expression subset
            expr_sub = expr[mask_p, genes_in_cluster]
            mean_expr_vals = expr_sub.X.mean(axis=0)
            if hasattr(mean_expr_vals, "A1"):
                mean_expr[p] = mean_expr_vals.A1
            else:
                mean_expr[p] = np.ravel(mean_expr_vals)

            # Attention subset
            attn_sub = attn[mask_p, genes_in_cluster]
            mean_attn_vals = attn_sub.X.mean(axis=0)
            if hasattr(mean_attn_vals, "A1"):
                mean_attn[p] = mean_attn_vals.A1
            else:
                mean_attn[p] = np.ravel(mean_attn_vals)

        mean_expr_df = pd.DataFrame(mean_expr, index=genes_in_cluster)
        mean_attn_df = pd.DataFrame(mean_attn, index=genes_in_cluster)

        other_classes = [pc for pc in perturbation_classes if pc != target_class]

        expr_diffs = []
        target_exprs = []
        mean_exprs = []

        for gene in genes_in_cluster:
            # expression diff
            target_expr = (
                mean_expr_df.loc[gene, target_class]
                if target_class in mean_expr_df.columns
                else 0.0
            )
            if other_classes:
                other_expr_mean = mean_expr_df.loc[gene, other_classes].mean()
            else:
                other_expr_mean = 0.0
            expr_diff = target_expr - other_expr_mean

            expr_diffs.append(expr_diff)
            target_exprs.append(target_expr)
            mean_exprs.append(mean_expr_df.loc[gene].mean())

        expr_diffs_arr = np.array(expr_diffs)

        gene_ranking = pd.DataFrame(
            {
                "gene": genes_in_cluster,
                "expr_diff": expr_diffs_arr,
                "target_class_expr": np.array(target_exprs),
                "mean_expr": np.array(mean_exprs),
            }
        )

        # Rank genes by expression difference (higher is better)
        gene_ranking = gene_ranking.sort_values("expr_diff", ascending=False)
        ranked_genes_per_cluster[c] = gene_ranking

        gene_ranking.to_csv(
            os.path.join(output_dir, "attention_simple", f"{c}_genes_ranked.csv"),
            index=False,
        )

    # ============ CREATE MASTER RANKED GENE LIST ============
    all_ranked_genes = []
    for rank_idx, row in cluster_metrics.iterrows():
        cluster_id = row["cluster"]
        if cluster_id in ranked_genes_per_cluster:
            cluster_genes = ranked_genes_per_cluster[cluster_id].copy()
            cluster_genes["cluster"] = cluster_id
            cluster_genes["cluster_rank"] = rank_idx + 1  # 1-based rank
            cluster_genes["cluster_mean_module_score"] = row["mean_module_score"]
            all_ranked_genes.append(cluster_genes)

    if all_ranked_genes:
        final_ranked_genes = pd.concat(all_ranked_genes, ignore_index=True)
        final_ranked_genes.to_csv(
            os.path.join(output_dir, "attention_simple", "gpdb_all_genes_ranked.csv"),
            index=False,
        )


def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="output", help="Main directory where all subfolders are located")
    parser.add_argument("--gp_of_interest", type=str)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    
    return parser.parse_args()

def main():
    args = parse_arguments()
    
    ######################################
    # Run clustering function
    ######################################
    
    GPFINDER_DIR = os.path.join(args.root_dir, args.gp_of_interest, f'output_gpfinder_{args.seed}')
    
    run_clustering(
        gpfinder_dir=GPFINDER_DIR,
        target_class=args.gp_of_interest,
    ) 

    
if __name__ == "__main__":
    main()
