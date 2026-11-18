"""scGraph metric.

Vendored from https://github.com/Genentech/Islander/blob/main/src/scGraph.py
(accessed 03.11.2024).

The metric itself is unchanged: per batch, a gene selection -> PCA(10) -> trimmed-mean
class centroids -> pairwise Euclidean distances, column-normalised; averaged over batches
into a consensus expression-space class graph. Each embedding in ``obsm`` gets the same
class-distance graph (over all cells at once), and is scored by per-column Spearman
("Rank-PCA"), Pearson ("Corr-PCA") and inverse-distance-weighted Pearson
("Corr-Weighted") against the consensus.

Five deliberate departures from the upstream copy:

1. ``scGraph`` takes an in-memory AnnData rather than a path. All three GP benchmarks are
   large (Jiang TNFa is 348k cells x 23,083 genes plus ~4k embedding dims) and there is
   no GPU step in the middle, so building and scoring in one process avoids writing a
   >10 GB intermediate h5ad and reading it straight back.
2. ``log_transform=True`` enables the ``normalize_per_cell`` + ``log1p`` block that
   upstream leaves commented out with a NOTE. Jiang (``Jiang.h5ad``) and Tahoe
   (``tahoe_gp_genes.h5ad``) both store raw integer counts; the endometrium atlas
   (``endometriumAtlasV2_cells.h5ad``) is already log1p and passes ``log_transform=False``.
   Normalisation is per cell, so doing it once up front is identical to doing it inside
   each batch, and much cheaper.
3. ``process_batches`` builds each per-batch AnnData from X + obs only. Upstream does
   ``self.adata[mask].copy()``, which copies every embedding matrix once per batch even
   though the reference graph only ever touches ``.X``.
4. ``main`` intersects the label sets of the embedding graph and the consensus graph
   before correlating, and reports any dropped labels. Upstream indexes ``df2[col]``
   directly, which raises KeyError when a label clears the global ``thres_celltype`` but
   is absent from every batch that clears ``thres_batch``.
5. ``gp_genes`` replaces the HVG step with an explicit gene set, and the PCA then runs on
   all of those genes rather than on ``use_highly_variable``. This is the important one
   for these benchmarks: we are asking whether an embedding preserves the class structure
   of a *gene programme*, so the reference graph has to be built from that programme's
   genes. Upstream's HVG(1000) selection builds a transcriptome-wide reference instead,
   which measures something else -- how well the embedding preserves overall
   transcriptomic structure. Pass ``gp_genes=None`` to get the original HVG behaviour.
   Note the normalisation in ``preprocess`` still runs over the full gene set, so library
   sizes are unaffected by the subsetting; only the PCA input changes.
"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix, issparse
from scipy.spatial.distance import cdist
from scipy.stats import trim_mean
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


####################################################
# Required functions
####################################################


def calculate_centroids(X, labels):
    centroids = dict()
    for label in labels.unique():
        centroids[label] = np.mean(X[labels == label], axis=0)
    return centroids


def calculate_trimmed_means(X, labels, trim_proportion=0.2, ignore_=[]):
    centroids = dict()
    if isinstance(X, csr_matrix) or issparse(X):
        X = np.asarray(X.todense())
    labels = np.asarray(labels)
    for label in pd.unique(labels):
        if label in ignore_:
            continue
        centroids[label] = trim_mean(X[labels == label], proportiontocut=trim_proportion, axis=0)
    return centroids


def compute_classwise_distances(centroids):
    keys = sorted(centroids.keys())
    centroid_vectors = np.array([centroids[key] for key in keys])
    distances = cdist(centroid_vectors, centroid_vectors, "euclidean")
    return pd.DataFrame(distances, columns=keys, index=keys)


####################################################
# Main class
####################################################


class scGraph:
    def __init__(
        self,
        adata,
        batch_key,
        label_key,
        trim_rate=0.05,
        thres_batch=100,
        thres_celltype=10,
        n_top_genes=1000,
        n_comps=10,
        log_transform=False,
        gp_genes=None,
        scale_reference=False,
    ):
        self.trim_rate = trim_rate
        self.thres_batch = thres_batch
        self.thres_celltype = thres_celltype
        self.n_top_genes = n_top_genes
        self.n_comps = n_comps
        self.log_transform = log_transform
        self.gp_genes = gp_genes
        self.scale_reference = scale_reference
        self.ignore_celltype = []  # List of cell types to be ignored
        self._collect_pca_ = dict()
        self._gene_mask = None     # set in preprocess() when gp_genes is given
        self.concensus_df_pca = None

        self.adata = adata
        self.batch_key = batch_key
        self.label_key = label_key

        # Labels/batches are read as plain strings throughout; leftover unused pandas
        # Categorical levels would otherwise create empty groups.
        for key in (self.batch_key, self.label_key):
            self.adata.obs[key] = self.adata.obs[key].astype(str)

    def preprocess(self):
        """Normalise, resolve the reference gene set, and flag classes that are too small."""
        if self.log_transform:
            # NOTE: scGraph requires log1p input. Jiang/Tahoe store raw counts.
            # Done over the FULL gene set, before any gp_genes subsetting, so that library
            # sizes are the real ones rather than GP-only sums.
            print("Normalising to 1e4 counts/cell and log1p-transforming .X")
            sc.pp.normalize_per_cell(self.adata, counts_per_cell_after=1e4)
            sc.pp.log1p(self.adata)

        if self.gp_genes is not None:
            want = pd.unique(pd.Series(list(self.gp_genes)).dropna().astype(str))
            var_names = pd.Index(self.adata.var_names.astype(str))
            self._gene_mask = var_names.isin(want)
            n_found = int(self._gene_mask.sum())
            print(f"GP reference gene set: {n_found}/{len(want)} genes found in var_names "
                  f"({100.0 * n_found / max(len(want), 1):.1f}%)")
            if n_found <= self.n_comps:
                raise RuntimeError(
                    f"Only {n_found} of the {len(want)} GP genes are present in the "
                    f"expression matrix, which cannot support PCA with n_comps="
                    f"{self.n_comps}. Check that the gpdb gene identifiers match "
                    f"var_names (symbols vs Ensembl IDs)."
                )
        else:
            print(f"No gp_genes given: falling back to HVG({self.n_top_genes}) selection, "
                  "i.e. a transcriptome-wide reference graph.")

        counts = self.adata.obs[self.label_key].value_counts()
        for celltype in self.adata.obs[self.label_key].unique():
            if counts[celltype] < self.thres_celltype:
                print(f"Skipped cell type {celltype}, due to < {self.thres_celltype} cells")
                self.ignore_celltype.append(celltype)

    def process_batches(self):
        """Build the per-batch expression-space class graphs (the reference)."""
        print("Processing batches, calcualte centroids and pairwise distances")
        batch_vals = self.adata.obs[self.batch_key].to_numpy()
        for BATCH_ in tqdm(pd.unique(batch_vals)):
            mask = batch_vals == BATCH_

            if mask.sum() < self.thres_batch:
                print(f"Skipped batch {BATCH_}, due to < {self.thres_batch} cells")
                continue

            # X + obs only: the reference graph never touches obsm, and copying every
            # embedding once per batch is the dominant memory cost otherwise. When a GP
            # gene set is given, the columns are subset here too, so the per-batch copy is
            # only (cells x GP genes).
            Xb = self.adata.X[mask]
            if self._gene_mask is not None:
                Xb = Xb[:, self._gene_mask]
                # Drop any inherited HVG flags: every one of these expression h5ads ships a
                # var['highly_variable'] from an earlier, unrelated selection, and scanpy
                # would otherwise quietly reuse it (see mask_var=None below).
                var_b = self.adata.var.loc[self._gene_mask].drop(
                    columns=[c for c in self.adata.var.columns
                             if c.startswith("highly_variable")],
                    errors="ignore",
                ).copy()
            else:
                var_b = self.adata.var.copy()
            adata_batch = ad.AnnData(
                X=Xb.copy(),
                obs=self.adata.obs.loc[mask, [self.label_key]].copy(),
                var=var_b,
            )
            del Xb

            n_comps = min(self.n_comps, min(adata_batch.shape) - 1)
            if self._gene_mask is None:
                # Original upstream behaviour: transcriptome-wide HVG reference.
                n_genes = min(self.n_top_genes, adata_batch.n_vars)
                sc.pp.highly_variable_genes(adata_batch, n_top_genes=n_genes)
                # Optional z-scoring (unit variance per gene, clipped) before PCA, AFTER HVG
                # selection so the HVG step still sees log-normalised values.
                if self.scale_reference:
                    sc.pp.scale(adata_batch, max_value=10)
                sc.pp.pca(adata_batch, n_comps=n_comps, use_highly_variable=True)
            else:
                # GP reference: PCA over the programme's genes, no HVG re-selection.
                # mask_var=None is REQUIRED, not cosmetic: sc.pp.pca defaults its mask to
                # .var['highly_variable'] whenever that column exists, so without it the
                # PCA silently runs on just the HVG subset of the GP genes -- and dies with
                # "n_components=10 must be between 1 and min(n_samples, n_features)" when
                # that subset is smaller than n_comps (observed: 7 of 192 MAPK genes,
                # 5 of 113 UPR genes).
                # --scale-reference z-scores each GP gene (unit variance, clipped at 10) so the
                # reference weights all programme genes evenly rather than being driven by its
                # few highest-variance members. adata_batch here is already GP-subset.
                if self.scale_reference:
                    sc.pp.scale(adata_batch, max_value=10)
                sc.pp.pca(adata_batch, n_comps=n_comps, mask_var=None)

            centroids_pca = calculate_trimmed_means(
                adata_batch.obsm["X_pca"],
                adata_batch.obs[self.label_key],
                trim_proportion=self.trim_rate,
                ignore_=self.ignore_celltype,
            )
            pca_pairdist = compute_classwise_distances(centroids_pca)
            self._collect_pca_[BATCH_] = pca_pairdist.div(pca_pairdist.max(axis=0), axis=1)
            del adata_batch

    def calculate_consensus(self):
        if not self._collect_pca_:
            raise RuntimeError(
                f"No batch had >= {self.thres_batch} cells; consensus graph is empty."
            )
        df_combined = pd.concat(self._collect_pca_.values(), axis=0, sort=False)
        self.concensus_df_pca = df_combined.groupby(df_combined.index).mean()
        self.concensus_df_pca = self.concensus_df_pca.loc[self.concensus_df_pca.columns, :]
        self.concensus_df_pca = self.concensus_df_pca / self.concensus_df_pca.max(axis=0)

    @staticmethod
    def rank_diff(df1, df2):
        spearman_corr = {}
        for col in df1.columns:
            paired_non_nan = pd.concat([df1[col], df2[col]], axis=1).dropna()
            spearman_corr[col] = paired_non_nan.iloc[:, 0].corr(
                paired_non_nan.iloc[:, 1], method="spearman"
            )
        return pd.DataFrame.from_dict(spearman_corr, orient="index", columns=["Spearman Correlation"])

    @staticmethod
    def corr_diff(df1, df2):
        pearson_corr = {}
        for col in df1.columns:
            paired_non_nan = pd.concat([df1[col], df2[col]], axis=1).dropna()
            pearson_corr[col] = paired_non_nan.iloc[:, 0].corr(
                paired_non_nan.iloc[:, 1], method="pearson"
            )
        return pd.DataFrame.from_dict(pearson_corr, orient="index", columns=["Pearson Correlation"])

    @staticmethod
    def corrw_diff(df1, df2):
        pearson_corr = {}
        for col in df1.columns:
            paired_non_nan = pd.concat([df1[col], df2[col]], axis=1).dropna()
            pearson_corr[col] = scGraph.weighted_pearson(
                paired_non_nan.iloc[:, 0], paired_non_nan.iloc[:, 1], paired_non_nan.iloc[:, 1]
            )
        return pd.DataFrame.from_dict(pearson_corr, orient="index", columns=["Pearson Correlation"])

    @staticmethod
    def weighted_pearson(x, y, distances):
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = 1 / distances
            weights[distances == 0] = 0
        weights /= np.sum(weights)
        weighted_mean_x = np.average(x, weights=weights)
        weighted_mean_y = np.average(y, weights=weights)
        covariance = np.sum(weights * (x - weighted_mean_x) * (y - weighted_mean_y))
        variance_x = np.sum(weights * (x - weighted_mean_x) ** 2)
        variance_y = np.sum(weights * (y - weighted_mean_y) ** 2)
        weighted_pearson_corr = covariance / np.sqrt(variance_x * variance_y)
        return weighted_pearson_corr

    def adata_concensus(self, obsm):
        X = np.asarray(self.adata.obsm[obsm])
        print(f"  {obsm}: embedding {X.shape}")
        _centroid = calculate_trimmed_means(
            X,
            self.adata.obs[self.label_key],
            trim_proportion=self.trim_rate,
            ignore_=self.ignore_celltype,
        )
        _pairdist = compute_classwise_distances(_centroid)
        return _pairdist.div(_pairdist.max(axis=0), axis=1)

    def main(self, _obsm_list=None):
        self.preprocess()
        self.process_batches()
        self.calculate_consensus()

        if _obsm_list is None:
            _obsm_list = sorted(list(self.adata.obsm))
        print(f"_obsm_list {_obsm_list}")
        print(
            f"consensus graph: {self.concensus_df_pca.shape[0]} labels over "
            f"{len(self._collect_pca_)} batches -> {sorted(self.concensus_df_pca.columns)}"
        )

        rows = []
        for _obsm in _obsm_list:
            adata_df = self.adata_concensus(_obsm)

            # A label can clear thres_celltype globally yet be absent from every batch
            # that clears thres_batch, in which case it has no consensus column.
            shared = [c for c in adata_df.columns if c in self.concensus_df_pca.columns]
            dropped = sorted(set(adata_df.columns) - set(shared))
            if dropped:
                print(f"    labels absent from the consensus graph, dropped: {dropped}")
            emb_df = adata_df.loc[shared, shared]
            ref_df = self.concensus_df_pca.loc[shared, shared]

            rows.append(
                pd.DataFrame(
                    {
                        "Rank-PCA": self.rank_diff(emb_df, ref_df).mean().values,
                        "Corr-PCA": self.corr_diff(emb_df, ref_df).mean().values,
                        "Corr-Weighted": self.corrw_diff(emb_df, ref_df).mean().values,
                        "n_labels": len(shared),
                    },
                    index=[_obsm],
                )
            )
        return pd.concat(rows, axis=0, sort=False)
