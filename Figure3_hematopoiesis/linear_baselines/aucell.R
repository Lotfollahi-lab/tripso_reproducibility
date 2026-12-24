# ============================================================
# AUCell baseline for HSC GP-activity scoring.
#
# Reads the prepared subset (aucell/cd34_relevant.h5ad, raw counts, ensembl var)
# written by aucell_prep.py, and the 2-program gpdb (JAK-STAT, GP_IKZF1), and
# writes per-cell AUC scores to aucell/auc_scores.csv. aucell_to_adata.py then
# assembles per-program AnnData (no train/test split).
#
# AUCell is per-cell, rank-based; monotonic transforms don't change ranking, so
# raw counts are used directly. AnnData stores X as CSR(cells x genes) whose
# data/indices/indptr are the CSC arrays of the transpose (genes x cells) AUCell
# wants -> no transpose needed.
# ============================================================

suppressPackageStartupMessages({
  library(rhdf5)
  library(Matrix)
  library(AUCell)
  library(data.table)
})

here <- "tripso_reproducibility/04.6_HSC_revisions/linear_baselines"
h5ad_path <- file.path(here, "aucell", "cd34_relevant.h5ad")
gpdb_path <- file.path(here, "gpdb_jakstat_ikzf1.csv")
out_dir   <- file.path(here, "aucell")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

n_cores <- as.integer(Sys.getenv("LSB_DJOB_NUMPROC", "1"))
block_size <- 50000L  # cells per AUCell block (bounds the dense rankings object)

# ---- read X (CSR cells x genes) directly as a CSC genes x cells dgCMatrix ----
shape <- h5readAttributes(h5ad_path, "X")$shape  # c(n_cells, n_genes)
n_cells <- as.integer(shape[1])
n_genes <- as.integer(shape[2])

x_data <- h5read(h5ad_path, "X/data")        # values
x_ind  <- h5read(h5ad_path, "X/indices")     # 0-based gene indices
x_ptr  <- h5read(h5ad_path, "X/indptr")      # length n_cells + 1
genes  <- as.character(h5read(h5ad_path, "var/gene_ids"))
cells  <- as.character(h5read(h5ad_path, "obs/_index"))
H5close()

# h5read returns arrays (with a dim attribute); sparseMatrix needs plain vectors
dim(x_data) <- NULL
dim(x_ind)  <- NULL
dim(x_ptr)  <- NULL

expr <- sparseMatrix(
  i = x_ind + 1L,        # -> 1-based row (gene) indices
  p = x_ptr,             # 0-based column (cell) pointers
  x = x_data,
  dims = c(n_genes, n_cells),
  dimnames = list(genes, cells),
  index1 = TRUE,
  repr = "C"
)
rm(x_data, x_ind, x_ptr); gc()
cat(sprintf("Loaded expression: %d genes x %d cells\n", nrow(expr), ncol(expr)))

# ---- gene programs -> named list, restricted to genes present ----
gpdb <- fread(gpdb_path)
geneSets <- lapply(gpdb, function(col) {
  g <- as.character(col)
  g <- g[!is.na(g) & g != ""]
  intersect(unique(g), rownames(expr))
})
names(geneSets) <- colnames(gpdb)
for (nm in names(geneSets)) {
  cat(sprintf("Gene set %s: %d genes present\n", nm, length(geneSets[[nm]])))
}

# ---- score cells in blocks ----
auc_max_rank <- ceiling(0.05 * n_genes)  # AUCell default: top 5% of ranked genes
cat(sprintf("aucMaxRank = %d (top 5%% of %d genes)\n", auc_max_rank, n_genes))

starts <- seq.int(1L, n_cells, by = block_size)
auc_blocks <- vector("list", length(starts))

for (bi in seq_along(starts)) {
  s <- starts[bi]
  e <- min(s + block_size - 1L, n_cells)
  sub <- expr[, s:e, drop = FALSE]

  rankings <- AUCell_buildRankings(sub, plotStats = FALSE, verbose = FALSE, nCores = n_cores)
  auc <- AUCell_calcAUC(geneSets, rankings, aucMaxRank = auc_max_rank, verbose = FALSE)

  auc_blocks[[bi]] <- t(getAUC(auc))  # cells x programs
  rm(sub, rankings, auc); gc()
  cat(sprintf("scored cells %d-%d / %d\n", s, e, n_cells)); flush.console()
}

auc_mat <- do.call(rbind, auc_blocks)          # cells x programs, cell order == `cells`
auc_mat <- auc_mat[, colnames(gpdb), drop = FALSE]

# ---- write (cell barcode + one column per program) ----
out <- data.table(cell = rownames(auc_mat))
out <- cbind(out, as.data.table(as.matrix(auc_mat)))
fwrite(out, file.path(out_dir, "auc_scores.csv"))
cat(sprintf("Wrote %s (%d cells x %d programs)\n",
            file.path(out_dir, "auc_scores.csv"), nrow(auc_mat), ncol(auc_mat)))
