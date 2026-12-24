# ============================================================
# AUCell baseline
#
# Analogue of ssgsea.py / scanpy_score_genes.py: score every cell against each
# gene program, here with AUCell (Aibar et al. 2017) following the Bioconductor
# vignette:
#   https://bioconductor.org/packages/release/bioc/vignettes/AUCell/inst/doc/AUCell.html
#
# AUCell is a per-cell, rank-based enrichment score, so cells are independent
# and monotonic transforms (norm/log) don't change the ranking -> we use the raw
# counts straight from the h5ad, exactly as the vignette does.
#
# The Jiang matrix (623k cells x 23k genes) is read directly from the .h5ad via
# rhdf5: AnnData stores X as CSR(cells x genes), whose data/indices/indptr are
# precisely the CSC arrays of the transpose (genes x cells) that AUCell wants,
# so no transpose/conversion is needed.
#
# AUCell's rankings object is dense (genes x cells), so we score in cell-blocks
# and discard each block's rankings to bound memory. AUC scores (cells x
# programs) are tiny and written to auc_scores.csv; aucell_split.py then builds
# the AnnData and does the train/test split.
#
# Seeding: AUCell_buildRankings breaks rank ties at random (ties.method =
# "random"), and raw counts are full of ties, so scores depend on the RNG. Its
# nCores argument is ignored (AUCell 1.28) and blocks run serially in this
# process, so one set.seed() before scoring makes a run reproducible.
#   Rscript aucell.R                   -> unseeded, writes baselines/aucell/auc_scores.csv
#   Rscript aucell.R <seed> <out_csv>  -> set.seed(seed), writes <out_csv>
# ============================================================

suppressPackageStartupMessages({
  library(rhdf5)
  library(Matrix)
  library(AUCell)
  library(data.table)
})

root_dir <- "tripso_reproducibility/02.1_benchmarking_repeat/perturbseq"
h5ad_path <- file.path(root_dir, "data", "Jiang.h5ad")
gpdb_path <- file.path(root_dir, "gpdb_progeny_tnfa_tgfb.csv")
args <- commandArgs(trailingOnly = TRUE)
seed <- if (length(args) >= 1) as.integer(args[1]) else NA_integer_
out_csv <- if (length(args) >= 2) args[2] else file.path(root_dir, "baselines", "aucell", "auc_scores.csv")
dir.create(dirname(out_csv), showWarnings = FALSE, recursive = TRUE)

n_cores <- as.integer(Sys.getenv("LSB_DJOB_NUMPROC", "1"))
block_size <- 50000L  # cells per AUCell block (bounds the dense rankings object)

# ---- read X (CSR cells x genes) directly as a CSC genes x cells dgCMatrix ----
shape <- h5readAttributes(h5ad_path, "X")$shape  # c(n_cells, n_genes)
n_cells <- as.integer(shape[1])
n_genes <- as.integer(shape[2])

x_data <- h5read(h5ad_path, "X/data")        # values
x_ind  <- h5read(h5ad_path, "X/indices")     # 0-based gene indices
x_ptr  <- h5read(h5ad_path, "X/indptr")      # length n_cells + 1
genes  <- as.character(h5read(h5ad_path, "var/_index"))
cells  <- as.character(h5read(h5ad_path, "obs/_index"))
H5close()

# h5read returns arrays (with a dim attribute); sparseMatrix needs plain
# vectors, so strip the dims in place (avoids copying the ~1.6e9-element arrays)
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

if (!is.na(seed)) {
  set.seed(seed)
  cat(sprintf("set.seed(%d)\n", seed))
}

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
fwrite(out, out_csv)
cat(sprintf("Wrote %s (%d cells x %d programs)\n", out_csv, nrow(auc_mat), ncol(auc_mat)))
