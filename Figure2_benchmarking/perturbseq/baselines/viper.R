# ============================================================
# VIPER baseline - step 2: PROGENy (TGFb, TNFa) activity per metacell
#
# Scores the ssGSEA metacells (exported by viper_pseudobulk.py) with VIPER
# (Alvarez et al. 2016) via decoupleR::run_viper, using PROGENy footprint genes
# with signed modes of regulation:
#   https://saezlab.github.io/decoupleR/reference/run_viper.html
#
# Signature: viper::viper defaults to method = "none", i.e. it ranks the input
# matrix as-is within each sample. On raw CLR means that ranking is dominated by
# each gene's baseline expression level, so each gene is first z-scored across
# all metacells (equivalent to viper's method = "scale").
#
# Network: top 200 genes per pathway by p-value from progeny::model_human_full,
# mor = sign(weight), restricted to the two Jiang pathways.
#
# Pleiotropy correction: decoupleR::run_viper defaults to pleiotropy = TRUE,
# whereas viper::viper defaults to FALSE; we set FALSE to match original VIPER.
# ============================================================

suppressPackageStartupMessages({
  library(rhdf5)
  library(dplyr)
  library(tidyr)
  library(progeny)
  library(decoupleR)
  library(data.table)
})

root_dir <- "tripso_reproducibility/02.1_benchmarking_repeat/perturbseq"
out_dir <- file.path(root_dir, "baselines", "viper")
h5ad_path <- file.path(out_dir, "metacells_clr_mean.h5ad")

pathways <- c("TNFa", "TGFb")  # same order as gpdb_progeny_tnfa_tgfb.csv

# ---- read metacells ----
# X is dense (metacells x genes) in row-major HDF5; rhdf5 returns it with the
# dims reversed, i.e. genes x metacells, which is the layout VIPER wants.
obs_index <- h5readAttributes(h5ad_path, "obs")$`_index`
var_index <- h5readAttributes(h5ad_path, "var")$`_index`
mat <- h5read(h5ad_path, "X")
genes <- as.character(h5read(h5ad_path, file.path("var", var_index)))
metacells <- as.character(h5read(h5ad_path, file.path("obs", obs_index)))
H5close()

stopifnot(nrow(mat) == length(genes), ncol(mat) == length(metacells))
dimnames(mat) <- list(genes, metacells)
cat(sprintf("metacells: %d genes x %d metacells\n", nrow(mat), ncol(mat)))

# ---- signature: per-gene z-score across metacells ----
mu <- rowMeans(mat)
mat <- mat - mu
sdev <- sqrt(rowSums(mat^2) / (ncol(mat) - 1))
keep <- sdev > 0
cat(sprintf("dropping %d zero-variance genes\n", sum(!keep)))
mat <- mat[keep, , drop = FALSE] / sdev[keep]
rm(mu, sdev, keep); invisible(gc())

# ---- PROGENy network ----
net_sign <- progeny::model_human_full |>
  group_by(pathway) |>
  slice_min(order_by = p.value, n = 200, with_ties = FALSE) |>  # top genes per pathway
  ungroup() |>
  transmute(source = as.character(pathway),
            target = gene,
            mor    = sign(weight)) |>
  filter(source %in% pathways)

print(table(net_sign$source, net_sign$mor))  # only -1 and 1
cat("targets present in the metacell matrix:\n")
print(tapply(net_sign$target %in% rownames(mat), net_sign$source, sum))

# ---- VIPER ----
acts <- decoupleR::run_viper(mat, net_sign, .mor = mor, minsize = 5, pleiotropy = FALSE)

scores <- acts |>
  select(condition, source, score) |>
  pivot_wider(names_from = source, values_from = score)
scores <- scores[match(metacells, scores$condition), c("condition", pathways)]

stopifnot(identical(scores$condition, metacells), !anyNA(scores[pathways]))
print(summary(scores[pathways]))

fwrite(scores, file.path(out_dir, "viper_scores.csv"))
cat("Finished viper.R\n")
