# ============================================================
# VIPER baseline for HSC GP-activity scoring - step 2: activity per metacell.
#
# Scores the entire-dataset metacells (viper_pseudobulk.py) with VIPER (Alvarez et al. 2016)
# via decoupleR::run_viper:
#   https://saezlab.github.io/decoupleR/reference/run_viper.html
#
# Signature: each gene is z-scored across ALL metacells (all cell types), i.e.
# viper method = "scale"; ranking raw CLR means would be dominated by baseline
# expression level.
#
# Regulons are keyed on the Ensembl ids of gpdb_jakstat_ikzf1.csv, so the gene
# sets match score_genes / AUCell / ssGSEA:
#   * JAK-STAT: gpdb column, mor = +1. It is the PROGENy top-200 set and all 200
#     model_human_full weights are positive, so this equals sign(weight).
#   * GP_IKZF1: gpdb column minus IKZF1 itself (= the 52 CollecTRI targets), with
#     the CollecTRI sign. CollecTRI is read from the cached OmniPath download,
#     because decoupleR::get_collectri() needs network access. mor follows
#     decoupleR: stimulation -> +1, inhibition -> -1.
#
# Pleiotropy correction: decoupleR::run_viper defaults to pleiotropy = TRUE,
# whereas viper::viper defaults to FALSE; we set FALSE to match original VIPER.
# ============================================================

suppressPackageStartupMessages({
  library(rhdf5)
  library(dplyr)
  library(tidyr)
  library(decoupleR)
  library(data.table)
})

here <- "tripso_reproducibility/04.6_HSC_revisions/linear_baselines"
out_dir <- file.path(here, "viper")
h5ad_path <- file.path(out_dir, "metacells_clr_mean.h5ad")
cd34_path <- file.path(here, "data", "cd34.h5ad")
gpdb_path <- file.path(here, "gpdb_jakstat_ikzf1.csv")
collectri_rds <- "/nfs/users/nfs_m/mm58/.cache/OmnipathR/b10176737ba43d460b13709623189f3911123779-1.rds"

programs <- c("JAK-STAT", "GP_IKZF1")  # same order as gpdb_jakstat_ikzf1.csv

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

# ---- signature: per-gene z-score across all metacells ----
mu <- rowMeans(mat)
mat <- mat - mu
sdev <- sqrt(rowSums(mat^2) / (ncol(mat) - 1))
keep <- sdev > 0
cat(sprintf("dropping %d zero-variance genes\n", sum(!keep)))
mat <- mat[keep, , drop = FALSE] / sdev[keep]
rm(mu, sdev, keep); invisible(gc())

# ---- cd34 symbol <-> ensembl (symbols are unique in cd34 var) ----
sym <- as.character(h5read(cd34_path, "var/index"))
ens <- as.character(h5read(cd34_path, "var/gene_ids"))
H5close()
stopifnot(!anyDuplicated(sym), !anyDuplicated(ens))
ens_to_sym <- setNames(sym, ens)

# ---- regulons ----
gpdb <- fread(gpdb_path)
gp_genes <- lapply(programs, function(p) {
  g <- as.character(gpdb[[p]])
  unique(g[!is.na(g) & g != ""])
})
names(gp_genes) <- programs

net_jak <- data.frame(source = "JAK-STAT", target = gp_genes[["JAK-STAT"]], mor = 1)

ikzf1_ens <- ens[sym == "IKZF1"]
ik_targets <- setdiff(gp_genes[["GP_IKZF1"]], ikzf1_ens)  # drop the TF itself
stopifnot(length(ik_targets) == length(gp_genes[["GP_IKZF1"]]) - 1)

collectri <- as.data.frame(readRDS(collectri_rds)) |>
  filter(source_genesymbol == "IKZF1") |>
  distinct(target_genesymbol, is_stimulation, is_inhibition)
stopifnot(!anyDuplicated(collectri$target_genesymbol),
          !any(collectri$is_stimulation == 1 & collectri$is_inhibition == 1))
collectri <- collectri |>
  mutate(target = unname(setNames(ens, sym)[target_genesymbol]),
         mor = ifelse(is_stimulation == 1, 1, ifelse(is_inhibition == 1, -1, 1)))
stopifnot(setequal(collectri$target, ik_targets))  # GP_IKZF1 is the CollecTRI regulon

net_ik <- data.frame(source = "GP_IKZF1",
                     target = collectri$target,
                     mor = collectri$mor)

net <- rbind(net_jak, net_ik)
net$target_symbol <- unname(ens_to_sym[net$target])
fwrite(net, file.path(out_dir, "regulons.csv"))

print(table(net$source, net$mor))
cat("targets present in the metacell matrix:\n")
print(tapply(net$target %in% rownames(mat), net$source, sum))

# ---- VIPER ----
acts <- decoupleR::run_viper(mat, net, .mor = mor, minsize = 5, pleiotropy = FALSE)

scores <- acts |>
  select(condition, source, score) |>
  pivot_wider(names_from = source, values_from = score)
scores <- scores[match(metacells, scores$condition), c("condition", programs)]

stopifnot(identical(scores$condition, metacells), !anyNA(scores[programs]))
print(summary(scores[programs]))

fwrite(scores, file.path(out_dir, "viper_scores.csv"))
cat("Finished viper.R\n")
