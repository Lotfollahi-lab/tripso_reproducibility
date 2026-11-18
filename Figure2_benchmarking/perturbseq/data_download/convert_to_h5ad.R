# Load required libraries
library(Seurat)
library(dplyr)
library(SoupX)

library(sceasy)
library(reticulate)
use_condaenv('conda_tf')
loompy <- reticulate::import('loompy')

# Set up PDF output options
options(stringsAsFactors = FALSE)

# ---------------------------------------------------------------
# TNFa
# ---------------------------------------------------------------

# Load Seurat object 
seurat_obj <- readRDS("Seurat_object_TNFA_Perturb_seq.rds")
print(seurat_obj)

# Convert seurat to anndata
sceasy::convertFormat(seurat_obj, from="seurat", to="anndata",
                    main_layer = "counts",
                    outFile='TNFA_Perturbseq.h5ad')



# ---------------------------------------------------------------
# TGFb
# ---------------------------------------------------------------

# Load Seurat object
seurat_obj <- readRDS("Seurat_object_TGFB_Perturb_seq.rds")
print(seurat_obj)

# Convert seurat to anndata
sceasy::convertFormat(seurat_obj, from="seurat", to="anndata",
                    main_layer = "counts",
                    outFile='TGFB_Perturbseq.h5ad')
                    