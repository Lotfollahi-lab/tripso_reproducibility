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

sakurai_rds <- readRDS("GSE192519_Integrated_hHSC.rds")

# Convert anndata to seurat object
sceasy::convertFormat(sakurai_rds, from="seurat", to="anndata",
                       outFile='sakurai_hsc.h5ad',
                       main_layer = "counts", 
)