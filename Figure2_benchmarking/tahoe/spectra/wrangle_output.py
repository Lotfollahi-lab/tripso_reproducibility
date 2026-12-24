import scanpy as sc
import pandas as pd
import numpy as np

spectra = sc.read_h5ad('adata_spectra.h5ad')

index_labels = spectra.uns['SPECTRA_overlap'].index
gene_weights = pd.DataFrame(spectra.uns['SPECTRA_factors'],
                            index= index_labels,
                            columns=spectra.var[spectra.var['spectra_vocab']].index)

sdata = sc.AnnData(X = spectra.obsm['SPECTRA_cell_scores'], 
                  obs = spectra.obs,
                  var = pd.DataFrame({"index_label" : index_labels})
                  )

sdata.var = sdata.var.set_index('index_label')

sdata.write_h5ad('spectra_latent.h5ad')