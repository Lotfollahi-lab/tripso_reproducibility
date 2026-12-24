##############################################
# Build gpdb_jakstat_ikzf1.csv, the gene programs scored by the linear baselines
# (aucell.R, viper.R, scanpy_score_genes.py, ssgsea.py).
#
# The file is the 'JAK-STAT' (PROGENy) and 'GP_IKZF1' (CollecTRI) columns of the
# gpdb the hematopoiesis model was trained on (gpdb_tf.csv, Ensembl ids), in that
# order, with genes in the same order as in gpdb_tf.csv. Run it once, before the
# baselines; it reproduces the file used for the paper byte for byte.
#
# Input : ../tripso_model_training/gpdb_tf.csv (from 00_make_gp_file.ipynb)
# Output: gpdb_jakstat_ikzf1.csv (this directory)
##############################################

import os

import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
gpdb_tf_path = os.path.join(here, '..', 'tripso_model_training', 'gpdb_tf.csv')
out_path = os.path.join(here, 'gpdb_jakstat_ikzf1.csv')

PROGRAMS = ['JAK-STAT', 'GP_IKZF1']  # column order read by viper.R

gpdb_tf = pd.read_csv(gpdb_tf_path)
# Rows are kept as in gpdb_tf.csv (NaN-padded, incl. genes without an Ensembl id);
# every reader drops NaNs per column.
gpdb = gpdb_tf[PROGRAMS]
gpdb.to_csv(out_path, index=False)

for gp in PROGRAMS:
    print(f'{gp}: {gpdb[gp].notna().sum()} genes')
print(f'-> {out_path}')
