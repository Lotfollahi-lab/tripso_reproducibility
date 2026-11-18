"""Build the gene-program database (gpdb) for the CD4+ T-cell study.

Extracts 7 immune gene programs from the Cytopus KnowledgeBase and writes them as a
wide, NaN-padded CSV (one gene-symbol column per GP), the gpdb layout tripso reads.

Run in the spectra_env venv (which has cytopus installed), from this directory:

    source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate
    python 00_build_gpdb.py

Output:
    gpdb_zhu_tcells.csv   (7 GP columns of gene symbols)
"""

import pandas as pd
import cytopus as cp

# The gene programs to extract from Cytopus (all verified present in the KnowledgeBase:
# 13 / 14 / 17 / 7 / 12 / 10 / 66 genes respectively).
GPS = [
    'CD4-T_IL12_response',
    'CD4-T_IL4_response',
    'CD4-T_TH17_UP',
    'CD4-T_TH22_UP',
    'CD4-T_TH2_UP',
    'CD4-T_TH9_UP',
    'T_tcr-activation',
]

G = cp.KnowledgeBase()

gpdb_dict = {}
for gp in GPS:
    genes = list(G.processes[gp])
    print(f'  {gp}: {len(genes)} genes')
    gpdb_dict[gp] = set(genes)

# Wide, ragged, NaN-padded table (one gene-symbol column per GP).
gpdb_df = pd.DataFrame.from_dict({k: pd.Series(list(v)) for k, v in gpdb_dict.items()})
gpdb_df.to_csv('gpdb_zhu_tcells.csv', index=False)

print(f'Wrote gpdb_zhu_tcells.csv  ({gpdb_df.shape[1]} GPs, up to {gpdb_df.shape[0]} genes)')
