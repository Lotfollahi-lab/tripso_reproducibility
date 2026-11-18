"""Biological sanity check on the DEG sign convention (query - ref)."""
import os
import pandas as pd
import config

# Ensembl ids for canonical marker genes of each contrast's query/ref side.
MARKERS = {
    'GATA1': 'ENSG00000102145', 'KLF1': 'ENSG00000105610', 'HBB': 'ENSG00000244734',
    'AHSP': 'ENSG00000169877', 'ITGA2B': 'ENSG00000005961', 'PF4': 'ENSG00000163737',
    'VWF': 'ENSG00000110799', 'GP9': 'ENSG00000169704', 'MPO': 'ENSG00000005381',
    'ELANE': 'ENSG00000197561', 'CD14': 'ENSG00000170458', 'LYZ': 'ENSG00000090382',
    'CLEC9A': 'ENSG00000197992', 'CD1C': 'ENSG00000158481', 'LILRA4': 'ENSG00000239961',
    'IRF7': 'ENSG00000185507', 'IRF8': 'ENSG00000140968',
    'FCGR3A': 'ENSG00000203747', 'CX3CR1': 'ENSG00000168329',
    'S100A12': 'ENSG00000163221', 'SELL': 'ENSG00000188404',
}
# expected sign of log2FC (query vs ref): +1 = query-high
EXPECT = {
    'ery_vs_mk':   {'GATA1': +1, 'KLF1': +1, 'HBB': +1, 'AHSP': +1,
                    'ITGA2B': -1, 'PF4': -1, 'VWF': -1, 'GP9': -1},
    'mk_vs_gmp':   {'ITGA2B': +1, 'PF4': +1, 'VWF': +1, 'MPO': -1, 'ELANE': -1},
    'mk_vs_mono':  {'ITGA2B': +1, 'PF4': +1, 'VWF': +1, 'CD14': -1, 'LYZ': -1},
    'memp_vs_gmp': {'GATA1': +1, 'KLF1': +1, 'MPO': -1, 'ELANE': -1},
    'mono_vs_cdc': {'CD14': +1, 'LYZ': +1, 'CLEC9A': -1, 'CD1C': -1},
    'pdc_vs_cdc':  {'LILRA4': +1, 'IRF7': +1, 'CD1C': -1, 'CLEC9A': -1},
    'pdc_vs_mono': {'LILRA4': +1, 'IRF7': +1, 'CD14': -1, 'LYZ': -1},
    # BFU-E/CFU-E is a progenitor, so the globin/AHSP programme is only just switching
    # on -- GATA1/KLF1 are the reliable erythroid calls here, not HBB.
    'bfue_vs_mk':   {'GATA1': +1, 'KLF1': +1,
                     'ITGA2B': -1, 'PF4': -1, 'VWF': -1, 'GP9': -1},
    # Mirror of pdc_vs_cdc: every sign should be exactly inverted.
    'cdc_vs_pdc':   {'CD1C': +1, 'CLEC9A': +1, 'LILRA4': -1, 'IRF7': -1},
    'cd14_vs_cd16': {'CD14': +1, 'S100A12': +1, 'SELL': +1,
                     'FCGR3A': -1, 'CX3CR1': -1},
}

ok = True
for contrast, expect in EXPECT.items():
    if not os.path.exists(config.deg_csv(contrast)):
        print(f'=== {contrast}: [skip] no DEG table yet')
        continue
    deg = pd.read_csv(config.deg_csv(contrast), index_col='ensembl_id')
    c = config.CONTRASTS[contrast]
    print(f'=== {contrast}: {c["query_label"]} (query) vs {c["ref_label"]} (ref) ===')
    for gene, sign in expect.items():
        ens = MARKERS[gene]
        if ens not in deg.index:
            print(f'  ??   {gene:7s} not in table')
            continue
        lfc = deg.loc[ens, 'log2FoldChange']
        padj = deg.loc[ens, 'padj']
        good = (lfc > 0) == (sign > 0)
        ok &= bool(good)
        side = c['query_label'] if sign > 0 else c['ref_label']
        print(f'  {"OK  " if good else "FAIL"} {gene:7s} log2FC={lfc:+7.2f} '
              f'padj={padj:.1e}  (expected {side}-high)')

print('\nRESULT:', 'SIGNS ALL CORRECT' if ok else 'SIGN ERRORS ABOVE')
