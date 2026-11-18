"""Build the TCR-activation perturbation gene sets used by the probing and scGraph panels.

The curated list below is the **published paper's** TCR-activation regulator list (27 known
+ 28 putative = 55 genes). The default whitelist of the scGraph and probing scripts is
the 47-gene biorxiv list hardcoded in ``evaluations/scgraph/run_scgraph_zhu.py::GENE_PROGRAMS``;
these sets are selected with ``--gene-set``.

Three sets are written:

    tcr_paper_all      every one of the 55 that has cells in the processed dataset
    tcr_paper_top10    the 10 strongest of those
    tcr_paper_top5     the 5 strongest of those

"Strongest" = ``n_total_de_genes`` at ``culture_condition == 'Stim8hr'`` in the paper's
supplementary DE table (``data/DE_stats.suppl_table.csv``), i.e. the size of the downstream
transcriptional response. Deliberately NOT ``ontarget_effect_size``, which measures how well
the guide knocked the target down rather than what that knockdown did: CD2 tops that ranking
with only 669 DE genes.

Genes with no cells are SKIPPED rather than leaving a hole, so top5/top10 always have exactly
5 and 10 members. Every absent gene and the reason for its absence is written to
``EXCLUDED_GENES.txt`` and to the ``exclusion_reason`` column of ``de_ranking_stim8hr.csv``.

Nothing here is hardcoded from a previous run: the memberships are derived, then asserted
against the expected set sizes so that a change in the underlying data is loud rather than
silent.

Usage:
    python gene_sets/build_gene_sets.py            # writes into this directory
    python gene_sets/build_gene_sets.py --check    # verify on-disk files match, write nothing
"""

import argparse
import json
import os
from datetime import date

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(HERE)
DE_STATS_CSV = os.path.join(ROOT_DIR, 'data', 'DE_stats.suppl_table.csv')
PROCESSED_H5AD = os.path.join(ROOT_DIR, 'data', 'processed', 'zhu_tcells.h5ad')

# The ranking metric and the timepoint it is read at.
RANK_METRIC = 'n_total_de_genes'
RANK_CONDITION = 'Stim8hr'

# The DE-quality filter applied at preprocessing time, mirrored from
# 00_preprocessing.py::significant_perturbations so absences can be explained here.
# A perturbation is kept if it passes ALL THREE in AT LEAST ONE of DE_CONDITIONS.
DE_CONDITIONS = ['Rest', 'Stim8hr']
DE_MIN_CATEGORY = '>10 DE genes'

PERT_COL = 'perturbed_gene_name'
GROUP_COL = 'culture_condition'
NTC_LABEL = 'NTC'

# The paper's curated regulator list, verbatim.
PAPER_GENES = {
    'known regulators': [
        'CD3G', 'CD3D', 'CD3E',
        'ZAP70', 'CD247', 'LAT',
        'LCP2', 'PLCG1', 'VAV1',
        'ITK', 'CD28', 'BCL10',
        'PTPRC', 'CARMIL2', 'MALT1',
        'LCK', 'TMX1', 'TLN1',
        'ATXN7L3', 'CD2', 'ORAI1',
        'WAS', 'SYK', 'UHRF1',
        'SOCS4', 'TBX21', 'IRF4',
    ],
    'putative regulators': [
        'CAMSAP1', 'EML2', 'COG6', 'SNAP23',
        'SNAP29', 'TMED9', 'VPS35', 'MYO9A',
        'ARID4B', 'MBD5', 'CYB5R4', 'UBIAD1',
        'BCL11B', 'SET', 'PLIN4', 'CDIPT',
        'KMT2E', 'PHF23', 'GPI', 'SIK3',
        'ATP2A2', 'ERCC4', 'RAD51B', 'RNF8',
        'ATP2A3', 'CEP89', 'FANCL', 'FIGNL1',
    ],
}

# Expected set sizes on the processed dataset. Asserted so a data change cannot pass silently.
EXPECTED = {'tcr_paper_all': 43, 'tcr_paper_top10': 10, 'tcr_paper_top5': 5}
EXPECTED_N_CURATED = 55

SET_NAMES = ('tcr_paper_all', 'tcr_paper_top10', 'tcr_paper_top5')


# ── Inputs ────────────────────────────────────────────────────────────────────


def read_obs_categorical(h5, col):
    """Return (categories, codes) for one categorical obs column, without touching X.

    The processed h5ad is 132 GB; only the tiny categories array and the int codes are
    read, which takes seconds even from a login node.
    """
    grp = h5[f'obs/{col}']
    cats = np.asarray(grp['categories'].asstr()[:])
    codes = np.asarray(grp['codes'][:])
    return cats, codes


def cell_counts():
    """Per-gene cell counts in the processed dataset: total and Stim8hr only."""
    with h5py.File(PROCESSED_H5AD, 'r') as h5:
        pert_cats, pert_codes = read_obs_categorical(h5, PERT_COL)
        cond_cats, cond_codes = read_obs_categorical(h5, GROUP_COL)

    pert = pd.Series(pert_cats[pert_codes])
    cond = pd.Series(cond_cats[cond_codes])
    total = pert.value_counts()
    stim = pert[cond == RANK_CONDITION].value_counts()
    return total, stim


def exclusion_reason(de_gene):
    """Why a gene failed the preprocessing DE filter, as a human-readable string.

    ``de_gene`` is the gene's rows from the DE table, restricted to DE_CONDITIONS.
    Returns '' if it should have passed (which would mean the absence has another cause).
    """
    if de_gene.empty:
        return 'no row in the DE stats table'

    per_condition = []
    for _, row in de_gene.sort_values(GROUP_COL).iterrows():
        fails = []
        if not bool(row['ontarget_significant']):
            fails.append('not ontarget_significant')
        if bool(row['offtarget_flag']):
            fails.append('offtarget_flag=True')
        if row['n_total_genes_category'] != DE_MIN_CATEGORY:
            fails.append(f'category={row["n_total_genes_category"]!r}')
        per_condition.append(
            f'{row[GROUP_COL]}: ' + ('; '.join(fails) if fails else 'PASSES'))
    return ' | '.join(per_condition)


def build_table():
    """One row per curated gene, ranked, with presence and exclusion reason."""
    de = pd.read_csv(DE_STATS_CSV)
    de_win = de[de[GROUP_COL].isin(DE_CONDITIONS)]
    de_rank = de[de[GROUP_COL] == RANK_CONDITION].set_index('target_contrast_gene_name')

    total_counts, stim_counts = cell_counts()
    present = set(total_counts.index) - {NTC_LABEL}

    rows = []
    for category, genes in PAPER_GENES.items():
        for gene in genes:
            r = de_rank.loc[gene] if gene in de_rank.index else None
            in_data = gene in present
            rows.append({
                'gene': gene,
                'category': category,
                'present_in_data': in_data,
                RANK_METRIC: int(r[RANK_METRIC]) if r is not None else -1,
                'n_downstream': int(r['n_downstream']) if r is not None else -1,
                'ontarget_effect_size': float(r['ontarget_effect_size']) if r is not None else np.nan,
                'n_cells_total': int(total_counts.get(gene, 0)),
                'n_cells_stim8hr': int(stim_counts.get(gene, 0)),
                'exclusion_reason': '' if in_data else exclusion_reason(
                    de_win[de_win.target_contrast_gene_name == gene]),
            })

    tab = pd.DataFrame(rows)
    if len(tab) != EXPECTED_N_CURATED:
        raise RuntimeError(f'curated list has {len(tab)} genes, expected {EXPECTED_N_CURATED}')

    # Rank over the PRESENT genes only; absent ones get rank -1 and are skipped, so the
    # top5/top10 sets always have exactly 5 and 10 members.
    tab = tab.sort_values([RANK_METRIC, 'gene'], ascending=[False, True]).reset_index(drop=True)
    tab['rank'] = -1
    avail = tab.index[tab.present_in_data]
    tab.loc[avail, 'rank'] = np.arange(1, len(avail) + 1)
    return tab.sort_values(['present_in_data', 'rank'], ascending=[False, True]).reset_index(drop=True)


def make_sets(tab):
    """name -> ordered gene list, derived from the ranked table."""
    avail = tab[tab.present_in_data].sort_values('rank')
    sets = {
        'tcr_paper_all': avail.gene.tolist(),
        'tcr_paper_top10': avail.gene.head(10).tolist(),
        'tcr_paper_top5': avail.gene.head(5).tolist(),
    }
    for name, genes in sets.items():
        if len(genes) != EXPECTED[name]:
            raise RuntimeError(
                f'{name} has {len(genes)} genes, expected {EXPECTED[name]}. The processed '
                f'dataset or the DE table has changed — re-verify before using these sets.')
        if len(set(genes)) != len(genes):
            raise RuntimeError(f'{name} contains duplicates')
    # top5 must nest inside top10 inside all, or the sets are not comparable.
    assert set(sets['tcr_paper_top5']) <= set(sets['tcr_paper_top10']) <= set(sets['tcr_paper_all'])
    return sets


# ── Outputs ───────────────────────────────────────────────────────────────────

SET_COLS = ['gene', 'category', 'rank', RANK_METRIC, 'n_downstream',
            'ontarget_effect_size', 'n_cells_total', 'n_cells_stim8hr']


def excluded_text(tab, sets):
    """The plain-text explanation of every curated gene missing from the data."""
    absent = tab[~tab.present_in_data].sort_values('gene')
    by_reason = {'offtarget_flag': [], 'not_significant': [], 'too_few_de': [], 'other': []}
    for _, r in absent.iterrows():
        reason = r.exclusion_reason
        conds = reason.split(' | ')
        if all('offtarget_flag=True' in c for c in conds) and not any(
                'not ontarget_significant' in c for c in conds):
            by_reason['offtarget_flag'].append(r)
        elif any('not ontarget_significant' in c for c in conds):
            by_reason['not_significant'].append(r)
        elif any('category=' in c for c in conds):
            by_reason['too_few_de'].append(r)
        else:
            by_reason['other'].append(r)

    L = []
    L.append('WHY SOME CURATED TCR-ACTIVATION GENES ARE ABSENT FROM THE BENCHMARKS')
    L.append('=' * 72)
    L.append('')
    L.append(f'Generated by gene_sets/build_gene_sets.py on {date.today().isoformat()}.')
    L.append('')
    L.append(f'The paper\'s curated list has {len(tab)} genes '
             f'({len(PAPER_GENES["known regulators"])} known + '
             f'{len(PAPER_GENES["putative regulators"])} putative regulators). Of these, '
             f'{int(tab.present_in_data.sum())} have cells in the processed dataset and '
             f'{int((~tab.present_in_data).sum())} do not.')
    L.append('')
    L.append('IMPORTANT: the missing genes WERE perturbed in the screen. Every one of them has')
    L.append('rows in data/DE_stats.suppl_table.csv. They are absent because OUR OWN')
    L.append('preprocessing dropped them, not because the experiment lacked them.')
    L.append('')
    L.append('The filter, from 00_preprocessing.py::significant_perturbations, keeps a')
    L.append(f'perturbation only if, in {" or ".join(DE_CONDITIONS)}, it passes ALL THREE of:')
    L.append('')
    L.append('    1. ontarget_significant == True        (the guide measurably knocked the target down)')
    L.append('    2. offtarget_flag == False             (no flagged off-target activity)')
    L.append(f'    3. n_total_genes_category == {DE_MIN_CATEGORY!r}')
    L.append('')
    L.append('Cells for genes that failed were never written into')
    L.append('data/processed/zhu_tcells.h5ad, so no model has ever seen them.')
    L.append('')

    titles = [
        ('offtarget_flag',
         'BLOCKED ONLY BY offtarget_flag  --  these would otherwise have qualified'),
        ('not_significant',
         'NO DETECTABLE ON-TARGET KNOCKDOWN  --  correctly excluded'),
        ('too_few_de',
         'TOO FEW DE GENES  --  correctly excluded'),
        ('other', 'OTHER'),
    ]
    for key, title in titles:
        rows = by_reason[key]
        if not rows:
            continue
        L.append('')
        L.append(title)
        L.append('-' * len(title))
        for r in rows:
            L.append(f'  {r.gene}')
            L.append(f'      {RANK_METRIC} at {RANK_CONDITION}: '
                     f'{r[RANK_METRIC] if r[RANK_METRIC] >= 0 else "n/a"}'
                     f'   ontarget_effect_size: {r.ontarget_effect_size:.2f}')
            L.append(f'      {r.exclusion_reason}')

    if by_reason['offtarget_flag']:
        flagged = sorted(r.gene for r in by_reason['offtarget_flag'])
        L.append('')
        L.append('NOTE ON CD3D AND CD3G')
        L.append('-' * len('NOTE ON CD3D AND CD3G'))
        L.append('At Stim8hr both are significant with roughly 4,980 DE genes each, which would')
        L.append('place them 5th and 7th in this list. They were removed purely on the')
        L.append('off-target flag, which is plausibly a false positive here: knocking out one')
        L.append('CD3 subunit destabilises the whole CD3 complex, so the sibling CD3 genes fall')
        L.append('too and the heuristic fires.')
        L.append('')
        L.append(f'Recovering them (and {", ".join(g for g in flagged if g not in ("CD3D", "CD3G"))})')
        L.append('would mean relaxing criterion 2 and re-running preprocessing. That is')
        L.append('expensive: data/filtered_parts/ is empty and both surviving h5ads are already')
        L.append('post-filter, so it needs a ~1.7 TB re-download from')
        L.append('s3://genome-scale-tcell-perturb-seq/marson2025_data/ followed by retraining and')
        L.append('re-embedding every model. Out of scope for this analysis.')

    L.append('')
    L.append('')
    L.append('RESULTING GENE SETS')
    L.append('-' * len('RESULTING GENE SETS'))
    L.append(f'Ranked by {RANK_METRIC} at {RANK_CONDITION}, skipping absent genes so the')
    L.append('top-N sets always have exactly N members.')
    L.append('')
    for name in SET_NAMES:
        L.append(f'  {name}  ({len(sets[name])} genes)')
        L.append(f'      {" ".join(sets[name])}')
        L.append('')
    return '\n'.join(L) + '\n'


def write_outputs(tab, sets):
    ranking_path = os.path.join(HERE, 'de_ranking_stim8hr.csv')
    tab.to_csv(ranking_path, index=False)
    print(f'wrote {ranking_path}  ({len(tab)} curated genes)')

    for name in SET_NAMES:
        genes = sets[name]
        sub = tab.set_index('gene').loc[genes, [c for c in SET_COLS if c != 'gene']]
        path = os.path.join(HERE, f'{name}.csv')
        sub.reset_index().to_csv(path, index=False)
        print(f'wrote {path}  ({len(genes)} genes)')

    txt_path = os.path.join(HERE, 'EXCLUDED_GENES.txt')
    with open(txt_path, 'w') as fh:
        fh.write(excluded_text(tab, sets))
    print(f'wrote {txt_path}')

    meta = {
        'generated': date.today().isoformat(),
        'rank_metric': RANK_METRIC,
        'rank_condition': RANK_CONDITION,
        'de_stats_csv': DE_STATS_CSV,
        'processed_h5ad': PROCESSED_H5AD,
        'n_curated': int(len(tab)),
        'n_present': int(tab.present_in_data.sum()),
        'n_absent': int((~tab.present_in_data).sum()),
        'sets': {k: sets[k] for k in SET_NAMES},
    }
    meta_path = os.path.join(HERE, 'gene_sets_meta.json')
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'wrote {meta_path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true',
                    help='Rebuild in memory and compare against the files on disk; '
                         'write nothing. Exits non-zero on any difference.')
    args = ap.parse_args()

    tab = build_table()
    sets = make_sets(tab)

    print(f'curated genes: {len(tab)}  present: {int(tab.present_in_data.sum())}  '
          f'absent: {int((~tab.present_in_data).sum())}')
    for name in SET_NAMES:
        print(f'  {name:16s} {len(sets[name]):3d}  {" ".join(sets[name][:10])}'
              f'{" ..." if len(sets[name]) > 10 else ""}')

    if args.check:
        bad = []
        for name in SET_NAMES:
            path = os.path.join(HERE, f'{name}.csv')
            if not os.path.exists(path):
                bad.append(f'{name}: missing {path}')
                continue
            on_disk = pd.read_csv(path).gene.tolist()
            if on_disk != sets[name]:
                bad.append(f'{name}: on disk {on_disk} != rebuilt {sets[name]}')
        if bad:
            raise SystemExit('CHECK FAILED:\n  ' + '\n  '.join(bad))
        print('check OK: on-disk gene sets match a fresh rebuild')
        return

    write_outputs(tab, sets)


if __name__ == '__main__':
    main()
