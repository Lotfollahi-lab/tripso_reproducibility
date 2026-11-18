# Curated TCR-activation perturbation gene sets

The perturbation whitelists used by the `T_tcr-activation` linear-probing and scGraph
panels. This directory is the **single source of truth**: both benchmarks import
`tcr_gene_sets.load_gene_set`, so they can never drift apart on which cells they score.

## What these sets are

The published paper's curated TCR-activation regulator list — 27 known + 28 putative
regulators, 55 genes — plus the strongest 5 and 10 of them.

The default whitelist of both benchmarks is the 47-gene list taken from the biorxiv
preprint, hardcoded as `GENE_PROGRAMS["T_tcr-activation"]` in
`../evaluations/scgraph/run_scgraph_zhu.py` (`--gene-set scgraph`); the sets here are
selected with `--gene-set tcr_paper_{all,top10,top5}`.

| set | n | members |
|---|---|---|
| `tcr_paper_top5` | 5 | CD3E LAT PLCG1 ZAP70 LCP2 |
| `tcr_paper_top10` | 10 | + VAV1 CD247 BCL10 ITK ATP2A2 |
| `tcr_paper_all` | 43 | every curated gene that has cells in the processed data |

The sets are strictly nested (`top5 ⊂ top10 ⊂ all`), which `build_gene_sets.py` asserts.

## Ranking

"Strongest perturbation effect" = **`n_total_de_genes` at `culture_condition == 'Stim8hr'`**,
read from `../data/DE_stats.suppl_table.csv` (the paper's supplementary DE table, published
alongside the dataset at
<https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq>).

That column counts the downstream transcriptional response. It is deliberately **not**
`ontarget_effect_size`, which measures how well the guide knocked the target down rather
than what the knockdown did — CD2 tops that ranking with only 669 DE genes, while CD3E has
5,711. `n_downstream` gives an identical ordering (it is `n_total_de_genes` minus the
on-target gene itself).

## Missing genes

12 of the 55 have no cells in `../data/processed/zhu_tcells.h5ad`. They were perturbed in
the screen, but our own DE-quality filter in `../00_preprocessing.py` dropped them. Absent
genes are **skipped** during ranking rather than leaving a hole, so `top5` and `top10`
always have exactly 5 and 10 members.

See **`EXCLUDED_GENES.txt`** for the full explanation, gene by gene. The short version:
CD3D and CD3G would rank 5th and 7th but were removed solely on `offtarget_flag`, probably a
false positive of that heuristic (knocking out one CD3 subunit destabilises the whole
complex). Recovering them would require re-filtering the raw data (~1.7 TB) and retraining.

## Files

| file | contents |
|---|---|
| `build_gene_sets.py` | derives everything below from the DE table + the processed h5ad obs |
| `tcr_gene_sets.py` | the loader both benchmarks import |
| `tcr_paper_{all,top10,top5}.csv` | one row per gene: rank, DE metrics, cell counts |
| `de_ranking_stim8hr.csv` | all 55 curated genes with `present_in_data` and `exclusion_reason` |
| `EXCLUDED_GENES.txt` | plain-text account of every absent gene |
| `gene_sets_meta.json` | provenance: inputs, metric, date, set memberships |
| `subsample_idx/` | cell-matched NTC subsets for the `balanced` probing arm (see below) |

## Regenerating

```bash
python gene_sets/build_gene_sets.py            # rewrite the CSVs and the txt
python gene_sets/build_gene_sets.py --check    # verify on-disk files match; write nothing
```

Reads only the `obs` categoricals from the 132 GB h5ad via h5py, never `X`, so it takes
seconds. The builder asserts the expected set sizes (43/10/5), so a change in the DE table
or the processed data fails loudly instead of silently reshaping the panels.

## `subsample_idx/`

The `balanced` probing arm needs the NTC controls downsampled, because at `top5` there are
only ~145 perturbed cells against 30,288 NTC in the test split. The retained NTC cells are
chosen **once** per `(gene set, task, split)` from the canonical seed-0 partition and written
here as `<set>__<task>__<split>.txt`, one cell `idx` per line. Every method and model seed
then filters to that same list, so tripso, expiMap and SPECTRA are scored on identical
cells — otherwise the comparison is not cell-matched. Written on demand by
`../scripts/09_linear_probing.py`.
