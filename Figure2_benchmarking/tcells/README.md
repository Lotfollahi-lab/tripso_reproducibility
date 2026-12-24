# Zhu CD4+ T-cell Perturb-seq benchmark

Tripso pipeline (preprocess → gpdb → tokenize → train → embed) and gene-program (GP)
benchmarks for the **genome-scale primary human CD4+ T-cell Perturb-seq** screen
(Zhu / Dann / Marson 2025, CZI Virtual Cells Platform). All settings live in
`scripts/config.py`; LSF submitters live in `job_scripts/`.

## Environment

- `tripso_env_2026` (Python environment with the tripso package) for the tripso
  pipeline and evaluations.
- **tripso version:** `build_gp_input_matrix` (`tripso/Utils/utils.py`) must handle a batch
  in which no cell expresses any gene of a GP (it builds the CLS column of the attention mask
  directly instead of indexing `[:, 0]` of a zero-width mask). Older versions raise
  `IndexError: index 0 is out of bounds for dimension 1 with size 0` in the scGPT / STATE /
  Tahoe gpMean extractors, because several Zhu GPs are tiny (`CD4-T_TH22_UP` = 7 genes,
  `CD4-T_TH9_UP` = 10, `CD4-T_IL12_response` = 13). With the fix, a cell expressing none of
  a program's genes gets a **zero GP embedding** (the extractors' `result_matrix.shape[1] == 0`
  branch); expect many zero gene counts for the small programs.
- `spectra_env` (cytopus, SPECTRA), `scarches-py310` (expiMap; V100 hosts only, see
  `job_scripts/submit_baseline_seeds.sh`), `scgpt_2026` / `state_2026` / `tahoe_2026` /
  `scfoundation_2026` for the foundation-model baselines.

## Dataset

Source (public): `s3://genome-scale-tcell-perturb-seq/marson2025_data/` (`--no-sign-request`).
Preprint: biorxiv `10.64898/2025.12.23.696273v1`. Companion repo:
`github.com/emdann/GWT_perturbseq_analysis_2025`. Download notes: `data/README_download.txt`.

Cell-level files, one per donor × condition, raw UMI counts (sparse CSR):
`D{1,2,3,4}_{Rest,Stim8hr,Stim48hr}.assigned_guide.h5ad` — ~119–173 GB each, ~1.7 TB total.
The pipeline uses **Rest + Stim8hr** for the 4 donors (8 files); Stim48hr is not downloaded.

Relevant `.obs` columns: `guide_id` (`"multi-guide"` for cells with >1 guide), `guide_type`
(`targeting`/`non-targeting`; **non-targeting == NTC**), `low_quality` (bool),
`perturbed_gene_name`, `n_genes_by_counts`, `total_counts`, `pct_counts_mt`, `lane_id`.
**No `culture_condition` / `donor_id` obs column exists** — both are parsed from the
filename during preprocessing. `.var`: `gene_ids` (Ensembl), `gene_name` (symbol), `mt`.

## Key settings (`scripts/config.py`)

| setting | value |
|---|---|
| group label | `culture_condition` (Rest / Stim8hr) |
| perturbation | `perturbed_gene_name` (genome-scale) |
| batch | `donor_id` (D1–D4) |
| controls | NTC via `guide_type == 'non-targeting'` |
| gpdb | 7 Cytopus GPs: `CD4-T_IL12_response`, `CD4-T_IL4_response`, `CD4-T_TH17_UP`, `CD4-T_TH22_UP`, `CD4-T_TH2_UP`, `CD4-T_TH9_UP`, `T_tcr-activation` |
| sampling | uniform (`sampler=None`) |
| data split | `data_seed=0` for every model seed; the seed-0 `main` run's embeddings define the canonical train/val/test split used by tripso and all baselines |

## Pipeline (run order)

| step | script | submitter | env | output |
|---|---|---|---|---|
| 0 | `00_build_gpdb.py` | `submit_build_gpdb.sh` | `spectra_env` | `gpdb_zhu_tcells.csv` (7 GP columns) |
| 1 | `00_preprocessing.py --file` (download + filter, one file per task) | `submit_download_filter.sh` | `tripso_env_2026` | `data/filtered_parts/*.filtered.h5ad` |
| 2 | `00_preprocessing.py --filter-de` (DE-quality filter + concat) | `submit_filter_de.sh` | `tripso_env_2026` | `data/zhu_tcells_filtered_de.h5ad` (~2.9M cells) |
| 3 | `scripts/01_prepare_data.py` then `scripts/02_tokenize.py` | `submit_prepare_and_tokenize.sh` | `tripso_env_2026` | `data/processed/zhu_tcells.h5ad`, `data/processed/input_dataset/` |
| 3b | `scripts/02.1_fix_id_cols.py` | — | `tripso_env_2026` | renames the string `guide_id` / `donor_id` columns of the tokenized dataset |
| 4 | `scripts/03_train.py` | `submit_train.sh` | `tripso_env_2026`+cuda | `runs/main/seed_*/output_base/` |
| 5 | `scripts/04_eval_embeddings.py` | `submit_eval_embed.sh` | `tripso_env_2026`+cuda | `runs/main/seed_*/output_base/embeddings/{train,val,test}_set/` |

`submit_cpu.sh` runs `00_preprocessing.py` over all locally staged raw files instead of
steps 1–2. Evaluations read the Base model's `output_base/embeddings`.

**Preprocessing filter** (`00_preprocessing.py`): per file, parse `donor_id` +
`culture_condition` from the filename, then keep cells with a single assigned guide that pass
QC: `guide_id.notna() & (guide_id != 'multi-guide') & (~low_quality) & guide_type ∈ {targeting, non-targeting}`.
Raw counts are kept in `X`.

**HVG** (`scripts/01_prepare_data.py`): scanpy `highly_variable_genes` (top 2000) on a
**20% downsample stratified by donor × condition** (`HVG_SUBSAMPLE_FRAC=0.2`), written onto
the full `var`. Tokenization uses the union of the 7 GP gene sets + HVGs.

## Seed grid and gene-embedding arm (`job_scripts/submit_seed_grid.sh`)

Seeds **0, 1, 2** for the two Tripso gene-embedding arms:

| arm | run dir | trainer | init |
|---|---|---|---|
| `geneformer` | `runs/main/seed_<N>/output_base` | `scripts/03_train.py` | `gf-12L-95M-i4096`, hidden 512, gp_latent 512, batch 128 |
| `state_learned` | `runs_gene_emb/state_learned/seed_<N>/output_base` | `scripts/03b_train_gene_emb.py` | `state_learned.pt`, hidden 2048, gp_latent 2048, batch 64 |

The `state_learned` arm initialises tripso's (trainable, `freeze_word_embeddings=False`)
word embeddings from STATE's learned gene-embedding table (token-id-indexed `(20275, dim)`
tensors keyed on the Geneformer vocabulary, `config.GENE_EMB_MAP`); every other
hyperparameter matches the `main` Base run except `hidden_size` / `gp_latent_size` (= table
width) and `batch_size` (`config.GENE_EMB_BATCH_SIZE`). It is registered for evaluation as
`tripso_state_learned` (`config.GENE_EMB_MODELS`) and must be passed explicitly, e.g.
`--models tripso tripso_state_learned`.

```bash
bash job_scripts/submit_seed_grid.sh            # both arms, seeds 1 2
DRY_RUN=1 bash job_scripts/submit_seed_grid.sh  # preview the bsub lines
SPLITS=val STAGE=embed bash job_scripts/submit_seed_grid.sh 1 2   # val_set for linear probing
```

The seed varies model init / training RNG only: `data_seed=0` is hardcoded in both training
scripts and both embedding stages build `gpEval` with `seed=0`, so all seeds share the seed-0
canonical split (the same cells the baselines are scored on). Seeds 1/2 are Base only and
embed `test_set` by default (~18 G/seed for `state_learned` instead of ~178 G for all
splits). Measured on seed 0: geneformer Base 8.9 h / peak 3.9 G, embed (3 splits) 2.3 h /
42 G; state_learned Base 23.7 h / 9.6 G on one H200, embed (3 splits) 9.8 h / 158 G.
Submit from a **tiger22** head node.

## Baselines

### scFM gpMean (`baselines/gpmean/`)

Per-cell GP embedding = mean of a foundation model's per-gene embeddings over the GP's
expressed genes (tripso `AverageNonZero`). Test split only.

| submitter | env | output | note |
|---|---|---|---|
| `submit_gpmean_geneformer.sh` | `tripso_env_2026` | `runs/geneformer/embeddings/test_set` | run first: **also the split source** (idx + metadata) for the others |
| `submit_scgpt.sh` | `scgpt_2026` | `runs/scgpt_gp/` | |
| `submit_state.sh` | `state_2026` | `runs/state_gp/` | |
| `submit_tahoe.sh` | `tahoe_2026` | `runs/tahoe_from_tuto/` | Tahoe-x1 70m from HF cache |
| `submit_gpmean_geneformer_native.sh` | `scfoundation_2026` | `runs/geneformer_gp/` | native full-transcriptome Geneformer tokenization |
| `submit_gpmean_geneformer_104m.sh` | `scfoundation_2026` | `runs/geneformer_104m/` | Geneformer-V2-104M, native tokenization |

The extractors join on `idx` to the geneformer test split and copy all non-embedding
columns verbatim; only the GP-embedding columns are recomputed. `SMOKE=1` runs a
256-cell/split smoke test.

### expiMap + SPECTRA (`baselines/{expimap,spectra}/`)

GP-structured latent models, three seeds each, one directory per seed:

| step | script | env | output |
|---|---|---|---|
| a | `baselines/expimap/run_expimap.py --seed N` | `scarches-py310`+cuda | `baselines/expimap/seed_N/{model/,train_latent.h5ad,test_latent.h5ad}` |
| b | `baselines/spectra/run_spectra.py --seed N` | `spectra_env` | `baselines/spectra/seed_N/{spectra_model_compact,adata_spectra.h5ad,spectra_latent.h5ad}` |
| c | `baselines/qc_gp_latent.py --method {expimap,spectra} --seed N` | either | `baselines/{method}/seed_N/qc_plots/` |
| d | `baselines/expimap/extract_latent.py --seed N --splits val` | `scarches-py310`+cuda | `baselines/expimap/seed_N/val_latent.h5ad` |

Steps a–c: `job_scripts/submit_baseline_seeds.sh` (default seeds `0 1 2`, `METHODS=` to pick
one, `DRY_RUN=1` to preview, finished seeds skipped). Step d: `job_scripts/submit_expimap_extract.sh`.

- expiMap trains on the canonical tripso split (`runs/main/seed_0/output_base/embeddings`,
  joined on `idx`), on the GP-annotated genes only (`add_annotations` + `varm['I'].sum(1) > 0`),
  conditioned on `donor_id`, `recon_loss='nb'` on raw counts.
- SPECTRA is fitted on all 2.90M cells (the split is applied at evaluation time) with
  `use_cell_types=False` — one global factor set (7 GPs + 1 free factor, labelled
  `<i>-X-global-X-<GP>`), because the only candidate keys are `donor_id` (batch) and
  `culture_condition` (the evaluation label, which would leak). Size factors are the
  full-transcriptome counts per cell (`obs['n_counts']`). `est_spectra` takes no seed, so
  `run_spectra.py` seeds `random`/`numpy`/`torch` globally. SPECTRA densifies `X`, hence
  `-M 200G` and `-q basement`; each seed writes ~7 GB.

## Evaluations

### scGraph (`evaluations/scgraph/`)

`run_scgraph_zhu.py` scores each embedding's class graph against a reference graph built from
the GP's gpdb member genes, for `T_tcr-activation`, `CD4-T_TH2_UP` and `CD4-T_TH17_UP`. Cells
are a curated perturbation whitelist (`GENE_PROGRAMS`, the 47-gene biorxiv list for
`T_tcr-activation`) plus NTC; label `perturbed_gene_name`; batch `culture_condition`; test split
only. `run_scgraph_null_zhu.py` adds the expression-matched random-reference null and scores
all Tripso seeds in one run per GP; submit with
`bash submit_scgraph_null.sh run_scgraph_null_zhu.py <n_gp> <mem_G> zhu [n_random] [extra] [out_dir]`.

### Linear probing (`scripts/09_linear_probing.py`)

Probes the `T_tcr-activation` representation of tripso (both arms), expiMap and SPECTRA,
seeds 0/1/2. Probe train = canonical seed-0 **val** split, probe test = **test** split
(needs `SPLITS=val` embeddings and expiMap val latents, see above). Tasks: `condition`
(Rest vs Stim8hr on NTC cells; saturated) and `perturbation_binary` (NTC vs whitelisted
perturbations in Stim8hr cells); `perturbation_multiclass` is selectable with `--tasks`.
Caveat: val was tripso's early-stopping monitor, and SPECTRA is fitted on all cells.

### Curated paper gene sets (`gene_sets/`)

Optional alternative perturbation whitelists from the published paper's TCR-activation
regulator list (`tcr_paper_all` 43 genes, `tcr_paper_top10`, `tcr_paper_top5`); see
`gene_sets/README.md`. The default whitelist (`--gene-set scgraph`) is unchanged.

```bash
python gene_sets/build_gene_sets.py                       # once
bash job_scripts/submit_linear_probing_gene_sets.sh       # 3 sets x 2 balances x 4 models
cd evaluations/scgraph && bash submit_scgraph_null_gene_sets.sh   # 3 chains, n_random=100
```

Linear-probing results land under `evaluations/linear_probing/gene_sets/<set>/<balance>/`;
scGraph results under `evaluations/scgraph/gene_sets/<set>/`.

- **Balance arms.** `full` keeps every NTC control (at `tcr_paper_top5`: ~145 perturbed test
  cells against 30,288 NTC, 0.48%, so minority-class F1 is noise-dominated); `balanced`
  downsamples NTC (binary 1:1, multiclass capped at the median per-gene count) to a subset
  cached once per (gene set, task, split) in `gene_sets/subsample_idx/`, so every method and
  seed is scored on identical cells. Use the balanced arm to compare across gene sets.
- **Read macro-averaged F1 on the full arm.** With NTC at 95-99% of cells the weighted
  average is dominated by the control class (0.92-0.99 for methods whose macro F1 is ~0.5).
  On the balanced arm the two averages coincide by construction.
- **Use `--sklearn` for 1-feature inputs on small balanced sets.** expiMap and SPECTRA expose
  one scalar per GP; at `tcr_paper_top5` balanced (324 training cells) the torch probe stays
  at chance (`val_loss` = ln 2), while sklearn's `LogisticRegression` (written under
  `sklearn/`) solves the same problem (F1(Perturbed) 0.857/0.823/0.876 vs 0.847/0.390/0.159
  under torch). Elsewhere the two classifiers agree to within 0.04.
- **scGraph at top5:** 6 label classes means `Corr-Weighted` is a correlation over six points,
  and ZAP70 sits near the `thres_celltype=10` floor per batch. Check `n_labels` and any
  `Skipped cell type` lines in the log; treat that column as exploratory.
- 12 of the 55 curated genes have no cells (dropped by the DE-quality filter in
  `00_preprocessing.py`); see `gene_sets/EXCLUDED_GENES.txt`.
