# Tripso pipeline on the Tahoe-100M MoA subset

Builds the Tahoe-100M downsample and trains the reference Tripso Base + Global models on it.
Each heavy step has a `.bsub`. Environment: `tripso_env_2026`
(`import tripso`). Never train on the head node.

## 0. Build the subset (`fetch_and_preprocess/`)
1. `fetch_metadata.py` — download the Tahoe-100M metadata tables from the Hugging Face Hub.
2. `bash submit_all.sh` — LSF worker array (`submit_hvg_worker.bsub`, `build_subset_hvg.py
   --mode worker`) streams the Parquet shards, keeps the MoA-filtered drugs + `DMSO_TF`
   with a 10% deterministic subsample, then `submit_hvg_reduce.bsub` (`--mode reduce`)
   computes 3000 seurat_v3 HVGs, batch-aware by `cell_line_id` x `plate`.
3. `bsub < submit_save_subset.bsub` — `save_subset_h5ad.py` concatenates the parts into one
   raw-count h5ad and merges the HVG table into `.var`.

Outputs:
- `tahoe/tahoe_subset_moa147_dmso_10pct.h5ad` — 3,772,166 × 62,710, X = RAW counts.
  var indexed by Geneformer `token_id`; columns include `ensembl_id`, `gene_symbol`,
  HVG flags. obs: BARCODE_SUB_LIB_ID, drug, cell_line_id, moa_fine, sample, plate.
- `tahoe/hvg_out/hvg_gene_symbols.txt` — 3000 HVG symbols.

The gene-program database is `../gpdb_tahoe.csv` — 17 gene programs, HGNC symbols
(name_tag = `tahoe`). Paths are set in `tahoe_common.py`.

## Gene-ID strategy
- Cell tokenization uses the `adata.var['ensembl_id']` COLUMN (not the var index),
  so the subset tokenizes as-is.
- GP genes (gpdb ∪ HVG) are HGNC SYMBOLS; `GPTokenizer(do_ensembl_conversion=True)`
  maps symbol → ensembl → token via Geneformer's may2025 dicts. The model resolves
  `all_genes` the same way (`gene_format='symbol'`), using the SAME may2025 token
  dict, so the tokenized cells and the model's gene-token lookup align.
- `save_gp_genes_object` and the Global NB reconstruction intersect `var_names` with
  GP SYMBOLS, so step 00 sets `var_names = gene_symbol` (token_id and ensembl_id are
  kept as columns). This breaks nothing because the tokenizer keys off ensembl_id.
- The obs column is `moa_fine` (not `moa-fine`).

`all_genes` = (gpdb symbols ∪ HVG symbols) ∩ present-in-subset:
- 2726 gpdb + 3000 HVG → 5476 raw union → **5394 present in subset** (`max_seq_len`)
  → 3783 resolve into the gf-12L-95M-i4096 vocab (20275).

## Covariate / batch / sampling choices
- `batch_keys = ['cell_line_id','plate']` — the HVGs were computed batch-aware by
  this composite; conditioning the NB decoder on it frees the GP latent for drug/MoA
  response.
- `cov_to_encode = ['cell_line_id','moa_fine']` — biological covariates kept as int
  IDs for downstream analysis (`batch_key` is appended automatically).
- `sample_by = 'moa_fine'` — weighted sampler balances across mechanism of action.

## Steps
| step | script | bsub | resource |
|------|--------|------|----------|
| 00 prep (n_counts + var_names=symbol) | `00_prep_for_tokenizer.py` | `00_prep_for_tokenizer.bsub` | CPU 200 GB |
| 01 tokenize | `01_tokenize_tahoe.py` | `01_tokenize_tahoe.bsub` | CPU 200 GB |
| 02 train Base + Global | `02_train_tahoe.py` | `02_train_tahoe.bsub` | 1×H200 |

Shared config/helpers: `tahoe_common.py`; reusable train calls: `train_lib.py`.

## LSF clusters
GPU/training jobs run on the `tiger22` cluster: use `training-parallel` for the H200
jobs (`training-normal` has no H200 hosts), group `-G s10396`. CPU jobs (steps 00, 01)
run on the **farm22** cluster, reached via `farm22-head1`, queue `normal`, group
`-G team361` (farm22 rejects `sXXXX` groups there).

## Run order
```bash
# CPU jobs: submit from farm22
ssh farm22-head1 'bash -lc "bsub < .../00_prep_for_tokenizer.bsub"'
ssh farm22-head1 'bash -lc "bsub < .../01_tokenize_tahoe.bsub"'   # after 00

# GPU training: submit from tiger22
bsub < 02_train_tahoe.bsub                                        # after 01
```
Logs land in `logs/`.
