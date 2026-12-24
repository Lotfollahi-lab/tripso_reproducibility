# Held-out-donor split — endometrium, Tripso GF-512

Trains Tripso GF-512 on one set of donors and evaluates it on donors the model has never
seen, then plots the result against the random-split runs of the same config.

## Why

The arms in `../runs_tripso/` use tripso's built-in **random** 80/10/10 cell-level split,
so cells from the same donor appear in both train and test. Their F1 therefore cannot
distinguish generalisable gene-program signal from donor-specific structure. This arm
removes that overlap.

## The split

The donor column is **`genotype`** (63 individuals), nested inside `dataset` (7 studies,
which is also the `batch_key`). There is no column literally called `donor`, and
`genotype` was not carried into the tokenized dataset by `pp.py` — `make_splits.py` joins
it back from `endometrium_gp_genes.h5ad` on `idx`.

Donors are assigned whole, largest first, into whichever split is furthest below its target
share (LPT bin packing). Assignment is **global rather than per study**: Lai has only 3
donors, so per-study targets cannot be met at all. Two repair passes follow — one ensuring
the test set actually contains each class the evaluation scores, one ensuring no study is
confined to a single split — and every move is logged and recorded in the meta JSON.

| split | cells | share | donors |
|---|---|---|---|
| train | 243,406 | 77.6% | 50 |
| val | 31,733 | 10.1% | 5 |
| test | 38,388 | 12.2% | 8 |

This is close to the random arm's 80/10/10 (250,821 / 31,352 / 31,354), so a gap in the
figures reads as donor generalisation rather than a training-set-size effect. All seven
studies appear in both train and test.

### The granular-stage task is not scored

Predicting the 6-class granular `Stage` from TGFb is omitted, because granular `Stage` is
a study-level annotation convention rather than a biological readout. Among Mesenchymal
cells:

| class | cells | donors | studies |
|---|---|---|---|
| Secretory Late | 1,165 | **1** | Wang |
| Proliferative Late | 2,902 | 2 | Mareckova |
| Proliferative Early | 16,228 | 6 | Huang, Mareckova |
| Secretory Early-Mid | 16,161 | 7 | GarciaAlonso, Lai, Wang |

Several studies label their cells with the coarse `Proliferative` / `Secretory` instead.
Holding out ~10% of donors empties most of these classes from the test set no matter which
donors are chosen, and forcing them in costs several whole donors and pushes test to ~15%
of cells, breaking the size-comparability with the random split. The two primary tasks are
kept, which is also exactly what `../eval.py` scores.

## Requirements

A tripso version with an optional `split_indices` that replaces the random 80/10/10 when
given (tripso branch `238-wrapper-for-baselines-scfm`):

- `Datamodules/datamodule.py` — `txDataModule(split_indices=...)` and
  `_assign_fixed_split()`, which builds `Subset`s from the index file and rejects
  out-of-range or overlapping input. The endometrium config's `sampler="weighted"` path
  works with it because it only reads `Subset.indices`.
- `Train/training.py` — `run_training(split_indices=...)`, forwarded to the datamodule.
- `Evaluate/downstream.py` — `gpEval(split_indices=...)`, forwarded in
  `generate_embeddings`. Without it, embedding generation would re-draw its own random
  split and silently embed a different partition than the model trained on.

In this repo, `../train_tripso.py` takes `--split_indices` and `--run_dir`, and
`../eval.py`'s `run_evaluation` takes optional `emb_path` / `out_label`. All of these
default to off.

## How to run

The GPU queues (`training-parallel`, `inference`) and the CPU queue (`normal`) are on
**different LSF clusters**, so a job id from one is meaningless to the other and `-w
ended(<id>)` cannot span them. The pipeline is therefore three scripts, each submitting a
chain that stays inside one cluster, with manual handoffs between them:

```bash
# 1. CPU cluster (farm22) — build the split (prints and exits if it already exists).
bash job_scripts/submit_splits.sh

# 2. GPU cluster — train all seeds sequentially, then one embed job per seed.
bash job_scripts/submit_gpu.sh
#    wait for every embed job, then sanity-check the runs reached epoch 19:
#    wc -l runs/geneformer_donor_holdout/seed_*/output_base/training_metrics.csv

# 3. CPU cluster (farm22) — check the split survived, score both arms, plot.
bash job_scripts/submit_eval.sh
```

`SEEDS="0"`, `STAGE=...` and `DRY_RUN=1` work on all three. `submit_eval.sh`'s stages are
`eval | plot | dist | all`; `dist` is the class-balance heatmap, kept separate from `plot`
because it re-reads the embedding datasets rather than the metric CSVs. Each script calls
`require_queue` first, so running one from the wrong login node fails immediately with an
explicit message instead of pending forever; `submit_gpu.sh` refuses without a split file
and `submit_eval.sh` refuses without embeddings.

Cost: **~1 h 42 min train + ~1 h 5 min embed per seed** (22844 s for all three seeds on
2 GPUs, 5.4 GB peak; 3609-4510 s per embed job on 1 GPU), close to the random arm's
111 min/seed.

| script | does |
|---|---|
| `make_splits.py` | builds the `.npz`, the per-donor assignment table, crosstabs and meta JSON |
| `check_split.py` | asserts the embeddings match the split file and donors are disjoint — **run before eval** |
| `eval_split.py` | scores both arms via `run_evaluation` from `../eval.py` |
| `plot_split_vs_random.py` | tidy CSV + the comparison figures |
| `plot_class_distribution.py` | class-balance heatmap of the LR tasks, train vs test, both arms |
| `job_scripts/_common.sh` | paths, environment, `submit`/`dep`/`require_queue` (sourced) |

## Outputs

```
splits/donor_holdout.npz                train / val / test positions
splits/donor_holdout_assignment.csv     genotype, dataset, n_cells, split  (inspect this first)
splits/donor_holdout_summary.csv        split x {dataset, celltype, lineage, Binary Stage, Stage}
splits/donor_holdout_meta.json          sizes, donor counts, every repair move, provenance
runs/geneformer_donor_holdout/seed_{0,1,2}/output_base/
evaluation_metrics/{donor_split,random_split}/seed_{0,1,2}/{knn,logistic_regression}/
figures/summary_long.csv  lr_tasks.{pdf,png}  knn_tasks.{pdf,png}
figures/class_distribution.csv  class_distribution.{pdf,png}
```

`class_distribution.{pdf,png}` is the companion to `lr_tasks.pdf`: one heatmap panel per
logistic-regression task, rows = the classes that were scored, columns = train and test
for each arm, colour = the class's share of its own column with the raw n printed
underneath. The two arms do not share a label balance — a random split puts every donor on
both sides, so its train and test columns match by construction, while the donor holdout
can leave a class with 3,201 train cells and 113 test cells. Without it a rare-class F1 gap
between arms cannot be told apart from a support artefact.

The counts are recomputed from the embeddings that were actually scored, with `../eval.py`'s
own subset filters reapplied, so each row is exactly the population behind the matching row
of `evaluation_metrics/{arm}/seed_N/logistic_regression/*.csv` — not read from
`splits/donor_holdout_summary.csv`, which has no task filters and no random-arm counterpart.
The script asserts the per-class counts agree across seeds (a split is a property of the
arm, not the training seed) and warns if they do not. `--from-cache` re-renders from
`figures/class_distribution.csv` without touching the arrow datasets.

Tasks scored (identical to `../eval.py`):

- `WNT` → epithelial cell type, and Ciliated vs Secretory
- `TGFb` → menstrual stage (Proliferative vs Secretory) in Mesenchymal cells

Both arms go through the same `run_evaluation` into the same layout; the random arm is
scored here for all three seeds so both arms use identical code.

## Verification

1. `check_split.py` — the train barcodes coming out of the model equal the split file's
   train set exactly, likewise test, and no `genotype` appears in two splits. Exits
   non-zero otherwise; the eval job runs it first so a mis-wired `--split_indices` fails
   loudly rather than producing plausible but leaky metrics.
2. `splits/donor_holdout_assignment.csv` is the human-readable record of which donor went
   where — check it before trusting any number here.
3. `training_metrics.csv` should end at `epoch 19.0` for each seed, with
   `trainer/global_step` ~18,999 (243,406 cells at batch 128 x 2 GPUs x 20 epochs) against
   the random arm's 19,549 — an OOM-killed run leaves a partial `last.ckpt` that a bare
   existence check would accept.
