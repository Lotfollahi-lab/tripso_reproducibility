# Weighted-F1 genetic-perturbation evaluation

Runs the **gene-perturbation task only** of the perturbseq benchmark and reports the
**weighted-average F1**, on a natural-abundance (`unbalanced`) and a cell-matched
`balanced` arm. Results are written under this folder only.

## Why

`calc_eval_metrics` → `wrangle_classification_report` drops the `macro avg` and
`weighted avg` rows before writing, so no aggregate F1 exists in the main benchmark's CSVs
(the genetic-classification panel of `plot_f1.ipynb` filters `output_class == 'NT'`, i.e.
the F1 of the **non-targeting class alone**). Recovering a weighted F1 means refitting the
classifier, which is what `eval_gene_f1.py` does.

The task is also strongly imbalanced (TNFa top-5 test: NT = 2,108 cells vs
TNFRSF1A = 219), so a weighted average over the natural distribution is still dominated by
NT. Hence the second arm.

## Arms

| Arm | Cells | Classifier |
|---|---|---|
| `unbalanced` | every cell of the GP, natural abundance | `LogisticRegression(class_weight='balanced', max_iter=2000)` |
| `balanced` | NT capped at the **median per-gene** cell count, in **both** train and test | same |

`class_weight='balanced'` is the setting `calc_eval_metrics` uses. `max_iter=2000` is
needed because sklearn's default of 100 does not converge on 512-d standardised features;
`eval_gene_f1.py` logs `n_iter_` plus any surviving `ConvergenceWarning` so a bad fit is
visible in the job log rather than silent.

### Cell matching

The balanced arm's retained cells are drawn **once** per (GP, top-K, split) with
`np.random.default_rng(0)` and cached in `subsample_idx/<GP>__top<k>__<split>.txt`. Every
model and every replicate filters to that same list, so all models are compared on the
same cells. Regenerating is byte-identical (ids are sorted before and after the draw);
`--refresh-subsample` forces a redraw.

This is only valid because the three trees share one split: `train.py` pins `data_seed=0`
across model seeds, and the baseline tree's split (`02.1_benchmarking_repeat/perturbseq`)
is set-identical to the Tripso split (train = 498,589 / test = 62,325 cells, no overlap).

## Models

| Label | Source | Features per GP |
|---|---|---|
| `Tripso` | `../runs/geneformer_h512_update_emb/seed_{0,1,2}/output_global/embeddings` | **512** |
| `Expimap` | `02.1_benchmarking_repeat/perturbseq/expimap/run_{1,2,3}/run_{1,2,3}/{train,test}_latent.h5ad` | **1** |
| `Spectra` | `02.1_benchmarking_repeat/perturbseq/spectra/run_{1,2,3}/spectra_latent.h5ad` | **1** |

Tripso is the Geneformer-512 arm with trainable gene embeddings. There is no
Geneformer-104M arm here.

Caveat: Tripso enters with 512 features per GP, the baselines with 1. Part of any gap is
dimensionality, not representation quality; and a 1-feature input on a small balanced set
is exactly the regime where an under-converged fit collapses to chance, which is why
`max_iter=2000` and the convergence logging matter.

Top-K ∈ {1,2,3,4,5}. NT is kept as an output class, so top-5 is a 6-class problem.

## Running

```bash
bash job_scripts/submit_gene_f1.sh            # one CPU job per (model, replicate)
bash job_scripts/submit_gene_f1.sh Tripso     # or just one model
python plot_gene_f1.py                        # once the jobs finish
```

`eval_gene_f1.py` skips CSVs that already exist; pass `--overwrite` to force. Run the
evaluation on a **compute node**, not the login node. The submitter pins
`NUMBA_CACHE_DIR` onto lustre — a full NFS home otherwise breaks `import scanpy` on nodes.

## Outputs

```
results/{balance}/{Model}/{rep}/logistic_regression_top_{k}/gene_id_from_{GP}.csv
```

Long format `output_class, metric, value, accuracy`, as elsewhere in the benchmark, but
**keeping** the `macro avg` and `weighted avg` rows. Per-class rows are kept too, so the
`NT` F1 is still available.

```
figures/gene_f1_weighted_{tnfa,tgfb}_{unbalanced,balanced}.{pdf,png}
figures/gene_f1_weighted_..._values.csv
```

Four panels; the y value is `weighted avg` F1. `plot_gene_f1.py` warns if any (model, K)
has fewer than three replicates, since a missing rep silently shrinks the error bar.

## Note for anyone editing the submitter

The `bsub ... /bin/bash -c "<body>"` payload is re-wrapped by LSF in **single** quotes, so
an apostrophe in the body — **including in a comment** — closes the quoting. An odd number
gives a loud syntax error; an **even** number leaves the script valid and silently drops
every line after it, while LSF still reports `Successfully completed` with an empty log.
Check completion by the 180 expected CSVs and the `echo end` sentinel, not by job status.
