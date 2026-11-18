# Held-out donors vs random split — endometrium figure panel

Figure rendering of `02.2_benchmark_scFM_endom/split_by_donor/`. That directory builds the
donor-disjoint split, trains Tripso GF-512 on it, scores both arms and plots all three
tasks; this one draws the **two tasks the figure keeps**, at final size, in the shared
Tripso palette.

```bash
bash submit_plot.sh                         # farm22 login node, queue `normal`
bash submit_plot.sh --suffix _fixciliated   # preCiliated counted as Ciliated (see below)
bash submit_plot.sh --no-value-labels       # any extra arg is forwarded to the python script
DRY_RUN=1 bash submit_plot.sh               # print the bsub body and exit
```

The job reads CSVs only — no datasets, no embeddings — and takes seconds, but goes through
`bsub` rather than a login node. It refuses immediately if run from a login node that
cannot see `normal` (the GPU queues are a different LSF cluster) or if its inputs are
missing (it checks the unsuffixed source inputs, also when `--suffix` is passed).

## What the figure shows

Single column (90 mm × 65 mm), two panels:

| panel | classes | probe |
|---|---|---|
| Ciliated vs Secretory | Ciliated, Secretory | logistic regression on the **WNT** program |
| Menstrual stage | Proliferative, Secretory | logistic regression on the **TGFb** program, Mesenchymal cells |

Bars are the mean per-class F1 over model seeds 0/1/2, whiskers ±1 SD, and each seed is
drawn as a dot so three runs are never hidden behind a summary.

Both arms are the **same model** — Tripso GF-512 — trained on two different partitions of
the same data, so both bars are the repo's Tripso navy `#25527c`
(`plot_scgraph_bars.TRIPSO_COLOR`, `gp_f1_summary_core.PALETTE["tripso"]`). The arm is
carried by the fill instead of a second hue:

- **solid** — random 80/10/10 cell-level split (cells of the same donor on both sides)
- **hollow** — held-out donors (the test donors were never seen in training)

That is the encoding `plot_scgraph_bars.bar_style` already uses for the gpMean ablation: a
hollow bar is the same model as the solid bar beside it, drawn subordinate to it. The panel
stays monochrome, so a reader never has to decide whether a second colour means a second
method, and every bar is named on the x axis regardless.

Under each class sit `n train/n test` for both arms, prefixed with the matching filled
(■ random) or hollow (□ held-out) square. They are on the figure rather than only in the
caption because the two arms **do not share a label balance**: a random split puts every
donor on both sides, so its train and test shares match by construction, while the donor
holdout leaves Ciliated with 3,201 train and 113 test cells (3,587 and 154 with
`--suffix _fixciliated`). Without the counts a rare-class F1 gap cannot be told apart from a
support artefact.

Counts of 10,000 or more are written `38.3k`: at 90 mm each class has roughly 18 mm for its
two count lines, and the Mesenchymal stage task runs to five digits on both sides of the
slash. The exact integers are in the `n_train` / `n_test` columns of
`donor_holdout_f1_values.csv`.

The granular 8-class epithelial task (`celltype_id`) that the source arm also scores is not
drawn here. Every number for it is in
`../../../02.2_benchmark_scFM_endom/split_by_donor/figures/summary_long.csv`.

## `--suffix _fixciliated`

The Ciliated vs Secretory label (`ct_broad`) is derived from the granular cell type over the
Glandular / Luminal / Ciliated epithelial cells. In the `_fixciliated` outputs preCiliated
cells count as Ciliated (`CILIATED_CLASSES = (Ciliated, preCiliated)` in
`02.2_benchmark_scFM_endom/eval.py`); in the unsuffixed outputs they are labelled Secretory.
The `_fixciliated` source outputs are produced by
`02.2_benchmark_scFM_endom/job_scripts/submit_fixciliated.sh`, which writes
`split_by_donor/evaluation_metrics_fixciliated/` and `split_by_donor/figures_fixciliated/`
(logistic regression only, no kNN). With `--suffix _fixciliated` this script reads those and
writes `figures_fixciliated/` here.

Test support with the fixed rule: Ciliated 154 / Secretory 4,329 on the donor split, 553 /
4,643 on the random split. The menstrual-stage task (`stage_id`) and the granular task
(`celltype_id`) do not depend on this rule.

## Inputs and outputs

Read (never written):

```
02.2_benchmark_scFM_endom/split_by_donor/
    evaluation_metrics{suffix}/{random_split,donor_split}/seed_{0,1,2}/logistic_regression/
        ct_broad_id_from_WNT.csv
        stage_id_from_TGFb.csv
    figures{suffix}/class_distribution.csv
```

Written:

```
figures{suffix}/donor_holdout_f1.pdf          the figure (vector, fonttype 42)
figures{suffix}/donor_holdout_f1.png          600 dpi
figures{suffix}/donor_holdout_f1_values.csv   per-seed F1, mean, SD, n train, n test, accuracy
logs/plot.{out,err}
```

The F1 comes from the **raw per-seed probe CSVs**, not from the source directory's
`figures/summary_long.csv`, so this figure does not depend on the source arm's own plotting
script having been re-run. A missing seed file is fatal rather than a quietly thinner bar.

The counts come from `class_distribution.csv`, which the source script recomputes from the
embeddings that were actually scored with `eval.py`'s own subset filters reapplied — so each
count is exactly the population behind the matching bar. Two checks guard the join:

1. the per-class counts must agree across seeds (a split is a property of the arm, not the
   training seed), and
2. `support` in each probe CSV must equal the arm's `n_test` for that class.

Either failing prints a `[WARN]` block naming the classes, because it would mean the bars
and the counts under them describe different populations.

## Sizing

Built for **90 mm** wide (`--width 3.54`, inches). Type sizes: panel titles 7 pt, GP
subtitle 5.5 pt, axis label 7 pt, class names 6.5 pt, tick numbers 6 pt, legend 6 pt, the
count lines and bar values 5 pt, the footnote 4.6 pt. All text is vector in the PDF
(`pdf.fonttype = 42`), so it stays selectable and rescalable in Illustrator.

`--width` / `--height` change the canvas without changing the type sizes, which is the
point: at a different width the figure gets roomier or tighter but the text stays legible
at print size. `--no-value-labels` drops the printed mean above each bar if the panel reads
as too busy at final size.
