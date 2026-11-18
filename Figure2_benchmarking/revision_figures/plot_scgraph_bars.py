"""scGraph GP-embedding bar figures: true score + delta over the control.

What the panels show
--------------------
scGraph asks whether a GP embedding preserves the class structure that the GP's own genes
impose in expression space. The reference class graph is built from **GP gene expression**;
the control is ``n_null`` expression-matched **random gene sets** of the same size. So each
(model, GP, metric) has two numbers worth reading, and each figure shows both:

    left panel   bar height = ``true``            score against the true GP reference
    right panel  bar height = ``true - mean_null`` how far that sits above the control

Both panels carry the same methods in the same left-to-right order (set by the left panel,
descending), so a bar can be tracked between them.

Two figures per (dataset, GP, metric)
-------------------------------------
``main_{gp}_{metric}.pdf``
    the single best-performing Tripso arm, plus the scFM baselines -- ONE Tripso bar and the
    zero-shot models it is being compared against, nothing else. "Best" is chosen per
    (dataset, METRIC) -- by mean delta on that metric across the dataset's plotted GPs --
    so each metric ranks the arms on its own scale, while the two GP figures of a metric
    still share one arm and can be read side by side. Random-init and gpMean arms are
    excluded: they are controls/ablations, so they belong beside the other Tripso arms in
    the suppl figure, not among the compared methods. Every metric's winner and the full
    ranking behind it go to ``main_selection_{dataset}.csv``, recording which arm was
    picked and by how much.

``suppl_{gp}_{metric}.pdf``
    Tripso arms only, no scFM baselines: every gene-embedding lookup-table initialisation
    in both freeze arms, plus the gpMean ("tripso mean") ablation -- the one figure the
    gpMean arm appears on, drawn as a HOLLOW bar outlined in the Tripso navy (see
    ``bar_style``). It is scored on jiang and endom only: tahoe and zhu have no
    ``output_base_gpmean`` head, so their suppl figures carry no hollow bar.

Plus one extra pair per dataset
-------------------------------
``main_meanGP_Corr-Weighted-Fixed.pdf`` / ``suppl_meanGP_Corr-Weighted-Fixed.pdf``
    the same two panels averaged across the dataset's plotted GPs, for
    ``Corr-Weighted-Fixed`` only -- the metric whose true and null scores share a footing,
    so it is the one worth collapsing to a single headline number per method. Bars are the
    mean of the per-GP means (seeds averaged within a GP first, so a GP with more seeds
    does not outvote one with fewer) and the dots are the per-GP values, not seeds; the
    legend says so. ``meanGP`` is not a real GP name, so these cannot collide with a
    per-GP file. ``--mean-metric ''`` skips them.

Metrics
-------
``Rank-PCA``, ``Corr-PCA`` and ``Corr-Weighted-Fixed``. Plain ``Corr-Weighted`` is
deliberately NOT plotted: it draws its weights from whichever reference is in play, so its
true and null scores are not on a common footing and its delta is not interpretable.
``Corr-Weighted-Fixed`` pins w_i = 1 / R_GP,i to the true GP reference and reuses it for
every null draw, which is what makes the right panel mean something. See the
``_score_graphs`` note in ``scgraph_null_core.py``.

Source
------
``scgraph_null_results_{dataset}_{gp}.csv`` from each dataset's scGraph directory -- the
only tables that carry ``mean_null``, and therefore the only possible source for the right
panel. Its ``true`` column is the same quantity ``scgraph_results_*.csv`` reports (the null
run scores identical model graphs against an identical true reference). Tripso seeds arrive
as their own ``<model>__seed<n>`` rows and are averaged here.

Two of the four datasets read a *variant* subdirectory rather than the scgraph dir itself
(tahoe: ``results_allgp``; zhu: ``results_nrand100``); endom and jiang read their scgraph dir
directly -- see the per-dataset notes in ``DATASETS``. Jiang is the one with a live toggle:
its scgraph dir is the UNFILTERED null run and ``null_dropmix1/`` beside it drops the
undetected (mixscale == 1) perturbations, which flips the sign of the Corr-Weighted-Fixed
delta; the ``DATASETS["jiang"]`` comment has the numbers. A relative ``--results-dir`` is
resolved inside whatever that entry points at, so ``--results-dir null_dropmix1`` selects the
filtered jiang run without editing anything (and for tahoe, ``--results-dir
../results_nrand100`` reaches the restricted-MoA 4-GP run).

Tahoe is the one dataset whose ``gps`` is *everything scored* -- all 17 -- so its ``meanGP``
pair is an average over the whole GP set rather than a hand-picked subset. That also makes
it the one dataset where the per-GP output is large (17 GPs x 3 metrics x main/suppl).

Embedding dimensionality comes from ``embedding_dims_{dataset}.csv``, written by
``cache_embedding_dims.py``. It is on the x axis because it is a live confounder in this
benchmark (256 to 2048 across methods). A method with no cached dimension degrades to a
bare name rather than a guessed one.

The palette, ``strip_seed``, the EXCLUDE list and the seed-dot convention follow
``02.2_benchmark_scFM/evaluation_metrics/scgraph/plot_combined.py``. One script serves all
datasets so every scGraph figure comes from one implementation.

Environment: any venv with pandas + matplotlib (e.g. state_2026 or lightning2). No
``datasets``, no GPU, no embeddings needed -- that is what the dims cache buys.

Usage:
    python plot_scgraph_bars.py --dataset jiang
    python plot_scgraph_bars.py --dataset endom
    python plot_scgraph_bars.py --dataset tahoe
    python plot_scgraph_bars.py --dataset jiang --order delta
    python plot_scgraph_bars.py --dataset endom --results-dir null_fixedweight
"""

import argparse
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

matplotlib.rcParams["pdf.fonttype"] = 42      # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams.update({"font.size": 13})

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(HERE)

# ── Datasets ─────────────────────────────────────────────────────────────────
# ``gps`` is the plotted subset, not everything scored. The endometrium 3-class ``WNT``
# key is scored but not plotted: a Spearman correlation over a 3-element column can only
# take a handful of discrete values, so every method ties there (every GP method at
# Rank-PCA 0.8333). See the docstring of run_scgraph_endom.py.
DATASETS = {
    # JIANG HAS TWO NULL RUNS AND THIS LINE IS THE TOGGLE between them. Both live under
    # 02.2_benchmark_scFM/evaluation_metrics/scgraph, both are n_null=100 and both include
    # the natively-tokenized Geneformer arm:
    #
    #   the scgraph dir itself  -- UNFILTERED: every perturbation scored   <-- currently on
    #   null_dropmix1/          -- drops perturbations whose mean mixscale_score is exactly
    #                              1.0, i.e. Mixscale's undetected-perturbation default
    #                              rather than a measured effect (TNFa 56 -> 36 label
    #                              classes, TGFb 53 -> 22; NT always kept). The same genes
    #                              are dropped from the EMD-vs-mixscale analysis, see
    #                              perturbseq/emd/plot_emd_vs_mixscale.py.
    #
    # Switch by editing the join below, or without editing anything by passing
    # ``--results-dir null_dropmix1`` / ``--results-dir ..`` (a relative --results-dir is
    # resolved inside whichever directory this entry names).
    #
    # THE CHOICE IS NOT COSMETIC on Corr-Weighted-Fixed, which is the metric the meanGP
    # headline uses. Dropping the undetected perturbations makes the classification task
    # easier for EVERY gene set, the expression-matched random controls included, and the
    # null rises further than the true score does, so the delta falls and can change sign.
    # Measured on Tripso_GF_train (the main-figure arm), mean over TGFb + TNFa:
    #
    #                        true     mean_null    delta
    #   unfiltered          0.5189      0.4999    +0.0190
    #   null_dropmix1       0.5790      0.5812    -0.0022
    #
    # For scale: n_null=50 vs 100 changes the same number by only +0.0035, and including
    # Geneformer_native changes it by exactly 0 -- the filter is the whole effect.
    # (Native Geneformer itself is +0.0294 unfiltered, i.e. above Tripso_GF_train there.)
    # So the two variants tell different stories about whether Tripso beats its null, and
    # a figure should say which one it is.
    #
    # WHICHEVER IS SELECTED WRITES TO THE SAME ``fig_dir``: the figure filenames carry no
    # variant tag, so re-running with the toggle flipped OVERWRITES the other variant's
    # PDFs and main_selection_jiang.csv in place. To keep both, pass a separate --fig-dir
    # (e.g. --fig-dir perturbseq/scgraph/figures_dropmix1). Only the figures are at risk --
    # the per-GP CSVs of both runs are kept in their own directories.
    "jiang": {
        "results_dir": os.path.join(REPRO_ROOT, "02.2_benchmark_scFM",
                                    "evaluation_metrics", "scgraph", ), #"null_dropmix1"),
        "fig_dir": os.path.join(HERE, "perturbseq", "scgraph", "figures"),
        "gps": ["TGFb", "TNFa"],
        "title": "Jiang perturb-seq",
    },
    "endom": {
        "results_dir": os.path.join(REPRO_ROOT, "02.2_benchmark_scFM_endom",
                                    "evaluation_metrics", "scgraph"),
        "fig_dir": os.path.join(HERE, "endometrium", "scgraph", "figures"),
        "gps": ["TGFb", "WNT_lineage"],
        "title": "Endometrium atlas",
    },
    # Tahoe labels by drug (with DMSO_TF as the control class) and batches by cell line, so
    # its bars answer the same question as the other two on a drug screen rather than a
    # perturbation or an atlas. Three structural differences worth knowing when reading the
    # figures:
    #   * ``results_dir`` is ``results_allgp``, not ``results_nrand100``: that is the 17-GP
    #     run from run_scgraph_null_all_tahoe_gp.py, which scores EVERY GP with EVERY drug
    #     mapping to it (the straight inverse of prepare_gpdb.ipynb's moa_fine_map) rather
    #     than 4 GPs under a deliberately restricted MoA set. Two of those 4 GPs are
    #     genuinely different between the runs -- MAPK 6 -> 20 drug labels (gains RAF and
    #     Other MAPK inhibitors), G2M_checkpoint 6 -> 13 (gains Microtubule inhibitors) --
    #     so their figures are NOT comparable with results_nrand100 figures of the same
    #     name. UPR and epigenetic_modification have the same labels in both (their
    #     restricted set is already the whole inverse) and reproduce results_nrand100 to
    #     0.00e+00, which checks that the wider MoA mapping changes nothing else.
    #     ``--results-dir ../results_nrand100`` plots the restricted run.
    #   * the bare ``Tripso`` label here is the TAHOE_global_model run -- a single unseeded
    #     model, NOT a gene-embedding arm. is_grid_candidate() treats it as a candidate, so
    #     it competes with the runs_gene_emb arms for the one main-figure Tripso slot. It is
    #     relabelled on the axis by DISPLAY_LABELS; see there for why.
    #   * runs_gene_emb has no random-init arm and no gpMean head, so the suppl figures
    #     carry no in-figure negative control (no grey, no hollow bar). The right panel's
    #     random-gene-set delta is the control; tahoe's dedicated negative control is the
    #     separate gene_shuffle_analysis (matched / mismatch / shuffle).
    #
    # ``gps`` is all 17, so ``meanGP`` is a genuine all-GP headline rather than an average
    # over a hand-picked three. Order is gpdb_tahoe.csv's column order (== GPS_ALL in
    # run_scgraph_null_all_tahoe_gp.py); it only sets the order figures are written in.
    "tahoe": {
        "results_dir": os.path.join(REPRO_ROOT, "10_revisions_tahoe",
                                    "evaluation_metrics", "scgraph", "results_allgp"),
        "fig_dir": os.path.join(HERE, "tahoe_100m", "scgraph", "figures"),
        "gps": ["dna_repair", "response_to_prostaglandin", "EGFR", "MAPK",
                "G2M_checkpoint", "MTORC1_signaling", "PI3K", "JAK-STAT",
                "glucocorticoid_receptor_pathway", "retinoic_acid", "KRAS", "UPR",
                "Hedgehog", "WNT", "Androgen", "glucose_metabolism_and_transport",
                "epigenetic_modification"],
        "title": "Tahoe drug screen",
    },
    # Zhu CD4+ T-cell Perturb-seq: labels are the perturbed gene (+ NTC), batches are the
    # stimulation state (Rest / Stim8hr).
    #   * ``results_dir`` is ``results_nrand100``, not the scgraph dir itself: the
    #     top-level zhu null CSVs were not made by the unified null engine and carry only
    #     3 metrics -- no ``Corr-Weighted-Fixed``, which is both a plotted metric and
    #     MEAN_METRIC -- and only 5 methods (no Tripso_STATE). The ``null_fixedweight``
    #     diagnostic has the same 4 metrics and 6 methods as results_nrand100 but
    #     n_null=50; results_nrand100 uses n_null=100, matching the other three datasets.
    #   * Both Tripso arms carry seeds 0/1/2, registered as ``Tripso__seed<N>`` /
    #     ``Tripso_STATE__seed<N>`` by run_scgraph_null_zhu.py --tripso-seeds. The scFM
    #     baselines are seed-free, so they keep an n=1 mark; that is a property of the
    #     baselines, not a gap in the run.
    "zhu": {
        "results_dir": os.path.join(REPRO_ROOT, "11.2_zhu_tcells", "evaluations",
                                    "scgraph", "results_nrand100"),
        # ``tcells_biorxiv_genes``, not ``tcells``: this entry scores the perturbation
        # whitelist taken from the BIORXIV preprint (47 genes, hardcoded as
        # GENE_PROGRAMS in run_scgraph_zhu.py). The published paper's curated list is a
        # different run and owns ``tcells`` -- see the ``zhu_tcr10`` entry below.
        "fig_dir": os.path.join(HERE, "tcells_biorxiv_genes", "scgraph", "figures"),
        "gps": ["T_tcr-activation", "CD4-T_TH2_UP", "CD4-T_TH17_UP"],
        "title": "Zhu T-cell perturb-seq",
    },
    # Same dataset, same models, same null engine as ``zhu`` -- the ONE difference is which
    # perturbations become label classes. This entry uses the published paper's curated
    # TCR-activation regulator list, restricted to the 10 with the largest downstream
    # response (n_total_de_genes at Stim8hr; see 11.2_zhu_tcells/gene_sets/README.md).
    # Built by 11.2_zhu_tcells/evaluations/scgraph/submit_scgraph_null_gene_sets.sh.
    #
    #   * ``stem: zhu`` because run_scgraph_null_zhu.py writes DATASET="zhu" into the CSV
    #     names whatever gene set is in play, and the models, their embedding dimensions
    #     and their axis labels are all unchanged. Only the label classes differ.
    #   * ONE GP. The curated gene sets are TCR-activation specific, so CD4-T_TH2_UP and
    #     CD4-T_TH17_UP have no counterpart here. With a single GP the ``meanGP`` pair is
    #     skipped automatically (it would duplicate the per-GP figure).
    #   * 11 label classes (10 genes + NTC) against the biorxiv run's 48, so the scores are
    #     NOT comparable with the ``zhu`` figures of the same metric -- a smaller, cleaner
    #     class set is an easier graph to reproduce. Read the delta over the random-gene-set
    #     null, which is on a common footing, rather than the raw ``true`` score.
    "zhu_tcr10": {
        "stem": "zhu",
        "results_dir": os.path.join(REPRO_ROOT, "11.2_zhu_tcells", "evaluations",
                                    "scgraph", "gene_sets", "tcr_paper_top10"),
        "fig_dir": os.path.join(HERE, "tcells", "scgraph", "figures"),
        "gps": ["T_tcr-activation"],
        "title": "Zhu T-cell perturb-seq (top-10 DE genes)",
    },
}

# Variant entries: a bare ``plot_scgraph_bars.py`` run skips these, so the default "plot
# everything" cannot overwrite a figure that a per-dataset wrapper owns. They are still
# selectable explicitly with ``--dataset``.
#
# ``zhu_tcr10``'s figures are written by ``tcells/plot_scgraph_tcr.py``, which names the
# tripso arm instead of contesting it. With one GP the two would write the same filenames,
# and the contest can pick a different arm per metric (on the biorxiv run it hands Corr-PCA
# to Tripso_STATE and the other two to Tripso), so a stray run here would silently swap the
# model in one of the three panels.
VARIANT_DATASETS = {"zhu_tcr10"}

METRICS = ["Rank-PCA", "Corr-PCA", "Corr-Weighted-Fixed"]
# The one metric that also gets a GP-averaged pair (main_/suppl_meanGP_<metric>.pdf).
MEAN_METRIC = "Corr-Weighted-Fixed"

# scFM baselines, in registry order (the figures sort by value, this is only a filter).
# ``Tahoe`` and ``Tahoe_70M`` are the same model (runs/tahoe_from_tuto) under two labels:
# the zhu runner registers it bare, the other three suffix it. Both are listed so neither
# spelling is silently dropped; no dataset carries both, so this cannot double a bar.
# ``Geneformer_native`` rather than ``Geneformer``: the registry carries both, and only the
# native one is a valid zero-shot Geneformer baseline. The ``Geneformer`` arm was built on
# tripso's GPTokenizer, which takes Geneformer's rank-value encoding and then keeps only the
# tokens that are gpdb-or-HVG genes -- so the model saw a short subsequence with shifted
# ranks and absolute positions and the rest of the transcriptome removed from attention
# (median encoding length 368 vs 2576 on jiang; 199 vs 3165 on zhu). Geneformer's per-gene
# embeddings are contextual, so that changes every embedding, not just the sequence length.
# ``Geneformer_native`` is the SAME checkpoint (gf-12L-95M-i4096) over the native
# full-transcriptome encoding, verified byte-equal to the official Geneformer tokenizer.
# There are TWO native arms, differing only in checkpoint (the tokenization is shared --
# both are V2, vocab 20,275, input 4096, so the rank encodings are byte-identical):
#   Geneformer_native -> gf-12L-95M-i4096,   12L / 512-d  -> axis label "Geneformer-95M"
#   Geneformer_104M   -> Geneformer-V2-104M, 12L / 768-d  -> axis label "Geneformer-104M"
# Both are relabelled on the axis by DISPLAY_LABELS; neither is shown as plain "Geneformer",
# because with two of them that name does not identify a checkpoint.
BASELINES = ["Geneformer_native", "Geneformer_104M", "scGPT", "STATE", "Tahoe_70M",
             "Tahoe", "scFoundation"]

# Atlas obsm that are not GP embeddings. X_scVI is a legitimate learned representation but
# a general-purpose atlas one, so it is not apples-to-apples with a GP embedding; X_umap is
# a 2-D layout. Same list as plot_combined.py.
#
# ``Geneformer`` (the GP-filtered-tokenizer arm, see BASELINES) is dropped here rather than
# merely left out of BASELINES, so it cannot reappear through any other code path. The rows
# are still in the null CSVs if the comparison is ever wanted.
EXCLUDE = ["X_scVI", "X_umap", "Geneformer"]

N_SEEDS_EXPECTED = 3          # arms below this get an explicit n= annotation

# Axis-only renames, keyed by (dataset, registry name). Display only: the dims lookup, the
# colour, is_grid_candidate() and the CSVs all still use the registry name.
#
# tahoe's bare ``Tripso`` is ``TAHOE_global_model/`` -- a wandb artifact from the reference
# TAHOE training, and its **Global** model. It is Geneformer-initialised with frozen word
# embeddings (tripso's freeze_word_embeddings defaults to True), so on the axis it reads as
# an un-seeded member of the Tripso_GF_* grid. It is not one. From the checkpoint
# hyper_parameters: gpTransformerGlobal with a 256-d GP latent behind
# a ReduceDim layer, 5 epochs at lr 1e-3, plus global_loss / lambda_clf_loss; the grid arms
# are gpTransformerBase, latent = hidden_size, 20 epochs at lr 1e-4. The two must never be
# pooled into one arm, and the ``_ref_Global`` suffix is what makes that visible -- the
# ``(256)`` the label already carries comes from the dims cache and only shows the symptom.
DISPLAY_LABELS = {
    ("tahoe", "Tripso"): "Tripso_ref_Global",
    # The two natively-tokenized Geneformer arms (see BASELINES), named on the axis by the
    # pretraining corpus that distinguishes them. The REGISTRY names are deliberately kept
    # -- "Geneformer_native" is the obsm key in the null CSVs, and renaming it would
    # orphan those rows; the dims lookup and the colour key on the registry name too. So
    # this is a display-only rename.
    ("jiang", "Geneformer_native"): "Geneformer-95M",
    ("endom", "Geneformer_native"): "Geneformer-95M",
    ("tahoe", "Geneformer_native"): "Geneformer-95M",
    ("zhu", "Geneformer_native"): "Geneformer-95M",
    ("jiang", "Geneformer_104M"): "Geneformer-104M",
    ("endom", "Geneformer_104M"): "Geneformer-104M",
    ("tahoe", "Geneformer_104M"): "Geneformer-104M",
    ("zhu", "Geneformer_104M"): "Geneformer-104M",
    # The Tripso arms initialised from Geneformer-V2-104M's lookup table (768-d), as opposed
    # to the Tripso_GF_* arms' gf-12L-95M-i4096 (512-d). Named on the axis by checkpoint for
    # the same reason the baselines above are: with two Geneformer initialisations in the
    # grid, "GF" alone does not identify one. NOTE Tripso_GF_frozen / Tripso_GF_train
    # keep their bare names on the axis; they are also the obsm keys in the null CSVs.
    ("jiang", "Tripso_GF104_frozen"): "Tripso_GF104M_frozen",
    ("jiang", "Tripso_GF104_train"): "Tripso_GF104M_train",
    # Tahoe's foundation model, shown by its published name. ``Tahoe_70M`` /
    # ``Tahoe`` are the same model under two registry spellings (see BASELINES); both are
    # display-only renames like every entry above.
    **{(ds, name): "Tahoe-X1"
       for ds in ("jiang", "endom", "tahoe", "zhu") for name in ("Tahoe_70M", "Tahoe")},
}

# Embedding dimensionality on the x-axis labels. Off: the labels are the method name only.
# The dims cache is still read, so setting this to True gives ``name\n(dim)`` labels.
# Display only -- nothing else keys on it.
SHOW_DIMS = False

# Font sizes, chosen for legibility at print size.
FS_XTICK = 11
FS_YTICK = 11
FS_YLABEL = 13
FS_TITLE = 14
FS_LEGEND = 12
FS_SUPTITLE = 15
FS_NOTE = 9            # the n= annotation

# Panel titles, shared with the paired-GP preview.
TITLE_TRUE = "GP gene-expression reference"
TITLE_DELTA = "Δ vs matched random control"

# Palette lifted verbatim from plot_combined.py, where it was checked for lightness band,
# chroma floor and contrast (navy/lightblue failed all three). Its one WARN -- the light
# step at 2.59:1 against the surface -- is discharged the same way here: every bar is named
# on the x axis, so identity is never carried by colour alone. Light surface only; these
# are print figures.
TRIPSO_COLOR = '#25527c'
OTHER_COLOR = "#6BA3DC"
# Tripso arms initialised from a random gene-embedding table = the negative control. Own
# grey so a control never reads as a pretrained-embedding Tripso bar; matches "Random" in
# the gene-embedding ablation figures.
RANDOM_COLOR = "#b0b0b0"
# The gpMean ("tripso mean") ablation: the same checkpoint as Tripso_GF_frozen with the
# per-GP transformer replaced by a masked mean over the GP's gene embeddings. It is a
# Tripso arm, but an architecture ablation rather than another lookup-table init, so it is
# drawn HOLLOW -- no fill, outlined in TRIPSO_COLOR at MEAN_BAR_LW. That encodes exactly
# what it is: the same model as the solid navy bars beside it with the nonlinearity taken
# out, so it reads as a Tripso arm (same hue) that is not another lookup-table init (no
# fill). The hollow bar also keeps the ablation visually subordinate to the arms it
# ablates rather than making it a third colour among them. Suppl figures only -- the mains
# are one Tripso arm + the scFM
# baselines. As everywhere here, the x axis still names every bar, so identity is never
# carried by the bar style alone.
MEAN_BAR_LW = 1.5
DOT_COLOR = "#17325C"         # darker step of TRIPSO_COLOR, as in plot_emd_mixscale_spearman

# The default ``dot_label``, and therefore the marker for "these dots are model seeds".
# Any caller whose dots mean something else overrides it -- the meanGP figures here and in
# the per-dataset wrappers pass "per-GP means".
SEED_DOT_LABEL = "individual seeds"

# SEED dots on top of the bars. Off: only the multi-seed Tripso arms would carry them
# (the scFM baselines are single runs), so they read as clutter belonging to one method
# rather than as a property of the panel. The
# ``n=`` annotation still records how many seeds went into each bar.
#
# This is deliberately scoped to seed dots. The meanGP figures KEEP their dots: there a dot
# is a per-GP mean and every bar has one, so the dots show how much the GPs disagree, which
# is the point of collapsing them. ``build_figure`` decides from ``dot_label``.
SHOW_SEED_DOTS = False

# Error bars = ± 1 sample standard deviation (ddof=1) across a Tripso arm's SEEDS, drawn on
# every Tripso bar with >= 2 seeds. The scFM baselines are single runs, so they have no
# seed spread and get no bar -- the same reason they get no seed dots.
#   per-GP figures   SD over the per-seed rows of that GP.
#   meanGP figures   each seed is first averaged over the GPs (only seeds scored on EVERY
#                    plotted GP), then the SD is taken over those per-seed GP-means -- so
#                    the bar is seed spread, not GP spread; the per-GP dots still show the
#                    latter. See ``average_across_gps``.
SHOW_SD_BARS = True
SD_DDOF = 1
ERR_COLOR = "0.15"
SD_LABEL = "± SD over seeds"

RANDOM_PREFIX = "Tripso_Random"
_SEED_RE = re.compile(r"__seed\d+$")


# ── Model classification ─────────────────────────────────────────────────────

def strip_seed(name):
    """``Tripso_GF_train__seed0`` -> ``Tripso_GF_train``."""
    return _SEED_RE.sub("", str(name))


def seed_of(name):
    """``Tripso_GF_train__seed0`` -> ``"0"``; an unseeded run -> ``""``."""
    m = _SEED_RE.search(str(name))
    return m.group(0)[len("__seed"):] if m else ""


def seed_sd(vals):
    """Sample SD (``SD_DDOF``) of the finite values, or NaN with fewer than two."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=SD_DDOF)) if len(v) >= 2 else np.nan


def is_tripso(name):
    return str(name).startswith("Tripso")


def is_random_arm(name):
    return str(name).startswith(RANDOM_PREFIX)


def is_mean_arm(name):
    """The gpMean nonlinearity ablation ("tripso mean"), e.g. Tripso_GF_frozen_mean."""
    return is_tripso(name) and str(name).endswith("_mean")


def is_star_arm(name):
    """``Tripso_S*`` -- the 256-d state_learned/output_global run.

    A different architecture from the freeze grid with no endometrium twin, so it is
    dropped from both datasets to keep the two suppl figures structurally identical.
    """
    return "*" in str(name)


def is_grid_candidate(name):
    """Eligible to be the dataset's single "best Tripso arm" in the main figures.

    gpMean and random-init arms fail this AND are not appended to the main figures by any
    other route: the mains are one Tripso arm + the scFM baselines. Both arms are on the
    suppl figure, which takes every Tripso arm present.
    """
    return (is_tripso(name) and not is_random_arm(name)
            and not is_mean_arm(name) and not is_star_arm(name))


def bar_style(name):
    """``(facecolor, edgecolor, linewidth)`` for one bar.

    Every arm but gpMean is a solid, unstroked bar; gpMean is hollow with a TRIPSO_COLOR
    outline (see MEAN_BAR_LW). Order matters: the gpMean and random arms are Tripso arms,
    so they have to be matched before the generic Tripso case.
    """
    if is_random_arm(name):
        return RANDOM_COLOR, "none", 0.0
    if is_mean_arm(name):
        return "none", TRIPSO_COLOR, MEAN_BAR_LW
    return (TRIPSO_COLOR if is_tripso(name) else OTHER_COLOR), "none", 0.0


# ── Loading ──────────────────────────────────────────────────────────────────

def load_dims(dataset):
    """{method: n_dims} from the cache, or {} with a warning if it is not there yet."""
    path = os.path.join(HERE, f"embedding_dims_{dataset}.csv")
    if not os.path.isfile(path):
        print(f"  [warn] no {os.path.basename(path)}; run cache_embedding_dims.py "
              f"-- labels will omit the embedding size")
        return {}
    df = pd.read_csv(path, index_col=0)
    return {str(k): int(v) for k, v in df["n_dims"].items()}


def label_for(method, dims, display=None):
    """``Tripso_S_train\\n(2048)`` -- two lines, so a 90-degree rotation stays readable.

    ``display`` renames a method on the axis only; the dims lookup, the colour and the
    grid-candidate contest all still key on the registry name, so nothing but the printed
    string changes.
    """
    d = dims.get(method)
    name = (display or {}).get(method, method)
    return f"{name}\n({d})" if d else str(name)


def load_gp(results_dir, dataset, gp):
    """Tidy per-seed rows for one GP: DataFrame[model, metric, true, mean_null, delta].

    Rows are per-obsm, so a Tripso arm contributes one row per seed; the seed label is
    collapsed into ``model`` and the averaging happens at plot time (the individual seeds
    are still needed for the dots).
    """
    path = os.path.join(results_dir, f"scgraph_null_results_{dataset}_{gp}.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df["model"] = df["obsm"].map(strip_seed)
    df["seed"] = df["obsm"].map(seed_of)     # kept for the across-GP seed SD
    df = df[~df["model"].isin(EXCLUDE)]
    df = df[~df["model"].map(is_star_arm)]
    return df[["model", "metric", "true", "mean_null", "delta", "seed"]]


def load_dataset(results_dir, dataset, gps):
    """{gp: tidy DataFrame} for the plotted GPs, skipping any that is not scored yet."""
    out = {}
    for gp in gps:
        df = load_gp(results_dir, dataset, gp)
        if df is None:
            print(f"  [warn] no null results for {dataset} / {gp} in {results_dir}")
            continue
        n_null = sorted(pd.read_csv(
            os.path.join(results_dir, f"scgraph_null_results_{dataset}_{gp}.csv")
        )["n_null"].unique())
        print(f"  loaded {gp}: {df['model'].nunique()} models, "
              f"{len(df)} rows, n_null={n_null}")
        out[gp] = df
    return out


# ── Averaging across GPs ─────────────────────────────────────────────────────

def average_across_gps(per_gp):
    """One row per (model, metric, GP), each already averaged over that arm's seeds.

    Feeding this to ``build_figure`` makes the bar a mean of per-GP means and the dots the
    per-GP values -- the same two-level convention ``plot_combined.py`` uses for its mean
    row. Averaging the seed rows first matters: otherwise a GP where an arm happens to have
    3 seeds would outvote a GP where it has 1, and the bar would stop being "the mean over
    GPs". Also returns {model: min seeds over GPs} for the n= annotation, so an arm that is
    thin on any GP is still flagged on the averaged figure.

    The rows also carry ``true_sd`` / ``delta_sd`` (repeated on every GP row of a model),
    which ``build_figure`` draws as the error bar: the SD across seeds of each seed's own
    GP-mean. Only seeds present on every GP enter it, so a seed missing one GP cannot pull
    its GP-mean toward the GPs it happens to have.
    """
    frames, seed_frames, seed_counts = [], [], {}
    for gp, df in per_gp.items():
        g = (df.groupby(["model", "metric"], as_index=False)
             .agg(true=("true", "mean"), mean_null=("mean_null", "mean"),
                  delta=("delta", "mean"), n_seeds=("true", "size")))
        g["gp"] = gp
        frames.append(g)
        for model, k in zip(g["model"], g["n_seeds"]):
            seed_counts[model] = min(seed_counts.get(model, k), int(k))
        if "seed" in df.columns:
            seed_frames.append(df.assign(gp=gp))
    out = pd.concat(frames, ignore_index=True)
    cols = ["model", "metric", "true", "mean_null", "delta"]
    if not seed_frames:
        return out[cols], seed_counts

    per_seed = (pd.concat(seed_frames, ignore_index=True)
                .groupby(["model", "metric", "seed"], as_index=False)
                .agg(true=("true", "mean"), delta=("delta", "mean"),
                     n_gp=("gp", "nunique")))
    per_seed = per_seed[per_seed["n_gp"] == len(per_gp)]
    sd = (per_seed.groupby(["model", "metric"], as_index=False)
          .agg(true_sd=("true", seed_sd), delta_sd=("delta", seed_sd)))
    out = out.merge(sd, on=["model", "metric"], how="left")
    return out[cols + ["true_sd", "delta_sd"]], seed_counts


# ── Selection of the main-figure Tripso arm ──────────────────────────────────

def choose_best_tripso(per_gp, dataset, metrics, fig_dir):
    """{metric: best freeze-grid arm}, by mean delta over that metric across the GPs.

    One winner per (dataset, metric) -- not per panel. Each metric ranks the arms on its
    own scale, but the winner is still shared by that metric's GP figures, so the two GP
    panels of a metric show the same arm and can be read side by side. Ties break on the
    mean ``true`` score, then on name, so the choice is deterministic.

    Also returns the full per-metric ranking, written to ``main_selection_<dataset>.csv``
    so a caption can state which arm was picked and by how much.
    """
    rows = []
    for metric in metrics:
        for gp, df in per_gp.items():
            sub = df[(df["metric"] == metric) & df["model"].map(is_grid_candidate)]
            for model, grp in sub.groupby("model"):
                rows.append({"metric": metric, "gp": gp, "model": model,
                             "delta": grp["delta"].mean(), "true": grp["true"].mean(),
                             "n_seeds": len(grp)})
    if not rows:
        raise RuntimeError(
            f"{dataset}: no freeze-grid Tripso arm has results for any of {metrics}; "
            "cannot pick a main-figure arm")

    ranking = (pd.DataFrame(rows).groupby(["metric", "model"])
               .agg(mean_delta=("delta", "mean"), mean_true=("true", "mean"),
                    n_gps=("gp", "nunique"), min_seeds=("n_seeds", "min"))
               .sort_values(["metric", "mean_delta", "mean_true"],
                            ascending=[True, False, False]))

    os.makedirs(fig_dir, exist_ok=True)
    out = os.path.join(fig_dir, f"main_selection_{dataset}.csv")
    ranking.to_csv(out)

    winners = {}
    for metric in metrics:
        if metric not in ranking.index.get_level_values("metric"):
            continue
        best = ranking.xs(metric, level="metric").index[0]
        winners[metric] = best
        r = ranking.loc[(metric, best)]
        print(f"  main-figure Tripso arm | {metric}: {best}  "
              f"(mean delta = {r['mean_delta']:+.4f} over {int(r['n_gps'])} GP(s))")
    print(f"  full per-metric ranking -> {out}")
    return winners, ranking


# ── Plot ─────────────────────────────────────────────────────────────────────

def _panel(ax, models, values, seed_values, styles, labels, ylabel, title,
           zero_line, pad_bottom_extra=False, show_dots=True, errs=None):
    """One bar panel: bar = mean over seeds, jittered dots = the individual seeds.

    ``errs`` is one half-length per bar (NaN = no error bar), drawn as ± that value.

    ``styles`` is one ``bar_style`` triple per model, so a hollow bar (gpMean) and a solid
    one can sit in the same panel. ``ax.bar`` broadcasts ``color``/``edgecolor``/
    ``linewidth`` over the bars, but ONLY under those names -- passing ``facecolor`` a list
    would hand the same list to every Rectangle, so the face has to go through ``color``.

    ``pad_bottom_extra`` reserves room under the lowest point for an ``n=`` annotation
    that will be drawn below a negative bar; without it that label lands on top of the
    rotated x tick labels.
    """
    x = np.arange(len(models))
    # Jitter only, and from a fixed seed, so re-running the script cannot move the dots.
    rng = np.random.default_rng(0)

    ax.bar(x, values, width=0.72, zorder=2,
           color=[s[0] for s in styles],
           edgecolor=[s[1] for s in styles],
           linewidth=[s[2] for s in styles])
    errs = (np.full(len(models), np.nan) if errs is None
            else np.asarray(errs, dtype=float))
    has_err = np.isfinite(errs) & np.isfinite(np.asarray(values, dtype=float))
    if has_err.any():
        ax.errorbar(x[has_err], np.asarray(values, dtype=float)[has_err],
                    yerr=errs[has_err], fmt="none", ecolor=ERR_COLOR, elinewidth=1.0,
                    capsize=3, capthick=1.0, zorder=3.5)
    if show_dots:
        for xi, vals in enumerate(seed_values):
            if len(vals) < 2:
                continue                  # single-run baselines get no dot
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            # White fill, dark rim -- deliberately not a solid dark dot. Most seed dots
            # land ON their own bar, and a dark fill (DOT_COLOR is a dark step of
            # TRIPSO_COLOR) disappears into the navy, leaving only its rim visible; a
            # white fill reads as a disc against the bar and as a ring against the white
            # ground, so the marker looks the same wherever it falls.
            ax.scatter(xi + jitter, vals, s=26, facecolor="white", edgecolor=DOT_COLOR,
                       linewidths=1.0, zorder=4)

    # Headroom so a dot never collides with the top spine or the panel title. With the dots
    # off the replicate values are excluded, so the panel scales to the bars themselves
    # rather than reserving room for markers that are not drawn.
    spread = ([np.asarray(s, dtype=float) for s in seed_values if len(s)]
              if show_dots else [])
    vals_arr = np.asarray(values, dtype=float)
    spread += [vals_arr[has_err] + errs[has_err], vals_arr[has_err] - errs[has_err]]
    finite = [v for v in np.concatenate([vals_arr] + spread)
              if np.isfinite(v)]
    if finite:
        lo, hi = min(finite), max(finite)
        span = max(hi - min(lo, 0.0), 1e-9)
        bottom_pad = (0.20 if pad_bottom_extra else 0.08) * span
        ax.set_ylim(min(lo, 0.0) - (bottom_pad if lo < 0 else 0.0), hi + 0.08 * span)

    if zero_line:
        ax.axhline(0, color="0.35", linewidth=0.9, zorder=3)
    ax.grid(axis="y", color="0.9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.6")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, ha="center", ma="center", fontsize=FS_XTICK)
    ax.set_xlim(-0.7, len(models) - 0.3)
    ax.tick_params(axis="y", labelsize=FS_YTICK, color="0.6")
    ax.set_ylabel(ylabel, fontsize=FS_YLABEL)
    ax.set_title(title, fontsize=FS_TITLE, pad=8)


def _annotate_seed_counts(ax, models, values, seed_values, n_seeds, errs=None):
    """Mark any Tripso arm that is short of N_SEEDS_EXPECTED seeds.

    Endometrium ``Tripso_Tahoe_frozen`` has a single trained seed, so its bar is a single
    run sitting next to 3-seed means. That has to be visible on the figure rather than
    implied by a missing dot.

    The label is pinned to the bar's own tip rather than to the bottom of the axes: on the
    delta panel bars run negative, and an annotation parked at the axis floor reads as
    unattached to any particular bar.
    """
    for xi, model in enumerate(models):
        k = n_seeds[xi]
        v = values[xi]
        if not is_tripso(model) or k >= N_SEEDS_EXPECTED or k == 0 or not np.isfinite(v):
            continue
        below = v < 0
        # Anchor beyond the seed dots, not at the bar tip: the dots cluster around the bar
        # top, so a tip-anchored label lands on top of one.
        dots = np.asarray(seed_values[xi], dtype=float)
        dots = dots[np.isfinite(dots)]
        # ... and beyond the error-bar cap, for the same reason.
        e = errs[xi] if errs is not None and np.isfinite(errs[xi]) else 0.0
        anchor = (min(v - e, dots.min(initial=v)) if below
                  else max(v + e, dots.max(initial=v)))
        ax.annotate(f"n={k}", (xi, anchor), xytext=(0, -11 if below else 4),
                    textcoords="offset points", ha="center",
                    va="top" if below else "bottom", fontsize=FS_NOTE, color="0.25")


def build_figure(df, models, gp, metric, dims, dataset_title, out_path,
                 order_by, show_baseline_key, dot_label=SEED_DOT_LABEL,
                 seed_counts=None, display=None):
    """One two-panel figure for a (GP, metric) and a fixed set of methods.

    ``df`` carries one row per replicate: per-seed rows for a single-GP figure, per-GP
    rows (already averaged over seeds) for the across-GP figure. Either way the bar is
    the mean of those rows and the dots are the rows themselves -- ``dot_label`` names
    which of the two the reader is looking at.

    ``seed_counts`` overrides the n= annotation's source. It has to, on the across-GP
    figure: there the row count is the number of GPs, so counting rows would flag every
    arm as short and hide the arms that genuinely are.

    Whether the dots are drawn follows from what they MEAN, not from the caller: seed dots
    obey ``SHOW_SEED_DOTS`` (False here), while dots that stand for
    anything else -- the meanGP figures' per-GP means -- are always drawn, because there
    they carry the spread across GPs that the figure exists to show.
    """
    show_dots = SHOW_SEED_DOTS or dot_label != SEED_DOT_LABEL

    sub = df[df["metric"] == metric]

    def seeds_of(model, column):
        return sub.loc[sub["model"] == model, column].dropna().to_numpy()

    true_seeds = [seeds_of(m, "true") for m in models]
    delta_seeds = [seeds_of(m, "delta") for m in models]
    n_seeds = ([len(v) for v in true_seeds] if seed_counts is None
               else [seed_counts.get(m, 0) for m in models])

    true_mean = [float(np.mean(v)) if len(v) else np.nan for v in true_seeds]
    delta_mean = [float(np.mean(v)) if len(v) else np.nan for v in delta_seeds]

    # Error bars (see SHOW_SD_BARS): SD over seeds, Tripso arms only. When the rows ARE
    # seeds it is computed here; on the across-GP figure the rows are per-GP means, so the
    # seed SD has to come precomputed from average_across_gps. Rows that are neither get
    # no error bar rather than an SD of the wrong thing.
    def err_of(model, column, rows):
        if not (SHOW_SD_BARS and is_tripso(model)):
            return np.nan
        if dot_label == SEED_DOT_LABEL:
            return seed_sd(rows)
        sd_col = f"{column}_sd"
        if sd_col in sub.columns:
            v = sub.loc[sub["model"] == model, sd_col].dropna()
            return float(v.iloc[0]) if len(v) else np.nan
        return np.nan

    true_err = [err_of(m, "true", v) for m, v in zip(models, true_seeds)]
    delta_err = [err_of(m, "delta", v) for m, v in zip(models, delta_seeds)]

    # One order for both panels, so a bar can be tracked left to right. NaNs sort last.
    key = true_mean if order_by == "true" else delta_mean
    idx = sorted(range(len(models)),
                 key=lambda i: -np.nan_to_num(key[i], nan=-np.inf))
    models = [models[i] for i in idx]
    true_mean = [true_mean[i] for i in idx]
    delta_mean = [delta_mean[i] for i in idx]
    true_seeds = [true_seeds[i] for i in idx]
    delta_seeds = [delta_seeds[i] for i in idx]
    n_seeds = [n_seeds[i] for i in idx]
    true_err = [true_err[i] for i in idx]
    delta_err = [delta_err[i] for i in idx]

    labels = [label_for(m, dims if SHOW_DIMS else {}, display) for m in models]
    styles = [bar_style(m) for m in models]

    # ~0.42 in per bar plus axis furniture; the height leaves room for the rotated
    # two-line labels, which bbox_inches='tight' then trims to fit.
    #
    # The 4.4 in floor is what a panel needs for the panel title (TITLE_TRUE / TITLE_DELTA)
    # to fit over it at FS_TITLE (14 pt). Without it the two panel titles of a 2-bar
    # figure (zhu suppl, 2.34 in) run into each other.
    panel_w = max(0.42 * len(models) + 1.5, 4.4)
    fig, axes = plt.subplots(1, 2, figsize=(panel_w * 2, 4), squeeze=True)

    def annotates_below(vals):
        """True if some short arm's n= label will be drawn under a negative bar."""
        return any(is_tripso(m) and 0 < k < N_SEEDS_EXPECTED
                   and np.isfinite(v) and v < 0
                   for m, k, v in zip(models, n_seeds, vals))

    _panel(axes[0], models, true_mean, true_seeds, styles, labels,
           ylabel=f"{metric}\n(vs true GP reference)",
           title=TITLE_TRUE,
           zero_line=min([v for v in true_mean if not np.isnan(v)], default=0) < 0,
           pad_bottom_extra=annotates_below(true_mean), show_dots=show_dots,
           errs=true_err)
    _panel(axes[1], models, delta_mean, delta_seeds, styles, labels,
           ylabel=f"Δ {metric}\n(true − random gene sets)",
           title=TITLE_DELTA,
           zero_line=True,
           pad_bottom_extra=annotates_below(delta_mean), show_dots=show_dots,
           errs=delta_err)
    _annotate_seed_counts(axes[0], models, true_mean, true_seeds, n_seeds, true_err)
    _annotate_seed_counts(axes[1], models, delta_mean, delta_seeds, n_seeds, delta_err)

    handles = [Patch(facecolor=TRIPSO_COLOR, label="Tripso")]
    if any(is_mean_arm(m) for m in models):
        handles.append(Patch(facecolor="none", edgecolor=TRIPSO_COLOR,
                             linewidth=MEAN_BAR_LW, label="Tripso (gpMean)"))
    if any(is_random_arm(m) for m in models):
        handles.append(Patch(facecolor=RANDOM_COLOR, label="Tripso (random init)"))
    if show_baseline_key and any(not is_tripso(m) for m in models):
        handles.append(Patch(facecolor=OTHER_COLOR, label="scFM baseline"))
    if show_dots:
        handles.append(Line2D([0], [0], marker="o", color="none",
                              markerfacecolor="white", markeredgecolor=DOT_COLOR,
                              markeredgewidth=1.0, markersize=6,
                              label=dot_label))
    if np.isfinite(np.asarray(true_err + delta_err, dtype=float)).any():
        handles.append(Line2D([0], [0], color=ERR_COLOR, linestyle="none", marker="|",
                              markersize=10, markeredgewidth=1.2, label=SD_LABEL))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, fontsize=FS_LEGEND, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"scGraph — {dataset_title} · {gp} · {metric}", fontsize=FS_SUPTITLE,
                 y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"    [ok] {len(models)} bars -> {os.path.basename(out_path)}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+",
                    default=sorted(set(DATASETS) - VARIANT_DATASETS),
                    choices=sorted(DATASETS),
                    help="Default: every dataset except the variant entries "
                         f"({', '.join(sorted(VARIANT_DATASETS))}), whose figures are "
                         "owned by a per-dataset wrapper.")
    ap.add_argument("--results-dir", default=None,
                    help="Override the null-results directory. A relative path is "
                         "resolved inside the dataset's scgraph dir, so "
                         "'--results-dir null_fixedweight' plots the variant run.")
    ap.add_argument("--metrics", nargs="+", default=METRICS)
    ap.add_argument("--gps", nargs="+", default=None,
                    help="Override the plotted GPs (default: the dataset's list).")
    ap.add_argument("--order", choices=["true", "delta"], default="true",
                    help="Which panel sets the shared left-to-right order (default: the "
                         "left/true panel).")
    ap.add_argument("--mean-metric", default=MEAN_METRIC,
                    help="Also emit main_/suppl_meanGP_<metric>.pdf averaged over the "
                         "dataset's GPs, for this metric only. Pass '' to skip.")
    ap.add_argument("--fig-dir", default=None, help="Override the output directory.")
    args = ap.parse_args()

    for dataset in args.dataset:
        cfg = DATASETS[dataset]
        results_dir = cfg["results_dir"]
        if args.results_dir:
            results_dir = (args.results_dir if os.path.isabs(args.results_dir)
                           else os.path.join(cfg["results_dir"], args.results_dir))
        fig_dir = args.fig_dir or cfg["fig_dir"]
        gps = args.gps or cfg["gps"]

        # A variant entry scores the same models on the same dataset, so it reads the same
        # ``scgraph_null_results_<stem>_<gp>.csv`` naming, the same embedding-dims cache and
        # the same DISPLAY_LABELS rows as its parent. Only the results dir, the GP list and
        # the output dir differ. ``stem`` defaults to the key, so a non-variant entry reads
        # its own files.
        stem = cfg.get("stem", dataset)

        print(f"=== {dataset} | {results_dir} ===")
        if stem != dataset:
            print(f"  (reading {stem!r} file/label naming)")
        per_gp = load_dataset(results_dir, stem, gps)
        if not per_gp:
            print(f"  [warn] nothing to plot for {dataset}")
            continue

        dims = load_dims(stem)
        display = {m: n for (ds, m), n in DISPLAY_LABELS.items() if ds == stem}
        if display:
            print(f"  axis relabels (display only): {display}")
        winners, _ = choose_best_tripso(per_gp, dataset, args.metrics, fig_dir)
        os.makedirs(fig_dir, exist_ok=True)

        for gp, df in per_gp.items():
            present = set(df["model"])
            # suppl: Tripso only -- every lookup-table init in both freeze arms, plus the
            # gpMean ablation. Sorted so a missing arm is obvious in the printed list.
            suppl_models = sorted(m for m in present if is_tripso(m))

            for metric in args.metrics:
                if metric not in set(df["metric"]):
                    print(f"  [warn] {gp}: metric {metric!r} not in the results; skipped")
                    continue
                if metric not in winners:
                    print(f"  [warn] {gp}: no Tripso arm ranked on {metric!r}; "
                          "main figure skipped")
                else:
                    # main: this metric's best Tripso arm + the scored scFM baselines.
                    main_models = ([winners[metric]]
                                   + [b for b in BASELINES if b in present])
                    build_figure(df, main_models, gp, metric, dims, cfg["title"],
                                 os.path.join(fig_dir, f"main_{gp}_{metric}.pdf"),
                                 args.order, show_baseline_key=True, display=display)
                build_figure(df, suppl_models, gp, metric, dims, cfg["title"],
                             os.path.join(fig_dir, f"suppl_{gp}_{metric}.pdf"),
                             args.order, show_baseline_key=False, display=display)

        # One extra pair per dataset, averaged over the plotted GPs. Only for
        # MEAN_METRIC: it is the metric whose true and null scores share a footing (the
        # weights are pinned to the true GP reference), so it is the one worth collapsing
        # to a single headline number per method.
        if args.mean_metric and args.mean_metric in args.metrics and len(per_gp) > 1:
            metric = args.mean_metric
            avg, seed_counts = average_across_gps(per_gp)
            avg = avg[avg["metric"] == metric]
            if avg.empty or metric not in winners:
                print(f"  [warn] no across-GP figure for {metric!r} "
                      f"(no rows or no ranked Tripso arm)")
            else:
                present = set(avg["model"])
                stem = "meanGP"     # not a real GP name, so it cannot collide
                # The title says which GPs were collapsed; the filename stays terse.
                # Naming every GP is useful at 2-3 and unreadable at 17, so the list
                # is only spelled out while it fits; the count always is.
                shown = (f"mean of {len(per_gp)} GPs ({', '.join(per_gp)})"
                         if len(per_gp) <= 4 else f"mean of all {len(per_gp)} GPs")
                build_figure(avg, [winners[metric]]
                             + [b for b in BASELINES if b in present],
                             shown, metric, dims, cfg["title"],
                             os.path.join(fig_dir, f"main_{stem}_{metric}.pdf"),
                             args.order, show_baseline_key=True,
                             dot_label="per-GP means", seed_counts=seed_counts,
                             display=display)
                build_figure(avg, sorted(m for m in present if is_tripso(m)),
                             shown, metric, dims, cfg["title"],
                             os.path.join(fig_dir, f"suppl_{stem}_{metric}.pdf"),
                             args.order, show_baseline_key=False,
                             dot_label="per-GP means", seed_counts=seed_counts,
                             display=display)

        print(f"  figures -> {fig_dir}")


if __name__ == "__main__":
    sys.exit(main())
