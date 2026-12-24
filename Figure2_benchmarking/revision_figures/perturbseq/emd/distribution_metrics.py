"""Perturbation-effect distribution metrics (NT vs perturbed).

For each (model, seed, gp, cell_type, perturbed gene) it computes distribution
distances (1-/2-Wasserstein, Linear/Poly MMD) between the perturbed and NT cell
populations in each model's GP-embedding space. The combined ``which == "all"``
records feed ``plot_emd_vs_mixscale.py`` and ``plot_emd_mixscale_spearman.py``.

Models (``MODEL_PATHS``)
------------------------
  * **Tripso freeze grid** -- the same six arms the sibling scGraph benchmark scores
    (``02.2_benchmark_scFM/evaluation_metrics/scgraph/run_scgraph_jiang.py``):
    {GF, T, S} x {frozen, trainable word embeddings}, seeds 0/1/2. ``tripso_gf_train`` is
    geneformer_h512_update_emb; its per-model CSV is reused from an existing
    ``tripso_gf`` CSV rather than recomputed (``REUSE_SOURCES``). ``Tripso_S*``
    (runs/state_learned, output_global) is excluded -- different architecture.
  * **scFM baselines** -- **scGPT -> runs/scgpt_gp**, **STATE -> runs/state_gp** (the
    *native*, expression-aware extractions), **Tahoe_70M** (Tahoe-x1, ``runs/tahoe_from_tuto``,
    expression-aware), **scFoundation**
    (``runs/scfoundation_gp``, gpMean encoder embeddings), and **Geneformer ->
    runs/geneformer_gp** (registry key ``geneformer_native``), plus Geneformer-104M
    (``runs/geneformer_104m``). Labels match the scGraph ones.
  * **Suppl-only Tripso arms** (``SUPPL_RUNS``) -- ``Tripso_Random_frozen`` /
    ``Tripso_Random_train`` (no pretrained gene embeddings, an N(0,1) lookup table) and
    ``Tripso_GF_frozen_mean`` (the gpMean nonlinearity ablation). Together with the freeze
    grid they are exactly the nine bars of
    ``perturbseq/scgraph/figures/suppl_meanGP_Corr-Weighted-Fixed.pdf``. They are
    deliberately absent from ``MODEL_ORDER`` -- see the comment there -- so they do not
    enter the main EMD figures. ``Tripso_Random_train`` has seeds 1/2 only.

Geneformer embeddings use the native full-transcriptome tokenization: ``geneformer_gp`` is
checkpoint gf-12L-95M-i4096 over Geneformer's rank-value encoding of the whole
transcriptome, verified byte-equal to the official Geneformer tokenizer. Restricting the
encoding to gpdb-or-HVG genes (as tripso's GPTokenizer does) would shift ranks and
positions and remove the rest of the transcriptome from attention, and Geneformer's
per-gene embeddings are contextual, so that would change every embedding.

Caveats: raw EMD magnitudes are not
standardised across models (fine for the per-subplot Spearman used by the plot);
train+test are pooled.

Run with the ``tahoe_2026`` venv.
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
from datasets import concatenate_datasets, load_from_disk

from tripso.Metrics.metrics import linear_mmd2, poly_mmd2, wasserstein

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "distribution_metrics_results")  # per-model CSVs
# .../02_benchmarking_revision_figures/perturbseq/emd -> repro root is 3 up.
REPRO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SCFM_ROOT = os.path.join(REPRO_ROOT, "02.2_benchmark_scFM")
GENE_EMB_ABLATION_ROOT = os.path.join(REPRO_ROOT, "02.2_benchmark_gene_emb_ablation")
TOP_K_GENES_PATH = os.path.join(
    REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq", "top_k_genes.pkl"
)
# 02.2_benchmark_scFM EMD results dir with per-model geneformer / tahoe_70b CSVs. No
# REUSE_SOURCES entry currently points here.
ORIG_RESULTS_DIR = os.path.join(
    SCFM_ROOT, "evaluation_metrics", "wasserstein", "distribution_metrics_results"
)

# --------------------------------------------------------------------------------------
# Model registry / styling
# --------------------------------------------------------------------------------------
TRIPSO_SEEDS = [0, 1, 2]
SPLITS = ["train_set", "test_set"]  # pooled to raise per-group cell counts

# --- Tripso freeze grid ---------------------------------------------------------------
# The Tripso arms scored here are exactly those of the sibling scGraph benchmark
# (``02.2_benchmark_scFM/evaluation_metrics/scgraph/run_scgraph_jiang.py``, FREEZE_GRID):
# every gene-embedding initialisation trained at full-dim Base (gp_latent_size ==
# hidden_size) twice -- once with the pretrained word embeddings FROZEN (run dir
# ``runs/{emb}_h{hidden}``) and once TRAINABLE (``runs/{emb}_h{hidden}_update_emb``) --
# for seeds 0/1/2. Display labels are copied verbatim from that script so the EMD and
# scGraph results can be read side by side.
#
# ``Tripso_S*`` (``runs/state_learned``, output_global, 256-d) is deliberately NOT
# included: it is a different architecture kept in the scGraph run only as a reference row.
FREEZE_GRID = {
    "Tripso_GF": "geneformer_h512",
    "Tripso_T": "tahoe_70m_h512",
    "Tripso_S": "state_learned_h2048",
}

# emb_name (per-model CSV key) -> (display label, run dir under the ablation runs/)
TRIPSO_RUNS = {}
for _label, _run in FREEZE_GRID.items():
    TRIPSO_RUNS[f"{_label.lower()}_frozen"] = (f"{_label}_frozen", _run)
    TRIPSO_RUNS[f"{_label.lower()}_train"] = (f"{_label}_train", f"{_run}_update_emb")

# --- Suppl-only Tripso arms (controls / ablations) -------------------------------------
# The three Tripso arms the sibling scGraph *suppl* figure carries beyond the freeze grid
# (see ``02_benchmarking_revision_figures/perturbseq/scgraph/figures/
# suppl_meanGP_Corr-Weighted-Fixed.pdf``, whose nine bars are exactly TRIPSO_MODELS +
# SUPPL_MODELS). They are registered here so the EMD benchmark can plot the same nine arms,
# but they are DELIBERATELY KEPT OUT OF ``MODEL_ORDER``: they are a negative control and an
# architecture ablation, not candidate models, and the main
# ``emd_mixscale_spearman{,_gpmean,_gpmean_featured}`` figures rank candidates. The sibling
# ``plot_emd_mixscale_spearman.py`` restricts those figures to ``MODEL_ORDER`` and reads
# ``SUPPL_MODELS`` only for the tripso-only suppl figure, so adding an arm here cannot move
# a bar or a ranking in them. ``plot_emd_vs_mixscale.py`` pins its own
# MODEL_ORDER and is unaffected either way.
#
# emb_name -> (display label, run dir under the ablation runs/, output subdir)
SUPPL_RUNS = {
    # No pretrained gene embeddings at all, just an N(0,1) lookup table
    # (gene_embeddings/tripso/random_s{seed}.pt, one draw per seed). Frozen = the
    # architecture never sees a learned gene representation; trainable = it has to learn one
    # from the GP training signal alone. NOTE: the trainable arm has seeds 1/2 only (there
    # is no seed 0), which is why the scGraph suppl figure marks it n=2.
    "tripso_random_frozen": ("Tripso_Random_frozen", "random_h512", "output_base"),
    "tripso_random_train": ("Tripso_Random_train", "random_h512_update_emb",
                            "output_base"),
    # Nonlinearity ablation: the SAME geneformer_h512 checkpoint as
    # Tripso_GF_frozen, but each per-GP transformer is replaced by a masked mean over the
    # GP's gene embeddings (gpMeanEval / TripsoMeanWrapper). The GP loss is detached from
    # the gene encoder, so the pooled gene embeddings are bit-identical to the ones the
    # transformer sees -- the aggregator is the only difference, and both arms are 512-d.
    "tripso_gf_frozen_mean": ("Tripso_GF_frozen_mean", "geneformer_h512",
                              "output_base_gpmean"),
}

# Baseline display names are aligned with run_scgraph_jiang.py's MODEL_PATHS keys, so both
# benchmarks label the same model identically ("Tahoe (tuto)" -> "Tahoe_70M").
DISPLAY_NAMES = {
    **{emb: label for emb, (label, _) in TRIPSO_RUNS.items()},
    **{emb: label for emb, (label, _, _) in SUPPL_RUNS.items()},
    # Two native-tokenization Geneformer checkpoints, named by pretraining corpus. Both
    # are V2 (vocab 20,275, input 4096), so they share the rank encoding exactly and
    # differ only in weights -- which is what makes the pair a clean checkpoint test.
    "geneformer_native": "Geneformer-95M",    # gf-12L-95M-i4096, 512-d, runs/geneformer_gp
    "geneformer_104m": "Geneformer-104M",     # Geneformer-V2-104M, 768-d, runs/geneformer_104m
    "scgpt": "scGPT",
    "state": "STATE",
    "tahoe_from_tuto": "Tahoe_70M",  # expression-aware Tahoe-x1 (native)
    "scfoundation": "scFoundation",
}

TRIPSO_MODELS = [label for label, _ in TRIPSO_RUNS.values()]
BASELINE_MODELS = ["Geneformer-95M", "Geneformer-104M", "scGPT", "STATE", "Tahoe_70M",
                   "scFoundation"]
MODEL_ORDER = TRIPSO_MODELS + BASELINE_MODELS

SUPPL_MODELS = [label for label, _, _ in SUPPL_RUNS.values()]
# The nine Tripso arms of the scGraph suppl figure, in registry order.
SUPPL_MODEL_ORDER = TRIPSO_MODELS + SUPPL_MODELS


def _tripso_paths(variant_dir, output_sub="output_base"):
    """Embedding split paths (train + test) for each Tripso seed.

    ``output_sub`` is the head the embeddings were written under: ``output_base`` for the
    freeze grid, ``output_base_gpmean`` for the gpMean ablation. A seed with no embeddings
    on disk is reported and skipped by ``compute_records``, so the trainable random arm's
    missing seed 0 needs no special case here.
    """
    return {
        seed: [
            os.path.join(
                GENE_EMB_ABLATION_ROOT, "runs", variant_dir, f"seed_{seed}",
                output_sub, "embeddings", split,
            )
            for split in SPLITS
        ]
        for seed in TRIPSO_SEEDS
    }


def _scfm_paths(model_dir):
    """Embedding split paths (train + test) for an scFM baseline (seed 0 only)."""
    return {
        0: [os.path.join(SCFM_ROOT, "runs", model_dir, "embeddings", split)
            for split in SPLITS],
    }


# emb_name -> {seed: [split paths]}. The scFM baselines map to their native,
# expression-aware extractions.
MODEL_PATHS = {
    **{emb: _tripso_paths(run) for emb, (_, run) in TRIPSO_RUNS.items()},
    # The suppl-only control / ablation arms (see SUPPL_RUNS). Registered so they can be
    # computed and combined; kept out of MODEL_ORDER so they cannot enter the main
    # figures.
    **{emb: _tripso_paths(run, sub) for emb, (_, run, sub) in SUPPL_RUNS.items()},
    # Native full-transcriptome tokenization, not the GP-filtered _scfm_paths("geneformer").
    "geneformer_native": _scfm_paths("geneformer_gp"),
    "geneformer_104m": _scfm_paths("geneformer_104m"),
    "scgpt": _scfm_paths("scgpt_gp"),   # native, expression-aware
    "state": _scfm_paths("state_gp"),   # native, expression-aware
    "tahoe_from_tuto": _scfm_paths("tahoe_from_tuto"),  # native, expression-aware
    "scfoundation": _scfm_paths("scfoundation_gp"),     # gpMean encoder embeddings
}

# Per-model CSVs reused rather than recomputed, as
#   new emb_name -> (source dir, source emb_name).
# ``tripso_gf_train`` (geneformer_h512_update_emb, all 3 seeds) is read from the CSV
# keyed ``tripso_gf`` and labelled "Tripso", which holds the same run -- the copy only
# re-keys and relabels it.
# (``distribution_metrics_tripso_state.csv``, seed 0 only, is not a MODEL_PATHS key and
# is ignored; ``tripso_s_train`` covers that model.)
REUSE_SOURCES = {
    # The Geneformer baseline is geneformer_native (runs/geneformer_gp), computed like
    # any other model rather than reused.
    "tripso_gf_train": (RESULTS_DIR, "tripso_gf"),
}

# Models actually recomputed here (the rest are reused CSVs).
COMPUTE_MODELS = [m for m in MODEL_PATHS if m not in REUSE_SOURCES]

# --------------------------------------------------------------------------------------
# Evaluation config
# --------------------------------------------------------------------------------------
PATHWAYS = ["TNFa", "TGFb"]
NT_LABEL = "NT"
MIN_CELLS = 20
OBS_COLS = ["cell_type", "gene", "target_pathway"]
METRICS = ["1-Wasserstein", "2-Wasserstein", "Linear_MMD", "Poly_MMD"]
WASSERSTEIN_METHOD = "exact"
SINKHORN_REG = 1e-4
DOWNSAMPLE_SEED = 0


def _method_tag():
    if WASSERSTEIN_METHOD == "sinkhorn":
        return f"sinkhorn_reg{SINKHORN_REG:g}"
    return ""  # exact solver -> untagged file names (matches the reused CSVs)


def _tag_suffix():
    tag = _method_tag()
    return f"_{tag}" if tag else ""


def _compute_distribution_distances(pred, true, method, reg):
    """Same metrics/order as tripso's compute_distribution_distances, threading reg."""
    min_size = min(pred.shape[0], true.shape[0])
    w1 = wasserstein(pred, true, method=method, reg=reg, power=1)
    w2 = wasserstein(pred, true, method=method, reg=reg, power=2)
    mmd_linear = linear_mmd2(pred[:min_size], true[:min_size]).item()
    mmd_poly = poly_mmd2(pred[:min_size], true[:min_size]).item()
    return dict(zip(METRICS, [w1, w2, mmd_linear, mmd_poly]))


def _top1_genes():
    with open(TOP_K_GENES_PATH, "rb") as fh:
        top_k = pickle.load(fh)
    return {gp: [g for g in top_k[f"{gp}_top_1"] if g != NT_LABEL][0] for gp in PATHWAYS}


def distribution_distances(pert, nt):
    print("pert shape", pert.shape, "nt shape", nt.shape)
    if nt.shape[0] > 3 * pert.shape[0]:
        rng = np.random.default_rng(DOWNSAMPLE_SEED)
        nt = nt[rng.choice(nt.shape[0], size=3 * pert.shape[0], replace=False)]
        print("downsampled nt shape", nt.shape)
    pred = torch.as_tensor(np.asarray(pert), dtype=torch.float32)
    true = torch.as_tensor(np.asarray(nt), dtype=torch.float32)
    return _compute_distribution_distances(
        pred, true, method=WASSERSTEIN_METHOD, reg=SINKHORN_REG
    )


def compute_records(emb_names):
    top1 = _top1_genes()
    print(f"Largest-effect (top-1 by mixscale) genes: {top1}")
    records, n_dropped = [], 0
    for emb_name in emb_names:
        seed_paths = MODEL_PATHS[emb_name]
        display = DISPLAY_NAMES[emb_name]
        for seed, split_paths in seed_paths.items():
            existing = [p for p in split_paths if os.path.isdir(p)]
            for p in [p for p in split_paths if not os.path.isdir(p)]:
                print(f"  [skip] missing embeddings split: {p}")
            if not existing:
                print(f"  [skip] no embedding splits for {display} seed {seed}")
                continue
            print(f"[{display} | seed {seed}] loading {len(existing)} split(s): "
                  + ", ".join(os.path.basename(p) for p in existing))
            parts = [load_from_disk(p) for p in existing]
            ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
            print(f"  pooled {ds.num_rows} cells across splits")
            obs = ds.select_columns(OBS_COLS).to_pandas()

            for gp in PATHWAYS:
                X = np.asarray(ds[gp], dtype=np.float64)
                pathway_mask = (obs["target_pathway"] == gp).to_numpy()
                nt_mask = pathway_mask & (obs["gene"] == NT_LABEL).to_numpy()
                if nt_mask.sum() == 0:
                    nt_mask = (obs["gene"] == NT_LABEL).to_numpy()
                    print(f"    [{gp}] no pathway-matched NT; using all NT cells")

                gene_arr = obs["gene"].to_numpy()
                for cell_type in obs["cell_type"].unique():
                    ct_mask = (obs["cell_type"] == cell_type).to_numpy()
                    nt = X[nt_mask & ct_mask]

                    perturbed_sets = [
                        ("top_gene", top1[gp],
                         X[pathway_mask & ct_mask & (gene_arr == top1[gp])]),
                    ]
                    for g in [g for g in np.unique(gene_arr[pathway_mask]) if g != NT_LABEL]:
                        perturbed_sets.append(
                            ("all", g, X[pathway_mask & ct_mask & (gene_arr == g)])
                        )

                    for which, gene, pert in perturbed_sets:
                        if len(nt) < MIN_CELLS or len(pert) < MIN_CELLS:
                            n_dropped += 1
                            continue
                        dists = distribution_distances(pert, nt)
                        records.append({
                            "emb_name": emb_name, "model": display, "seed": seed,
                            "gp": gp, "cell_type": cell_type, "gene": gene,
                            "which": which, "wasserstein_method": WASSERSTEIN_METHOD,
                            "reg": (SINKHORN_REG if WASSERSTEIN_METHOD == "sinkhorn"
                                    else np.nan),
                            **{m: dists[m] for m in METRICS},
                        })
    print(f"Computed {len(records)} values; dropped {n_dropped} groups "
          f"below MIN_CELLS={MIN_CELLS}")
    return pd.DataFrame(records)


def run_compute(emb_names):
    """Compute records for the given models and write per-model CSVs."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = compute_records(emb_names)
    if df.empty:
        raise RuntimeError(f"No records computed for {emb_names} -- check paths.")
    suffix = _tag_suffix()
    for emb_name, sub in df.groupby("emb_name"):
        out = os.path.join(RESULTS_DIR, f"distribution_metrics_{emb_name}{suffix}.csv")
        sub.to_csv(out, index=False)
        print(f"Wrote {out}")


def _ensure_reused_csvs(suffix):
    """Materialise the reused per-model CSVs, re-keyed and relabelled to this registry."""
    for emb_name, (src_dir, src_key) in REUSE_SOURCES.items():
        dst = os.path.join(RESULTS_DIR, f"distribution_metrics_{emb_name}{suffix}.csv")
        if os.path.isfile(dst):
            continue
        src = os.path.join(src_dir, f"distribution_metrics_{src_key}{suffix}.csv")
        if not os.path.isfile(src):
            print(f"  [warn] reusable CSV not found: {src}")
            continue
        sub = pd.read_csv(src)
        sub["emb_name"] = emb_name
        sub["model"] = DISPLAY_NAMES[emb_name]
        sub.to_csv(dst, index=False)
        print(f"Reused {src} -> {dst} (relabelled {DISPLAY_NAMES[emb_name]})")


def run_plot():
    """Combine per-model CSVs into the single combined CSV read by the plot script."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = _tag_suffix()
    _ensure_reused_csvs(suffix)

    csvs = sorted(
        p for p in (os.path.join(RESULTS_DIR, f"distribution_metrics_{m}{suffix}.csv")
                    for m in MODEL_PATHS)
        if os.path.isfile(p)
    )
    if not csvs:
        raise RuntimeError(f"No per-model CSVs in {RESULTS_DIR}; run compute first.")
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    # Some per-model CSVs bake in their display label ("Tripso", "Tahoe (tuto)"); the
    # registry is the single source of truth, so re-derive the column from emb_name.
    df["model"] = df["emb_name"].map(DISPLAY_NAMES).fillna(df["model"])

    combined = os.path.join(HERE, f"distribution_metrics_nt_vs_perturbed{suffix}.csv")
    df.to_csv(combined, index=False)
    print(f"Combined {len(csvs)} CSVs -> {combined}")
    print("Models present:", sorted(df["model"].unique()))


def main():
    global WASSERSTEIN_METHOD, SINKHORN_REG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=COMPUTE_MODELS,
                        help="Compute distribution metrics for a single model "
                             "(one CPU job per model).")
    parser.add_argument("--plot", action="store_true",
                        help="Combine per-model CSVs (copying the reused baseline CSVs) "
                             "into the combined CSV read by plot_emd_vs_mixscale.py.")
    parser.add_argument("--method", choices=["exact", "sinkhorn"],
                        default=WASSERSTEIN_METHOD)
    parser.add_argument("--reg", type=float, default=SINKHORN_REG)
    args = parser.parse_args()

    WASSERSTEIN_METHOD = args.method
    SINKHORN_REG = args.reg
    print(f"Wasserstein method: {WASSERSTEIN_METHOD}"
          + (f" (reg={SINKHORN_REG:g})" if WASSERSTEIN_METHOD == "sinkhorn" else ""))

    if args.plot:
        run_plot()
    elif args.model_name:
        run_compute([args.model_name])
    else:
        run_compute(COMPUTE_MODELS)
        run_plot()


if __name__ == "__main__":
    main()
