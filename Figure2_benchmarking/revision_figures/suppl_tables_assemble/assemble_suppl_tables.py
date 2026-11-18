"""Assemble the supplementary tables into one Excel workbook, one tab per table.

Conventions, applied to every benchmark table:

* The value is the one the figure reports: the mean over seeds (replicates).
* SD is recomputed here from the per-seed values as the SAMPLE SD (ddof=1) -- the same
  convention as the seaborn ``errorbar='sd'`` bars in f1_TGFb/f1_TNFa.pdf. Several source
  CSVs store the population SD (ddof=0, ``np.std``); those stored SDs are replaced, never
  mixed in. A single-run method (every scFM baseline) has SD = NaN (an empty cell), not 0.
* Where the main figure averages over GPs, the table reports each GP separately.
* Every recomputed mean is checked against the value the figure CSV stored; a mismatch
  aborts rather than writing a silently different table.
* Method names go through ``DISPLAY_NAMES`` so one model carries one name in every tab.
* Numbers are rounded to 2 decimal places when written.
* Each tab carries a journal-style caption (no paths). Paths live only in this docstring.

Tables with no source are written as tabs holding only their title, to be filled by hand.

Where each table comes from:

  T1   Jiang LP        per-seed F1 CSVs read by perturbseq/plot_f1.ipynb (the PDFs'
                       source), F1 of the stimulated class from its own GP representation
  T2   Jiang EMD       perturbseq/emd/emd_mixscale_spearman.csv, featured arm set
  T3   Jiang recovery  perturbseq/figures/gene_recovery_summary_RERUN_2509.csv
  T4   Zhu LP          tcells/linear_probing/gp_f1_tcr_values.csv (top-10 / balanced /
                       sklearn / multiclass); class list read from a classification report
  T5   Zhu scGraph     raw scgraph_null_results (zhu_tcr10), models of the _values.csv
  T6   Tahoe nDEGs     10_revisions_tahoe/pseudobulk_deg/deg_*.csv, via
                       gp_signal_vs_benchmark.contrast_stats, at |lfc| > 0.5 AND > 1.0
  T7   Tahoe LP        tahoe_100m/linear_probing/gp_moa_f1_summary_GF_values.csv
  T8   Tahoe scGraph   raw scgraph_null_results (tahoe, results_allgp), MAPK + UPR
  T9   Endom LP        endometrium/linear_probing_fixciliated/gp_f1_per_class_all.csv
                       + gp_f1_summary_values.csv (the figure's class-averaged value)
  T10  Endom scGraph   raw scgraph_null_results (endom), TGFb + WNT_lineage
  T14  Zhu GPs         11.2_zhu_tcells/gpdb_zhu_tcells.csv
  T15  Tahoe GPs       10_revisions_tahoe/gpdb_tahoe.csv
  T16  Tahoe MoA->GP   ``moa_fine_map`` in 10_revisions_tahoe/prepare_gpdb.ipynb

Run with the singlecellatlas env (pandas + openpyxl + anndata; T6 reads the Tahoe h5ad's
var table, backed, to map token ids to gene symbols). See submit_assemble.sh.

    python assemble_suppl_tables.py [--out supplementary_tables.xlsx]
"""

import argparse
import ast
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_ROOT = os.path.dirname(HERE)                       # 02_benchmarking_revision_figures
REPRO_ROOT = os.path.dirname(FIG_ROOT)                 # gplearner_reproducibility
TAHOE_ROOT = os.path.join(REPRO_ROOT, "10_revisions_tahoe")
DEG_DIR = os.path.join(TAHOE_ROOT, "pseudobulk_deg")
ZHU_ROOT = os.path.join(REPRO_ROOT, "11.2_zhu_tcells")

sys.path.insert(0, FIG_ROOT)
from plot_scgraph_bars import DATASETS, EXCLUDE, strip_seed  # noqa: E402

SCGRAPH_METRIC = "Corr-Weighted-Fixed"
SCGRAPH_METRIC_LABEL = "Corr-Weighted"
DECIMALS = 2
TOL = 1e-3          # recomputed vs stored means; per-seed strings are rounded to 4 dp
_SEED_RE = re.compile(r"__seed(\d+)$")

# One name per model across every tab. Keys are the registry / source-CSV spellings.
# Geneformer_native is the gf-12L-95M-i4096 checkpoint, labelled Geneformer-95M on every
# figure axis (plot_scgraph_bars.DISPLAY_LABELS, distribution_metrics.py).
DISPLAY_NAMES = {
    "Tripso_GF_train": "Tripso",
    "tripso": "Tripso",
    "tripso (Geneformer-512)": "Tripso",
    "Geneformer_native": "Geneformer-95M",
    "Geneformer_104M": "Geneformer-104M",
    "Tahoe": "Tahoe-X1",
    "Tahoe_70M": "Tahoe-X1",
    "Expimap": "expiMap",
    "expimap": "expiMap",
    "spectra": "Spectra",
    "mofa": "MOFA+",
    "cnmf": "cNMF",
}

SEEDS_NOTE = ("Tripso, expiMap and Spectra values are mean and standard deviation (SD) over "
              "three independently initialised training runs (seeds).")
SCFM_SEEDS_NOTE = ("Tripso values are mean and SD over three training seeds. The "
                   "single-cell foundation models (scFMs: Geneformer, scGPT, scFoundation, "
                   "STATE, Tahoe-X1) are used zero-shot from a single released pretrained "
                   "checkpoint; with only one set of weights there is nothing to re-seed, so "
                   "each was evaluated once and no SD is reported.")


# ── Helpers ──────────────────────────────────────────────────────────────────

def sd(values):
    """Sample SD (ddof=1); NaN for a single run rather than a misleading 0."""
    v = np.asarray([x for x in values if pd.notna(x)], dtype=float)
    return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan


def parse_seeds(s):
    """'0.1;0.2;0.3' -> [0.1, 0.2, 0.3]. An empty cell is no seeds."""
    if pd.isna(s) or str(s).strip() == "":
        return []
    return [float(x) for x in str(s).split(";")]


def check_close(recomputed, stored, what):
    if pd.isna(stored) and pd.isna(recomputed):
        return
    if not np.isclose(recomputed, stored, atol=TOL, rtol=0):
        raise ValueError(f"{what}: recomputed {recomputed:.6f} != stored {stored:.6f}")


def resd_from_per_seed(df, per_col, mean_col, sd_col):
    """Replace a stored SD by the sample SD of the per-seed string, after checking the
    stored mean against those same per-seed values."""
    df = df.copy()
    for i, r in df.iterrows():
        vals = parse_seeds(r[per_col])
        check_close(np.mean(vals), r[mean_col], f"{mean_col} row {i}")
        df.at[i, sd_col] = sd(vals)
    return df


def display(series):
    return series.map(lambda m: DISPLAY_NAMES.get(m, m))


# ── T1: Jiang linear probing ─────────────────────────────────────────────────

T1_TRIPSO_ROOT = os.path.join(REPRO_ROOT, "02.2_benchmark_gene_emb_ablation",
                              "evaluation_metrics", "geneformer_h512_update_emb")
T1_BASELINE_ROOT = os.path.join(REPRO_ROOT, "02.1_benchmarking_repeat", "perturbseq",
                                "evaluation_metrics")
T1_RUNS = [  # same replicate trees as perturbseq/plot_f1.ipynb
    ("Tripso", ["seed_0", "seed_1", "seed_2"], T1_TRIPSO_ROOT),
    ("expiMap", ["run_1", "run_2", "run_3"], os.path.join(T1_BASELINE_ROOT, "expimap")),
    ("Spectra", ["run_1", "run_2", "run_3"], os.path.join(T1_BASELINE_ROOT, "spectra")),
]


def t1_jiang_lp():
    rows = []
    for gp in ["TGFb", "TNFa"]:
        for model, reps, root in T1_RUNS:
            vals = []
            for rep in reps:
                path = os.path.join(root, rep, "logistic_regression",
                                    f"target_pathway_id_from_{gp}.csv")
                df = pd.read_csv(path)
                v = df.loc[(df["output_class"] == gp) & (df["metric"] == "f1-score"),
                           "value"]
                if len(v) != 1:
                    raise ValueError(f"{path}: expected one F1 row for {gp}, got {len(v)}")
                vals.append(float(v.iloc[0]))
            rows.append({"gene_program": gp,
                         "task": f"{gp} stimulation vs rest",
                         "method": model, "n_seeds": len(vals),
                         "f1_mean": np.mean(vals), "f1_sd": sd(vals)})
    caption = ("Linear probing on the Jiang et al. Perturb-seq screen. A logistic-regression "
               "classifier was trained on each method's representation of the TGFβ or TNFα "
               "gene program to identify cells stimulated with the matching cytokine; the "
               "F1 score of the stimulated class on held-out cells is reported. "
               + SEEDS_NOTE)
    return pd.DataFrame(rows), caption


# ── T2: Jiang EMD vs mixscale ────────────────────────────────────────────────

T2_SRC = os.path.join(FIG_ROOT, "perturbseq", "emd", "emd_mixscale_spearman.csv")
# The featured figure's arm set: FEATURED_TRIPSO + distribution_metrics.BASELINE_MODELS.
T2_MODELS = ["Tripso_GF_train", "Geneformer-95M", "Geneformer-104M", "scGPT", "STATE",
             "Tahoe_70M", "scFoundation"]


def t2_jiang_emd():
    df = pd.read_csv(T2_SRC)
    missing = set(T2_MODELS) - set(df["model"])
    if missing:
        raise ValueError(f"{T2_SRC}: no rows for {sorted(missing)}")
    df = df[df["model"].isin(T2_MODELS)]

    rows = []
    for (gp, model), g in df.groupby(["gp", "model"]):
        n_genes = g["n_genes"].unique()
        if len(n_genes) != 1:
            raise ValueError(f"T2 {gp}/{model}: n_genes differs across seeds {n_genes}")
        rows.append({"gene_program": gp, "model": model, "n_seeds": len(g),
                     "n_perturbed_genes": int(n_genes[0]),
                     "spearman_rho_mean": g["spearman_rho"].mean(),
                     "spearman_rho_sd": sd(g["spearman_rho"])})
    out = pd.DataFrame(rows)
    # Within each GP, the figure's left-to-right order (descending GP-mean rho).
    order = (df.groupby(["model", "seed"])["spearman_rho"].mean()
               .groupby("model").mean().sort_values(ascending=False).index.tolist())
    out["_m"] = out["model"].map({m: i for i, m in enumerate(order)})
    out = out.sort_values(["gene_program", "_m"]).drop(columns="_m")
    out["model"] = display(out["model"])
    caption = ("Agreement between embedding-space perturbation strength and Mixscale scores "
               "on the Jiang et al. Perturb-seq screen. For each perturbed gene, the earth "
               "mover's distance (EMD) between non-targeting control and perturbed cells in "
               "the embedding was averaged over cell lines and correlated (Spearman's ρ) "
               "with the gene's mean Mixscale score, separately for the TGFβ and TNFα "
               "screens; genes with a mean Mixscale score of exactly 1 were excluded. "
               + SCFM_SEEDS_NOTE)
    return out, caption


# ── T3: Jiang GP recovery ────────────────────────────────────────────────────

def t3_jiang_recovery():
    src = os.path.join(FIG_ROOT, "perturbseq", "figures",
                       "gene_recovery_summary_RERUN_2509.csv")
    df = pd.read_csv(src).rename(columns={"std": "sd", "per_run": "correct_per_run"})
    df = resd_from_per_seed(df, "correct_per_run", "mean_correct", "sd")
    df = df[df["task"] != "all"].drop(columns="correct_per_run")
    df = df.rename(columns={"task": "gene_program", "model": "method",
                            "topN": "top_n_genes", "n_runs": "n_seeds",
                            "mean_correct": "n_recovered_mean", "sd": "n_recovered_sd"})
    df["method"] = display(df["method"])
    caption = ("Gene program discovery on the Jiang et al. Perturb-seq screen. For each "
               "method, the number of ground-truth TGFβ or TNFα pathway genes found among "
               "the N top-ranked genes of its learned program. " + SEEDS_NOTE)
    return df, caption


# ── T4: Zhu linear probing ───────────────────────────────────────────────────

T4_GENE_SET = "tcr_paper_top10"


def t4_zhu_lp():
    src = os.path.join(FIG_ROOT, "tcells", "linear_probing", "gp_f1_tcr_values.csv")
    df = resd_from_per_seed(pd.read_csv(src), "f1_per_seed", "f1_mean", "f1_sd")
    expect = {"gene_set": T4_GENE_SET, "balance": "balanced",
              "task": "perturbation_multiclass", "average": "macro avg",
              "classifier": "sklearn"}
    for col, val in expect.items():
        if set(df[col]) != {val}:
            raise ValueError(f"T4: expected {col} == {val!r}, got {sorted(set(df[col]))}")

    # The class list, read from one probe's classification report (same for every method:
    # the balanced cell subsample is shared).
    report = glob.glob(os.path.join(
        ZHU_ROOT, "evaluations", "linear_probing", "gene_sets", T4_GENE_SET, "balanced",
        "*__seed0", "T_tcr-activation", "perturbation_multiclass", "sklearn",
        "classification_report.csv"))[0]
    classes = [c for c in pd.read_csv(report)["output_class"].unique()
               if c not in ("accuracy", "macro avg", "weighted avg")]
    genes = [c for c in classes if c != "NTC"]
    if len(genes) != 10 or "NTC" not in classes:
        raise ValueError(f"T4: unexpected class list {classes}")

    out = pd.DataFrame({
        "method": display(df["method"]),
        "task": "Perturbation identity (multiclass)",
        "perturbed_genes": ", ".join(sorted(genes)),
        "ntc_included": "Yes, subsampled to the median per-gene cell count",
        "n_classes": len(classes),
        "metric": f"Macro-averaged F1 over {len(classes)} classes "
                  f"({len(genes)} perturbed genes + NTC)",
        "n_seeds": df["n_seeds"],
        "f1_mean": df["f1_mean"], "f1_sd": df["f1_sd"],
    })
    caption = ("Linear probing on the Zhu et al. CD4+ T-cell Perturb-seq screen. A "
               "logistic-regression classifier (scikit-learn) was trained on each method's "
               "representation of the TCR-activation gene program to assign stimulated "
               "(8 h) cells to their perturbation: one of the ten TCR-signalling regulators "
               "with the most differentially expressed genes in the published screen, or "
               "non-targeting control (NTC). NTC cells were subsampled to the median "
               f"per-gene cell count to balance the classes (chance level = 1/{len(classes)} "
               f"= {1 / len(classes):.2f}). expiMap and Spectra represent a gene program by a "
               "single latent dimension. " + SEEDS_NOTE)
    return out, caption


# ── T7: Tahoe linear probing ─────────────────────────────────────────────────

def t7_tahoe_lp():
    src = os.path.join(FIG_ROOT, "tahoe_100m", "linear_probing",
                       "gp_moa_f1_summary_GF_values.csv")
    df = resd_from_per_seed(pd.read_csv(src), "f1_per_replicate", "f1_mean", "f1_sd")
    out = pd.DataFrame({
        "gene_program": df["gp_label"], "method": display(df["method"]),
        "n_moa_classes": df["n_classes"], "moa_classes": df["classes"].str.replace(";", ", "),
        "n_seeds": df["n_reps"], "f1_mean": df["f1_mean"], "f1_sd": df["f1_sd"]})
    caption = ("Linear probing on the Tahoe-100M drug screen. A logistic-regression "
               "classifier was trained on each method's representation of the MAPK or UPR "
               "gene program to assign cells to their drug mechanism of action (MoA), with "
               "DMSO-treated control cells as an additional class. The reported F1 is the "
               "mean over the drug MoA classes only: the DMSO class is excluded from the "
               "average because it is the largest and most easily separated class, and "
               "including it would push all methods towards a common high value. "
               + SEEDS_NOTE + " For UPR, Spectra is reported for seed 0 only: Spectra's "
               "factor labelling is not stable across seeds, and no UPR factor was "
               "recovered at seeds 1 and 2.")
    return out, caption


# ── T9: endometrium linear probing ───────────────────────────────────────────

T9_MEAN_LABEL = "Mean over classes"


def t9_endom_lp():
    d = os.path.join(FIG_ROOT, "endometrium", "linear_probing_fixciliated")
    per_class = resd_from_per_seed(pd.read_csv(os.path.join(d, "gp_f1_per_class_all.csv")),
                                   "f1_per_replicate", "f1_mean", "f1_sd")
    summary = resd_from_per_seed(pd.read_csv(os.path.join(d, "gp_f1_summary_values.csv")),
                                 "f1_per_replicate", "f1_mean", "f1_sd")
    per_class = per_class[per_class["gp"] != "WNT_granular"]   # the 8-class cell-type task

    def support(s):                         # test cells per class; identical across seeds
        vals = set(str(s).split(";"))
        if len(vals) != 1:
            raise ValueError(f"T9: support differs across seeds: {s}")
        return int(vals.pop())

    per_class = per_class.assign(n_test_cells=per_class["support_per_replicate"].map(support))
    summary = summary.assign(output_class=T9_MEAN_LABEL)
    out = pd.concat([summary, per_class], ignore_index=True)
    out["_s"] = (out["output_class"] != T9_MEAN_LABEL).astype(int)
    out = out.sort_values(["gp", "_s", "output_class", "method"], kind="stable")
    out = pd.DataFrame({
        "gene_program": out["gp_label"].str.replace(" → ", " → ", regex=False),
        "class": out["output_class"], "method": display(out["method"]),
        "n_test_cells": out["n_test_cells"].astype("Int64"),
        "n_seeds": out["n_reps"], "f1_mean": out["f1_mean"], "f1_sd": out["f1_sd"]})
    caption = ("Linear probing on the Mareckova et al. endometrium atlas. A "
               "logistic-regression classifier was trained on each method's representation "
               "of the TGFβ gene program to classify menstrual-cycle stage (proliferative vs "
               "secretory), and of the WNT gene program to classify epithelial cell type "
               "(ciliated vs secretory). F1 is reported per class and as the mean over the "
               "two classes (shown in the main figure). " + SEEDS_NOTE)
    return out, caption


# ── T5, T8, T10: scGraph ─────────────────────────────────────────────────────

def scgraph_table(dataset_key, gps, values_csv):
    """Per (GP, model) true / null / delta over seeds. The model set is the figure's, read
    from its _values.csv; each GP-averaged figure value is checked against that CSV."""
    cfg = DATASETS[dataset_key]
    stem = cfg.get("stem", dataset_key)
    values = pd.read_csv(values_csv)
    models = values["model"].tolist()

    frames = []
    for gp in gps:
        path = os.path.join(cfg["results_dir"], f"scgraph_null_results_{stem}_{gp}.csv")
        df = pd.read_csv(path)
        df = df[df["metric"] == SCGRAPH_METRIC].copy()
        df["model"] = df["obsm"].map(strip_seed)
        df["seed"] = df["obsm"].str.extract(_SEED_RE, expand=False).fillna("0")
        df = df[~df["model"].isin(EXCLUDE) & df["model"].isin(models)]
        frames.append(df.assign(gp=gp))
    raw = pd.concat(frames, ignore_index=True)
    missing = set(models) - set(raw["model"])
    if missing:
        raise ValueError(f"{dataset_key}: no raw rows for {sorted(missing)}")
    n_null = sorted(raw["n_null"].unique())
    if len(n_null) != 1:
        raise ValueError(f"{dataset_key}: mixed n_null {n_null}")

    # Check against the figure: mean over seeds per GP, then mean over GPs.
    fig_vals = raw.groupby(["model", "gp"])[["true", "delta"]].mean().groupby("model").mean()
    for _, v in values.iterrows():
        for q in ["true", "delta"]:
            check_close(fig_vals.loc[v["model"], q], v[f"{q}_mean"],
                        f"{dataset_key} {v['model']} {q}")

    rows = []
    for (gp, model), g in raw.groupby(["gp", "model"], sort=False):
        row = {"gene_program": gp, "model": model, "metric": SCGRAPH_METRIC_LABEL,
               "n_seeds": len(g)}
        for q, name in [("true", "true"), ("mean_null", "null"), ("delta", "delta")]:
            row[f"{name}_mean"] = g[q].mean()
            row[f"{name}_sd"] = sd(g[q])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_m"] = out["model"].map({m: i for i, m in enumerate(models)})
    out["_g"] = out["gene_program"].map({g: i for i, g in enumerate(gps)})
    out = out.sort_values(["_g", "_m"]).drop(columns=["_m", "_g"])
    out["model"] = display(out["model"])
    return out, int(n_null[0])


def scgraph_caption(dataset, gps_text, classes_text, n_null):
    return (f"scGraph evaluation on {dataset}, for the {gps_text}. scGraph builds a "
            f"consensus graph of distances between {classes_text} in expression space, "
            "using only the gene program's genes, and asks how well the same class-distance "
            "graph computed in each embedding reproduces it (Pearson correlation per class, "
            "averaged over classes). In the Corr-Weighted variant, each pair of classes is "
            "weighted by the inverse of its distance in the reference graph, so that "
            "closely related, harder-to-separate classes count more than classes that are "
            "trivially far apart. true: score against the gene-program reference. null: "
            f"mean score against {n_null} references built from random gene sets matched to "
            "the program in size and expression; the inverse-distance weights are fixed "
            "from the gene-program reference and reused for every random set, so true and "
            "null are scored under identical weights. delta = true − null and measures how "
            "specifically the embedding captures that gene program. " + SCFM_SEEDS_NOTE)


def t5_zhu_scgraph():
    out, n_null = scgraph_table(
        "zhu_tcr10", ["T_tcr-activation"],
        os.path.join(FIG_ROOT, "tcells", "scgraph", "figures",
                     "main_T_tcr-activation_Corr-Weighted-Fixed_values.csv"))
    return out, scgraph_caption("the Zhu et al. CD4+ T-cell Perturb-seq screen",
                                "TCR-activation gene program",
                                "perturbation classes (top ten TCR-signalling regulators)",
                                n_null)


def t8_tahoe_scgraph():
    out, n_null = scgraph_table(
        "tahoe", ["MAPK", "UPR"],
        os.path.join(FIG_ROOT, "tahoe_100m", "scgraph", "figures",
                     "main_MAPK_UPR_Corr-Weighted-Fixed_GF_values.csv"))
    return out, scgraph_caption("the Tahoe-100M drug screen", "MAPK and UPR gene programs",
                                "drug mechanism-of-action classes", n_null)


def t10_endom_scgraph():
    out, n_null = scgraph_table(
        "endom", ["TGFb", "WNT_lineage"],
        os.path.join(FIG_ROOT, "endometrium", "scgraph", "figures",
                     "main_TGFb_WNTlineage_Corr-Weighted-Fixed_values.csv"))
    return out, scgraph_caption("the Mareckova et al. endometrium atlas",
                                "TGFβ (menstrual-cycle stage) and WNT (epithelial lineage) "
                                "gene programs", "cell classes", n_null)


# ── T6: Tahoe nDEGs per MoA ──────────────────────────────────────────────────

T6_LFCS = [0.5, 1.0]
T6_PADJ = 0.05


def t6_tahoe_degs():
    sys.path.insert(0, DEG_DIR)
    import gp_signal_vs_benchmark as gsb  # noqa: E402

    sym = gsb.token_to_symbol()
    gpdb = gsb.load_gpdb()
    rows = []
    for path in sorted(glob.glob(os.path.join(DEG_DIR, "deg_*.csv"))):
        m = gsb._FNAME.match(os.path.basename(path))
        if not m:
            raise ValueError(f"T6: unparseable DEG filename {path}")
        gp, moa = m.group("gp"), m.group("moa").replace("_", " ")
        for lfc in T6_LFCS:
            st = gsb.contrast_stats(path, sym, gpdb[gp], T6_PADJ, lfc)
            rows.append({"lfc_threshold": lfc, "gp": gp, "moa": moa,
                         "n_gp_genes": len(gpdb[gp]),
                         **{k: v for k, v in st.items() if not k.startswith("_")}})
    out = pd.DataFrame(rows)

    # The |lfc| > 0.5 rows must reproduce the committed table.
    committed = pd.read_csv(os.path.join(DEG_DIR, "gp_signal_vs_benchmark_moa.csv"))
    mine = out[out["lfc_threshold"] == 0.5].merge(committed, on=["gp", "moa"],
                                                  suffixes=("", "_c"))
    if len(mine) != len(committed) or (
            (mine["n_deg"] != mine["n_deg_c"]) | (mine["n_gp_deg"] != mine["n_gp_deg_c"])
    ).any():
        raise ValueError("T6: |lfc|>0.5 counts do not reproduce gp_signal_vs_benchmark_moa.csv")

    out = out.sort_values(["lfc_threshold", "gp", "moa"])
    out = out[["lfc_threshold", "gp", "moa", "n_tested", "n_deg", "deg_rate",
               "n_gp_genes", "n_gp_tested", "n_gp_deg"]].rename(columns={
                   "lfc_threshold": "abs_log2fc_threshold", "gp": "gene_program",
                   "n_tested": "n_genes_tested", "n_deg": "n_DEGs",
                   "deg_rate": "fraction_DEGs", "n_gp_genes": "gene_program_size",
                   "n_gp_tested": "n_program_genes_tested",
                   "n_gp_deg": "n_program_DEGs"})
    caption = ("Transcriptional response to each drug mechanism of action (MoA) in the "
               "Tahoe-100M drug screen. Pseudobulk differential expression (DESeq2) of each "
               "MoA against DMSO-treated controls, blocked on cell line. A gene is "
               f"differentially expressed (DEG) at adjusted P < {T6_PADJ} and |log2 fold "
               "change| above the stated threshold (0.5 or 1). DEGs are counted genome-wide "
               "and within the genes of the gene program assigned to that MoA. Because the "
               "pseudobulk design yields many samples, nearly all genes reach adjusted "
               "P < 0.05; the |log2 fold change| > 1 counts are therefore the more "
               "conservative measure of response strength.")
    return out, caption


# ── T14-T16: GP definitions ──────────────────────────────────────────────────

def t14_zhu_gps():
    src = os.path.join(ZHU_ROOT, "gpdb_zhu_tcells.csv")
    return pd.read_csv(src), ("Gene programs used for the Zhu et al. CD4+ T-cell "
                              "benchmark. One column per program; member genes listed "
                              "below.")


def t15_tahoe_gps():
    src = os.path.join(TAHOE_ROOT, "gpdb_tahoe.csv")
    return pd.read_csv(src), ("Gene programs used for the Tahoe-100M benchmark. One "
                              "column per program; member genes listed below.")


def t16_tahoe_moa_gp():
    src = os.path.join(TAHOE_ROOT, "prepare_gpdb.ipynb")
    nb = json.load(open(src))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    hits = [c for c in cells if re.search(r"^moa_fine_map\s*=", c, re.M)]
    if len(hits) != 1:
        raise ValueError(f"{src}: expected one moa_fine_map cell, found {len(hits)}")
    tree = ast.parse(hits[0])
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "moa_fine_map")
    mapping = ast.literal_eval(node.value)
    out = pd.DataFrame({"moa": list(mapping),
                        "gene_program": [g if g else "Not assigned"
                                         for g in mapping.values()]})
    out["_u"] = (out["gene_program"] == "Not assigned").astype(int)
    out = out.sort_values(["_u", "gene_program", "moa"]).drop(columns="_u")
    caption = ("Assignment of Tahoe-100M drug mechanisms of action (MoA) to gene programs. "
               "MoAs without a matching gene program were not used in the benchmark.")
    return out, caption


# ── Registry ─────────────────────────────────────────────────────────────────

TABLES = [
    ("T1", "Jiang benchmark - linear probing", t1_jiang_lp),
    ("T2", "Jiang benchmark - EMD vs Mixscale", t2_jiang_emd),
    ("T3", "Jiang benchmark - GP recovery", t3_jiang_recovery),
    ("T4", "Zhu benchmark - linear probing", t4_zhu_lp),
    ("T5", "Zhu benchmark - scGraph", t5_zhu_scgraph),
    ("T6", "Zheng benchmark - nDEGs per MoA", t6_tahoe_degs),
    ("T7", "Zheng benchmark - linear probing", t7_tahoe_lp),
    ("T8", "Zheng benchmark - scGraph", t8_tahoe_scgraph),
    ("T9", "Mareckova benchmark - linear probing", t9_endom_lp),
    ("T10", "Mareckova benchmark - scGraph", t10_endom_scgraph),
    ("T11", "MNC markers", None),
    ("T12", "Skin atlas number of cells", None),
    ("T13", "PROGENy 200 GP", None),
    ("T14", "Zhu GP", t14_zhu_gps),
    ("T15", "Zheng GP", t15_tahoe_gps),
    ("T16", "Zheng GP to MoA mapping", t16_tahoe_moa_gp),
    ("T17", "MNC samples", None),
    ("T18", "CITEseq antibodies", None),
    ("T19", "CITEseq competition ab", None),
    ("T20", "Hematopoiesis GP", None),
    ("T21", "Flow cytometry GP", None),
    ("T22", "In house xenium panel", None),
]

HEADER_ROWS = 3     # title, caption, blank; the table starts below
NUMBER_FORMAT = "0." + "0" * DECIMALS


def round_floats(df):
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].round(DECIMALS)
    return df


def _format_sheet(ws, df):
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=HEADER_ROWS + 1, column=j).font = Font(bold=True)
        if pd.api.types.is_float_dtype(df[col]):
            for i in range(len(df)):
                ws.cell(row=HEADER_ROWS + 2 + i, column=j).number_format = NUMBER_FORMAT
        width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)])
        ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 8), 60)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "supplementary_tables.xlsx"))
    args = ap.parse_args()

    contents, built = [], {}
    for key, title, fn in TABLES:
        if fn is None:
            print(f"[{key}] {title}: no source, blank tab")
            contents.append({"table": key, "title": title, "description": ""})
            continue
        df, caption = fn()
        df = round_floats(df)
        print(f"[{key}] {title}: {df.shape[0]} rows x {df.shape[1]} cols")
        built[key] = (df, caption)
        contents.append({"table": key, "title": title, "description": caption})

    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        cdf = pd.DataFrame(contents)
        cdf.to_excel(xw, sheet_name="Contents", index=False)
        ws = xw.sheets["Contents"]
        for j, (col, width) in enumerate([("table", 8), ("title", 42),
                                          ("description", 120)], start=1):
            ws.cell(row=1, column=j).font = Font(bold=True)
            ws.column_dimensions[get_column_letter(j)].width = width
        for i in range(len(cdf)):
            ws.cell(row=i + 2, column=3).alignment = Alignment(wrap_text=True,
                                                               vertical="top")

        for key, title, _ in TABLES:
            if key in built:
                df, caption = built[key]
                df.to_excel(xw, sheet_name=key, index=False, startrow=HEADER_ROWS)
                ws = xw.sheets[key]
                ws["A2"] = caption
                _format_sheet(ws, df)
            else:
                ws = xw.book.create_sheet(key)
            ws["A1"] = f"Supplementary Table {key[1:]}: {title}"
            ws["A1"].font = Font(bold=True, size=12)

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
