"""Random-transcriptome-reference null for the scGraph GP benchmark (shared engine).

Every model's GP-embedding class graph is kept FIXED -- exactly as in scgraph_core. What
changes is only the *reference*: instead of scoring each embedding against the one true
GP reference graph, we also score it against 100 expression-matched RANDOM gene sets of
the same size, and report how far the true score sits above that null (delta + percentile).

The reference graphs -- true and random -- are built by the UNCHANGED
``scgraph_core.scGraph.process_batches`` / ``calculate_consensus`` (same preprocessing,
same n_comps, same per-batch averaging). The only new machinery here is:
  1. ``full_dataset_gene_means`` -- per-gene mean expression over the FULL dataset, for bins;
  2. ``sample_matched_gene_sets`` -- scanpy ``score_genes``-style expression-matched sampling;
  3. ``run_null`` -- rebuild the reference per gene set and re-correlate the fixed model graphs.

A dataset wrapper (``run_scgraph_null_<dataset>.py``) supplies a scGraph object with
``preprocess()`` already called (X normalised, ``ignore_celltype`` resolved), the obsm list,
the true GP genes, and the gene-mean Series. Corr-Weighted is the PRIMARY metric; Rank-PCA
and Corr-PCA are carried as supplementary sensitivity analyses.

The three per-column statistics mirror ``scgraph_core`` exactly (Spearman = Rank-PCA,
Pearson = Corr-PCA, inverse-distance-weighted Pearson = Corr-Weighted) but the weighted
Pearson is hardened to return NaN instead of dividing by zero when a label co-occurs with
too few others -- one degenerate label must not abort a 100-reference sweep.

A fourth, diagnostic column ``Corr-Weighted-Fixed`` is scored alongside them. Corr-Weighted
draws its weights from whichever reference is in play, so true and null are not compared on
a common footing; the fixed variant pins w_i = 1 / R_GP,i to the true GP reference and
reuses it for every null. Comparing the two isolates how much of a true-vs-null gap is
weighting rather than GP specificity. See ``_score_graphs``.
"""

import glob
import os
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from scgraph_core import scGraph

# Corr-Weighted first: it is the primary metric everywhere downstream.
# Corr-Weighted-Fixed is the diagnostic twin of Corr-Weighted -- see _score_graphs.
METRIC_COLS = ["Corr-Weighted", "Corr-Weighted-Fixed", "Rank-PCA", "Corr-PCA"]
PRIMARY = "Corr-Weighted"
_SEED_RE = re.compile(r"__seed\d+$")


def strip_seed(obsm):
    """`Tripso_GF__seed2` -> `Tripso_GF`; leaves un-seeded names unchanged."""
    return _SEED_RE.sub("", str(obsm))


# ======================================================================================
# Expression-matched control-gene sampling (scanpy score_genes style)
# ======================================================================================
def full_dataset_gene_means(h5ad_path, gene_symbol_col=None, log_norm=True,
                            chunk=200_000, subsample=None, cache_path=None, seed=0):
    """Per-gene mean expression over the FULL dataset (all cells), for the expression bins.

    ``log_norm=True`` normalises each cell to 1e4 counts and log1p-transforms per chunk
    before averaging (raw-count h5ads: Tahoe/Jiang/Zhu), matching ``scgraph_core.preprocess``.
    ``log_norm=False`` averages ``.X`` as stored (already log1p, e.g. endometrium). The
    result is indexed by gene symbol (``var[gene_symbol_col]`` if given, else ``var_names``)
    and cached to ``cache_path`` so the (heavy) full-matrix pass runs once per dataset.
    """
    if cache_path and os.path.isfile(cache_path):
        s = pd.read_csv(cache_path, index_col=0).iloc[:, 0]
        s.index = s.index.astype(str)
        print(f"[means] loaded cached gene means: {cache_path} ({len(s)} genes)")
        return s

    a = ad.read_h5ad(h5ad_path, backed="r")
    n = a.n_obs
    idx = np.arange(n)
    if subsample and subsample < n:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=subsample, replace=False))
        print(f"[means] subsampling {subsample}/{n} cells for gene-mean bins")

    genes = (a.var[gene_symbol_col].astype(str).to_numpy()
             if (gene_symbol_col and gene_symbol_col in a.var.columns)
             else a.var_names.astype(str).to_numpy())

    gsum = np.zeros(a.n_vars, dtype=np.float64)
    ncell = 0
    for start in range(0, idx.size, chunk):
        sel = idx[start:start + chunk]
        Xc = a.X[sel]
        if issparse(Xc):
            Xc = Xc.tocsr().astype(np.float64)
            if log_norm:
                rs = np.asarray(Xc.sum(1)).ravel()
                rs[rs == 0] = 1.0
                Xc = Xc.multiply((1e4 / rs)[:, None]).tocsr()
                np.log1p(Xc.data, out=Xc.data)
            gsum += np.asarray(Xc.sum(0)).ravel()
        else:
            Xc = np.asarray(Xc, dtype=np.float64)
            if log_norm:
                rs = Xc.sum(1)
                rs[rs == 0] = 1.0
                Xc = np.log1p(Xc * (1e4 / rs)[:, None])
            gsum += Xc.sum(0)
        ncell += sel.size
        print(f"[means] {ncell}/{idx.size} cells processed", end="\r")

    means = pd.Series(gsum / max(ncell, 1), index=genes)
    means = means.groupby(level=0).mean()          # collapse any duplicate symbols
    print(f"\n[means] computed mean expression for {len(means)} genes over {ncell} cells")
    if cache_path:
        means.to_frame("mean").to_csv(cache_path)
        print(f"[means] cached -> {cache_path}")
    return means


def sample_matched_gene_sets(gp_genes, gene_means, n_sets=100, n_bins=25, seed=0):
    """``n_sets`` expression-matched random gene sets, |set| == |GP genes|, paired.

    Bins every gene by rank of its mean expression into ``n_bins`` groups (scanpy
    ``score_genes``: ``rank(method='min') // n_items``). For each true GP gene, a
    replacement is drawn from the SAME bin's pool with the true GP genes excluded, so each
    random set reproduces the GP's per-bin expression composition. One ``seed`` -> identical
    sets returned to every model and every Tripso seed (paired comparison).

    Returns ``(true_genes_present, [random_set, ...])``.
    """
    means = gene_means[~gene_means.index.duplicated()].dropna()
    universe = pd.Index(means.index.astype(str))
    true = [g for g in pd.unique(pd.Series(gp_genes).astype(str)) if g in universe]
    if len(true) < 2:
        raise RuntimeError(
            f"Only {len(true)} GP genes found among {len(universe)} genes with a mean; "
            "cannot build a matched null.")

    n_items = max(int(np.round(len(means) / max(n_bins, 1))), 1)
    obs_cut = (means.rank(method="min") // n_items).astype(int)      # gene -> bin index
    obs_cut.index = obs_cut.index.astype(str)

    true_set = set(true)
    pools = {}
    for b, grp in obs_cut.groupby(obs_cut):
        pools[b] = np.array([g for g in grp.index if g not in true_set], dtype=object)
    counts = obs_cut.loc[true].value_counts().to_dict()             # bin -> n GP genes

    rng = np.random.default_rng(seed)
    sets = []
    short_bins = 0
    for _ in range(n_sets):
        chosen = []
        for b, k in counts.items():
            pool = pools.get(b, np.empty(0, dtype=object))
            if pool.size >= k:
                chosen.extend(rng.choice(pool, size=k, replace=False))
            elif pool.size > 0:
                chosen.extend(rng.choice(pool, size=k, replace=True))   # tiny-bin fallback
                short_bins += 1
            # else: no non-GP gene in this bin -> that slot is dropped (rare)
        sets.append([str(g) for g in chosen])

    sizes = [len(s) for s in sets]
    print(f"[nullsets] {n_sets} matched sets | target |GP|={len(true)} | "
          f"realized size min/med/max = {min(sizes)}/{int(np.median(sizes))}/{max(sizes)}"
          + (f" | {short_bins} tiny-bin draws with replacement" if short_bins else ""))
    return true, sets


# ======================================================================================
# scGraph scoring (mirrors scgraph_core corrw/rank/corr, hardened weighted Pearson)
# ======================================================================================
def _weighted_pearson(x, y, distances):
    """Inverse-distance-weighted Pearson, hardened to NaN on degenerate weights."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = np.asarray(distances, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 1.0 / d
        w[d == 0] = 0.0
    ws = np.nansum(w)
    if not np.isfinite(ws) or ws <= 0 or np.count_nonzero(w) < 2:
        return np.nan
    w = w / ws
    mx = np.sum(w * x)
    my = np.sum(w * y)
    cov = np.sum(w * (x - mx) * (y - my))
    vx = np.sum(w * (x - mx) ** 2)
    vy = np.sum(w * (y - my) ** 2)
    den = np.sqrt(vx * vy)
    return cov / den if den > 0 else np.nan


def _score_graphs(model_graph, ref_graph, weight_graph=None):
    """Per-column Corr-Weighted / -Fixed / Rank-PCA / Corr-PCA of a model graph vs one reference.

    Restricts to labels shared by all supplied graphs (as scgraph_core.main does), computes
    each metric per label column against the reference, and returns the column means.

    ``Corr-Weighted`` takes its inverse-distance weights from whichever reference is being
    scored, so the true GP and each random set are compared under DIFFERENT weightings --
    the weights move with the thing being tested. ``Corr-Weighted-Fixed`` closes that hole:
    pass ``weight_graph`` (the true GP reference) and the weights w_i = 1 / R_GP,i are
    computed once from the GP geometry and reused for every null reference. The question it
    answers is the intended one -- among the label relationships the GP itself calls
    important, does the GP reference fit the model better than a random expression
    reference? For the true reference the two are identical by construction (the weight
    graph *is* the reference), so any true-vs-null gap that appears only in the unfixed
    column is a weighting artefact rather than GP specificity.

    ``weight_graph=None`` leaves the fixed column NaN.
    """
    shared = [c for c in model_graph.columns if c in ref_graph.columns]
    if weight_graph is not None:
        shared = [c for c in shared if c in weight_graph.columns]
    m = model_graph.loc[shared, shared]
    r = ref_graph.loc[shared, shared]
    wg = weight_graph.loc[shared, shared] if weight_graph is not None else None
    cw, cwf, rk, cp = [], [], [], []
    for col in m.columns:
        parts = [m[col], r[col]] + ([wg[col]] if wg is not None else [])
        pair = pd.concat(parts, axis=1).dropna()
        if len(pair) < 2:
            cw.append(np.nan); cwf.append(np.nan); rk.append(np.nan); cp.append(np.nan)
            continue
        xm = pair.iloc[:, 0]
        xr = pair.iloc[:, 1]
        cw.append(_weighted_pearson(xm.to_numpy(), xr.to_numpy(), xr.to_numpy()))
        cwf.append(_weighted_pearson(xm.to_numpy(), xr.to_numpy(), pair.iloc[:, 2].to_numpy())
                   if wg is not None else np.nan)
        rk.append(xm.corr(xr, method="spearman"))
        cp.append(xm.corr(xr, method="pearson"))
    return {
        "Corr-Weighted": float(np.nanmean(cw)) if len(cw) else np.nan,
        "Corr-Weighted-Fixed": (float(np.nanmean(cwf))
                                if len(cwf) and not np.all(np.isnan(cwf)) else np.nan),
        "Rank-PCA": float(np.nanmean(rk)) if len(rk) else np.nan,
        "Corr-PCA": float(np.nanmean(cp)) if len(cp) else np.nan,
    }


def build_reference(sg, gene_set):
    """Rebuild the scGraph reference consensus for an arbitrary gene set (unchanged core).

    Mutates only ``sg._gene_mask`` and ``sg._collect_pca_`` then re-runs the stock
    ``process_batches`` + ``calculate_consensus``. ``sg.preprocess()`` MUST have run first
    (X already normalised, ``ignore_celltype`` resolved). Returns the consensus graph, or
    ``None`` if too few of the genes are present for the PCA.
    """
    var_names = pd.Index(sg.adata.var_names.astype(str))
    mask = np.asarray(var_names.isin(pd.unique(pd.Series(gene_set).astype(str))))
    if int(mask.sum()) <= sg.n_comps:
        return None
    sg._gene_mask = mask
    sg._collect_pca_ = {}
    sg.process_batches()
    sg.calculate_consensus()
    return sg.concensus_df_pca.copy()


def run_null(sg, obsm_list, true_gp_genes, random_sets, label=""):
    """Score every obsm's fixed graph against the true + each random reference.

    Returns ``(true_scores, null_scores)``:
      * ``true_scores[obsm]``  -> {metric: value}
      * ``null_scores[obsm][metric]`` -> list of per-random-set values
    """
    # Model embedding graphs -- computed ONCE; independent of the reference gene set.
    model_graphs = {o: sg.adata_concensus(o) for o in obsm_list}

    true_ref = build_reference(sg, true_gp_genes)
    if true_ref is None:
        raise RuntimeError("True GP reference could not be built (too few genes present).")
    # The true GP reference doubles as the fixed weight source, here and for every null
    # below, so Corr-Weighted-Fixed is scored under one constant weighting throughout.
    true_scores = {o: _score_graphs(model_graphs[o], true_ref, weight_graph=true_ref)
                   for o in obsm_list}

    null_scores = {o: {m: [] for m in METRIC_COLS} for o in obsm_list}
    n_used = 0
    for i, gs in enumerate(random_sets):
        ref = build_reference(sg, gs)
        if ref is None:
            print(f"[null{label}] set {i}: too few genes present, skipped")
            continue
        n_used += 1
        for o in obsm_list:
            s = _score_graphs(model_graphs[o], ref, weight_graph=true_ref)
            for m in METRIC_COLS:
                null_scores[o][m].append(s[m])
        if (i + 1) % 10 == 0:
            print(f"[null{label}] {i + 1}/{len(random_sets)} random references done")
    print(f"[null{label}] used {n_used}/{len(random_sets)} random references")
    return true_scores, null_scores


def summarise(true_scores, null_scores):
    """Long-format per (obsm, metric): true, mean_null, delta, one-sided percentile.

    ``percentile`` = 100 * fraction of random-reference scores strictly below the true
    score (higher => the true reference is more distinctive than the matched null).
    """
    rows = []
    for o, tsc in true_scores.items():
        for m in METRIC_COLS:
            t = tsc[m]
            null = np.asarray(null_scores[o][m], dtype=float)
            null = null[np.isfinite(null)]
            mean_null = float(np.mean(null)) if null.size else np.nan
            delta = t - mean_null if np.isfinite(t) and null.size else np.nan
            pct = (100.0 * float(np.mean(null < t))
                   if (null.size and np.isfinite(t)) else np.nan)
            rows.append({
                "obsm": o, "metric": m,
                "true": t, "mean_null": mean_null, "delta": delta,
                "percentile": pct, "n_null": int(null.size),
            })
    return pd.DataFrame(rows)


# ======================================================================================
# Per-GP driver + output helpers (shared by every dataset wrapper)
# ======================================================================================
def score_gp(adata, true_genes, batch_key, label_key, log_transform, gene_means,
             n_random=50, n_bins=25, seed=0, scale_reference=False, gp_label=""):
    """Build the scGraph object exactly like the primary runner, then run the null.

    Returns ``(summary_df, null_scores, obsm_list)``.
    """
    # Match the primary run (unscaled reference). scale_reference is only forwarded when the
    # local scgraph_core supports it AND it is requested -- the Zhu copy lacks the arg.
    kwargs = dict(adata=adata, batch_key=batch_key, label_key=label_key,
                  log_transform=log_transform, gp_genes=true_genes)
    import inspect
    if scale_reference and "scale_reference" in inspect.signature(scGraph.__init__).parameters:
        kwargs["scale_reference"] = scale_reference
    sg = scGraph(**kwargs)
    sg.preprocess()
    true_present, random_sets = sample_matched_gene_sets(
        true_genes, gene_means, n_sets=n_random, n_bins=n_bins, seed=seed)
    obsm_list = list(adata.obsm)
    true_scores, null_scores = run_null(sg, obsm_list, true_present, random_sets,
                                        label=f":{gp_label}")
    return summarise(true_scores, null_scores), null_scores, obsm_list


def write_gp_outputs(here, dataset, gp, summary, null_scores, obsm_list):
    """Write the per-GP long summary + the full null-distribution table."""
    summary = summary.copy()
    summary.insert(0, "gp", gp)
    summary.to_csv(os.path.join(here, f"scgraph_null_results_{dataset}_{gp}.csv"), index=False)

    rows = []
    for o in obsm_list:
        for m in METRIC_COLS:
            for i, v in enumerate(null_scores[o][m]):
                rows.append({"gp": gp, "obsm": o, "metric": m, "i": i, "value": v})
    pd.DataFrame(rows).to_csv(
        os.path.join(here, f"scgraph_null_dist_{dataset}_{gp}.csv"), index=False)
    print(f"[out] wrote scgraph_null_results/dist_{dataset}_{gp}.csv")


def build_summary(here, dataset, primary=PRIMARY):
    """Two per-dataset model rankings on the primary metric; seeds averaged per model.

    Reads every ``scgraph_null_results_{dataset}_*.csv`` in ``here``, collapses Tripso
    seeds (``__seed<n>``) to one model by averaging, and ranks models by (1) mean true
    Corr-Weighted and (2) mean specificity delta, across the dataset's GPs. Per-GP columns
    are retained so a ranking driven by one GP is visible.
    """
    csvs = sorted(glob.glob(os.path.join(here, f"scgraph_null_results_{dataset}_*.csv")))
    if not csvs:
        raise RuntimeError(f"No scgraph_null_results_{dataset}_*.csv in {here}")
    allrows = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    cw = allrows[allrows["metric"] == primary].copy()
    cw["model"] = cw["obsm"].map(strip_seed)                 # average Tripso seeds
    g = cw.groupby(["model", "gp"]).agg(true=("true", "mean"),
                                        delta=("delta", "mean")).reset_index()
    piv_true = g.pivot(index="model", columns="gp", values="true")
    piv_delta = g.pivot(index="model", columns="gp", values="delta")

    out = pd.DataFrame(index=piv_true.index)
    out["mean_true_CW"] = piv_true.mean(axis=1)
    out["mean_delta_CW"] = piv_delta.mean(axis=1)
    out["rank_by_true"] = out["mean_true_CW"].rank(ascending=False).astype(int)
    out["rank_by_delta"] = out["mean_delta_CW"].rank(ascending=False).astype(int)
    for gp in piv_true.columns:
        out[f"true_{gp}"] = piv_true[gp]
        out[f"delta_{gp}"] = piv_delta[gp]
    out = out.sort_values("mean_delta_CW", ascending=False)
    out.to_csv(os.path.join(here, f"scgraph_null_summary_{dataset}.csv"))
    print("\n" + "=" * 72)
    print(f"SUMMARY ({dataset}) -- {primary}: mean true & mean specificity delta (seeds avg)")
    print("=" * 72)
    print(out[["mean_true_CW", "mean_delta_CW", "rank_by_true", "rank_by_delta"]]
          .round(4).to_string())
    return out
