"""Numerical equivalence check: local scGraph cores vs upstream Islander scGraph.

Runs upstream ``src/scGraph.py`` VERBATIM (commit in UPSTREAM_COMMIT.txt; its two helper
functions from Utils_Handler.py are copied verbatim, the rest of that module is not needed)
against the vendored cores used by the benchmark, on small synthetic data:

  T1  HVG path      local(gp_genes=None)              vs upstream(adata)
  T2  GP path       local(gp_genes=G)                 vs upstream(adata[:, G])   (log-normalised
                    BEFORE subsetting, so upstream's HVG(1000) keeps all |G| < 1000 genes) --
                    i.e. the intentional change is exactly "reference = GP genes".
  T3  log_transform local(raw counts, log_transform=True) vs upstream(normalize_per_cell+log1p)
  T4  null engine   scgraph_null_core._score_graphs(model, true_ref, weight=true_ref)
                    vs upstream Rank-PCA / Corr-PCA / Corr-Weighted, and
                    Corr-Weighted-Fixed(true) == Corr-Weighted(true)

Core tested: shared/scgraph/scgraph_core.py (used by all four datasets).
"""

import importlib.util
import os
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.dirname(os.path.dirname(HERE))
CORES = {
    "shared": os.path.join(REPRO, "shared/scgraph"),
}
TOL = 1e-6   # float32 data: PCA agrees to ~1e-7; the float64 run is checked at 1e-10
TOL64 = 1e-10
METRICS = ["Rank-PCA", "Corr-PCA", "Corr-Weighted"]

sys.path.insert(0, HERE)
import upstream_scGraph as up  # noqa: E402


def load(path, name, modname):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(path, name))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def synthetic(seed=0, n_cells=4000, n_genes=400, n_labels=7, n_batches=4, dtype=np.float32):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_labels, n_cells)
    batches = rng.integers(0, n_batches, n_cells)
    base = rng.gamma(2.0, 1.0, n_genes)
    lab_eff = rng.normal(0, 0.6, (n_labels, n_genes))
    bat_eff = rng.normal(0, 0.3, (n_batches, n_genes))
    mu = base * np.exp(lab_eff[labels] + bat_eff[batches]) * rng.uniform(0.5, 2, n_cells)[:, None]
    counts = rng.poisson(mu).astype(dtype)
    obs = pd.DataFrame({"label": [f"L{i}" for i in labels],
                        "batch": [f"B{i}" for i in batches]},
                       index=[f"c{i}" for i in range(n_cells)])
    # one rare label (< thres_celltype=10) to exercise the ignore path
    obs.iloc[:6, obs.columns.get_loc("label")] = "Lrare"
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)])
    a = ad.AnnData(X=counts, obs=obs, var=var)
    onehot = pd.get_dummies(obs["label"]).to_numpy(float)
    a.obsm["emb_informative"] = onehot @ rng.normal(0, 1, (onehot.shape[1], 16)) + rng.normal(0, 1.0, (n_cells, 16))
    a.obsm["emb_noise"] = rng.normal(0, 1, (n_cells, 32))
    a.obsm["emb_partial"] = np.c_[a.obsm["emb_informative"][:, :4], rng.normal(0, 1, (n_cells, 60))]
    return a


def lognorm(a):
    a = a.copy()
    sc.pp.normalize_per_cell(a, counts_per_cell_after=1e4)
    sc.pp.log1p(a)
    return a


def run_upstream(a):
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        p = os.path.join(td, "x.h5ad")
        a.write_h5ad(p)
        g = up.scGraph(p, batch_key="batch", label_key="label")
        res = g.main().astype(float)
        return res, g


def cmp(name, local_df, up_df, rows, tol=None):
    tol = TOL if tol is None else tol
    worst = 0.0
    for m in METRICS:
        d = (local_df.loc[up_df.index, m].astype(float) - up_df[m]).abs().max()
        worst = max(worst, d)
    ok = worst < tol
    rows.append({"test": name, "max_abs_diff": worst, "pass": ok})
    print(f"{'PASS' if ok else 'FAIL'}  {name:60s} max|diff| = {worst:.3e}")


def main():
    rows = []
    for dtype, tol in [(np.float32, TOL), (np.float64, TOL64)]:
        print(f"\n===== dtype {np.dtype(dtype).name}, tol {tol:g} =====")
        run_all(rows, dtype, tol)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "equivalence_results_RERUN_2509.csv"), index=False)
    print("\nALL PASS" if out["pass"].all() else "\nSOME TESTS FAILED")


def run_all(rows, dtype, tol):
    dn = np.dtype(dtype).name
    raw = synthetic(dtype=dtype)
    logn = lognorm(raw)
    gp_genes = [f"g{i}" for i in range(0, 400, 4)]           # 100-gene "programme"

    up_hvg, _ = run_upstream(logn)
    up_gp, up_gp_obj = run_upstream(logn[:, gp_genes].copy())
    print("upstream HVG-path scores:\n", up_hvg.round(4))

    for label, path in CORES.items():
        tag = label.split("(")[0]
        core = load(path, "scgraph_core.py", f"scgraph_core_{tag}")
        # T1
        l1 = core.scGraph(adata=logn.copy(), batch_key="batch", label_key="label").main()
        cmp(f"T1 HVG path            [{label}] {dn}", l1, up_hvg, rows, tol)
        # T2
        l2 = core.scGraph(adata=logn.copy(), batch_key="batch", label_key="label",
                          gp_genes=gp_genes).main()
        cmp(f"T2 GP-gene reference   [{label}] {dn}", l2, up_gp, rows, tol)
        # T3
        l3 = core.scGraph(adata=raw.copy(), batch_key="batch", label_key="label",
                          log_transform=True, gp_genes=gp_genes).main()
        cmp(f"T3 log_transform=True  [{label}] {dn}", l3, up_gp, rows, tol)

        # T4: the null engine (imports `scgraph_core` by name -> point it at this copy)
        sys.modules["scgraph_core"] = core
        null = load(path, "scgraph_null_core.py", f"scgraph_null_core_{tag}")
        sg = core.scGraph(adata=logn.copy(), batch_key="batch", label_key="label",
                          gp_genes=gp_genes)
        sg.preprocess()
        true_ref = null.build_reference(sg, gp_genes)
        recs = {}
        for o in sorted(logn.obsm):
            s = null._score_graphs(sg.adata_concensus(o), true_ref, weight_graph=true_ref)
            recs[o] = s
        l4 = pd.DataFrame(recs).T
        cmp(f"T4 null engine (true)  [{label}] {dn}", l4, up_gp, rows, tol)
        d = (l4["Corr-Weighted-Fixed"] - l4["Corr-Weighted"]).abs().max()
        ok = d < tol
        rows.append({"test": f"T4b CW-Fixed(true)==CW(true) [{label}] {dn}", "max_abs_diff": d, "pass": ok})
        print(f"{'PASS' if ok else 'FAIL'}  {'T4b CW-Fixed(true) == CW(true) [' + label + ']':60s} max|diff| = {d:.3e}")


if __name__ == "__main__":
    main()
