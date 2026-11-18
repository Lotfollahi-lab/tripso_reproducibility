"""Genetic-perturbation classification with weighted-F1 reporting, balanced + unbalanced.

Runs only the *gene* task of the perturbseq benchmark -- classify the perturbed gene
identity (top-K strongest-effect genes plus NT) from a single gene-program representation
-- for Tripso, Expimap and Spectra, and writes the **full** sklearn classification report
including the ``macro avg`` and ``weighted avg`` rows.

``calc_eval_metrics`` -> ``wrangle_classification_report`` drops the ``macro avg`` and
``weighted avg`` rows before writing, so the aggregate F1 is not recoverable from the
main benchmark's CSVs. This script recomputes the task from the latents so a
weighted-average F1 can be reported.

Two arms
--------
``unbalanced``  every cell of the GP, natural abundance (NT dominates).
``balanced``    NT capped at the median per-gene cell count, in *both* train and test.
                The retained cells are drawn ONCE per (GP, top-K, split) from a fixed RNG
                and cached under ``subsample_idx/``; every model and replicate filters to
                that same list, so the comparison is cell-matched.

Both arms fit ``LogisticRegression(class_weight='balanced')``, the classifier used in the
main benchmark, with ``max_iter=2000`` (sklearn's default of 100 does not converge on
512-d standardised features); surviving ConvergenceWarnings are logged rather than
swallowed.

The three trees share one train/test split (498,589 / 62,325 cells, set-identical, verified
via the ``idx`` column), which is what makes a shared subsample valid.

Outputs
-------
results/{balance}/{Model}/{rep}/logistic_regression_top_{k}/gene_id_from_{GP}.csv
    Long format ``output_class, metric, value, accuracy`` -- as the rest of the benchmark,
    plus the two aggregate rows.
subsample_idx/{GP}__top{k}__{split}.txt
    One cell ``idx`` per line; the balanced arm's cell-matched selection.

Usage
-----
    python eval_gene_f1.py                        # everything
    python eval_gene_f1.py --models Tripso --reps seed_0 --gps TGFb --topk 5 \
        --balance unbalanced                      # single-cell smoke test
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from datasets import load_from_disk
from sklearn import preprocessing
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ``pp_tripso`` (HF dataset -> per-GP AnnData, with NaN-row dropping) is the parent
# evaluator's, so the Tripso side is loaded by exactly the code that produces the
# main benchmark's CSVs rather than a copy of it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import pp_tripso  # noqa: E402

from tripso.Utils.utils import encode_labels_h5ad  # noqa: E402

np.random.seed(0)

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()
ABLATION_DIR = ROOT_DIR.parent
REPRO_ROOT = ABLATION_DIR.parent
P021 = REPRO_ROOT / "02.1_benchmarking_repeat" / "perturbseq"

TOP_K_GENES_PATH = P021 / "top_k_genes.pkl"
RESULTS_DIR = ROOT_DIR / "results"
SUBSAMPLE_DIR = ROOT_DIR / "subsample_idx"

TRIPSO_RUN = "geneformer_h512_update_emb"  # Geneformer-512, trainable gene embeddings

# family, replicate dirs, path builder. The "family" picks the loader branch below.
MODELS = {
    "Tripso": (
        "tripso",
        ["seed_0", "seed_1", "seed_2"],
        lambda r: ABLATION_DIR / "runs" / TRIPSO_RUN / r / "output_global" / "embeddings",
    ),
    "Expimap": (
        "expimap",
        ["run_1", "run_2", "run_3"],
        lambda r: P021 / "expimap" / r / r,  # the doubled dir is real
    ),
    "Spectra": (
        "spectra",
        ["run_1", "run_2", "run_3"],
        lambda r: P021 / "spectra" / r / "spectra_latent.h5ad",
    ),
}

GPS = ["TNFa", "TGFb"]
TOPK = [1, 2, 3, 4, 5]
BALANCES = ["unbalanced", "balanced"]
OBS_COLS = ["idx", "target_pathway", "gene"]

# ── Loaders ───────────────────────────────────────────────────────────────────


def _dense(X):
    """All three latent sources are dense on disk; guard anyway."""
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X)


def _drop_nonfinite(adata, tag):
    """Drop cells whose representation contains NaN/inf -- sklearn rejects them."""
    X = _dense(adata.X)
    finite = np.isfinite(X).all(axis=1)
    n_bad = int((~finite).sum())
    if n_bad:
        print(f"  [NaN] {tag}: dropping {n_bad}/{adata.n_obs} non-finite cells")
        adata = adata[finite].copy()
    return adata


def pp_scalar(adata, gp, idx_to_keep=None):
    """Slice a scalar-latent AnnData to one GP's column(s), optionally to a cell list.

    Ported from ``02.1_benchmarking_repeat/perturbseq/evaluation_metrics/eval_knn.py``.
    Spectra has no ``idx`` obs column -- its ``obs.index`` carries the idx strings.
    """
    adata = adata[:, adata.var.index.str.contains(gp, case=False)].copy()
    if idx_to_keep is not None:
        keep = set(idx_to_keep)
        if "idx" in adata.obs.columns:
            adata = adata[adata.obs["idx"].isin(keep)].copy()
        else:
            adata = adata[adata.obs.index.isin(keep)].copy()
    return adata


def _as_idx_series(adata):
    """The cell-id series to match the subsample cache against."""
    if "idx" in adata.obs.columns:
        return adata.obs["idx"].astype(str)
    return pd.Series(adata.obs.index.astype(str), index=adata.obs.index)


def load_model_gp(family, path, gp, split_idx):
    """Return (train, test) AnnData of the ``gp`` representation for one replicate.

    ``split_idx`` is the ``{'train': [...], 'test': [...]}`` idx lists, needed only by
    Spectra, whose single latent file holds every cell.
    """
    if family == "tripso":
        train_set = load_from_disk(str(Path(path) / "train_set")).shuffle(seed=0)
        test_set = load_from_disk(str(Path(path) / "test_set")).shuffle(seed=0)
        return (
            pp_tripso(train_set, gp, OBS_COLS),
            pp_tripso(test_set, gp, OBS_COLS),
        )

    if family == "expimap":
        train = sc.read_h5ad(str(Path(path) / "train_latent.h5ad"))
        test = sc.read_h5ad(str(Path(path) / "test_latent.h5ad"))
        return (
            _drop_nonfinite(pp_scalar(train, gp), f"{gp} expimap train"),
            _drop_nonfinite(pp_scalar(test, gp), f"{gp} expimap test"),
        )

    if family == "spectra":
        latent = sc.read_h5ad(str(path))
        return (
            _drop_nonfinite(
                pp_scalar(latent, gp, split_idx["train"]), f"{gp} spectra train"
            ),
            _drop_nonfinite(
                pp_scalar(latent, gp, split_idx["test"]), f"{gp} spectra test"
            ),
        )

    raise ValueError(f"unknown model family: {family}")


def load_split_obs():
    """Read (idx, target_pathway, gene) for both splits from the Tripso seed_0 run.

    The split is shared by every model in both trees (train.py pins ``data_seed=0``, and
    the 02.1 tree's split is set-identical), so one read defines the subsample for all.
    """
    base = MODELS["Tripso"][2]("seed_0")
    obs = {}
    for split, name in (("train", "train_set"), ("test", "test_set")):
        ds = load_from_disk(str(base / name)).select_columns(OBS_COLS)
        obs[split] = ds.to_pandas()
        obs[split]["idx"] = obs[split]["idx"].astype(str)
    return obs


# ── Balanced subsample ────────────────────────────────────────────────────────


def subsample_path(gp, k, split):
    return SUBSAMPLE_DIR / f"{gp}__top{k}__{split}.txt"


def build_subsample(obs_split, topk_genes, gp, k, split, seed=0):
    """Cell ids for the balanced arm: NT capped at the median per-gene count.

    Perturbed-gene classes are left untouched. Deterministic given ``seed``, so the file
    is reproducible and can be regenerated byte-identically.
    """
    sub = obs_split[
        (obs_split["target_pathway"] == gp) & (obs_split["gene"].isin(topk_genes))
    ]
    counts = sub.groupby("gene", observed=True).size()
    gene_counts = counts.drop("NT", errors="ignore")
    if gene_counts.empty:
        raise ValueError(f"no perturbed-gene cells for {gp} top_{k} ({split})")
    cap = int(np.median(gene_counts.values))

    rng = np.random.default_rng(seed)
    keep = []
    for gene, grp in sub.groupby("gene", observed=True):
        ids = np.sort(grp["idx"].to_numpy())  # sort first: order must not depend on input
        if gene == "NT" and len(ids) > cap:
            ids = np.sort(rng.choice(ids, size=cap, replace=False))
        keep.append(ids)
    keep = np.concatenate(keep)

    print(
        f"  [subsample] {gp} top_{k} {split}: NT cap={cap} "
        f"({counts.get('NT', 0)} -> {min(counts.get('NT', 0), cap)}), "
        f"kept {len(keep)}/{len(sub)} cells"
    )
    return keep


def get_subsample(obs, topk_genes, gp, k, split, refresh=False):
    path = subsample_path(gp, k, split)
    if path.exists() and not refresh:
        return path.read_text().split()
    ids = build_subsample(obs[split], topk_genes, gp, k, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written via a unique temp file + atomic rename: the per-(model, replicate) jobs run
    # concurrently and all derive byte-identical content, so a racing writer is harmless
    # as long as no reader can ever see a half-written file.
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(ids) + "\n")
    os.replace(tmp, path)
    return list(ids)


# ── Evaluation ────────────────────────────────────────────────────────────────


def report_to_long(report, id_to_name, accuracy):
    """sklearn ``classification_report`` dict -> the benchmark's long CSV format.

    Unlike ``wrangle_classification_report``, the ``macro avg`` and ``weighted avg`` rows
    are KEPT -- they are the whole point of this script.
    """
    rows = []
    for key, vals in report.items():
        if key == "accuracy":
            continue
        name = id_to_name.get(key, id_to_name.get(str(key), key))
        for metric, value in vals.items():
            rows.append(
                {
                    "output_class": name,
                    "metric": metric,
                    "value": value,
                    "accuracy": accuracy,
                }
            )
    return pd.DataFrame(rows)


def fit_and_report(train, test, out_csv, max_iter, tag):
    """StandardScaler -> balanced logistic regression -> full classification report."""
    enc_df = train.obs[["gene", "gene_id"]].drop_duplicates()
    id_to_name = {str(v): k for k, v in zip(enc_df["gene"], enc_df["gene_id"])}

    X_train = _dense(train.X)
    X_test = _dense(test.X)
    scaler = preprocessing.StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    y_train = train.obs["gene_id"].to_numpy()
    y_test = test.obs["gene_id"].to_numpy()

    clf = LogisticRegression(class_weight="balanced", max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_train, y_train)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        print(f"  [WARN] {tag}: lbfgs did NOT converge in {max_iter} iters "
              f"(n_iter={clf.n_iter_})")
    else:
        print(f"  [ok] {tag}: converged, n_iter={np.max(clf.n_iter_)}")

    y_pred = clf.predict(X_test)
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    accuracy = report["accuracy"]
    df = report_to_long(report, id_to_name, accuracy)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    wf1 = df[(df["output_class"] == "weighted avg") & (df["metric"] == "f1-score")]
    print(f"  -> {out_csv.relative_to(ROOT_DIR)}  "
          f"weighted F1={float(wf1['value'].iloc[0]):.4f}  acc={accuracy:.4f}  "
          f"n_train={train.n_obs} n_test={test.n_obs} n_features={X_train.shape[1]}")
    return df


def run_one(model, rep, gp, k, balance, topk_genes, train_gp, test_gp, keep_ids,
            max_iter, overwrite):
    """One (model, rep, GP, top-K, balance) cell of the grid."""
    out_csv = (
        RESULTS_DIR / balance / model / rep / f"logistic_regression_top_{k}"
        / f"gene_id_from_{gp}.csv"
    )
    if out_csv.exists() and not overwrite:
        print(f"  [skip] exists: {out_csv.relative_to(ROOT_DIR)}")
        return

    def prep(adata, split):
        sub = adata[adata.obs["gene"].isin(topk_genes)].copy()
        sub = sub[sub.obs["target_pathway"] == gp].copy()
        if balance == "balanced":
            ids = _as_idx_series(sub)
            sub = sub[ids.isin(set(keep_ids[split]))].copy()
        return sub

    train = prep(train_gp, "train")
    test = prep(test_gp, "test")

    # Encode on train only, then map onto test -- same discipline as eval.py:106-109.
    train = encode_labels_h5ad(train, "gene", "gene_id")
    enc_df = train.obs[["gene", "gene_id"]].drop_duplicates()
    enc_dict = dict(zip(enc_df["gene"], enc_df["gene_id"]))
    test.obs["gene_id"] = test.obs["gene"].map(enc_dict)
    n_unmapped = int(test.obs["gene_id"].isna().sum())
    if n_unmapped:
        print(f"  [WARN] {gp} top_{k}: {n_unmapped} test cells have a gene unseen in "
              f"train; dropping them")
        test = test[test.obs["gene_id"].notna()].copy()
    test.obs["gene_id"] = test.obs["gene_id"].astype(int)

    fit_and_report(train, test, out_csv, max_iter, f"{model}/{rep} {gp} top_{k} {balance}")


def run_model(model, reps, gps, topks, balances, topk_genes, obs, split_idx,
              max_iter, overwrite, refresh_subsample):
    family, all_reps, path_of = MODELS[model]
    for rep in reps or all_reps:
        path = path_of(rep)
        if not Path(path).exists():
            print(f"[SKIP] {model}/{rep}: not found at {path}")
            continue
        for gp in gps:
            print(f"\n=== {model}/{rep} :: {gp} ===")
            train_gp, test_gp = load_model_gp(family, path, gp, split_idx)
            for k in topks:
                genes = topk_genes[f"{gp}_top_{k}"]
                keep_ids = {
                    s: get_subsample(obs, genes, gp, k, s, refresh=refresh_subsample)
                    for s in ("train", "test")
                } if "balanced" in balances else {}
                for balance in balances:
                    run_one(model, rep, gp, k, balance, genes, train_gp, test_gp,
                            keep_ids, max_iter, overwrite)
            del train_gp, test_gp


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--reps", nargs="+", default=None,
                   help="Replicate dirs (seed_N / run_N). Default: all for each model.")
    p.add_argument("--gps", nargs="+", default=GPS, choices=GPS)
    p.add_argument("--topk", nargs="+", type=int, default=TOPK)
    p.add_argument("--balance", nargs="+", default=BALANCES, choices=BALANCES)
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--refresh-subsample", action="store_true",
                   help="Redraw the balanced-arm cell lists instead of reusing the cache.")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute CSVs that already exist (default: skip them).")
    return p.parse_args()


def main():
    args = parse_args()
    topk_genes = pd.read_pickle(str(TOP_K_GENES_PATH))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBSAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading the shared train/test split obs ...")
    obs = load_split_obs()
    split_idx = {s: obs[s]["idx"].tolist() for s in ("train", "test")}
    print(f"  train={len(split_idx['train'])}  test={len(split_idx['test'])}")

    for model in args.models:
        run_model(model, args.reps, args.gps, args.topk, args.balance, topk_genes,
                  obs, split_idx, args.max_iter, args.overwrite,
                  args.refresh_subsample)

    print("\nAll evaluations complete.")


if __name__ == "__main__":
    main()
