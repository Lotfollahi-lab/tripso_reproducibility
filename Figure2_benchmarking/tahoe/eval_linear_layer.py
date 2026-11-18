"""
Evaluate TAHOE GP embeddings and EXPIMAP / SPECTRA baselines with a
Lightning linear-layer probe.

Each GP representation is scored with the PyTorch Lightning linear probe
exposed as ``tripso.run_linear_probing`` (see ``tripso/Evaluate/linear_probing.py``).

For every GP two classification probes are trained:
  1. moa_fine  (fine-grained mechanism of action)
  2. drug      (compound identity)

Per-GP cell subsetting
----------------------
Rather than passing all cells to every GP probe, each GP only sees the cells
relevant to it: the DMSO controls plus the perturbations whose ``moa_fine`` maps
to that GP via ``MOA_FINE_MAP``. Subsetting is done in memory (no temp files) and
the subset is handed straight to ``tripso.run_linear_probing``.

Input data formats
------------------
  * tahoe   — HuggingFace datasets (``data_type="dataset"``); each GP is a
              feature column, moa_fine / drug are metadata columns.
                  TAHOE_global_model/embeddings/{train_set,test_set}/
  * expimap — separate train / test ``.h5ad`` latents (``data_type="h5ad"``);
              GP dimensions selected from ``adata.var.index`` (substring match).
                  expimap/{train_latent,test_latent}.h5ad
  * spectra — a single ``.h5ad`` latent split into train / test by ``idx``
              (using the TAHOE train/test split), written to a temp dir and
              then evaluated as ``data_type="h5ad"``.
                  spectra/spectra_latent.h5ad

Outputs
-------
evaluation_metrics_linear/{method}/{gp_name}/moa_fine/
evaluation_metrics_linear/{method}/{gp_name}/drug/

Each result dir holds ``summary.json``, ``classification_report.csv``,
``predictions.csv`` and ``training_curves.png`` written by the probe.

Usage
-----
    python eval_linear_layer.py
    python eval_linear_layer.py --methods tahoe
    python eval_linear_layer.py --methods expimap spectra --gp_names dna_repair EGFR
    python eval_linear_layer.py --max-epochs 50 --lr 1e-3
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from datasets import load_from_disk

import tripso

np.random.seed(0)

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR    = Path(__file__).parent.resolve()
MODEL_DIR   = ROOT_DIR / "TAHOE_global_model"
EMB_DIR     = MODEL_DIR / "embeddings"
OUTPUT_BASE = ROOT_DIR / "evaluation_metrics_linear"

gpdb     = pd.read_csv(ROOT_DIR / "gpdb_tahoe.csv")
GP_NAMES = list(gpdb.columns)

METHODS = ["tahoe", "spectra", "expimap"]

# (label string column) -> subdirectory name for the two classification tasks.
TASKS = ["moa_fine", "drug"]

# ── Per-GP cell selection ──────────────────────────────────────────────────────
# Control drug label; these cells are kept for every GP.
CONTROL_DRUG = "DMSO_TF"

# moa_fine label -> GP it is relevant to (None = not mapped to any GP). Copied
# from TAHOE_global_model/visualize_embeddings.ipynb.
MOA_FINE_MAP = {
    "unclear": None,
    "Proteasome inhibitor": "UPR",
    "Adrenoceptor agonist": None,
    "DNA synthesis/repair inhibitor": "dna_repair",
    "Cyclooxygenase inhibitor": "response_to_prostaglandin",
    "Other MAPK inhibitor": "MAPK",
    "JAK/STAT inhibitor": "JAK-STAT",
    "HDAC inhibitor": "epigenetic_modification",
    "Multi-TK inhibitor": None,
    "Protein synthesis inhibitor": "UPR",
    "PI3K/AKT inhibitor": "PI3K",
    "DNA methyltransferase inhibitor": "epigenetic_modification",
    "Other TK inhibitor": None,
    "GSK3 inhibitor": "WNT",
    "MEK inhibitor": "MAPK",
    "RAS inhibitor": "KRAS",
    "CDK inhibitor": "G2M_checkpoint",
    "Retinoic receptor agonist": "retinoic_acid",
    "RAF inhibitor": "MAPK",
    "Androgen receptor antagonist": "Androgen",
    "MTOR inhibitor": "MTORC1_signaling",
    "Glucose transporter inhibitor": "glucose_metabolism_and_transport",
    "EGFR/ERBB inhibitor": "EGFR",
    "Microtubule inhibitor": "G2M_checkpoint",
    "Glucocorticoid receptor agonist": "glucocorticoid_receptor_pathway",
    "Sonic inhibitor": "Hedgehog",
}

# GP name -> list of moa_fine labels relevant to it (inverse of MOA_FINE_MAP).
GP_TO_MOAS = {}
for _moa, _gp in MOA_FINE_MAP.items():
    if _gp is not None:
        GP_TO_MOAS.setdefault(_gp, []).append(_moa)


# ── Helpers ───────────────────────────────────────────────────────────────────


def probe_gp(data_type, gp, train_path, test_path, out_gp, probe_kwargs):
    """Run the moa_fine and drug linear probes for one GP.

    Parameters
    ----------
    data_type : {'dataset', 'h5ad'}
        Format passed to ``tripso.run_linear_probing``.
    gp : str
        GP column name (HF dataset) or var-name substring pattern (AnnData).
    train_path, test_path : str, datasets.Dataset or anndata.AnnData
        External train / test splits, as on-disk paths or already-loaded and
        subset in-memory objects.
    out_gp : pathlib.Path
        Output directory for this GP; per-task subdirs are created underneath.
    probe_kwargs : dict
        Hyper-parameters forwarded to ``tripso.run_linear_probing``.
    """
    # For AnnData the probe selects GP dimensions from var_names by substring.
    extra = {} if data_type == "dataset" else dict(feature_mode="gp_vars_contains")

    for task in TASKS:
        print(f"    linear layer: {task}")
        try:
            tripso.run_linear_probing(
                data_type=data_type,
                gp=gp,
                label_col=task,
                train_path=train_path,
                test_path=test_path,
                output_dir=str(out_gp / task),
                **extra,
                **probe_kwargs,
            )
        except (KeyError, ValueError) as e:
            # KeyError: GP / label column missing. ValueError: no vars matched GP.
            print(f"    [SKIP] {gp} / {task}: {e}")


def _relevant_mask(moa, drug, relevant_moas):
    """Boolean mask selecting DMSO controls + cells whose moa_fine is relevant.

    Parameters
    ----------
    moa, drug : array-like
        ``moa_fine`` and ``drug`` label columns, same length.
    relevant_moas : sequence of str
        moa_fine labels mapped to the current GP.
    """
    moa = np.asarray(moa).astype(str)
    drug = np.asarray(drug).astype(str)
    return (drug == CONTROL_DRUG) | np.isin(moa, relevant_moas)


def subset_dataset_to_gp(ds, relevant_moas):
    """Subset a HuggingFace ``Dataset`` to DMSO + GP-relevant perturbations."""
    mask = _relevant_mask(ds["moa_fine"], ds["drug"], relevant_moas)
    return ds.select(np.where(mask)[0])


def subset_adata_to_gp(adata, relevant_moas):
    """Subset an ``AnnData`` to DMSO + GP-relevant perturbations."""
    mask = _relevant_mask(
        adata.obs["moa_fine"].to_numpy(), adata.obs["drug"].to_numpy(), relevant_moas
    )
    return adata[mask].copy()


def subset_adata_by_idx(latent, idx_set):
    """Subset an ``AnnData`` to cells whose id is in ``idx_set``.

    Mirrors the idx-based subsetting of ``eval_baselines.pp_scalar``: idx is
    read from ``obs['idx']`` when present, otherwise from ``obs.index``.
    """
    if "idx" in latent.obs.columns:
        mask = latent.obs["idx"].isin(idx_set).to_numpy()
    else:
        mask = latent.obs.index.isin(idx_set)
    return latent[mask].copy()


# ── Per-method drivers ──────────────────────────────────────────────────────


def _gp_moas(gp):
    """Return the moa_fine labels relevant to ``gp``, or None to skip it."""
    relevant = GP_TO_MOAS.get(gp)
    if not relevant:
        print(f"  [SKIP] GP {gp!r}: no moa_fine maps to it (see MOA_FINE_MAP).")
        return None
    return relevant


def run_tahoe(gp_names, output_dir, probe_kwargs):
    """Evaluate the TAHOE global model embeddings (HuggingFace datasets)."""
    train_path = EMB_DIR / "train_set"
    test_path  = EMB_DIR / "test_set"

    if not train_path.exists() or not test_path.exists():
        print(f"[SKIP] TAHOE embeddings not found at {EMB_DIR}. "
              "Run generate_embeddings_tahoe.py first.")
        return

    print("\n=== Evaluating TAHOE ===")
    train_set  = load_from_disk(str(train_path))
    test_set   = load_from_disk(str(test_path))
    method_out = output_dir / "tahoe"

    for gp in gp_names:
        relevant_moas = _gp_moas(gp)
        if relevant_moas is None:
            continue
        train_gp = subset_dataset_to_gp(train_set, relevant_moas)
        test_gp  = subset_dataset_to_gp(test_set, relevant_moas)
        print(f"  GP: {gp}  (DMSO + {len(relevant_moas)} MOA group(s); "
              f"train={train_gp.num_rows}, test={test_gp.num_rows})")
        probe_gp(
            data_type="dataset",
            gp=gp,
            train_path=train_gp,
            test_path=test_gp,
            out_gp=method_out / gp,
            probe_kwargs=probe_kwargs,
        )
        print(f"    Saved → {method_out / gp}/")


def run_expimap(gp_names, output_dir, probe_kwargs):
    """Evaluate the EXPIMAP latents (separate train / test .h5ad)."""
    train_path = ROOT_DIR / "expimap" / "train_latent.h5ad"
    test_path  = ROOT_DIR / "expimap" / "test_latent.h5ad"

    if not train_path.exists() or not test_path.exists():
        print("[SKIP] expimap latents not found. Run expimap/run_expimap.py first.")
        return

    print("\n=== Evaluating EXPIMAP ===")
    train_adata = sc.read_h5ad(str(train_path))
    test_adata  = sc.read_h5ad(str(test_path))
    method_out  = output_dir / "expimap"

    for gp in gp_names:
        relevant_moas = _gp_moas(gp)
        if relevant_moas is None:
            continue
        train_gp = subset_adata_to_gp(train_adata, relevant_moas)
        test_gp  = subset_adata_to_gp(test_adata, relevant_moas)
        print(f"  GP: {gp}  (DMSO + {len(relevant_moas)} MOA group(s); "
              f"train={train_gp.n_obs}, test={test_gp.n_obs})")
        probe_gp(
            data_type="h5ad",
            gp=gp,
            train_path=train_gp,
            test_path=test_gp,
            out_gp=method_out / gp,
            probe_kwargs=probe_kwargs,
        )
        print(f"    Saved → {method_out / gp}/")


def run_spectra(gp_names, output_dir, probe_kwargs):
    """Evaluate the SPECTRA latent (single .h5ad split by idx)."""
    latent_path = ROOT_DIR / "spectra" / "spectra_latent.h5ad"

    if not latent_path.exists():
        print("[SKIP] spectra latent not found. Run spectra/run_spectra.py first.")
        return

    if not (EMB_DIR / "train_set").exists() or not (EMB_DIR / "test_set").exists():
        print("[SKIP] TAHOE embeddings not found; needed for spectra train/test split.")
        return

    train_idx = set(load_from_disk(str(EMB_DIR / "train_set"))["idx"])
    test_idx  = set(load_from_disk(str(EMB_DIR / "test_set"))["idx"])

    print("\n=== Evaluating SPECTRA ===")
    latent     = sc.read_h5ad(str(latent_path))
    method_out = output_dir / "spectra"

    # Split once (idx-based, GP-independent), reuse across all GPs.
    train_adata = subset_adata_by_idx(latent, train_idx)
    test_adata  = subset_adata_by_idx(latent, test_idx)

    for gp in gp_names:
        relevant_moas = _gp_moas(gp)
        if relevant_moas is None:
            continue
        train_gp = subset_adata_to_gp(train_adata, relevant_moas)
        test_gp  = subset_adata_to_gp(test_adata, relevant_moas)
        print(f"  GP: {gp}  (DMSO + {len(relevant_moas)} MOA group(s); "
              f"train={train_gp.n_obs}, test={test_gp.n_obs})")
        probe_gp(
            data_type="h5ad",
            gp=gp,
            train_path=train_gp,
            test_path=test_gp,
            out_gp=method_out / gp,
            probe_kwargs=probe_kwargs,
        )
        print(f"    Saved → {method_out / gp}/")


RUNNERS = {
    "tahoe":   run_tahoe,
    "expimap": run_expimap,
    "spectra": run_spectra,
}


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate TAHOE / EXPIMAP / SPECTRA GP embeddings with a "
                    "Lightning linear-layer probe.",
    )
    p.add_argument(
        "--methods", nargs="+", default=METHODS, choices=METHODS,
        help="Methods to evaluate (default: all).",
    )
    p.add_argument(
        "--gp_names", nargs="+", default=GP_NAMES,
        help="GP names to evaluate (default: all from gpdb_tahoe.csv).",
    )
    # Probe hyper-parameters forwarded to tripso.run_linear_probing.
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-class-weights", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    probe_kwargs = dict(
        val_size=args.val_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        no_class_weights=args.no_class_weights,
    )

    for method in args.methods:
        RUNNERS[method](args.gp_names, OUTPUT_BASE, probe_kwargs)

    print("\nAll linear-layer evaluations complete.")


if __name__ == "__main__":
    main()
