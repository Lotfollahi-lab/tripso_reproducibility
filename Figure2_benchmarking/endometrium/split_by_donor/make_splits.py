"""
Build the held-out-donor split for the endometrium dataset.

Donors (`genotype`, 63 individuals) are kept whole and assigned to train / val / test,
targeting 80/10/10 by cell count to match the sizes of the random split. Assignment is
global (largest-first bin packing, see `assign_donors`) rather than per study, followed by
a repair pass so that no study (`dataset`, 7 studies, which is also the `batch_key`) is
confined to a single split; the contrast is donor-level rather than study-level.
A leave-studies-out split is not usable here: Wang has no Hormones cells, Tan has zero
Secretory, and Lai has zero epithelial cells, so the eval labels would not be scorable.

`genotype` was not carried into the tokenized dataset by pp.py (only celltype, n_counts,
Binary Stage, Group, Endometriosis_stage, Hormonal treatment, lineage, idx and batch_key
were), so donor identity is joined back from endometrium_gp_genes.h5ad on `idx`.

After the greedy assignment the test split is repaired so that every class the downstream
evaluation classifies on is actually present in it -- see REQUIREMENTS below. Repairs move
the *smallest* eligible train donor into test, and every move is logged.

Outputs
-------
splits/donor_holdout.npz               train / val / test index arrays
splits/donor_holdout_assignment.csv    genotype, dataset, n_cells, split
splits/donor_holdout_summary.csv       split x {dataset, celltype, lineage, Binary Stage, Stage}
splits/donor_holdout_meta.json         sizes + provenance + any dropped granular classes

Usage
-----
    python make_splits.py
    python make_splits.py --test_frac 0.1 --val_frac 0.1
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from datasets import load_from_disk

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()

ENDOM_DIR = Path(
    "tripso_reproducibility"
    "/02.1_benchmarking_repeat/endometrium"
)
DATA_DIR = ENDOM_DIR / "data/processed/input_dataset"
ADATA_PATH = ENDOM_DIR / "data/processed/input_h5ad/endometrium_gp_genes.h5ad"

SPLIT_DIR = ROOT_DIR / "splits"
SPLIT_NAME = "donor_holdout"

DONOR_COL = "genotype"
STUDY_COL = "dataset"

SPLIT_SEED = 0

# Columns pulled from the h5ad. `Stage` is the granular menstrual stage; the reference eval
# script reads it from /nfs/team292/lg18/..., but this h5ad already carries it.
H5AD_COLS = [DONOR_COL, STUDY_COL, "celltype", "lineage", "Binary Stage", "Stage"]

# ── What the downstream evaluation needs to be present in the test split ──────
# (see eval_split.py; mirrors 02.1_benchmarking_repeat/endometrium/.../eval_knn.py)

EPITHELIAL_PATTERN = "Glandular|Luminal|Ciliated"   # WNT -> celltype / ct_broad
STAGE_LINEAGE = "Mesenchymal"                        # TGFb -> stage
BINARY_STAGES = ["Proliferative", "Secretory"]

# The granular-stage task from 02.1_benchmarking_repeat/endometrium/.../eval_knn.py
# (predicting the 6-class `Stage` from TGFb) is NOT scorable under a donor holdout and is
# deliberately not part of this split's requirements. Granular Stage is a study-level
# annotation convention rather than a biological readout: among Mesenchymal cells,
# Secretory Late occurs in a single donor (1,165 cells, Wang only), Proliferative Late in
# two donors (Mareckova only), Proliferative Early in Huang + Mareckova only, and several
# studies label their cells with the coarse "Proliferative"/"Secretory" instead. Holding
# out ~10% of donors therefore empties most classes from the test set no matter how the
# donors are chosen, and forcing them in costs several whole donors and pushes the test
# split to ~15% of cells -- destroying the size-comparability with the random 80/10/10 arm
# that this split exists to provide. eval_split.py scores the two primary tasks only,
# which is also what 02.2_benchmark_scFM_endom/eval.py does.
GRANULAR_STAGE_NOTE = (
    "granular-stage task omitted: `Stage` is study-confounded and concentrated in 1-2 "
    "donors per class, so it is not scorable under a donor holdout"
)

# Minimum test-set support per class. Scaled by class rarity: three of the epithelial
# celltypes are tiny dataset-wide (preCiliated 427 cells, Glandular_secretory_FGF7 804,
# preLuminal 2735), and demanding the same absolute support from them as from Glandular
# (13,050) drags whole donors into test and wrecks the 80/10/10 sizing for no benefit.
MIN_CELLTYPE_COMMON = 20     # classes with >= RARE_CLASS_CUTOFF cells dataset-wide
MIN_CELLTYPE_RARE = 5
RARE_CLASS_CUTOFF = 1000
MIN_BINARY_STAGE = 200
MAX_REPAIRS = 10


# ── Helpers ───────────────────────────────────────────────────────────────────

def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def read_obs(path: Path, columns) -> pd.DataFrame:
    """Read obs columns from an h5ad with h5py -- no scanpy, no matrix read."""
    out = {}
    with h5py.File(str(path), "r") as f:
        obs = f["obs"]
        index_key = obs.attrs.get("_index", "_index")
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        raw_index = obs[index_key][:]
        out["_obs_index"] = np.array(
            [v.decode() if isinstance(v, bytes) else v for v in raw_index]
        )
        for col in columns:
            g = obs[col]
            if isinstance(g, h5py.Group):  # categorical
                cats = np.array(
                    [c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]]
                )
                out[col] = np.asarray(cats[g["codes"][:]], dtype=object)
            else:
                v = g[:]
                out[col] = np.array(
                    [x.decode() if isinstance(x, bytes) else x for x in v]
                ) if v.dtype.kind in "SO" else v
    return pd.DataFrame(out)


def strata_counts(meta: pd.DataFrame) -> pd.DataFrame:
    """Per-cell membership of each eval-critical stratum, for coverage checks."""
    celltype = meta["celltype"].astype(str)
    lineage = meta["lineage"].astype(str)
    binary = meta["Binary Stage"].astype(str)

    epi = celltype.str.contains(EPITHELIAL_PATTERN, regex=True)
    mes = lineage == STAGE_LINEAGE

    cols = {}
    for ct in sorted(celltype[epi].unique()):
        cols[f"celltype::{ct}"] = (epi & (celltype == ct)).to_numpy()
    for st in BINARY_STAGES:
        cols[f"binary_stage::{st}"] = (mes & (binary == st)).to_numpy()
    return pd.DataFrame(cols, index=meta.index)


def assign_donors(meta: pd.DataFrame, test_frac: float, val_frac: float,
                  rng: np.random.Generator) -> pd.Series:
    """Assign whole donors to train / val / test, hitting the cell-count targets.

    Longest-processing-time-first bin packing: walk donors largest to smallest and put
    each into whichever split is currently furthest below its target, measured as a
    fraction of that target so the three differently-sized bins compete fairly. Donor
    sizes here span 42 to 14,520 cells, and placing the largest ones while every bin is
    still empty is what keeps the final error small -- a first-come greedy overshoots by
    an entire large donor.

    Assignment is global rather than per study: with only 3 donors in Lai, per-study
    targets cannot be met at all, and 63 donors spread across the studies on their own.
    Study balance is checked and reported by the caller.
    """
    donors = meta.groupby(DONOR_COL, observed=True).size()
    donors = donors[donors > 0]
    total = int(donors.sum())

    targets = {
        "train": (1.0 - test_frac - val_frac) * total,
        "val": val_frac * total,
        "test": test_frac * total,
    }
    filled = {k: 0 for k in targets}
    assignment = {}

    # Shuffle first so that equal-sized donors are ordered deterministically by the split
    # seed rather than by whatever order pandas produced.
    shuffled = donors.iloc[rng.permutation(len(donors))]
    for donor, n in shuffled.sort_values(ascending=False, kind="stable").items():
        split = max(targets, key=lambda s: (targets[s] - filled[s]) / targets[s])
        assignment[donor] = split
        filled[split] += int(n)

    for split in ("train", "val", "test"):
        print(f"  {split:<5} {filled[split]:>7} cells "
              f"({filled[split]/total:.1%}, target {targets[split]/total:.0%})")
    return pd.Series(assignment, name="split")


def repair_test_coverage(meta: pd.DataFrame, donor_split: pd.Series,
                         strata: pd.DataFrame) -> tuple:
    """Move train donors into test until every eval class is adequately represented.

    Returns (donor_split, moves).
    """
    totals = strata.sum()
    minimums = {}
    for col in strata.columns:
        kind = col.split("::", 1)[0]
        if kind == "celltype":
            minimums[col] = (MIN_CELLTYPE_COMMON if totals[col] >= RARE_CLASS_CUTOFF
                             else MIN_CELLTYPE_RARE)
        else:
            minimums[col] = MIN_BINARY_STAGE

    per_donor = strata.groupby(meta[DONOR_COL].to_numpy(), observed=True).sum()
    donor_sizes = meta.groupby(DONOR_COL, observed=True).size()

    moves = []
    for _ in range(MAX_REPAIRS):
        test_donors = donor_split[donor_split == "test"].index
        have = per_donor.loc[per_donor.index.isin(test_donors)].sum()
        deficient = [c for c in strata.columns if have[c] < minimums[c]]
        if not deficient:
            break

        # Fix the largest relative shortfall first.
        col = min(deficient, key=lambda c: have[c] / minimums[c])
        deficit = minimums[col] - have[col]
        candidates = donor_split[donor_split == "train"].index
        carriers = per_donor.loc[per_donor.index.isin(candidates), col]
        carriers = carriers[carriers > 0]
        if carriers.empty:
            break  # nothing left to move; reported below

        # Prefer a donor that closes the whole deficit on its own, and among those the
        # smallest, so the 80/10/10 sizing moves as little as possible. Picking the
        # smallest carrier outright instead would contribute one or two cells and force
        # another move on the next pass.
        enough = carriers[carriers >= deficit]
        donor = (donor_sizes.loc[enough.index].idxmin() if len(enough)
                 else carriers.idxmax())
        donor_split[donor] = "test"
        moves.append({
            "donor": donor, "for_stratum": col,
            "n_cells": int(donor_sizes[donor]),
            "n_stratum_cells": int(per_donor.loc[donor, col]),
        })
        print(f"  repair: moved donor {donor} ({donor_sizes[donor]} cells, "
              f"{int(per_donor.loc[donor, col])} of them {col}) into test")

    # Anything still deficient is fatal: the evaluation would silently score a class that
    # has no test support rather than tell us the split is unusable.
    test_donors = donor_split[donor_split == "test"].index
    have = per_donor.loc[per_donor.index.isin(test_donors)].sum()
    fatal = [
        f"{col} has only {int(have[col])} test cells (< {minimums[col]})"
        for col in strata.columns if have[col] < minimums[col]
    ]
    if fatal:
        raise RuntimeError(
            "Test split does not cover the evaluation labels:\n  " + "\n  ".join(fatal)
        )

    return donor_split, moves


def repair_study_representation(meta: pd.DataFrame, donor_split: pd.Series) -> list:
    """Ensure every study contributes at least one donor to test.

    Assignment is by donor size alone, so a small study can land entirely in train. That
    would make the split partly leave-studies-out, which is not the contrast intended
    here. Moving that study's *smallest* train donor fixes it at minimal cost to the
    80/10/10 sizing; a study whose smallest donor is still large relative to the test set
    is left alone and warned about rather than distorting the sizes.
    """
    donor_study = meta.groupby(DONOR_COL, observed=True)[STUDY_COL].first()
    donor_sizes = meta.groupby(DONOR_COL, observed=True).size()

    moves = []
    for study in sorted(meta[STUDY_COL].unique()):
        study_donors = donor_study[donor_study == study].index
        if (donor_split[study_donors] == "test").any():
            continue

        n_test = int(donor_sizes[donor_split[donor_split == "test"].index].sum())
        candidates = [d for d in study_donors if donor_split[d] == "train"]
        if not candidates:
            print(f"  WARNING: study {study} has no train donor to move into test")
            continue

        donor = donor_sizes.loc[candidates].idxmin()
        n = int(donor_sizes[donor])
        if n > 0.25 * n_test:
            print(f"  WARNING: study {study} absent from test; its smallest donor "
                  f"{donor} has {n} cells (>25% of the {n_test}-cell test set), "
                  f"so it was left in train")
            continue

        donor_split[donor] = "test"
        moves.append({"donor": donor, "for_study": study, "n_cells": n})
        print(f"  representation: moved donor {donor} ({n} cells) into test "
              f"so study {study} is represented")
    return moves


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Build the held-out-donor split.")
    p.add_argument("--test_frac", type=float, default=0.1,
                   help="Target fraction of cells held out for test (default 0.1).")
    p.add_argument("--val_frac", type=float, default=0.1,
                   help="Target fraction of cells held out for validation (default 0.1).")
    args = p.parse_args()

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SPLIT_SEED)

    print(f"Loading tokenized dataset: {DATA_DIR}")
    ds = load_from_disk(str(DATA_DIR))
    n_cells = len(ds)
    tok_idx = np.asarray(ds["idx"], dtype=object)
    print(f"  {n_cells} cells")

    print(f"Loading donor metadata: {ADATA_PATH}")
    obs = read_obs(ADATA_PATH, H5AD_COLS)
    print(f"  {len(obs)} obs rows, {obs[DONOR_COL].nunique()} donors, "
          f"{obs[STUDY_COL].nunique()} studies")

    # Align h5ad obs to the tokenized dataset order.
    if len(obs) == n_cells and np.array_equal(obs["_obs_index"].to_numpy(), tok_idx):
        meta = obs.drop(columns="_obs_index").reset_index(drop=True)
        print("  obs order matches the tokenized dataset exactly")
    else:
        print("  obs order differs; joining on idx")
        obs = obs.set_index("_obs_index")
        missing = set(tok_idx) - set(obs.index)
        if missing:
            raise ValueError(
                f"{len(missing)} tokenized cells have no obs row, e.g. {list(missing)[:5]}"
            )
        meta = obs.loc[tok_idx].reset_index(drop=True)
    assert len(meta) == n_cells

    # ── Assign donors ─────────────────────────────────────────────────────────
    print(f"\nAssigning donors (target test {args.test_frac:.0%}, val {args.val_frac:.0%}):")
    donor_split = assign_donors(meta, args.test_frac, args.val_frac, rng)

    print("\nChecking test-split coverage of the evaluation labels:")
    strata = strata_counts(meta)
    donor_split, moves = repair_test_coverage(meta, donor_split, strata)
    if not moves:
        print("  all evaluation classes adequately represented; no repairs needed")

    print("\nChecking every study is represented in test:")
    study_moves = repair_study_representation(meta, donor_split)
    if not study_moves:
        print("  all studies already represented in test")
    moves = moves + study_moves

    split_label = meta[DONOR_COL].map(donor_split)
    if split_label.isna().any():
        raise RuntimeError("some cells have an unassigned donor")

    all_positions = np.arange(n_cells, dtype=np.int64)
    train_idx = all_positions[(split_label == "train").to_numpy()]
    val_idx = all_positions[(split_label == "val").to_numpy()]
    test_idx = all_positions[(split_label == "test").to_numpy()]

    # ── Sanity ────────────────────────────────────────────────────────────────
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_cells
    for a, b in [(train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)]:
        assert np.intersect1d(a, b).size == 0
    donors_by_split = {
        s: set(meta.loc[split_label == s, DONOR_COL]) for s in ("train", "val", "test")
    }
    assert not donors_by_split["train"] & donors_by_split["val"]
    assert not donors_by_split["train"] & donors_by_split["test"]
    assert not donors_by_split["val"] & donors_by_split["test"]

    print("\nFinal split:")
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        print(f"  {name:<5} {len(idx):>7} cells ({len(idx)/n_cells:.1%}), "
              f"{len(donors_by_split[name]):>2} donors")

    # Assignment is global, so confirm the studies did in fact spread: a study confined to
    # one split would make this a partial leave-studies-out split rather than the
    # donor-level contrast intended.
    study_tab = pd.crosstab(split_label, meta[STUDY_COL])
    one_sided = [s for s in study_tab.columns
                 if study_tab.loc["train", s] == 0 or study_tab.loc["test", s] == 0]
    if one_sided:
        print(f"  WARNING: studies absent from train or test: {one_sided}")
    else:
        print("  all studies represented in both train and test")

    # ── Write ─────────────────────────────────────────────────────────────────
    npz_path = SPLIT_DIR / f"{SPLIT_NAME}.npz"
    np.savez(npz_path, train=train_idx, val=val_idx, test=test_idx)
    print(f"\nWrote {npz_path}")

    donor_table = (
        meta.groupby([DONOR_COL, STUDY_COL], observed=True).size()
        .rename("n_cells").reset_index()
    )
    donor_table["split"] = donor_table[DONOR_COL].map(donor_split)
    donor_table = donor_table.sort_values([STUDY_COL, "split", "n_cells"])
    assign_path = SPLIT_DIR / f"{SPLIT_NAME}_assignment.csv"
    donor_table.to_csv(assign_path, index=False)
    print(f"Wrote {assign_path}")

    meta = meta.assign(split=split_label)
    summary_rows = []
    for col in [STUDY_COL, "celltype", "lineage", "Binary Stage", "Stage"]:
        tab = pd.crosstab(meta["split"], meta[col]).reindex(["train", "val", "test"])
        for level in tab.columns:
            for split in tab.index:
                summary_rows.append(
                    {"variable": col, "level": level, "split": split,
                     "n_cells": int(tab.loc[split, level])}
                )
    summary_path = SPLIT_DIR / f"{SPLIT_NAME}_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    for col in [STUDY_COL, "lineage", "Binary Stage"]:
        print(f"\nsplit x {col}")
        print(pd.crosstab(meta["split"], meta[col]).reindex(["train", "val", "test"]).to_string())

    meta_path = SPLIT_DIR / f"{SPLIT_NAME}_meta.json"
    meta_path.write_text(json.dumps({
        "split_name": SPLIT_NAME,
        "description": (
            f"Held-out donor: whole {DONOR_COL} groups assigned to train/val/test, "
            f"stratified within {STUDY_COL}."
        ),
        "dataset_path": str(DATA_DIR),
        "adata_path": str(ADATA_PATH),
        "n_cells": int(n_cells),
        "donor_col": DONOR_COL,
        "study_col": STUDY_COL,
        "test_frac": args.test_frac,
        "val_frac": args.val_frac,
        "split_seed": SPLIT_SEED,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_donors": {k: len(v) for k, v in donors_by_split.items()},
        "coverage_repairs": moves,
        "granular_stage_task": GRANULAR_STAGE_NOTE,
        "reference_random_split": {"n_train": 250821, "n_val": 31352, "n_test": 31354},
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
    }, indent=2) + "\n")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
