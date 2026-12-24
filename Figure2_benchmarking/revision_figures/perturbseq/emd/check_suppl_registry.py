"""Pre-flight check for the suppl-only Tripso EMD arms (see ../../submit_emd_suppl.sh).

Runs in seconds and answers the two things that would otherwise only surface after a 150G
job had already loaded its embeddings:

  1. Do the three SUPPL_RUNS arms resolve to embedding splits that exist on disk?
  2. Is the main figures' model set (MODEL_ORDER) free of the suppl-only arms?

Exits non-zero on either failure, so the chained compute jobs never start on a broken
registry. Run with the ``tahoe_2026`` venv.
"""

import os
import sys

import distribution_metrics as dm
import plot_emd_mixscale_spearman as pl

# The main figures' model set, written out rather than derived, so
# this is a real assertion and not a tautology.
EXPECTED_MODEL_ORDER = [
    "Tripso_GF_frozen", "Tripso_GF_train", "Tripso_T_frozen", "Tripso_T_train",
    "Tripso_S_frozen", "Tripso_S_train",
    "Geneformer-95M", "Geneformer-104M", "scGPT", "STATE", "Tahoe_70M", "scFoundation",
]
EXPECTED_SUPPL = ["Tripso_Random_frozen", "Tripso_Random_train", "Tripso_GF_frozen_mean"]
# Tripso_Random_train has no seed 0; the scGraph suppl figure marks it n=2.
EXPECTED_SEEDS = {"Tripso_Random_frozen": 3, "Tripso_Random_train": 2,
                  "Tripso_GF_frozen_mean": 3}

failures = []


def check(ok, msg):
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        failures.append(msg)


print("1. Main figures' model set is unchanged")
check(dm.MODEL_ORDER == EXPECTED_MODEL_ORDER,
      f"MODEL_ORDER == the 12 main-figure models (got {dm.MODEL_ORDER})")
check(dm.SUPPL_MODELS == EXPECTED_SUPPL,
      f"SUPPL_MODELS == {EXPECTED_SUPPL} (got {dm.SUPPL_MODELS})")
check(not set(dm.SUPPL_MODELS) & set(dm.MODEL_ORDER),
      "no suppl arm is in MODEL_ORDER")
check(dm.SUPPL_MODEL_ORDER == dm.TRIPSO_MODELS + dm.SUPPL_MODELS,
      "SUPPL_MODEL_ORDER == freeze grid + suppl arms (9 arms)")
check(len(dm.SUPPL_MODEL_ORDER) == 9,
      f"suppl figure plots 9 arms (got {len(dm.SUPPL_MODEL_ORDER)})")

print("\n2. Colour classes")
for m in dm.SUPPL_MODEL_ORDER:
    kind = pl._kind(m)
    want = ("random" if m.startswith("Tripso_Random")
            else "mean" if m.endswith("_mean") else "tripso")
    check(kind == want, f"{m} -> {kind}")

print("\n3. Suppl arms are computable and their embeddings are on disk")
for emb, (label, run, sub) in dm.SUPPL_RUNS.items():
    check(emb in dm.COMPUTE_MODELS, f"{emb} is a valid --model_name")
    n_ok = 0
    for seed, paths in dm.MODEL_PATHS[emb].items():
        present = [p for p in paths if os.path.isfile(os.path.join(p, "state.json"))]
        if len(present) == len(paths):
            n_ok += 1
        elif present:
            print(f"       [note] {label} seed {seed}: only {len(present)}/{len(paths)} "
                  f"splits written")
        else:
            print(f"       [note] {label} seed {seed}: no embeddings ({run}/{sub})")
    check(n_ok == EXPECTED_SEEDS[label],
          f"{label} has {n_ok} complete seed(s), expected {EXPECTED_SEEDS[label]}")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED -- not starting the compute jobs")
    sys.exit(1)
print("All checks passed.")
