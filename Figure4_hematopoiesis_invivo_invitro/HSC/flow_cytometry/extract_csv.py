#!/usr/bin/env python3
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd


# -------------------- Outputs --------------------

OUTPUT_MAP = {
    # "differentiated_cell_proportion_extended": "differented_cell_proportion_extended.csv",
    "hsc_counts": "hsc_counts.csv",
    # "hsc_prop": "hsc_prop.csv",
    # "differentiated_prop": "differentited_prop.csv",
    "total_live_cells": "total_live_cells.csv",
}


def classify_file(filename: str) -> Optional[str]:
    lower = filename.lower()

    # if lower.startswith("copy of ") and "key%" in lower and lower.endswith(".csv"):
    #     return "differentiated_cell_proportion_extended"

    if "hsc" in lower and lower.endswith(".csv"):
        # if re.search(r"hsc_\.csv$", lower):
        #     return "hsc_prop"
        if re.search(r"hsc\.csv$", lower):
            return "hsc_counts"

    # if ("key_" in lower) and lower.endswith(".csv") and not lower.startswith("copy of "):
    #     return "differentiated_prop"

    if re.search(r"live\.csv$", lower):
        return "total_live_cells"

    return None


# -------------------- Context inference --------------------

@dataclass(frozen=True)
class Context:
    treatment: str
    media: str


def _strip_copy_prefix(stem: str) -> str:
    return re.sub(r"^copy of\s+", "", stem, flags=re.IGNORECASE).strip()


def infer_context(csv_path: Path, root_dir: Path) -> Context:
    stem = _strip_copy_prefix(csv_path.stem)
    tokens = [t for t in stem.split("_") if t]

    media = tokens[0] if len(tokens) >= 1 else None
    treatment = tokens[1] if len(tokens) >= 2 else None

    if media is None or treatment is None:
        # fallback: last dirs above file
        try:
            rel_parts = csv_path.relative_to(root_dir).parts
        except ValueError:
            rel_parts = csv_path.parts
        dirs = list(rel_parts[:-1])
        if len(dirs) >= 2:
            treatment = treatment or dirs[-2]
            media = media or dirs[-1]
        elif len(dirs) == 1:
            treatment = treatment or dirs[-1]
            media = media or "unknown_media"

    if media is None or treatment is None:
        raise ValueError(f"Could not infer media/treatment for: {csv_path}")

    return Context(treatment=str(treatment), media=str(media))


# -------------------- Concentration normalization --------------------

_CONC_SUFFIX_RE = re.compile(r"^(?P<base>.*?)(?:\.(?P<rep>\d+))?$")


def split_concentration(label: str) -> tuple[str, int]:
    """
    Turn:
      '10mM'     -> ('10mM', 0)
      '10mM.1'   -> ('10mM', 1)
      'No inhibitors.2' -> ('No inhibitors', 2)

    Only strips a FINAL ".<digits>" suffix.
    """
    s = str(label).strip()
    m = _CONC_SUFFIX_RE.match(s)
    if not m:
        return s, 0
    base = (m.group("base") or "").strip()
    rep = m.group("rep")
    return base, int(rep) if rep is not None else 0


# -------------------- Transform + checks --------------------

def wide_csv_to_long(df: pd.DataFrame, *, ctx: Context) -> pd.DataFrame:
    if df.shape[1] < 2:
        raise ValueError("Expected at least 2 columns (bio replicate + data columns).")

    df = df.rename(columns={df.columns[0]: "biological_replicate"})

    long_df = df.melt(
        id_vars=["biological_replicate"],
        var_name="concentration_raw",
        value_name="value",
    )

    # Normalize concentration and infer tech replicate
    conc_split = long_df["concentration_raw"].map(split_concentration)
    long_df["concentration"] = conc_split.map(lambda x: x[0])
    long_df["technical_replicate"] = conc_split.map(lambda x: x[1])

    long_df.insert(0, "media", ctx.media)
    long_df.insert(0, "treatment", ctx.treatment)

    long_df["biological_replicate"] = long_df["biological_replicate"].astype(str)
    long_df["concentration"] = long_df["concentration"].astype(str)
    long_df["concentration_raw"] = long_df["concentration_raw"].astype(str)

    return long_df


def assert_three_tech_reps(long_df: pd.DataFrame, *, label: str) -> None:
    """
    Require 3 rows per (treatment, media, biological_replicate, concentration) AFTER normalization.
    """
    group_cols = ["treatment", "media", "biological_replicate", "concentration"]
    counts = long_df.groupby(group_cols, dropna=False).size()
    bad = counts[counts != 3]

    if not bad.empty:
        preview = bad.reset_index(name="n").head(25)
        raise ValueError(
            f"{label}: expected exactly 3 technical replicates per "
            f"(treatment, media, biological_replicate, concentration). "
            f"Offending groups (first 25):\n{preview}"
        )

    # Optional stricter check: tech replicate IDs should be exactly {0,1,2}
    tech_sets = (
        long_df.groupby(group_cols, dropna=False)["technical_replicate"]
        .apply(lambda s: tuple(sorted(set(s))))
    )
    bad_sets = tech_sets[tech_sets != (0, 1, 2)]
    if not bad_sets.empty:
        preview = bad_sets.reset_index(name="tech_reps").head(25)
        raise ValueError(
            f"{label}: found 3 rows per group, but technical_replicate IDs are not (0,1,2) for some groups. "
            f"Example(s):\n{preview}"
        )


# -------------------- IO pipeline --------------------

def iter_csv_files(root_dir: Path) -> Iterable[Path]:
    yield from root_dir.rglob("*.csv")


def build_outputs(root_dir: Path) -> Dict[str, pd.DataFrame]:
    buckets: Dict[str, List[pd.DataFrame]] = {k: [] for k in OUTPUT_MAP.keys()}

    for csv_path in iter_csv_files(root_dir):
        bucket = classify_file(csv_path.name)
        if bucket is None:
            continue

        ctx = infer_context(csv_path, root_dir)
        df = pd.read_csv(csv_path)

        long_df = wide_csv_to_long(df, ctx=ctx)

        # provenance
        try:
            long_df["source_file"] = str(csv_path.relative_to(root_dir))
        except ValueError:
            long_df["source_file"] = str(csv_path)

        buckets[bucket].append(long_df)

    out: Dict[str, pd.DataFrame] = {}
    cols = [
        "treatment",
        "media",
        "biological_replicate",
        "concentration",
        "technical_replicate",
        "concentration_raw",
        "value",
        "source_file",
    ]
    for k, frames in buckets.items():
        out[k] = pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)
    return out


def write_outputs(outputs: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, df in outputs.items():
        if not df.empty:
            assert_three_tech_reps(df, label=key)

        out_path = out_dir / OUTPUT_MAP[key]
        df.to_csv(out_path, index=False)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Extract assay CSVs and write 5 long-format CSV outputs.")
    parser.add_argument("root", type=str, help="Root directory to search recursively for CSVs.")
    parser.add_argument("--out", type=str, default=None, help="Output dir (default: <root>/long_outputs).")
    args = parser.parse_args()

    root_dir = Path(args.root).resolve()
    if not root_dir.is_dir():
        raise SystemExit(f"Not a directory: {root_dir}")

    out_dir = Path(args.out).resolve() if args.out else (root_dir / "long_outputs")

    outputs = build_outputs(root_dir)
    write_outputs(outputs, out_dir)

    print("Wrote:")
    for k in OUTPUT_MAP:
        print(f"  - {out_dir / OUTPUT_MAP[k]}")


if __name__ == "__main__":
    main()
