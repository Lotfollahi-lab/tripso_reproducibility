import pandas as pd
import numpy as np
import re

# List of marker names we want to keep
MARKERS = [
    "CD7+","CD10+","CD14+","CD15+","CD16+","CD19+","CD34+",
    "CD34+/CD10-CD7-/GMPs","CD34+CD45RA-","CD34+CD45RA-/CD90+EPCR+",
    "CD38+","CD41+","CD45+","CD45RA+","CD49c+","CD49f+",
    "CD56+","CD90+","CD117+","CD123+","CD135+","CD184+",
    "CD235a+","EPCR+","HLADR++"
]


def tidy_sheet(df_raw: pd.DataFrame, sheet_name: str) -> pd.DataFrame:
    """
    Convert a single sheet into long format with columns:
    Experiment, Sample, Sample type, Media, SEC61, Live, Marker, Proportion
    """

    # 1. Find the header row: first row whose first column contains 'Sample'
    first_col = df_raw.iloc[:, 0].astype(str)
    header_idx = df_raw.index[first_col.str.contains("Sample", na=False)][0]
    header = df_raw.iloc[header_idx, :]

    # 2. Identify key column indices from the original header row
    # Sample column
    sample_idx = header[header.astype(str).str.contains("Sample", na=False)].index[0]

    # Live column: header starting with 'Live' (covers 'Live' and 'Live | Freq. of Parent')
    live_candidates = header[header.astype(str).str.startswith("Live")].index
    if len(live_candidates) == 0:
        raise ValueError(f"No 'Live' column found in sheet '{sheet_name}'")
    live_idx = live_candidates[0]

    # Annotation columns: Sample type, Media, SEC61
    annot_indices = {}
    for name in ["Sample type", "Media", "SEC61"]:
        matches = header[header.astype(str).str.strip() == name].index
        if len(matches):
            annot_indices[name] = matches[0]

    # Marker columns: look for headers whose "base" matches our marker list
    # and which are *not* Count/Actual count columns
    marker_idx_map = {}
    for idx, val in header.items():
        s = str(val)
        base = re.split(r"\s*\|\s*", s)[0].replace(":", "").strip()
        if base in MARKERS and "Count" not in s and "Actual count" not in s:
            marker_idx_map[idx] = base

    # Columns to keep: Sample, Live, annotations, marker columns
    use_cols = set([sample_idx, live_idx] + list(marker_idx_map.keys()) + list(annot_indices.values()))
    data = df_raw.iloc[header_idx + 1 :, sorted(use_cols)].copy()

    # 3. Rename columns to clean names
    new_cols = []
    for col in data.columns:
        if col == sample_idx:
            new_cols.append("Sample")
        elif col == live_idx:
            new_cols.append("Live")
        elif col in annot_indices.values():
            name = [k for k, v in annot_indices.items() if v == col][0]
            new_cols.append(name)
        elif col in marker_idx_map:
            new_cols.append(marker_idx_map[col])
        else:
            # fallback: cleaned version of original header (shouldn’t really happen)
            s = str(header[col])
            base = re.split(r"\s*\|\s*", s)[0].replace(":", "").strip()
            new_cols.append(base)
    data.columns = new_cols

    # 4. Remove empty and non-data rows
    data = data.dropna(how="all")                      # completely empty rows
    data = data[~data["Sample"].isna()]                # rows without Sample
    data = data[data["Sample"].astype(str).str.strip() != ""]
    data = data[~data["Sample"].astype(str).str.contains("Sample", case=False)]

    # 5. Forward-fill merged annotation cells (Sample type, Media, SEC61)
    for col in ["Sample type", "Media", "SEC61"]:
        if col in data.columns:
            data[col] = data[col].ffill()

    # 6. Melt to long format over marker columns
    marker_cols = [m for m in MARKERS if m in data.columns]

    id_vars = ["Sample"]
    for col in ["Sample type", "Media", "SEC61", "Live"]:
        if col in data.columns:
            id_vars.append(col)

    long_df = data.melt(
        id_vars=id_vars,
        value_vars=marker_cols,
        var_name="Marker",
        value_name="Proportion",
    )

    # Ensure all requested id columns exist
    for col in ["Sample type", "Media", "SEC61", "Live"]:
        if col not in long_df.columns:
            long_df[col] = np.nan

    # Add Experiment column and set final column order
    long_df.insert(0, "Experiment", sheet_name)
    long_df = long_df[
        ["Experiment", "Sample", "Sample type", "Media", "SEC61", "Live", "Marker", "Proportion"]
    ]

    return long_df


def tidy_excel_to_long(path: str) -> pd.DataFrame:
    """
    Read the Excel file at `path` and return a single long-format DataFrame
    combining all sheets.
    """
    xls = pd.ExcelFile(path)
    all_long = []

    for sheet in xls.sheet_names:
        df_raw = pd.read_excel(path, sheet_name=sheet, header=None)
        long_df = tidy_sheet(df_raw, sheet)
        all_long.append(long_df)

    result = pd.concat(all_long, ignore_index=True)
    return result


if __name__ == "__main__":
    excel_path = "graphpad_CSV_files/LPHO07_analysis_final_updated_pHSC_frequencies.xlsx"
    long_df = tidy_excel_to_long(excel_path)

    # Inspect results
    print(long_df.head())
    print(long_df.shape)

    # save to CSV
    long_df.to_csv("graphpad_CSV_files/marker_proportion.csv", index=False)
