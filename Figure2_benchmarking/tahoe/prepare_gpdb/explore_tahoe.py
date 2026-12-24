from datasets import load_dataset, concatenate_datasets

# Load drug_metadata across all available splits
ds_dict = load_dataset("tahoebio/Tahoe-100M", "drug_metadata")
print(f"Available splits: {list(ds_dict.keys())}")

all_splits = concatenate_datasets([ds_dict[s] for s in ds_dict])

cols = ["drug", "targets", "moa-broad", "moa-fine"]
df = all_splits.select_columns(cols).to_pandas()

out_path = "tahoe_drug_metadata.parquet"
df.to_parquet(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")

# ── summary stats ──────────────────────────────────────────────
n_moa_broad = df["moa-broad"].nunique()
n_moa_fine  = df["moa-fine"].nunique()
print(f"\nUnique moa-broad: {n_moa_broad}")
print(f"Unique moa-fine:  {n_moa_fine}")

# mean number of unique drugs per class
mean_drugs_per_moa_broad = (
    df.groupby("moa-broad")["drug"].nunique().mean()
)
mean_drugs_per_moa_fine = (
    df.groupby("moa-fine")["drug"].nunique().mean()
)
print(f"\nMean unique drugs per moa-broad class: {mean_drugs_per_moa_broad:.2f}")
print(f"Mean unique drugs per moa-fine class:  {mean_drugs_per_moa_fine:.2f}")

# per-class breakdown
print("\n── Unique drugs per moa-broad ──")
print(df.groupby("moa-broad")["drug"].nunique().sort_values(ascending=False).to_string())

print("\n── Unique drugs per moa-fine ──")
print(df.groupby("moa-fine")["drug"].nunique().sort_values(ascending=False).to_string())
