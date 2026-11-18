"""Per-GP DEG counts across |log2FC| thresholds: does UPR ever lead on raw count?

Ranks all 17 GPs at several |log2FC| cuts, to check whether the per-GP DEG ranking is
robust to the threshold. DEGs are unioned over each GP's MoAs (scGraph pools those
cells). Counts both all DEGs and the on-target subset (DE genes inside the GP's own set).
"""
import glob, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAHOE = os.path.dirname(HERE)
import anndata as ad
a = ad.read_h5ad("/lustre/scratch126/cellgen/lotfollahi/ha11/tripso/tahoe/"
                 "tahoe_subset_moa147_dmso_10pct.h5ad", backed="r")
sym = pd.Series(a.var["gene_symbol"].astype(str).to_numpy(), index=a.var_names.astype(str))
a.file.close()
gpdb = pd.read_csv(os.path.join(TAHOE, "gpdb_tahoe.csv"))
GP = {c: set(pd.unique(gpdb[c].dropna().astype(str))) for c in gpdb.columns}
_F = re.compile(r"^deg_(?P<gp>.+?)__(?P<moa>.+)_vs_DMSO_TF\.csv$")

tabs = {}
for p in sorted(glob.glob(os.path.join(HERE, "deg_*.csv"))):
    m = _F.match(os.path.basename(p))
    d = pd.read_csv(p)
    d["symbol"] = d["token_id"].astype(str).map(sym)
    tabs.setdefault(m.group("gp"), []).append(d.dropna(subset=["symbol", "padj"]))

THRESH = [0.5, 1.0, 1.5, 2.0]
rows = []
for gp, parts in tabs.items():
    r = {"gp": gp, "n_moas": len(parts)}
    for t in THRESH:
        deg, on = set(), set()
        for d in parts:
            s = d[(d["padj"] < 0.05) & (d["log2FoldChange"].abs() > t)]
            deg |= set(s["symbol"]); on |= set(s.loc[s["symbol"].isin(GP[gp]), "symbol"])
        r[f"deg@{t}"] = len(deg); r[f"on@{t}"] = len(on)
    rows.append(r)
df = pd.DataFrame(rows)
pd.set_option("display.width", 220)
for t in THRESH:
    df[f"rk@{t}"] = df[f"deg@{t}"].rank(ascending=False).astype(int)
cols = ["gp", "n_moas"] + [c for t in THRESH for c in (f"deg@{t}", f"rk@{t}", f"on@{t}")]
print("=" * 120)
print("PER-GP DEG COUNTS BY |log2FC| THRESHOLD (padj<0.05; deg = all, on = inside the GP set, rk = rank on deg)")
print("=" * 120)
print(df[cols].sort_values("deg@0.5", ascending=False)
      .to_string(index=False))
print("\nUPR rank on total DEGs at each threshold: "
      + ", ".join(f"|lfc|>{t}: {int(df.loc[df.gp=='UPR', f'rk@{t}'].iloc[0])}" for t in THRESH))
print("MAPK rank on total DEGs at each threshold: "
      + ", ".join(f"|lfc|>{t}: {int(df.loc[df.gp=='MAPK', f'rk@{t}'].iloc[0])}" for t in THRESH))
df.to_csv(os.path.join(HERE, "lfc_sweep_per_gp.csv"), index=False)
