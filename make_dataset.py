import sys
import pandas as pd

manifest, checked, out, mode = sys.argv[1:5]
df = pd.read_csv(manifest).drop_duplicates("path")
df = df[df["nodata"] <= 0.02].copy()
df.loc[df["kind"] == "pool", "split"] = "pool"

if mode != "raw":
    checks = pd.read_csv(checked)
    df = df[~df["path"].isin(checks.loc[checks["battery"] == 0, "path"])]
if mode == "hard":
    mined = pd.read_csv(sys.argv[5]).set_index("path")["battery"]
    hit = df["path"].isin(mined.index)
    df.loc[hit, ["split", "kind"]] = ["train", "mined"]
    df.loc[hit, "label"] = df.loc[hit, "path"].map(mined)

df.to_csv(out, index=False)
print(df.groupby(["split", "kind"]).size().unstack(fill_value=0))
