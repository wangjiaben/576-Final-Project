import sys
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
year = src.rstrip("/\\")[-4:]

def read_sheet(name, tab="Operable"):
    df = pd.read_excel(f"{src}/{name}_Y{year}.xlsx", sheet_name=tab, skiprows=1)
    return df[pd.to_numeric(df["Plant Code"], errors="coerce").notna()]

storage = read_sheet("3_4_Energy_Storage")
storage = storage[storage["Technology"] == "Batteries"]
gen = read_sheet("3_1_Generator")
plants = read_sheet("2___Plant", "Plant")

alone = gen.groupby("Plant Code")["Prime Mover"].agg(lambda pm: set(pm) == {"BA"})
df = (storage.groupby("Plant Code")
      .agg(name=("Plant Name", "first"), state=("State", "first"), county=("County", "first"),
           mw=("Nameplate Capacity (MW)", "sum"), mwh=("Nameplate Energy Capacity (MWh)", "sum"),
           first_year=("Operating Year", "min"), last_year=("Operating Year", "max"),
           enclosure=("Storage Enclosure Type", lambda s: "/".join(sorted(set(s.dropna().astype(str))))))
      .join(alone.rename("standalone"))
      .join(plants.set_index("Plant Code")[["Latitude", "Longitude"]]))
df = df.rename(columns={"Latitude": "lat", "Longitude": "lon"})

assert df["standalone"].notna().all() and df["lat"].between(17, 72).all(), "plant join failed"
df.to_csv(out)
print(len(df), "battery plants,", (df["mw"] >= 5).sum(), "of at least 5 MW")
