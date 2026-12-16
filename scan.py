import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from matplotlib.path import Path as Polygon
from PIL import Image
from requests import RequestException
from build_dataset import box, download, distance_km, search
from train import build_model, predict

root, county, crops = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out = root / "runs" / f"scan_{county.lower()}.csv"

def tiles(bounds):
    body = dict(bbox=bounds, query={"naip:state": {"eq": "tx"}}, limit=1, sortby=[{"field": "datetime", "direction": "desc"}])
    year = search(body)["features"][0]["properties"]["datetime"][:4]
    body, features = dict(body, datetime=f"{year}-01-01/{year}-12-31", limit=500), []
    while body:
        page = search(body)
        features += page["features"]
        body = next((link["body"] for link in page["links"] if link["rel"] == "next"), None)
    rings = [np.array(f["geometry"]["coordinates"][0]) for f in features]

    return int(year), [(f["id"], Polygon(r), *r.min(axis=0), *r.max(axis=0)) for f, r in zip(features, rings)]

def fetch_cell(job):
    lat, lon, item = job
    path = crops / f"{item}_{lat:.5f}_{lon:.5f}.jpg"
    if not path.exists():
        try:
            path.write_bytes(download(box(lat, lon), item))
        except RequestException as e:
            print("failed", lat, lon, e, flush=True)
            return None
    return path.name, float((np.asarray(Image.open(path)).sum(axis=2) < 15).mean())

if not out.exists():
    outline = np.array(next(f for f in json.load(open(root / "data" / "counties.geojson"))["features"]
                         if f["properties"]["BASENAME"] == county)["geometry"]["coordinates"][0])
    year, items = tiles([*outline.min(axis=0), *outline.max(axis=0)])
    jobs, dlat = [], 500 / 111_320
    for lat in np.arange(outline[:, 1].min() + dlat / 2, outline[:, 1].max(), dlat):
        dlon = dlat / math.cos(math.radians(lat))
        lons = np.arange(outline[:, 0].min() + dlon / 2, outline[:, 0].max(), dlon)
        for lon in lons[Polygon(outline).contains_points(np.c_[lons, np.full_like(lons, lat)])]:
            near = [(i, footprint) for i, footprint, x0, y0, x1, y1 in items if x0 <= lon <= x1 and y0 <= lat <= y1]
            corners = [(lon + sx * dlon / 2, lat + sy * dlat / 2) for sx in (-1, 1) for sy in (-1, 1)]
            chosen = ([i for i, footprint in near if footprint.contains_points(corners).all()]
                    or [i for i, footprint in near if footprint.contains_point((lon, lat))])
            if chosen:
                jobs.append((round(lat, 5), round(lon, 5), chosen[0]))

    crops.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        df = pd.DataFrame([dict(lat=j[0], lon=j[1], item=j[2], year=year, path=got[0], nodata=got[1])
                           for j, got in zip(jobs, ex.map(fetch_cell, jobs)) if got])

    net = build_model("pretrained").cuda()
    net.load_state_dict(torch.load(root / "runs" / "pretrained_hn" / "model.pt"))
    df["score"] = predict(net, df.assign(label=0), crops)
    df.to_csv(out, index=False)

scan = pd.read_csv(out)
detections = scan[scan["score"] >= 0.5].sort_values("score", ascending=False).reset_index(drop=True)
parent = list(range(len(detections)))

def leader(i):
    while parent[i] != i:
        i = parent[i]
    return i

for i in range(len(detections)):
    for j in np.nonzero(distance_km(detections["lat"][i], detections["lon"][i], detections["lat"], detections["lon"]) < 0.75)[0]:
        parent[leader(int(j))] = leader(i)
detections["site"] = [leader(i) for i in range(len(detections))]

plants = pd.read_csv(root / "data" / "battery_plants_2025.csv")
sites = (detections.groupby("site").agg(score=("score", "max"), crops=("score", "size"), path=("path", "first"),
                                 lat=("lat", "first"), lon=("lon", "first"))
         .sort_values("score", ascending=False).reset_index(drop=True))
sites["listed_km"] = [distance_km(a, b, plants["lat"], plants["lon"]).min() for a, b in zip(sites["lat"], sites["lon"])]

sites.to_csv(root / "runs" / f"scan_{county.lower()}_sites.csv", index_label="rank")
print(f"{county}: {len(scan)} crops, {len(detections)} at p >= 0.5 in {len(sites)} sites")

checked = root / "data" / "scan_checked.csv"
if checked.exists():
    checks = pd.read_csv(checked)
    batteries = sites.loc[checks.loc[(checks["county"] == county) & (checks["battery"] == 1), "rank"]]
    local = plants[(plants["state"] == "TX") & (plants["county"] == county)]
    print(local.assign(battery_km=[distance_km(a, b, batteries["lat"], batteries["lon"]).min() for a, b in zip(local["lat"], local["lon"])])
          [["name", "mw", "first_year", "battery_km"]].round(2).to_string(index=False))
