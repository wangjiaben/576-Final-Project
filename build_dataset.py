import io
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from PIL import Image
from scipy.ndimage import binary_dilation

API = "https://planetarycomputer.microsoft.com/api"
SPLIT = {"TX": "test", "AZ": "val"}
SITES = [(29.168010, -95.445062), (36.808039, -121.781788), (31.191687, -102.317227), (29.678170, -95.001000), (32.116388, -102.528333)]

def get(method, url, **kw):
    for i in range(6):
        try:
            r = requests.request(method, url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 5:
                raise
            time.sleep(2 ** i)

def search(body):
    return get("POST", f"{API}/stac/v1/search", json={"collections": ["naip"], **body}).json()

def latest_items(lat, lon, n):
    hits = search({"intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": n, "sortby": [{"field": "datetime", "direction": "desc"}]})["features"]
    return [(feature["id"], int(feature["properties"]["datetime"][:4])) for feature in hits]

def box(lat, lon, half=250):
    dlat = half / 111_320
    dlon = dlat / math.cos(math.radians(lat))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]

def download(bbox, item, px=512):
    return get("GET", f"{API}/data/v1/item/bbox/{','.join(map(str, bbox))}/{px}x{px}.jpg", params={"collection": "naip", "item": item, "assets": "image", "asset_bidx": "image|1,2,3"}).content

def distance_km(lat, lon, lats, lons):
    la, lo, las, los = map(np.radians, (lat, lon, np.asarray(lats, float), np.asarray(lons, float)))
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((las - la) / 2) ** 2 + np.cos(la) * np.cos(las) * np.sin((los - lo) / 2) ** 2))

def pixels(jpg):
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")).copy()

def crop(job):
    if "item" not in job:
        found = latest_items(job["lat"], job["lon"], 1)
        if not found:
            return None
        job["item"], job["year"] = found[0]
    path = out / f"{job['item']}_{job['lat']:.5f}_{job['lon']:.5f}.jpg"
    if not path.exists():
        bbox = box(job["lat"], job["lon"])
        jpg = download(bbox, job["item"])
        path.write_bytes(jpg)
        img = pixels(jpg)
        if (img.sum(axis=2) < 15).mean() > 0.02:
            for feature in search({"bbox": bbox, "datetime": f"{job['year']}-01-01/{job['year']}-12-31", "limit": 20})["features"]:
                hole = binary_dilation(img.sum(axis=2) < 15, iterations=3)
                if feature["id"] != job["item"] and hole.any():
                    other = pixels(download(bbox, feature["id"]))
                    img[hole & (other.sum(axis=2) >= 15)] = other[hole & (other.sum(axis=2) >= 15)]
            Image.fromarray(img).save(path, quality=92)
    job["path"], job["nodata"] = path.name, float((np.asarray(Image.open(path)).sum(axis=2) < 15).mean())

    return job

def try_crop(job):
    try:
        return crop(job)
    except requests.RequestException as e:
        print("failed", job["plant"], job["kind"], e, flush=True)

if __name__ == "__main__":
    plants = pd.read_csv(sys.argv[1]).rename(columns={"Plant Code": "plant"})
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    big = plants[plants["mw"] >= 5]
    with ThreadPoolExecutor(8) as ex:
        vintages = list(ex.map(lambda row: latest_items(row.lat, row.lon, 50), big.itertuples()))

    rng, jobs = random.Random(0), []
    for row, items in zip(big.itertuples(), vintages):
        base = dict(plant=int(row.plant), state=row.state, mw=row.mw, first_year=int(row.first_year), split=SPLIT.get(row.state, "train"))
        if items and row.first_year < items[0][1]:
            jobs.append(dict(base, kind="pos", label=1, lat=row.lat, lon=row.lon, item=items[0][0], year=items[0][1]))
        before = [it for it in items if it[1] <= row.first_year - 2]
        if before:
            jobs.append(dict(base, kind="before", label=0, lat=row.lat, lon=row.lon, item=before[0][0], year=before[0][1]))
        for kind, n, lo, hi in [("random", 6, 1.5, 8), ("pool", 6 * (base["split"] == "train"), 2, 15)]:
            count = 0
            while count < n:
                dist, bearing = rng.uniform(lo, hi), rng.uniform(0, 2 * math.pi)
                lat = row.lat + dist * math.cos(bearing) / 111.32
                lon = row.lon + dist * math.sin(bearing) / (111.32 * math.cos(math.radians(row.lat)))
                if distance_km(lat, lon, plants["lat"], plants["lon"]).min() >= 1:
                    jobs.append(dict(base, kind=kind, label=0 if kind == "random" else -1, lat=lat, lon=lon))
                    count += 1

    with ThreadPoolExecutor(8) as ex:
        df = pd.DataFrame([job for job in ex.map(try_crop, jobs) if job])
    df.to_csv(sys.argv[3], index=False)
    print(df.groupby(["split", "kind"]).size().unstack(fill_value=0))

    if len(sys.argv) > 4:
        for lat, lon in SITES:
            item = latest_items(lat, lon, 1)[0][0]
            path = Path(sys.argv[4]) / f"{item}_{lat:.4f}_{lon:.4f}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(download(box(lat, lon), item, 800))
