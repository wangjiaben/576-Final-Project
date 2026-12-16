import sys
from pathlib import Path
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data, root, run = sys.argv[1:4]
run = Path(run)
run.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data)
df = df[df["label"] >= 0]

def histogram(path):
    img = Image.open(f"{root}/{path}").convert("RGB").resize((256, 256))
    channels = np.concatenate([np.asarray(img).reshape(-1, 3), np.asarray(img.convert("HSV")).reshape(-1, 3)], axis=1)
    return np.concatenate([np.histogram(c, bins=32, range=(0, 256))[0] for c in channels.T]) / len(channels)

features = np.stack([histogram(p) for p in df["path"]])
train, val = (df["split"] == "train").to_numpy(), (df["split"] == "val").to_numpy()
models = {C: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(features[train], df["label"][train]) for C in [0.001, 0.01, 0.1, 1]}
aps = {C: average_precision_score(df["label"][val], f.predict_proba(features[val])[:, 1]) for C, f in models.items()}
best = max(aps, key=aps.get)

print("val AP by C:", aps)
df[~train].assign(score=models[best].predict_proba(features[~train])[:, 1]).to_csv(run / "scores.csv", index=False)
