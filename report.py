import json
import sys
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from matplotlib import font_manager
from PIL import Image
from scipy import ndimage
from sklearn.metrics import average_precision_score, precision_recall_curve
from train import eval_tf, build_model

root = Path(sys.argv[1])
figs = root / "figures"

for ttf in (Path.home() / "AppData/Local/Programs/MiKTeX/fonts/truetype/typoland").rglob("Lato-*.ttf"):
    font_manager.fontManager.addfont(str(ttf))
    
INK, SERIES = "#191919", ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
mpl.rcParams.update({
    "font.family": "Lato", "font.size": 8, "text.color": INK, "axes.labelcolor": "#666666", "axes.labelsize": 8,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 6.5, "savefig.dpi": 300,
    "savefig.bbox": "tight"})

NAME = {"pretrained_hn": "Checked + hard negatives", "pretrained": "Checked labels", "scratch": "From scratch", "baseline": "Color histograms", "pretrained_raw": "All survey points"}
COLOR = dict(zip(NAME, SERIES))
TABLE = ["baseline", "scratch", "pretrained_raw", "pretrained", "pretrained_hn"]
FINAL, THRESHOLDS = "pretrained_hn", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def evaluate(name, data):
    s = pd.read_csv(root / "runs" / name / "scores.csv")[["path", "score"]]
    val, test = (data[data["split"] == k].merge(s, on="path") for k in ("val", "test"))
    pred, pos = test["score"] >= 0.5, test["label"] == 1
    tp, fp, fn = int((pred & pos).sum()), int((pred & ~pos).sum()), int((~pred & pos).sum())
    
    return dict(run=name, val_ap=average_precision_score(val["label"], val["score"]), ap=average_precision_score(test["label"], test["score"]), tp=tp, fp=fp, fn=fn, precision=tp / max(tp + fp, 1), recall=tp / (tp + fn), test=test.assign(pred=pred))

def bootstrap(results):
    y = results[FINAL]["test"]["label"].to_numpy()
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    rng, ap, false_alarms = np.random.default_rng(0), {r: [] for r in TABLE}, {r: [] for r in TABLE}
    for _ in range(2000):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for r in TABLE:
            s = results[r]["test"]["score"].to_numpy()[idx]
            ap[r].append(average_precision_score(y[idx], s))
            false_alarms[r].append(((s >= 0.5) & (y[idx] == 0)).sum())
    interval = lambda a: f"[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]"
    
    for r in TABLE:
        print(f"{r:15s} AP {results[r]['ap']:.3f} {interval(ap[r])}")
    for a, b in [("pretrained", "pretrained_raw"), ("pretrained_hn", "pretrained"), ("pretrained", "scratch")]:
        d = np.subtract(ap[a], ap[b])
        print(f"AP {a} - {b}: {d.mean():+.3f} {interval(d)}, above 0 in {(d > 0).mean():.0%} of resamples")
    
    print("false alarms raw - checked:", interval(np.subtract(false_alarms["pretrained_raw"], false_alarms["pretrained"])))

def seeds(data):
    summary = {}
    for name in ["pretrained_raw", "pretrained", "pretrained_hn"]:
        repeats = [evaluate(n, data) for n in (name, f"{name}_s1", f"{name}_s2")]
        summary[name] = {k: [float(r[k]) for r in repeats] for k in ("ap", "val_ap", "tp", "fp", "precision", "recall")}
        print(name, {k: np.round(v, 3).tolist() for k, v in summary[name].items() if k in ("ap", "tp", "fp")})
    
    json.dump(summary, open(root / "runs" / "seeds.json", "w"), indent=1)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def inside(x, y, refs, tol=15):
    return any(r[0] - tol <= x <= r[2] + tol and r[1] - tol <= y <= r[3] + tol for r in refs)


def normalize(c):
    c = np.array(Image.fromarray(c.astype(np.float32)).resize((512, 512), Image.BILINEAR))
    return (c - c.min()) / (c.max() - c.min() + 1e-9)

def evidence(net, path):
    acts = {}
    hooks = [getattr(net, n).register_forward_hook(lambda mod, i, o, n=n: acts.update({n: o})) for n in ("Mixed_6e", "Mixed_7c")]
    logit = net(eval_tf(Image.open(path).convert("RGB"))[None].cuda())[0, 0]
    for h in hooks:
        h.remove()
    g, = torch.autograd.grad(logit, acts["Mixed_6e"])
    cam = torch.einsum("c,chw->hw", net.fc.weight[0], acts["Mixed_7c"][0])
    grad = torch.relu(torch.einsum("c,chw->hw", g[0].mean(dim=(1, 2)), acts["Mixed_6e"][0]))
    
    return torch.sigmoid(logit).item(), normalize(cam.detach().cpu().numpy()), normalize(grad.detach().cpu().numpy())

def box(c, thr):
    lab, n = ndimage.label(c >= thr)
    if n == 0:
        return 0, 0, 511, 511
    ys, xs = np.nonzero(lab == 1 + np.argmax(ndimage.sum(c >= thr, lab, range(1, n + 1))))
    return xs.min(), ys.min(), xs.max(), ys.max()

def locate(data, net):
    boxes = pd.read_csv(root / "data" / "boxes.csv")
    rows = []
    for t in data[data["split"].isin(["val", "test"]) & (data["label"] == 1)].itertuples():
        refs = boxes.loc[boxes["path"] == t.path, ["x0", "y0", "x1", "y1"]].to_numpy().tolist()
        if not refs:
            continue
        p, *maps = evidence(net, root / "data" / "crops" / t.path)
        row = dict(split=t.split, path=t.path, plant=t.plant, mw=t.mw, p=p, survey_on_yard=inside(256, 256, refs))
        for name, c in zip(("cam", "grad"), maps):
            y, x = np.unravel_index(c.argmax(), c.shape)
            row[f"{name}_peak_on_yard"] = inside(x, y, refs)
            for thr in THRESHOLDS:
                b = box(c, thr)
                w, h = b[2] - b[0], b[3] - b[1]
                row[f"{name}_{thr}"] = max(iou(b, r) for r in refs)
                row[f"{name}_{thr}_centred"] = max(iou((256 - w / 2, 256 - h / 2, 256 + w / 2, 256 + h / 2), r) for r in refs)
                row[f"{name}_{thr}_box"] = list(map(int, b))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(root / "runs" / "localization.csv", index=False)
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    found, hit = test["p"] >= 0.5, lambda s: int((s >= 0.5).sum())
    summary = dict(val_sites=len(val), test_sites=len(test), test_found=int(found.sum()), survey_on_yard=int(test["survey_on_yard"].sum()))
    
    for name in ("cam", "grad"):
        best = max(THRESHOLDS, key=lambda t: (hit(val[f"{name}_{t}"]), val[f"{name}_{t}"].mean()))
        size = pd.cut(test["mw"], [5, 20, 100, 1e4], right=False, labels=["5-20", "20-100", "100+"])
        summary[name] = dict(threshold=best, peak_on_yard=int(test[f"{name}_peak_on_yard"].sum()),
                         val_hits={t: hit(val[f"{name}_{t}"]) for t in THRESHOLDS}, test_hits={t: hit(test[f"{name}_{t}"]) for t in THRESHOLDS},
                         test_hits_found=hit(test.loc[found, f"{name}_{best}"]), test_centred_hits=hit(test[f"{name}_{best}_centred"]),
                         test_median_iou=float(test[f"{name}_{best}"].median()),
                         by_size=test.groupby(size, observed=False)[f"{name}_{best}"].agg(lambda s: f"{hit(s)} of {len(s)}").to_dict())
    print(json.dumps(summary, default=str))
    json.dump(summary, open(root / "runs" / "localization.json", "w"), indent=1, default=str)
    
    return summary["cam"]["threshold"]

def crop(path):
    return Image.open(root / "data" / "crops" / path)

def overlay(ax, path, c):
    ax.imshow(crop(path))
    ax.imshow(np.dstack([np.full((512, 512, 3), mpl.colors.to_rgb(SERIES[1])), 0.55 * c ** 2]))
    ax.axis("off")

def bar_chart(ax, g, ymax, pad):
    x = np.arange(len(g))
    ax.bar(x, g["sum"] / g["count"], width=0.5, color=SERIES[0])
    for i, (k, n) in enumerate(zip(g["sum"], g["count"])):
        ax.text(i, k / n + pad, f"{k} of {n}", ha="center", fontsize=7, color=INK)
    ax.set(xticks=x, ylim=(0, ymax))
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="x", visible=False)

def examples():
    tiles = [("Battery\nAngleton, TX", "naip_examples/tx_m_2909553"), ("Battery\nMoss Landing, CA", "naip_examples/ca_m_3612110"),
             ("Battery\nCrane County, TX", "naip_examples/tx_m_3110254"), ("Look-alike\ncontainer port", "naip_examples/tx_m_2909524"),
             ("Survey point in\na solar farm", "naip_examples/tx_m_3210260"),
             ("No battery at\nthe survey point", "crops/ca_m_3612056_sw_10_060_20240622_36.15319_-120.10448")]
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.75), gridspec_kw=dict(wspace=0.04, hspace=0.3))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
    for ax, (title, prefix) in zip(axes.flat, tiles):
        folder, stem = prefix.split("/")
        im = Image.open(next((root / "data" / folder).glob(stem + "*.jpg")))
        bar = 100 / (500 / im.width)
        ax.imshow(im)
        ax.plot([20, 20 + bar], [im.height - 28] * 2, color="white", lw=1.5)
        ax.text(20 + bar / 2, im.height - 40, "100 m", color="white", ha="center", va="bottom", fontsize=5.5)
        ax.set_title(title, fontsize=6.5, pad=2, linespacing=1.1)
        ax.axis("off")
    fig.savefig(figs / "report_examples.png")

def check():
    man = pd.read_csv(root / "data" / "manifest.csv").drop_duplicates("path")
    chk = man[man["kind"] == "pos"].merge(pd.read_csv(root / "data" / "checked.csv"), on="path")
    region = chk["state"].where(chk["state"].isin(["CA", "TX", "AZ"]), "Other")
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    bar_chart(ax, chk.groupby(region)["battery"].agg(["sum", "count"]).loc[["CA", "TX", "AZ", "Other"]], 0.78, 0.02)
    ax.set(xticklabels=["California", "Texas", "Arizona", "Other states"], ylabel="Survey points with\na visible battery yard")
    fig.savefig(figs / "report_check.png")

def curves():
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    for name, label, color in (("pretrained", "Pretrained", SERIES[1]), ("scratch", "From scratch", SERIES[2])):
        for s, run in enumerate([name, f"{name}_s1", f"{name}_s2"]):
            if (root / "runs" / run / "history.json").exists():
                h = pd.DataFrame(json.load(open(root / "runs" / run / "history.json")))
                ax.plot(h["epoch"], h["val_ap"], color=color, lw=1.4 if s == 0 else 0.8, alpha=1 if s == 0 else 0.6,
                        label=None if s else label)
    ax.set(xlabel="Epoch", ylabel="Validation AP (Arizona)", ylim=(0, 1.03), xlim=(0.8, 8.2), xticks=range(1, 9))
    ax.legend(loc="center right")
    fig.savefig(figs / "report_training.png")

def precision_recall(results):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for name in ["pretrained_hn", "pretrained", "pretrained_raw", "scratch", "baseline"]:
        p, r, _ = precision_recall_curve(results[name]["test"]["label"], results[name]["test"]["score"])
        ax.plot(r, p, color=COLOR[name], label=f"{NAME[name]} ({results[name]['ap']:.2f})", drawstyle="steps-post")
        ax.plot(results[name]["recall"], results[name]["precision"], "o", ms=5, color=COLOR[name], mec="white", mew=1)
    ax.set(xlabel="Texas recall", ylabel="Texas precision", xlim=(0, 1.02), ylim=(0, 1.04))
    ax.legend(loc="center", bbox_to_anchor=(0.4, 0.46), handlelength=1.2, borderaxespad=0,
              title="Test AP in parentheses, dots mark p = 0.5", title_fontsize=6.5, alignment="left")
    fig.savefig(figs / "report_pr.png")

def size_recall(r):
    test = r["test"][r["test"]["label"] == 1]
    g = test.groupby(pd.cut(test["mw"], [5, 20, 100, 1e4], right=False, labels=["5 to 20 MW", "20 to 100 MW", "100 MW or more"]),
                   observed=False)["pred"].agg(["sum", "count"])
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    bar_chart(ax, g, 1.2, 0.03)
    ax.set(xticklabels=g.index, ylabel="Texas recall\nat p = 0.5", yticks=[0, 0.5, 1])
    fig.savefig(figs / "report_size.png")

def boxes(net, thr, plants):
    loc, refs = pd.read_csv(root / "runs" / "localization.csv"), pd.read_csv(root / "data" / "boxes.csv")
    fig, axes = plt.subplots(1, len(plants), figsize=(7.16, 7.16 / len(plants) + 0.25))
    for ax, plant in zip(axes, plants):
        row = loc[(loc["split"] == "test") & (loc["plant"] == plant)].iloc[0]
        _, c, _ = evidence(net, root / "data" / "crops" / row["path"])
        x0, y0, x1, y1 = box(c, thr)
        overlay(ax, row["path"], c)
        for r in refs[refs["path"] == row["path"]].itertuples():
            ax.add_patch(plt.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="white", lw=1.2, ls="--"))
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=SERIES[1], lw=1.6))
        ax.plot(256, 256, "+", color="white", ms=7, mew=1.5)
        ax.set_title(f"{row['mw']:.0f} MW, IoU {row[f'cam_{thr}']:.2f}", fontsize=7.5, pad=3)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0.03)
    fig.savefig(figs / "report_boxes.png")

def pipeline(net, thr, point, kept, dropped):
    fig = plt.figure(figsize=(3.4, 3.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop(point))
    ax.plot(256, 256, "o", ms=26, mfc="none", mec="white", mew=4)
    ax.plot(256, 256, "o", ms=6, color="white")
    ax.axis("off")
    fig.savefig(figs / "pipe_point.png", bbox_inches=None, dpi=200)

    fig = plt.figure(figsize=(3.4, 3.4))
    for k, (path, word) in enumerate([(p, "kept") for p in kept] + [(p, "dropped") for p in dropped]):
        ax = fig.add_axes([k % 2 * 0.51, 0.51 - k // 2 * 0.51, 0.49, 0.49])
        ax.imshow(crop(path))
        ax.text(256, 490, word, ha="center", va="bottom", fontsize=15, color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc=INK, ec="none", alpha=0.75))
        ax.axis("off")
    fig.savefig(figs / "pipe_check.png", bbox_inches=None, dpi=200)

    prob, c, _ = evidence(net, root / "data" / "crops" / point)
    x0, y0, x1, y1 = box(c, thr)
    fig = plt.figure(figsize=(1.6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1])
    overlay(ax, point, c)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.4))
    ax.text(14, 498, f"p = {prob:.2f}", fontsize=7, color="white", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc=INK, ec="none", alpha=0.75))
    fig.savefig(figs / "report_pipe_cam.png", bbox_inches=None)

def errors(tiles):
    fig, axes = plt.subplots(1, len(tiles), figsize=(3.6 * len(tiles), 4.0))
    for ax, (path, title) in zip(axes, tiles):
        ax.imshow(crop(path))
        ax.set_title(title, fontsize=19, pad=6)
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0.03)
    fig.savefig(figs / "report_errors.png", dpi=200)

def scans(counties):
    chk, plants = pd.read_csv(root / "data" / "scan_checked.csv"), pd.read_csv(root / "data" / "battery_plants_2025.csv")
    fig, axes = plt.subplots(1, len(counties), figsize=(7.16, 3.3), gridspec_kw=dict(wspace=0.08))
    for ax, county in zip(axes, counties):
        scan = pd.read_csv(root / "runs" / f"scan_{county.lower()}.csv")
        sites = pd.read_csv(root / "runs" / f"scan_{county.lower()}_sites.csv").merge(
            chk[chk["county"] == county][["rank", "battery"]], on="rank", how="left")
        ax.scatter(scan["lon"], scan["lat"], s=0.4, c="#e7e7e7", marker="s", linewidths=0, rasterized=True)
        local = plants[(plants["state"] == "TX") & (plants["county"].str.lower() == county.lower())]
        ax.scatter(local["lon"], local["lat"], s=60, facecolors="none", edgecolors=INK, linewidths=0.9,
                   label="Battery plant in the survey")
        new = sites["listed_km"] > 2
        for keep, color, marker, size, label in [
                (sites["battery"] == 0, "#999999", "x", 10, "Detection, not a battery"),
                ((sites["battery"] == 1) & ~new, SERIES[0], "o", 16, "Detection, listed battery"),
                ((sites["battery"] == 1) & new, SERIES[1], "o", 22, "Detection, battery not in the survey")]:
            if keep.any():
                ax.scatter(sites.loc[keep, "lon"], sites.loc[keep, "lat"], s=size, c=color, marker=marker,
                           linewidths=0.8 if marker == "x" else 0.5, edgecolors="white" if marker == "o" else None,
                           label=label, zorder=3)
        ax.set_aspect(1 / np.cos(np.radians(scan["lat"].mean())))
        ax.set_title(f"{county} County, {len(scan):,} crops", fontsize=8)
        ax.axis("off")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.04, 0.02), ncol=3, frameon=False, handletextpad=0.3,
                   columnspacing=1.0)
    fig.savefig(figs / "report_scan.png")


if __name__ == "__main__":
    data = pd.read_csv(root / "data" / "dataset.csv")
    data = data[data["label"] >= 0]
    results = {n: evaluate(n, data) for n in TABLE}
    rows = [{k: v for k, v in r.items() if k != "test"} for r in results.values()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    json.dump(rows, open(root / "runs" / "results.json", "w"), indent=1, default=float)
    bootstrap(results)
    seeds(data)
    net = build_model("pretrained").cuda().eval()
    net.load_state_dict(torch.load(root / "runs" / FINAL / "model.pt"))
    thr = locate(data, net)
    examples()
    check()
    curves()
    precision_recall(results)
    size_recall(results[FINAL])
    boxes(net, thr, [64528, 65259, 66927, 66170])
    pipeline(net, thr, "ca_m_3411822_se_11_060_20240506_34.68325_-118.30530.jpg",
             ["ca_m_3311426_nw_11_060_20240503_33.57345_-114.81454.jpg", "ca_m_3411760_ne_11_060_20240507_34.09030_-117.53430.jpg"],
             ["az_m_3311259_SE_12_060_20250610_33.02111_-112.66139.jpg", "ca_m_3211715_ne_11_060_20240506_32.83289_-117.13229.jpg"])
    errors([("ca_m_3411610_ne_11_060_20240512_34.86609_-116.75498.jpg", "No battery listed nearby"),
            ("tx_m_3209716_se_14_060_20241026_32.79851_-97.01313.jpg", "False alarm, trailer lot"),
            ("tx_m_3009923_nw_14_060_20181114_20190503_30.73775_-99.23178.jpg", "False alarm, substation"),
            ("tx_m_2609856_nw_14_060_20241015_26.23068_-98.11404.jpg", "Missed 10 MW site, p = 0.23")])
    scans(["Brazoria", "Reeves"])
