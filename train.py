import json
import sys
from pathlib import Path
import pandas as pd
import torch
import torchvision

from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torchvision.transforms import v2 as T

EPOCHS, BATCH, SIZE = 8, 16, 448
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def rot90(x):
    return torch.rot90(x, int(torch.randint(4, ())), (1, 2))

train_tf = T.Compose([T.ToImage(), T.RandomResizedCrop(SIZE, scale=(0.7, 1), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD), T.Lambda(rot90)])
eval_tf = T.Compose([T.ToImage(), T.Resize(SIZE), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])

class Crops(torch.utils.data.Dataset):
    def __init__(self, df, root, tf):
        self.paths, self.labels, self.root, self.tf = list(df["path"]), list(df["label"].clip(lower=0)), root, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(f"{self.root}/{self.paths[i]}").convert("RGB")), float(self.labels[i])

def build_model(arch):
    if arch == "pretrained":
        net = torchvision.models.inception_v3(weights="IMAGENET1K_V1")
        net.aux_logits, net.AuxLogits = False, None
    else:
        net = torchvision.models.inception_v3(weights=None, aux_logits=False, init_weights=True)
    net.fc = nn.Linear(2048, 1)
    return net

@torch.no_grad()
def predict(net, df, root):
    net.eval()
    probs = []
    for x, _ in torch.utils.data.DataLoader(Crops(df, root, eval_tf), batch_size=32):
        with torch.autocast("cuda", torch.bfloat16):
            probs.append(torch.sigmoid(net(x.cuda()).float()).squeeze(1).cpu())

    return torch.cat(probs).numpy()

if __name__ == "__main__":
    data, root, run, arch = sys.argv[1:5]
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    df = pd.read_csv(data)
    train, val = df[(df["split"] == "train") & (df["label"] >= 0)], df[df["split"] == "val"]
    loader = torch.utils.data.DataLoader(Crops(train, root, train_tf), batch_size=BATCH, shuffle=True, drop_last=True,
                                     num_workers=4, persistent_workers=True)

    net = build_model(arch).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4 if arch == "pretrained" else 1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * len(loader))
    weight = torch.tensor((train["label"] == 0).sum() / (train["label"] == 1).sum()).cuda()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)

    best, history = -1.0, []
    for epoch in range(EPOCHS):
        net.train()
        total = 0.0
        for x, y in loader:
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(net(x.cuda()).float().squeeze(1), y.float().cuda())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        ap = round(average_precision_score(val["label"], predict(net, val, root)), 6)
        history.append(dict(epoch=epoch + 1, loss=total / len(loader), val_ap=ap))
        print(history[-1], flush=True)
        if ap >= best:
            best = ap
            torch.save(net.state_dict(), run / "model.pt")

    net.load_state_dict(torch.load(run / "model.pt"))
    rest = df[df["split"] != "train"]
    rest.assign(score=predict(net, rest, root)).to_csv(run / "scores.csv", index=False)
    json.dump(history, open(run / "history.json", "w"), indent=1)
