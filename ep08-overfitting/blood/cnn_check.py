"""같은 혈액 세포 데이터에서 모델만 바꾸면? MLP(2352→128→8) 대신 작은 CNN. blood.py의 fit·데이터·나누기를 그대로 씀."""
import json, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import blood as B


class CNN(nn.Module):
    def __init__(self, drop=0.0):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(3, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1)
        self.fc1, self.fc2, self.drop = nn.Linear(64 * 7 * 7, 128), nn.Linear(128, B.NC), nn.Dropout(drop)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x.view(-1, 3, 28, 28))), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))


B.MLP = CNN
xtr, ytr, xte, yte = B.load()
perm = B.split(xtr, ytr)
xs, ys = xtr[perm[:1000]], ytr[perm[:1000]]
R = {"params": sum(p.numel() for p in CNN().parameters())}
for name, kw, x, y, ep in (("cnn_1k", {}, xs, ys, 200), ("cnn_1k_flip_rot", {"rot": True}, xs, ys, 200), ("cnn_all", {}, xtr, ytr, round(2000 * 100 / len(xtr)))):
    runs = []
    for sd in (0, 1, 2):
        m, r = B.fit(x, y, xte, yte, sd, epochs=ep, **kw)
        runs.append({"seed": sd, "train_acc": r["train"]["acc"], "test_acc": r["test"]["acc"], "sec": r["sec"]})
        print(name, sd, runs[-1], flush=True)
    R[name] = {"epochs": ep, "runs": runs, "train_acc": round(float(np.mean([q["train_acc"] for q in runs])), 4),
               "test_acc": round(float(np.mean([q["test_acc"] for q in runs])), 4)}
    print(" ", name, R[name]["train_acc"], R[name]["test_acc"], flush=True)
B.OUT.mkdir(exist_ok=True)
(B.OUT / "blood_cnn.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("params", R["params"])
