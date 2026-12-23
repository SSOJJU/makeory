"""EP.09 앙코르 · 바이오 실전: 같은 20층 · 같은 한 줄을 혈액 세포 사진에 (BloodMNIST, 28×28 컬러, 8종류).

bn.py의 deep() · init_() 그대로, 입력만 2,352(28×28×3) · 출력 8. SGD 학습률 0.1 · 128장씩 · MNIST 1에폭과 같은 469걸음 (세포 사진 11,959장이라 약 5바퀴).
데이터: BloodMNIST (MedMNIST v2, Yang et al. 2023) bloodmnist.npz — Zenodo 10519652, CC BY 4.0, md5 7053d0359d879ad8a5505303e11de1dc
원본: Acevedo et al. 2020 Data in Brief 30:105474 (바르셀로나 병원 검사실 CellaVision DM96으로 찍은 정상 말초혈액 세포 17,092장)

python3 blood_bn.py --data bloodmnist.npz   # → out/blood_bn.json
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import bn as B

DATA = sys.argv[sys.argv.index("--data") + 1]
STEPS, EVERY = 469, 20
CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # 라벨 0~7 순서 = MedMNIST info.py (basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet)


def load():
    d = np.load(DATA, allow_pickle=False)
    f = lambda k: torch.from_numpy(d[k + "_images"]).permute(0, 3, 1, 2).reshape(-1, 2352).float() / 255
    g = lambda k: torch.from_numpy(d[k + "_labels"].ravel().astype(np.int64))
    return f("train"), g("train"), f("test"), g("test")


@torch.no_grad()
def evaluate(m, x, y):
    m.eval()
    pred = m(x).argmax(1)
    return round((pred == y).float().mean().item(), 4), torch.bincount(pred, minlength=8).tolist()


def train(m, xtr, ytr, xte, yte, seed, lr=0.1):
    """bn.py train()과 같음 (SGD, 128장씩, seed로 섞기) · 469걸음까지 바퀴를 넘겨 계속 (바퀴마다 다시 섞음)."""
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    k, rows = 0, [[0, evaluate(m, xte, yte)[0]]]
    while k < STEPS:
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), 128):
            if k >= STEPS:
                break
            m.train()
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            k += 1
            if k % EVERY == 0 or k == STEPS:
                rows.append([k, evaluate(m, xte, yte)[0]])
    return rows, loss.item()


def main():
    xtr, ytr, xte, yte = load()
    R = {"data": {"train": len(xtr), "test": len(xte), "classes": CLASSES, "test_counts": torch.bincount(yte, minlength=8).tolist(),
                  "majority_share": round(torch.bincount(yte).max().item() / len(yte), 4)}}
    print("data", R["data"], flush=True)
    t = time.perf_counter()
    for name, c in {"plain_default": {"init": "default"}, "plain_he": {"init": "he"}, "bn_default": {"init": "default", "bn": True}}.items():
        runs = []
        for sd in (0, 1, 2):
            m = B.make(sd, d_in=2352, n_out=8, **c)
            rows, last = train(m, xtr, ytr, xte, yte, sd)
            acc, hist = evaluate(m, xte, yte)
            runs.append({"seed": sd, "acc": acc, "pred_hist": hist, "curve": rows, "loss_last": round(last, 4) if last == last else None})
            print(" ", f"{name:14s}", sd, "시험", acc, "예측 분포", hist, flush=True)
        R[name] = {"cfg": c, "runs": runs, "accs": [q["acc"] for q in runs], "mean": round(float(np.mean([q["acc"] for q in runs])), 4)}
        print("  평균", name, R[name]["mean"], flush=True)
    R["total_s"] = round(time.perf_counter() - t, 1)
    B.OUT.mkdir(exist_ok=True)
    (B.OUT / "blood_bn.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print("saved blood_bn.json", R["total_s"], "s")


if __name__ == "__main__":
    main()
