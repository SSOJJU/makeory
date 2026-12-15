"""EP.01 실험: 같은 문제(MNIST 손글씨 숫자 10종)를 세 가지 방법으로 풀고 실제로 잰다.

A. 규칙 기반  — 사람이 정한 규칙(구멍 수·구멍 위치·가로세로 비율·획 위치). 정답 라벨로 학습하지 않음.
               규칙을 하나씩 늘린 v1~v4를 모두 재서 '규칙을 늘릴수록' 곡선을 만든다.
B. 머신러닝   — B1 픽셀 그대로 + 로지스틱 회귀, B2 사람이 설계한 특징(HOG) + 선형 SVM.
               규제 세기 C는 학습용에서 떼어 낸 검증용 1만 장으로 고름.
C. 딥러닝     — 픽셀 그대로 + 작은 CNN(PyTorch). 시드 3개로 반복해 평균과 편차.
덤. 시험 그림을 오른쪽으로 2픽셀 민 뒤 같은 모델로 다시 잼 (픽셀을 따로 보는 모델이 위치 변화에 약한지 확인).

영상에 나오는 숫자는 전부 여기서 나온 results.json을 그대로 씀 (손으로 옮겨 적지 않음).

python3 three_ways.py            # 전체 (4코어 ARM CPU에서 약 10분)
python3 three_ways.py --quick    # 동작 확인용 (데이터 일부)
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.ndimage as ndi
import sklearn
import skimage
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
QUICK = "--quick" in sys.argv
SEEDS = [0, 1, 2]


def load_mnist():
    tr = torchvision.datasets.MNIST(DATA, train=True, download=True)
    te = torchvision.datasets.MNIST(DATA, train=False, download=True)
    xtr, ytr = tr.data.numpy().astype(np.float32) / 255, tr.targets.numpy()
    xte, yte = te.data.numpy().astype(np.float32) / 255, te.targets.numpy()
    if QUICK:
        xtr, ytr, xte, yte = xtr[:6000], ytr[:6000], xte[:2000], yte[:2000]
    return xtr, ytr, xte, yte


def shift_right(x, k=2):
    """그림 전체를 오른쪽으로 k픽셀 밀기 (빈 곳은 0). MNIST 숫자는 가장자리에 4픽셀 여백이 있어 잘리지 않음."""
    y = np.zeros_like(x)
    y[:, :, k:] = x[:, :, :-k]
    return y


# ---------------------------------------------------------------- A. 규칙 기반
def shape_features(img):
    """한 장에서 사람이 이해할 수 있는 모양 특징을 뽑음."""
    ink = img > 0.5
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return None
    c = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = c.shape
    # 구멍: 테두리에 닿지 않는 배경 덩어리 (4-이웃, 4픽셀 미만은 잡음으로 무시)
    bg, n = ndi.label(~np.pad(c, 1))
    edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    holes = [k for k in range(1, n + 1) if k not in edge and (bg == k).sum() >= 4]
    hole_y = float(np.mean([np.nonzero(bg == k)[0].mean() - 1 for k in holes]) / h) if holes else None
    mass = c.sum()
    rows = c.sum(1) / w
    return {
        "holes": len(holes),
        "hole_y": hole_y,                                      # 구멍 높이 (0=위, 1=아래)
        "aspect": w / h,                                       # 가로/세로
        "top_mass": float(c[: h // 2].sum() / mass),           # 위쪽 절반 잉크 비율
        "left_mass": float(c[:, : w // 2].sum() / mass),       # 왼쪽 절반 잉크 비율
        "top_bar": float(rows[: max(1, h // 5)].max()),        # 위쪽 1/5 안의 가장 긴 가로획
        "bottom_bar": float(rows[-max(1, h // 5):].max()),     # 아래쪽 1/5 안의 가장 긴 가로획
        "topleft_mass": float(c[: h // 2, : w // 2].sum() / mass),
    }


def rule_v1(f):  # 구멍 개수만
    return {2: 8, 1: 0}.get(f["holes"], 1)


def rule_v2(f):  # + 구멍 위치
    if f["holes"] >= 2:
        return 8
    if f["holes"] == 1:
        return 9 if f["hole_y"] < 0.42 else 6 if f["hole_y"] > 0.58 else 0
    return 1


def rule_v3(f):  # + 가로세로 비율 (구멍 없는 넓은 숫자는 일단 7)
    if f["holes"] >= 1:
        return rule_v2(f)
    return 1 if f["aspect"] < 0.5 else 7


def rule_v4(f):  # + 획 위치 (구멍 없는 넓은 숫자 2·3·4·5·7 가르기)
    if f["holes"] >= 1 or f["aspect"] < 0.5:
        return rule_v3(f)
    if f["bottom_bar"] > 0.6:
        return 2
    if f["top_bar"] > 0.6 and f["top_mass"] > 0.55:
        return 7 if f["topleft_mass"] < 0.3 else 5
    if f["left_mass"] < 0.4:
        return 3
    return 4


RULES = {"v1_holes": rule_v1, "v2_hole_position": rule_v2, "v3_aspect": rule_v3, "v4_strokes": rule_v4}
RULE_COUNT = {"v1_holes": 3, "v2_hole_position": 5, "v3_aspect": 6, "v4_strokes": 10}  # if 분기 수


def run_rules(x, y):
    t = time.perf_counter()
    feats = [shape_features(im) for im in x]
    out = {}
    for name, fn in RULES.items():
        pred = np.array([fn(f) if f else 1 for f in feats])
        out[name] = {"acc": float((pred == y).mean()), "rules": RULE_COUNT[name], "pred": pred}
    return out, time.perf_counter() - t


# ---------------------------------------------------------------- B. 머신러닝
def pick_C(make, X, y, grid):
    """학습용 6만 장의 마지막 1만 장을 검증용으로 떼어 규제 세기 C를 고름 (시험용 1만 장은 마지막에 한 번만 씀)."""
    n_val = min(10000, len(X) // 6)
    scores = {}
    for C in grid:
        m = make(C).fit(X[:-n_val], y[:-n_val])
        scores[C] = float((m.predict(X[-n_val:]) == y[-n_val:]).mean())
        print(f"  C={C} val_acc={scores[C]:.4f}", flush=True)
    best = max(scores, key=scores.get)
    return best, {str(k): v for k, v in scores.items()}


def hog_all(x):
    return np.array([hog(im, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)) for im in x],
                    dtype=np.float32)


# ---------------------------------------------------------------- C. 딥러닝
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, 5, padding=2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x, keep=None):
        a1 = F.relu(self.conv1(x))
        a2 = F.relu(self.conv2(F.max_pool2d(a1, 2)))
        if keep is not None:
            keep["conv1"], keep["conv2"] = a1, a2
        h = F.relu(self.fc1(F.max_pool2d(a2, 2).flatten(1)))
        return self.fc2(h)


def run_cnn(xtr, ytr, xte, yte, seed, epochs=3, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    norm = lambda a: (torch.from_numpy(a)[:, None] - 0.1307) / 0.3081
    Xtr, Ytr, Xte, Yte = norm(xtr), torch.from_numpy(ytr), norm(xte), torch.from_numpy(yte)
    net = SmallCNN()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    hist, t0 = [], time.perf_counter()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        losses = []
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(Xtr[idx]), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(Xte[i:i + 1000]).argmax(1) for i in range(0, len(Xte), 1000)])
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)),
                     "loss_curve": [float(np.mean(losses[j:j + 20])) for j in range(0, len(losses), 20)],
                     "test_acc": float((pred == Yte).float().mean())})
        print(f"  CNN seed{seed} epoch{ep + 1} loss={hist[-1]['train_loss']:.4f} acc={hist[-1]['test_acc']:.4f}", flush=True)
    train_s = time.perf_counter() - t0
    return net, pred.numpy(), hist, train_s


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    xtr, ytr, xte, yte = load_mnist()
    xsh = shift_right(xte, 2)
    R = {"dataset": {"name": "MNIST", "train": int(len(xtr)), "test": int(len(xte)), "size": "28x28 grayscale"},
         "quick": QUICK}
    arrays = {}

    print("A. rules", flush=True)
    rtr, _ = run_rules(xtr, ytr)
    rte, rule_s = run_rules(xte, yte)
    R["A_rules"] = {k: {"test_acc": v["acc"], "train_acc": rtr[k]["acc"], "rules": v["rules"]} for k, v in rte.items()}
    R["A_rules"]["time_s_test"] = rule_s
    rsh, _ = run_rules(xsh, yte)
    R["A_rules"]["v4_strokes"]["test_acc_shift2"] = rsh["v4_strokes"]["acc"]
    arrays["pred_rules"] = rte["v4_strokes"]["pred"]
    for k, v in R["A_rules"].items():
        print("  ", k, v)

    print("B1. pixels + logistic regression", flush=True)
    Xtr_flat = xtr.reshape(len(xtr), -1)
    C_lr, val_lr = pick_C(lambda C: LogisticRegression(C=C, max_iter=300), Xtr_flat, ytr, [1.0, 0.1, 0.01, 0.001])
    t = time.perf_counter()
    lr = LogisticRegression(C=C_lr, max_iter=300).fit(Xtr_flat, ytr)
    fit_s = time.perf_counter() - t
    p = lr.predict(xte.reshape(len(xte), -1))
    lr_shift = float((lr.predict(xsh.reshape(len(xsh), -1)) == yte).mean())
    R["B1_logreg_pixels"] = {"test_acc": float((p == yte).mean()), "train_s": fit_s, "C": C_lr, "val_acc": val_lr, "test_acc_shift2": lr_shift,
                            "params": int(lr.coef_.size + lr.intercept_.size), "features": "784 raw pixels"}
    arrays["pred_logreg"], arrays["logreg_coef"] = p, lr.coef_.reshape(10, 28, 28).astype(np.float32)
    print("  ", R["B1_logreg_pixels"], flush=True)

    print("B2. HOG + linear SVM", flush=True)
    t = time.perf_counter()
    htr, hte = hog_all(xtr), hog_all(xte)
    hog_s = time.perf_counter() - t
    C_svm, val_svm = pick_C(lambda C: LinearSVC(C=C, max_iter=5000), htr, ytr, [1.0, 0.1, 0.01])
    t = time.perf_counter()
    svm = LinearSVC(C=C_svm, max_iter=5000).fit(htr, ytr)
    fit_s = time.perf_counter() - t
    p = svm.predict(hte)
    svm_shift = float((svm.predict(hog_all(xsh)) == yte).mean())
    R["B2_hog_svm"] = {"test_acc": float((p == yte).mean()), "train_s": fit_s, "feature_s": hog_s, "C": C_svm, "val_acc": val_svm, "test_acc_shift2": svm_shift,
                       "params": int(svm.coef_.size + svm.intercept_.size), "features": f"HOG {htr.shape[1]} dims"}
    arrays["pred_hog_svm"] = p
    print("  ", R["B2_hog_svm"], flush=True)

    print("C. small CNN", flush=True)
    runs = []
    for s in SEEDS:
        net, p, hist, train_s = run_cnn(xtr, ytr, xte, yte, s, epochs=1 if QUICK else 3)
        with torch.no_grad():
            Xs = (torch.from_numpy(xsh)[:, None] - 0.1307) / 0.3081
            psh = torch.cat([net(Xs[i:i + 1000]).argmax(1) for i in range(0, len(Xs), 1000)]).numpy()
        runs.append({"seed": s, "test_acc": hist[-1]["test_acc"], "test_acc_shift2": float((psh == yte).mean()),
                     "wrong": int((p != yte).sum()), "train_s": train_s, "history": hist})
        if s == SEEDS[0]:
            arrays["pred_cnn"] = p
            arrays["cnn_conv1_w"] = net.conv1.weight.detach().numpy()[:, 0]
            keep = {}
            sample = 0  # 테스트 첫 장
            with torch.no_grad():
                net(((torch.from_numpy(xte[sample:sample + 1])[:, None]) - 0.1307) / 0.3081, keep)
            arrays["cnn_conv1_act"] = keep["conv1"][0].numpy()
            arrays["cnn_conv2_act"] = keep["conv2"][0].numpy()
            arrays["sample_img"], R["sample_label"] = xte[sample], int(yte[sample])
    accs = [r["test_acc"] for r in runs]
    R["C_cnn"] = {"runs": runs, "test_acc_mean": float(np.mean(accs)), "test_acc_std": float(np.std(accs, ddof=1)),
                  "test_acc_shift2_mean": float(np.mean([r["test_acc_shift2"] for r in runs])),
                  "train_s_mean": float(np.mean([r["train_s"] for r in runs])),
                  "params": int(sum(p.numel() for p in SmallCNN().parameters())), "epochs": 1 if QUICK else 3,
                  "optimizer": "Adam lr=1e-3, batch 128", "features": "784 raw pixels (learned filters)"}
    print("   CNN mean", R["C_cnn"]["test_acc_mean"], "std", R["C_cnn"]["test_acc_std"], flush=True)

    # 틀린 예시 (영상 소재): 방법별 앞쪽 24장
    for k in ["pred_rules", "pred_logreg", "pred_hog_svm", "pred_cnn"]:
        wrong = np.nonzero(arrays[k] != yte)[0]
        R.setdefault("wrong_counts", {})[k] = int(len(wrong))
        arrays[k.replace("pred", "wrong_idx")] = wrong[:24]
    arrays["y_test"] = yte
    arrays["x_test_head"] = xte[:200]

    R["env"] = {"cpu": "ARM Neoverse-N1 x4 (Oracle Cloud)", "gpu": None, "python": platform.python_version(),
                "torch": torch.__version__, "torchvision": torchvision.__version__, "sklearn": sklearn.__version__,
                "skimage": skimage.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                "date": time.strftime("%Y-%m-%d")}
    name = "results_quick" if QUICK else "results"
    (OUT / f"{name}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    np.savez_compressed(OUT / f"{name}_arrays.npz", **arrays)
    print("saved", OUT / f"{name}.json")


if __name__ == "__main__":
    main()
