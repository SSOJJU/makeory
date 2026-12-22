"""EP.08 번외: EP.08 실험(overfit.py)을 혈액 세포 사진(BloodMNIST, 28×28 컬러, 8종류)으로 — 손글씨 대신 혈액 세포여도 똑같을까?

 G1. 혈액 세포 1,000장으로 2,352(28×28×3)→128→8을 200에폭: 학습 정확도 vs 시험 정확도 · 벌점 곡선 · 틀린 답의 확신도
 G2. 학습 사진 수 1,000 · 3,000 · 11,959장(전부) (똑같이 2,000걸음): 학습 점수와 시험 점수의 차이
 G3. 정답을 무작위로 바꾼 1,000장도 다 외울까? (최대 3,000에폭) · 진짜 정답과 외우는 속도 비교
 G4. 1,000장에서 정규화 비교 (시드 3개): 없음 · L2 · AdamW · 드롭아웃 · 사진 밀기 · 뒤집기·90도 돌리기 · 조기 종료 · 섞어서
 G5. 첫 층 가중치 크기 · 가장자리(바깥 4칸, 세포 밖 배경) vs 가운데
 G6. 드롭아웃 모델을 model.eval() 없이 시험 보면 · 같은 사진을 5번 넣었을 때 답이 바뀌는 비율
같은 데이터에서 모델만 작은 CNN으로 바꾼 비교는 cnn_check.py.

데이터: BloodMNIST (MedMNIST v2) bloodmnist.npz — Zenodo 10519652, CC BY 4.0, md5 7053d0359d879ad8a5505303e11de1dc
결과는 out/blood.json (영상 숫자는 여기서 그대로).

python3 blood.py --data bloodmnist.npz           # 전체
python3 blood.py --data bloodmnist.npz --quick   # 동작 확인용
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = Path(sys.argv[sys.argv.index("--data") + 1])   # bloodmnist.npz (Zenodo 10519652, MedMNIST v3.0, CC BY 4.0)
QUICK = "--quick" in sys.argv
R = {}
torch.set_num_threads(4)

N_SMALL = 1000          # 작은 학습 세트
BATCH = 100
EPOCHS = 20 if QUICK else 200
SEEDS = (0,) if QUICK else (0, 1, 2)
LR = 1e-3               # Adam (EP.07: 어디서나 무난)


def log(*a):
    print(*a, flush=True)


def env():
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "machine": platform.machine(), "threads": torch.get_num_threads()}
    log("env", R["env"])


CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # 라벨 0~7 순서 = MedMNIST info.py (basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet)
NC, D = 8, 3 * 28 * 28   # 채널 먼저 (3, 28, 28) → 2,352


def load():
    d = np.load(DATA, allow_pickle=False)
    f = lambda k: torch.from_numpy(d[k + "_images"]).permute(0, 3, 1, 2).reshape(-1, D).float() / 255
    g = lambda k: torch.from_numpy(d[k + "_labels"].ravel().astype(np.int64))
    return f("train"), g("train"), f("test"), g("test")


def split(xtr, ytr):
    """학습 6만 장을 시드 0으로 섞어서: 앞 1,000장 = 작은 학습 세트, 다음 1,000장 = 검증(조기 종료용)."""
    perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))
    return perm


class MLP(nn.Module):
    def __init__(self, drop=0.0):
        super().__init__()
        self.fc1, self.fc2, self.drop = nn.Linear(D, 128), nn.Linear(128, NC), nn.Dropout(drop)

    def forward(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))


@torch.no_grad()
def evaluate(m, x, y):
    out = m(x)
    p = out.softmax(1)
    conf, pred = p.max(1)
    wrong = pred != y
    return {"acc": round((~wrong).float().mean().item(), 4), "loss": round(F.cross_entropy(out, y).item(), 4),
            "wrong": int(wrong.sum()), "wrong_conf99": int((wrong & (conf > 0.99)).sum()),
            "wrong_conf_mean": round(conf[wrong].mean().item(), 4) if wrong.any() else None}


def shift(x, g, k=2):
    """사진을 위아래·좌우로 -k ~ +k 칸 무작위로 밀기 (빈 곳은 가장자리 색으로: 배경이 검지 않아서)."""
    n = len(x)
    img = F.pad(x.view(n, 3, 28, 28), (k, k, k, k), mode="replicate")
    dx = torch.randint(0, 2 * k + 1, (n,), generator=g)
    dy = torch.randint(0, 2 * k + 1, (n,), generator=g)
    rows = (dy.view(n, 1) + torch.arange(28).view(1, 28))            # n × 28
    cols = (dx.view(n, 1) + torch.arange(28).view(1, 28))
    out = img[torch.arange(n).view(n, 1, 1, 1), torch.arange(3).view(1, 3, 1, 1), rows.view(n, 1, 28, 1), cols.view(n, 1, 1, 28)]
    return out.reshape(n, D)


def flip_rot(x, g):
    """세포 사진은 위아래가 없음: 뒤집기·90도 돌리기 8가지 중 하나를 무작위로 (손글씨는 6↔9라 못 씀)."""
    n = len(x)
    img = x.view(n, 3, 28, 28)
    k = torch.randint(0, 4, (n,), generator=g)
    fl = torch.randint(0, 2, (n,), generator=g).bool()
    img = torch.where(fl.view(n, 1, 1, 1), img.flip(3), img)
    out = torch.stack([torch.rot90(img[i], int(k[i]), (1, 2)) for i in range(n)])
    return out.reshape(n, D)


def fit(xtr, ytr, xte, yte, seed, epochs=EPOCHS, drop=0.0, l2=0.0, wd=0.0, aug=False, rot=False, xval=None, yval=None,
        curve=False, stop_at_100=False, patience=None):
    """Adam(lr 0.001), 배치 100. l2 = 벌점에 l2·Σw² 더하기 (가중치만), wd = AdamW 가중치 감쇠."""
    torch.manual_seed(seed)
    m = MLP(drop)
    if wd:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=wd)   # 가중치를 직접 줄임 (기울기와 따로)
    else:
        opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(1000 + seed)
    rows, vrows, best, hit100 = [], [], None, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            xb = shift(xtr[idx], g) if aug else xtr[idx]
            xb = flip_rot(xb, g) if rot else xb
            loss = F.cross_entropy(m(xb), ytr[idx])
            if l2:
                loss = loss + l2 * (m.fc1.weight.pow(2).sum() + m.fc2.weight.pow(2).sum())
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        tr = evaluate(m, xtr, ytr)
        if hit100 is None and tr["acc"] >= 1.0:
            hit100 = ep
        te = evaluate(m, xte, yte) if (curve or xval is not None) else None
        va = evaluate(m, xval, yval) if xval is not None else None
        if curve:
            rows.append([ep, tr["acc"], tr["loss"], te["acc"], te["loss"], te["wrong_conf99"]])
        if va is not None:
            vrows.append([ep, va["loss"], va["acc"], te["acc"]])
        if va is not None and (best is None or va["loss"] < best["val_loss"]):
            best = {"epoch": ep, "val_loss": va["loss"], "val_acc": va["acc"], "test_acc": te["acc"], "train_acc": tr["acc"]}
        if stop_at_100 and hit100:
            break
        if patience and best and ep - best["epoch"] >= patience:
            break
    m.eval()
    return m, {"train": evaluate(m, xtr, ytr), "test": evaluate(m, xte, yte), "epochs_run": ep, "hit100": hit100,
               "best_val": best, "curve": rows, "val_curve": vrows, "sec": round(time.perf_counter() - t0, 1)}


def w_stats(m):
    w = m.fc1.weight.detach()
    img = w.view(-1, 3, 28, 28)
    tv = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean() + (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean()
    edge = torch.zeros(28, 28, dtype=torch.bool); edge[:4] = edge[-4:] = True; edge[:, :4] = edge[:, -4:] = True   # 바깥 4칸 = 세포 밖 배경
    return {"border_abs_mean": round(img[:, :, edge].abs().mean().item(), 5), "center_abs_mean": round(img[:, :, ~edge].abs().mean().item(), 5),"fc1_abs_mean": round(w.abs().mean().item(), 5), "fc1_abs_max": round(w.abs().max().item(), 4),
            "fc1_norm": round(w.norm().item(), 3), "fc2_norm": round(m.fc2.weight.detach().norm().item(), 3),
            "fc1_tv": round(tv.item(), 5)}


# ---------------------------------------------------------------- G1
def g1(xs, ys, xte, yte):
    log(f"G1. {N_SMALL}장 × {EPOCHS}에폭, 정규화 없음")
    res = {"runs": []}
    for sd in SEEDS:
        m, r = fit(xs, ys, xte, yte, sd, curve=True)
        c = r["curve"]
        best = max(c, key=lambda row: row[3])
        lmin = min(c, key=lambda row: row[4])
        hit = r["hit100"]
        at_hit = next(row for row in c if row[0] == hit) if hit else None
        run = {"seed": sd, "final": {"train": r["train"], "test": r["test"]}, "hit100_epoch": hit,
               "test_acc_at_hit100": at_hit[3] if at_hit else None,
               "best_test": {"epoch": best[0], "acc": best[3]}, "min_test_loss": {"epoch": lmin[0], "loss": lmin[4]},
               "w": w_stats(m), "sec": r["sec"]}
        if sd == 0:
            run["curve"] = c                 # [에폭, 학습 정확도, 학습 벌점, 시험 정확도, 시험 벌점, 확신 99% 넘는 오답 수]
            # 에폭별 틀린 답 확신도 (최저 시험 벌점 에폭 vs 마지막)
            run["wrong_conf"] = {"final": {k: r["test"][k] for k in ("wrong", "wrong_conf99", "wrong_conf_mean")}}
        res["runs"].append(run)
        log(" ", sd, "학습", r["train"]["acc"], "시험", r["test"]["acc"], "100% 도달", hit, "최고 시험", best[:1] + best[3:4],
            "최저 시험 벌점", lmin[0], lmin[4], "→ 마지막", r["test"]["loss"], f"{r['sec']}s")
    f = lambda key: round(float(np.mean([key(x) for x in res["runs"]])), 4)
    res["mean"] = {"train_acc": f(lambda x: x["final"]["train"]["acc"]), "test_acc": f(lambda x: x["final"]["test"]["acc"]),
                   "best_test_acc": f(lambda x: x["best_test"]["acc"]), "hit100_epoch": f(lambda x: x["hit100_epoch"] or 0)}
    log("  평균", res["mean"])
    R["G1"] = res


# ---------------------------------------------------------------- G2
def g2(xtr, ytr, perm, xte, yte):
    sizes = (1000, 3000) if QUICK else (1000, 3000, len(xtr))
    steps = 200 if QUICK else 2000
    log(f"G2. 학습 사진 수별 (똑같이 {steps}걸음 = 배치 {BATCH})")
    res = {}
    for n in sizes:
        idx = perm[:n] if n < len(xtr) else torch.arange(len(xtr))
        x, y = xtr[idx], ytr[idx]
        runs = []
        for sd in SEEDS:
            ep = max(1, round(steps * BATCH / n))
            m, r = fit(x, y, xte, yte, sd, epochs=ep)
            runs.append({"seed": sd, "epochs": ep, "train_acc": r["train"]["acc"], "test_acc": r["test"]["acc"],
                         "train_loss": r["train"]["loss"], "test_loss": r["test"]["loss"]})
        mean = lambda k: round(float(np.mean([q[k] for q in runs])), 4)
        res[str(n)] = {"runs": runs, "train_acc": mean("train_acc"), "test_acc": mean("test_acc"),
                       "gap": round(mean("train_acc") - mean("test_acc"), 4)}
        log(" ", n, "장", runs[0]["epochs"], "에폭 · 학습", res[str(n)]["train_acc"], "시험", res[str(n)]["test_acc"], "차이", res[str(n)]["gap"])
    R["G2"] = res


# ---------------------------------------------------------------- G3
def g3(xs, ys, xte, yte):
    cap = 100 if QUICK else 3000
    log(f"G3. 정답 무작위 {N_SMALL}장 (최대 {cap}에폭, 100% 외우면 멈춤)")
    yr = ys[torch.randperm(len(ys), generator=torch.Generator().manual_seed(7))]
    same = int((yr == ys).sum())
    res = {"labels_unchanged": same}
    for name, y in (("true", ys), ("random", yr)):
        runs = []
        for sd in SEEDS:
            m, r = fit(xs, y, xte, yte, sd, epochs=cap, stop_at_100=True)
            runs.append({"seed": sd, "hit100_epoch": r["hit100"], "epochs_run": r["epochs_run"], "train_acc": r["train"]["acc"],
                         "test_acc": r["test"]["acc"], "sec": r["sec"]})
            log(" ", name, sd, "100% 도달 에폭", r["hit100"], "학습", r["train"]["acc"], "시험(진짜 정답 기준)", r["test"]["acc"], f"{r['sec']}s")
        res[name] = {"runs": runs, "hit100_mean": round(float(np.mean([q["hit100_epoch"] or cap for q in runs])), 1),
                     "test_acc_mean": round(float(np.mean([q["test_acc"] for q in runs])), 4)}
    res["slowdown"] = round(res["random"]["hit100_mean"] / res["true"]["hit100_mean"], 2)
    log("  무작위 정답은", res["slowdown"], "배 느리게 외움 · 원래 정답과 같은 칸", same)
    R["G3"] = res


# ---------------------------------------------------------------- G4 · G5
CONFIGS = {
    "none": {},
    "l2_1e-4": {"l2": 1e-4},
    "l2_1e-3": {"l2": 1e-3},
    "l2_1e-2": {"l2": 1e-2},
    "adamw_0.1": {"wd": 0.1},
    "dropout_0.2": {"drop": 0.2},
    "dropout_0.5": {"drop": 0.5},
    "shift_2px": {"aug": True},
    "flip_rot": {"rot": True},
    "shift+flip_rot": {"aug": True, "rot": True},
    "early_stop": {"early": True},
    "l2+drop+shift": {"l2": 1e-3, "drop": 0.5, "aug": True},
    "all": {"l2": 1e-3, "drop": 0.5, "aug": True, "rot": True},
}


def g4(xs, ys, xv, yv, xte, yte):
    log(f"G4. {N_SMALL}장 정규화 비교 ({EPOCHS}에폭, 시드 {len(SEEDS)}개)")
    res, models = {}, {}
    cfgs = {k: CONFIGS[k] for k in (("none", "l2_1e-3", "dropout_0.5", "flip_rot", "early_stop") if QUICK else CONFIGS)}
    for name, c in cfgs.items():
        runs = []
        for sd in SEEDS:
            kw = {k: v for k, v in c.items() if k != "early"}
            if c.get("early"):
                m, r = fit(xs, ys, xte, yte, sd, xval=xv, yval=yv, patience=10)
                b = r["best_val"]
                runs.append({"seed": sd, "train_acc": b["train_acc"], "test_acc": b["test_acc"], "stop_epoch": r["epochs_run"],
                             "best_epoch": b["epoch"]})
                if sd == 0:
                    runs[-1]["val_curve"] = r["val_curve"]   # [에폭, 검증 벌점, 검증 정확도, 시험 정확도]
            else:
                m, r = fit(xs, ys, xte, yte, sd, **kw)
                runs.append({"seed": sd, "train_acc": r["train"]["acc"], "test_acc": r["test"]["acc"],
                             "test_loss": r["test"]["loss"], "wrong_conf99": r["test"]["wrong_conf99"]})
            if sd == 0:
                models[name] = m
        mean = lambda k: round(float(np.mean([q[k] for q in runs])), 4)
        res[name] = {"cfg": c, "runs": runs, "train_acc": mean("train_acc"), "test_acc": mean("test_acc"),
                     "gap": round(mean("train_acc") - mean("test_acc"), 4)}
        log(" ", f"{name:14s}", "학습", res[name]["train_acc"], "시험", res[name]["test_acc"], [q["test_acc"] for q in runs],
            ("멈춘 에폭 " + str([q["stop_epoch"] for q in runs])) if c.get("early") else "")
    R["G4"] = res
    # G5: 첫 층 가중치 그림 (시드 0, 뉴런 0~15)
    pics = {}
    for name in ("none", "l2_1e-3", "dropout_0.5"):
        m = models[name]
        w = m.fc1.weight.detach()[:16]
        pics[name] = {"stats": w_stats(m), "neurons": [[round(v, 3) for v in row.tolist()] for row in w]}
        log("  G5", name, pics[name]["stats"])
    R["G5"] = pics
    return models


# ---------------------------------------------------------------- G6
@torch.no_grad()
def g6(models, xte, yte):
    log("G6. 드롭아웃 0.5 모델: eval() 하고 vs 안 하고")
    m = models["dropout_0.5"]
    m.eval()
    ev = evaluate(m, xte, yte)
    ep_pred = m(xte).argmax(1)
    m.train()
    torch.manual_seed(123)
    preds = torch.stack([m(xte).argmax(1) for _ in range(5)])
    accs = [round((p == yte).float().mean().item(), 4) for p in preds]
    flip = round((preds != preds[0]).any(0).float().mean().item(), 4)
    m.eval()
    ch = (preds != preds[0]).any(0).nonzero().flatten()[:12].tolist()   # 답이 바뀐 시험 사진 예 (앞에서 12장)
    R["G6"] = {"eval_acc": ev["acc"], "train_mode_accs": accs, "train_mode_mean": round(float(np.mean(accs)), 4),
               "answer_changes": flip,
               "examples": [{"idx": i, "label": int(yte[i]), "eval_pred": int(ep_pred[i]), "train_preds": preds[:, i].tolist()} for i in ch]}
    log(" ", R["G6"])


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    perm = split(xtr, ytr)
    si, vi = perm[:N_SMALL], perm[N_SMALL:2 * N_SMALL]
    xs, ys, xv, yv = xtr[si], ytr[si], xtr[vi], ytr[vi]
    R["data"] = {"small_train": N_SMALL, "val": N_SMALL, "test": len(xte), "class_counts": torch.bincount(ys, minlength=NC).tolist(),
                 "train_total": len(xtr), "classes": CLASSES}
    log("data", R["data"])
    g1(xs, ys, xte, yte)
    g2(xtr, ytr, perm, xte, yte)
    g3(xs, ys, xte, yte)
    models = g4(xs, ys, xv, yv, xte, yte)
    g6(models, xte, yte)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("blood_quick.json" if QUICK else "blood.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
