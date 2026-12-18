"""EP.04 실험: 미분과 경사 하강법 — 신경망은 벌점을 어떻게 줄일까?

 G1. 처음부터 학습: EP.03과 같은 신경망(784→128→10)을 무작위 값에서 시작해 경사 하강법(SGD)으로 학습.
     걸음마다 벌점(교차 엔트로피)과 시험 정확도 기록. 처음 벌점이 ln(10) ≈ 2.303 근처인지 확인
 G2. 미분 = 기울기. f(x) = x² 의 x = 3 에서 (f(x+h) - f(x)) / h 를 h = 1 … 1e-15 로 줄여 가며 (float64 / float32)
     → h를 무작정 작게 하면 오히려 틀려짐 (컴퓨터 소수의 반올림)
 G3. 1차원 경사 하강법: f(w) = (w - 3)², w = 0 에서 출발. 학습률별로 몇 걸음 만에 도착하나 / 튕기나 / 발산하나
 G4. 2차원 골짜기: f(x, y) = x² + 10y² (길쭉한 골짜기). 학습률별 지그재그 경로와 걸음 수
 G5. 골짜기가 둘인 길: f(w) = w⁴ - 3w² + w. 출발점에 따라 다른 골짜기에 멈춤
 G6. 수치 미분 vs 자동 미분(역전파): 신경망 파라미터 101,770개의 기울기를
     (a) 파라미터마다 살짝 밀어 보고 다시 계산 (중앙 차분, float64)  (b) loss.backward() 한 번 → 시간과 차이
 G7. 학습률 바꿔 보기: 같은 신경망, SGD 1에폭, 학습률 0.0001 … 10
 G8. 묶음 크기: 전체(60,000장)로 한 걸음 vs 128장씩 여러 걸음 vs 1장씩 — 90% 도달까지 걸음 수·시간
 G9. 출발점 → 도착점 직선 위의 벌점 (Goodfellow·Vinyals·Saxe 2015 방식): 산길이 울퉁불퉁한가?

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀. 시간은 반복 측정 중앙값.

python3 descent.py           # 전체 (4코어 ARM CPU에서 약 15분. 대부분 G6(a) 수치 미분)
python3 descent.py --quick   # 동작 확인용
"""
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
QUICK = "--quick" in sys.argv
R = {}
torch.set_num_threads(4)


def log(*a):
    print(*a, flush=True)


def timeit(fn, reps=5, warm=1):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def env():
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "machine": platform.machine(), "threads": torch.get_num_threads()}
    log("env", R["env"])


def load():
    tr = torchvision.datasets.MNIST(DATA, train=True, download=True)
    te = torchvision.datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: d.data.float().view(-1, 784) / 255
    return f(tr), tr.targets.clone(), f(te), te.targets.clone()


class MLP(nn.Module):  # EP.03과 같은 신경망
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


def acc(m, x, y):
    with torch.no_grad():
        return (m(x).argmax(1) == y).float().mean().item()


def loss_on(m, x, y):
    with torch.no_grad():
        return F.cross_entropy(m(x), y).item()


# ---------------------------------------------------------------- G1
def g1(xtr, ytr, xte, yte):
    log("G1. 무작위에서 시작해 경사 하강법으로 학습 (SGD, 학습률 0.1, 128장씩)")
    torch.manual_seed(0)
    m = MLP()
    theta0 = [p.detach().clone() for p in m.parameters()]
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(0)
    marks = {0, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 469, 938, 1407}
    sub = slice(0, 10000)  # 학습 벌점은 학습 사진 1만 장으로 잼
    hist, step = [], 0
    rec = lambda: hist.append({"step": step, "train_loss": round(loss_on(m, xtr[sub], ytr[sub]), 4),
                               "test_acc": round(acc(m, xte, yte), 4)})
    rec()
    with torch.no_grad():
        first = {"pred_counts": torch.bincount(m(xte).argmax(1), minlength=10).tolist(),
                 "preds40": m(xte[:40]).argmax(1).tolist(), "probs0": [round(v, 4) for v in F.softmax(m(xte[:1]), 1)[0].tolist()]}
    t0 = time.perf_counter()
    for ep in range(1 if QUICK else 3):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step in marks:
                rec()
    sec = time.perf_counter() - t0
    if hist[-1]["step"] != step:
        rec()
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        final = {"preds40": m(xte[:40]).argmax(1).tolist(), "probs0": [round(v, 4) for v in F.softmax(m(xte[:1]), 1)[0].tolist()]}
    R["G1"] = {"hist": hist, "first": first, "final": final, "labels40": yte[:40].tolist(), "ln10": math.log(10), "steps": step, "epochs": 1 if QUICK else 3,
               "sec": round(sec, 2), "n_params": n_params, "final_acc": hist[-1]["test_acc"],
               "first_loss": hist[0]["train_loss"], "first_acc": hist[0]["test_acc"]}
    log(" ", {k: v for k, v in R["G1"].items() if k != "hist"})
    for h in hist:
        log("   ", h)
    return m, theta0


# ---------------------------------------------------------------- G2
def g2():
    log("G2. 미분 = 기울기: f(x)=x², x=3, 참값 6")
    out = []
    for k in range(0, 16):
        h = 10.0 ** -k
        r = {"k": k}
        for name, dt in (("f64", np.float64), ("f32", np.float32)):
            x, hh = dt(3.0), dt(h)
            fwd = (dt(x + hh) ** 2 - x ** 2) / hh
            cen = ((x + hh) ** 2 - (x - hh) ** 2) / (dt(2) * hh)
            r[name] = float(fwd); r[name + "_err"] = float(abs(fwd - 6.0))
            r[name + "_c"] = float(cen); r[name + "_c_err"] = float(abs(cen - 6.0))
        out.append(r)
        log("  h=1e-%02d  f64 %.15f  f32 %.7f" % (k, r["f64"], r["f32"]))
    best64 = min(out, key=lambda r: r["f64_err"]); best32 = min(out, key=lambda r: r["f32_err"])
    R["G2"] = {"rows": out, "best_f64_k": best64["k"], "best_f64_err": best64["f64_err"],
               "best_f32_k": best32["k"], "best_f32_err": best32["f32_err"],
               "eps64": float(np.finfo(np.float64).eps), "eps32": float(np.finfo(np.float32).eps)}
    log(" ", {k: v for k, v in R["G2"].items() if k != "rows"})


# ---------------------------------------------------------------- G3
def g3():
    log("G3. 1차원: f(w)=(w-3)², w0=0")
    res = []
    for lr in (0.01, 0.1, 0.3, 0.5, 0.9, 1.0, 1.1):
        w, path, arrive = 0.0, [0.0], None
        for s in range(1, 10001):
            w = w - lr * 2 * (w - 3)
            if s <= 40:
                path.append(round(w, 6))
            if arrive is None and abs(w - 3) < 1e-3:
                arrive = s
            if abs(w) > 1e6:
                break
        res.append({"lr": lr, "arrive_steps": arrive, "path": path, "final": w if abs(w) < 1e6 else None,
                    "diverged": abs(w) > 1e6 or (arrive is None and abs(w - 3) > 1)})
        log("  lr", lr, "도착", arrive, "처음 6걸음", path[:7])
    R["G3"] = res


# ---------------------------------------------------------------- G4
def g4():
    log("G4. 2차원 길쭉한 골짜기 f=x²+10y², 출발 (-9, 2.4)")
    res = []
    for lr in (0.01, 0.05, 0.09, 0.1, 0.11):
        p, path, arrive = np.array([-9.0, 2.4]), [[-9.0, 2.4]], None
        for s in range(1, 5001):
            g = np.array([2 * p[0], 20 * p[1]])
            p = p - lr * g
            if s <= 60:
                path.append([round(float(p[0]), 5), round(float(p[1]), 5)])
            if arrive is None and np.hypot(*p) < 1e-2:
                arrive = s
            if np.abs(p).max() > 1e6:
                break
        res.append({"lr": lr, "arrive_steps": arrive, "path": path, "diverged": bool(np.abs(p).max() > 1e3)})
        log("  lr", lr, "도착", arrive, "발산" if res[-1]["diverged"] else "")
    R["G4"] = res


# ---------------------------------------------------------------- G5
def g5():
    log("G5. 골짜기 둘: f(w)=w⁴-3w²+w")
    f = lambda w: w ** 4 - 3 * w ** 2 + w
    df = lambda w: 4 * w ** 3 - 6 * w + 1
    res = []
    for w0 in (-2.0, -0.5, 0.0, 0.5, 2.0):
        w = w0
        for _ in range(2000):
            w -= 0.01 * df(w)
        res.append({"w0": w0, "w": round(w, 4), "f": round(f(w), 4)})
        log("  출발", w0, "→", res[-1])
    xs = np.linspace(-2.2, 2.2, 441)
    R["G5"] = {"runs": res, "curve": [[round(float(x), 3), round(float(f(x)), 4)] for x in xs[::4]],
               "global_min": round(float(xs[np.argmin(f(xs))]), 3)}


# ---------------------------------------------------------------- G6
def g6(xtr, ytr):
    log("G6. 수치 미분 vs 자동 미분 (파라미터 전부, float64, 사진 128장)")
    torch.manual_seed(0)
    m = MLP().double()
    x, y = xtr[:128].double(), ytr[:128]
    params = list(m.parameters())
    n = sum(p.numel() for p in params)

    def auto():
        m.zero_grad()
        F.cross_entropy(m(x), y).backward()
    t_auto = timeit(auto, reps=20, warm=3)
    auto()
    g_auto = torch.cat([p.grad.flatten() for p in params])

    t_fwd = timeit(lambda: F.cross_entropy(m(x), y).item(), reps=20, warm=3)
    h = 1e-6
    lim = 2000 if QUICK else n
    g_num, k = torch.zeros(n, dtype=torch.float64), 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for p in params:
            flat = p.view(-1)
            for i in range(flat.numel()):
                if k >= lim:
                    break
                old = flat[i].item()
                flat[i] = old + h; lp = F.cross_entropy(m(x), y).item()
                flat[i] = old - h; lm = F.cross_entropy(m(x), y).item()
                flat[i] = old
                g_num[k] = (lp - lm) / (2 * h)
                k += 1
    t_num = time.perf_counter() - t0
    d = (g_num[:k] - g_auto[:k]).abs()
    rel = (d.norm() / g_auto[:k].norm()).item()
    R["G6"] = {"n_params": n, "done": k, "auto_s": t_auto, "num_s": t_num, "num_s_full_est": t_num * n / k, "fwd_s": t_fwd,
               "forwards": 2 * k, "max_abs_diff": d.max().item(), "rel_diff": rel, "speedup": t_num * n / k / t_auto,
               "h": h, "batch": 128}
    log(" ", R["G6"])


# ---------------------------------------------------------------- G7
def train_sgd(xtr, ytr, xte, yte, lr, batch=128, epochs=1, seed=0, every=25, max_steps=None, target=None, budget_s=None):
    torch.manual_seed(seed)
    m = MLP()
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    curve, step, reached, nan_at = [], 0, None, None
    t0 = time.perf_counter()
    done = False
    for ep in range(epochs):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            if not torch.isfinite(loss):
                nan_at = nan_at or step
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % every == 0 or step == 1:
                curve.append([step, round(loss.item(), 4) if torch.isfinite(loss) else None])
            if target is not None and reached is None and step % max(1, every) == 0:
                a = acc(m, xte, yte)
                if a >= target:
                    reached = {"step": step, "sec": round(time.perf_counter() - t0, 3), "acc": round(a, 4), "images": step * batch}
                    done = True
            if (max_steps and step >= max_steps) or done or (budget_s and time.perf_counter() - t0 > budget_s):
                done = True
                break
        if done:
            break
    a = acc(m, xte, yte)
    return {"lr": lr, "batch": batch, "steps": step, "test_acc": round(a, 4) if math.isfinite(a) else None, "curve": curve,
            "nan_at": nan_at, "sec": round(time.perf_counter() - t0, 3), "reached": reached}


def g7(xtr, ytr, xte, yte):
    log("G7. 학습률 바꿔 보기 (SGD 1에폭, 128장씩)")
    res = []
    for lr in (0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        r = train_sgd(xtr, ytr, xte, yte, lr)
        res.append(r)
        log("  lr", lr, "정확도", r["test_acc"], "NaN 걸음", r["nan_at"], "마지막 벌점", r["curve"][-1])
    R["G7"] = res


# ---------------------------------------------------------------- G8
def g8(xtr, ytr, xte, yte):
    log("G8. 묶음 크기: 시험 정확도 90% 도달까지")
    res = []
    for batch, lr, every in ((60000, 0.5, 1), (1024, 0.5, 5), (128, 0.1, 10), (1, 0.01, 200)):
        r = train_sgd(xtr, ytr, xte, yte, lr, batch=batch, epochs=400 if batch == 60000 else 20, every=every, target=0.90,
                      budget_s=300 if not QUICK else 20)
        r.pop("curve")
        res.append(r)
        log("  묶음", batch, "학습률", lr, "→", r["reached"], "걸음", r["steps"], "시간", r["sec"])
    R["G8"] = res


# ---------------------------------------------------------------- G9
def g9(m_final, theta0, xtr, ytr):
    log("G9. 출발점 → 도착점 직선 위의 벌점")
    m = MLP()
    fin = [p.detach().clone() for p in m_final.parameters()]
    rows = []
    for a in np.round(np.arange(-0.4, 1.41, 0.05), 3):
        with torch.no_grad():
            for p, p0, p1 in zip(m.parameters(), theta0, fin):
                p.copy_((1 - a) * p0 + a * p1)
        rows.append([float(a), round(loss_on(m, xtr[:10000], ytr[:10000]), 4)])
    mono = all(rows[i + 1][1] <= rows[i][1] + 1e-6 for i in range(len(rows)) if 0 <= rows[i][0] < 1.0 - 1e-9)
    R["G9"] = {"rows": rows, "monotone_0_to_1": mono}
    log(" ", rows[::4], "0→1 내내 내리막:", mono)


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    m, theta0 = g1(xtr, ytr, xte, yte)
    g2(); g3(); g4(); g5()
    g9(m, theta0, xtr, ytr)
    g7(xtr, ytr, xte, yte)
    g8(xtr, ytr, xte, yte)
    g6(xtr, ytr)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
