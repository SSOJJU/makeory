"""EP.07 실험: 옵티마이저 — 학습률 하나로 버티던 경사 하강법이 모멘텀·Adam으로 빨라지는 이유

 G1. 길쭉한 골짜기 f = x² + k·y² (k = 10은 EP.04 G4와 같음, 100 · 1000은 더 길쭉), 출발 (-9, 2.4), 원점 0.01 안이면 도착:
     SGD vs 모멘텀 vs 네스테로프 vs RMSprop vs Adam · 학습률 61개 중 가장 빠른 걸음 수 · 경로
 G2. 손글씨 784→128→10, 1에폭, 시드 3개: SGD · SGD+모멘텀 · RMSprop · Adam · AdamW · 정확도, 90%까지 걸음 수, 벌점 곡선
 G3. 학습률 민감도: SGD vs Adam, 학습률 1e-5 ~ 10 (1에폭 정확도) · 쓸 만한 학습률 범위 폭
 G4. EP.06 20층 ReLU + He (시드 0·1·2, SGD는 시드 2가 29.5%) → Adam으로
 G5. Adam 편향 보정: 첫 걸음 크기 (보정 있음 / 없음)
 G6. 메모리: 옵티마이저가 들고 있는 상태 개수 (가중치 101,770개 기준)

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 optim.py           # 전체
python3 optim.py --quick   # 동작 확인용
"""
import json
import math
import platform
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


def env():
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "machine": platform.machine(), "threads": torch.get_num_threads()}
    log("env", R["env"])


def load():
    tr = torchvision.datasets.MNIST(DATA, train=True, download=True)
    te = torchvision.datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: d.data.float().view(-1, 784) / 255
    return f(tr), tr.targets.clone(), f(te), te.targets.clone()


@torch.no_grad()
def acc(m, xte, yte):
    return round((m(xte).argmax(1) == yte).float().mean().item(), 4)


def mlp():
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def deep(depth=20, width=128):
    layers, d = [], 784
    for _ in range(depth - 1):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, 10))
    m = nn.Sequential(*layers)
    for l in m:
        if isinstance(l, nn.Linear):
            nn.init.normal_(l.weight, 0, math.sqrt(2 / l.in_features)); nn.init.zeros_(l.bias)   # EP.06 He
    return m


# ---------------------------------------------------------------- 옵티마이저 (영상에 나오는 코드: 넘파이로 한 걸음씩)
def step_sgd(p, g, s, lr):
    return p - lr * g


def step_momentum(p, g, s, lr, beta=0.9):
    s["v"] = beta * s.get("v", 0) + g              # 속도 = 지난 속도 × 0.9 + 이번 기울기
    return p - lr * s["v"]


def step_nesterov(p, g_at, s, lr, beta=0.9):
    v = s.get("v", 0)
    g = g_at(p - lr * beta * v)                     # 한 발 앞에서 기울기를 봄
    s["v"] = beta * v + g
    return p - lr * s["v"]


def step_rmsprop(p, g, s, lr, rho=0.9, eps=1e-8):
    s["r"] = rho * s.get("r", 0) + (1 - rho) * g * g   # 기울기 제곱의 이동 평균
    return p - lr * g / (np.sqrt(s["r"]) + eps)


def step_adam(p, g, s, lr, b1=0.9, b2=0.999, eps=1e-8, correct=True):
    t = s["t"] = s.get("t", 0) + 1
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g         # 기울기 평균 (모멘텀)
    s["r"] = b2 * s.get("r", 0) + (1 - b2) * g * g     # 기울기 제곱 평균 (RMSprop)
    mh = s["m"] / (1 - b1 ** t) if correct else s["m"]  # 편향 보정
    rh = s["r"] / (1 - b2 ** t) if correct else s["r"]
    return p - lr * mh / (np.sqrt(rh) + eps)


# ---------------------------------------------------------------- G1
def g1():
    log("G1. 길쭉한 골짜기 f = x² + k·y² (k = 10은 EP.04 G4와 같음), 출발 (-9, 2.4), 원점 0.01 안이면 도착")
    LRS = sorted([float(v) for v in np.geomspace(1e-4, 3, 61)] + [0.09])   # 0.09 = EP.04 G4 최고 학습률

    c = s45 = math.sqrt(0.5)

    def run(kind, lr, k, steps=20000, keep=0):
        if k == "100rot":  # 같은 골짜기(k=100)를 45도 돌림: 축마다 따로 재는 RMSprop·Adam의 이점이 사라지는지
            def grad(p):
                u, v = c * p[0] + s45 * p[1], -s45 * p[0] + c * p[1]
                gu, gv = 2 * u, 200 * v
                return np.array([c * gu - s45 * gv, s45 * gu + c * gv])
        else:
            grad = lambda p: np.array([2 * p[0], 2 * k * p[1]])
        p, s, path, arrive = np.array([-9.0, 2.4]), {}, [[-9.0, 2.4]], None
        for i in range(1, steps + 1):
            if kind == "nesterov":
                p = step_nesterov(p, grad, s, lr)
            else:
                p = {"sgd": step_sgd, "momentum": step_momentum, "rmsprop": step_rmsprop, "adam": step_adam}[kind](p, grad(p), s, lr)
            if i <= keep:
                path.append([round(float(p[0]), 5), round(float(p[1]), 5)])
            if not np.isfinite(p).all() or np.abs(p).max() > 1e6:
                return {"lr": lr, "arrive_steps": None, "diverged": True, "path": path}
            if np.hypot(*p) < 1e-2:
                arrive = i
                break
        return {"lr": lr, "arrive_steps": arrive, "diverged": False, "path": path}

    res = {}
    for k in (10, 100, 1000, "100rot"):
        res[k] = {}
        for kind in ("sgd", "momentum", "nesterov", "rmsprop", "adam"):
            runs = [run(kind, lr, k) for lr in LRS]
            ok = [r for r in runs if r["arrive_steps"]]
            best = min(ok, key=lambda r: (r["arrive_steps"], r["lr"])) if ok else None
            # 그림용 경로: 가장 빠른 학습률로 처음 150걸음
            path = run(kind, best["lr"], k, keep=150)["path"] if best else []
            res[k][kind] = {"best_lr": best and best["lr"], "best_steps": best and best["arrive_steps"], "path": path,
                            "ok_lr_range": [min(r["lr"] for r in ok), max(r["lr"] for r in ok)] if ok else None,
                            "grid": [[r["lr"], r["arrive_steps"], r["diverged"]] for r in runs]}
            log(" ", f"k={k!s:>6}", f"{kind:9s}", "최고 학습률", best and round(best["lr"], 5), "걸음", best and best["arrive_steps"])
    # EP.04 그대로: SGD 학습률 0.09 (그때 35걸음) · 같은 학습률 0.09로 모멘텀
    res["ep04_sgd_0.09"] = run("sgd", 0.09, 10, keep=60)["arrive_steps"]
    res["lrs"] = LRS
    R["G1"] = {str(k): v for k, v in res.items()}


# ---------------------------------------------------------------- G2
OPTS = {
    "sgd": lambda ps: torch.optim.SGD(ps, lr=0.1),
    "momentum": lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.9),
    "rmsprop": lambda ps: torch.optim.RMSprop(ps, lr=1e-3),
    "adam": lambda ps: torch.optim.Adam(ps, lr=1e-3),
    "adamw": lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.01),
}


def train(m, opt, xtr, ytr, xte, yte, seed=0, steps=None, every=25, target=0.9, sub=2000):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(xtr), generator=g)
    curve, reach, t0 = [], None, time.perf_counter()
    for k, i in enumerate(range(0, len(xtr), 128)):
        if steps and k >= steps:
            break
        idx = perm[i:i + 128]
        loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (k + 1) % every == 0 or k == 0:
            a = acc(m, xte[:sub], yte[:sub])
            curve.append([k + 1, round(loss.item(), 4), a])
            if reach is None and a >= target:
                reach = k + 1
    return curve, reach, time.perf_counter() - t0


def g2(xtr, ytr, xte, yte):
    log("G2. 784→128→10, 1에폭, 시드 3개")
    res = {}
    for name, mk in OPTS.items():
        runs = []
        for sd in ((0,) if QUICK else (0, 1, 2)):
            torch.manual_seed(sd)
            m = mlp()
            curve, reach, sec = train(m, mk(m.parameters()), xtr, ytr, xte, yte, seed=sd, steps=100 if QUICK else None)
            runs.append({"seed": sd, "acc": acc(m, xte, yte), "reach90_step": reach, "curve": curve, "sec": round(sec, 2)})
        res[name] = {"runs": runs, "mean": round(float(np.mean([r["acc"] for r in runs])), 4),
                     "reach90": [r["reach90_step"] for r in runs]}
        log(" ", name, res[name]["mean"], [r["acc"] for r in runs], "90%까지", res[name]["reach90"])
    R["G2"] = res


# ---------------------------------------------------------------- G3
def g3(xtr, ytr, xte, yte):
    log("G3. 학습률 민감도: SGD vs Adam (1에폭)")
    lrs = [1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    res = {}
    for name, mk in (("sgd", lambda ps, lr: torch.optim.SGD(ps, lr=lr)), ("adam", lambda ps, lr: torch.optim.Adam(ps, lr=lr))):
        out = []
        for lr in lrs:
            torch.manual_seed(0)
            m = mlp()
            train(m, mk(m.parameters(), lr), xtr, ytr, xte, yte, steps=100 if QUICK else None, every=10 ** 9)
            a = acc(m, xte, yte)
            out.append({"lr": lr, "acc": a if math.isfinite(a) else 0.0})
        res[name] = out
        log(" ", name, [(o["lr"], o["acc"]) for o in out])
    R["G3"] = res


# ---------------------------------------------------------------- G4
def g4(xtr, ytr, xte, yte):
    log("G4. EP.06 20층 ReLU + He: SGD vs Adam (시드 0·1·2)")
    res = {}
    for name, mk in (("sgd", lambda ps: torch.optim.SGD(ps, lr=0.1)), ("adam", lambda ps: torch.optim.Adam(ps, lr=1e-3))):
        accs = []
        for sd in ((0,) if QUICK else (0, 1, 2)):
            torch.manual_seed(sd)
            m = deep()
            train(m, mk(m.parameters()), xtr, ytr, xte, yte, seed=sd, steps=100 if QUICK else None, every=10 ** 9)
            accs.append(acc(m, xte, yte))
        res[name] = {"accs": accs, "mean": round(float(np.mean(accs)), 4)}
        log(" ", name, accs)
    R["G4"] = res


# ---------------------------------------------------------------- G5
def g5():
    log("G5. Adam 편향 보정: 첫 걸음")
    g = np.array([0.001, 1.0, 1000.0])   # 기울기 크기가 아주 다른 세 가중치
    out = {}
    for corr in (True, False):
        p, s = np.zeros(3), {}
        p1 = step_adam(p, g, s, 1e-3, correct=corr)
        out["corrected" if corr else "uncorrected"] = {"first_step": [float(-v) for v in p1]}
    out["grad"] = g.tolist()
    R["G5"] = out
    log(" ", out)


# ---------------------------------------------------------------- G6
def g6():
    log("G6. 옵티마이저 상태 개수")
    torch.manual_seed(0)
    res = {}
    for name, mk in OPTS.items():
        m = mlp()
        opt = mk(m.parameters())
        F.cross_entropy(m(torch.zeros(2, 784)), torch.zeros(2, dtype=torch.long)).backward()
        opt.step()
        n = sum(v.numel() for st in opt.state.values() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
        res[name] = {"state_numbers": n, "params": sum(p.numel() for p in m.parameters())}
    R["G6"] = res
    log(" ", res)


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    g1(); g5(); g6()
    g2(xtr, ytr, xte, yte)
    g3(xtr, ytr, xte, yte)
    g4(xtr, ytr, xte, yte)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
