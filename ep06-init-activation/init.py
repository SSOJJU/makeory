"""EP.06 실험: 초기화와 활성 함수 — 깊은 신경망을 살리는 시작값

 G1. 대칭: 784→128→10 신경망을 전부 0 / 전부 같은 값 / 랜덤으로 시작 → 학습 뒤 뉴런 128개가 몇 종류인지, 정확도
     (+ 뉴런 1개짜리 신경망 정확도: '128개가 1개 몫'인지 비교)
 G2. 크기: 20층 tanh 신경망을 가중치 표준편차 0.01 / 1/√n / 1로 시작 → 층마다 신호 크기, ±1에 붙은 비율, 1에폭 정확도
 G3. 왜 √n: 128개를 더하면 크기가 128배가 아니라 √128 ≈ 11.3배 (±1 동전 128개, 가중치 1 vs 1/√128)
 G4. ReLU는 절반을 끈다: 20층 ReLU를 파이토치 기본값 / 자비에(1/n) / He(2/n)로 시작 → 층마다 신호 크기, 1에폭 정확도, 깊이 10·20·30·50층
 G5. 활성 함수 대결: 20층 · 각자 맞는 시작값 · 1에폭 · 시드 3개 (시그모이드·tanh·ReLU·Leaky ReLU·GELU·SiLU) + 기울기 최댓값
 G6. 죽은 ReLU: 784→128→10을 학습률 0.1 / 1 / 2로 1에폭 학습 (EP.04와 같은 조건) → 시험 사진 1만 장 내내 0만 내는 뉴런 수 (Leaky ReLU 비교)
 G7. 파이토치 기본 시작값의 크기: nn.Linear 가중치 표준편차 × √n (기본 1/√3 vs He √2)
 G8. G5 진단: 활성 함수마다 (맞는 시작값) 층별 신호 크기·기울기 비, 학습 중 벌점 변화, 학습 뒤 층마다 죽은 뉴런 비율 (시드 3개)

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 init.py           # 전체 (4코어 ARM CPU에서 약 10분)
python3 init.py --quick   # 동작 확인용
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


def train(m, xtr, ytr, epochs=1, lr=0.1, seed=0, steps=None):
    """EP.04·05와 같은 학습: SGD, 128장씩, 섞는 순서는 seed로 고정."""
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    k = 0
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), 128):
            if steps and k >= steps:
                return
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            k += 1


@torch.no_grad()
def acc(m, xte, yte):
    return round((m(xte).argmax(1) == yte).float().mean().item(), 4)


# ---------------------------------------------------------------- 시작값 (영상에 나오는 코드)
def init_(m, how):
    for l in m.modules():
        if not isinstance(l, nn.Linear):
            continue
        n = l.in_features
        if how == "zeros":
            nn.init.zeros_(l.weight)
        elif how == "const":
            nn.init.constant_(l.weight, 0.01)                 # 전부 같은 값
        elif how == "std0.01":
            nn.init.normal_(l.weight, 0, 0.01)
        elif how == "std1":
            nn.init.normal_(l.weight, 0, 1.0)
        elif how == "xavier":                                  # 자비에 (Glorot & Bengio 2010)
            nn.init.normal_(l.weight, 0, math.sqrt(2 / (n + l.out_features)))
        elif how == "he":                                      # He (He et al. 2015)
            nn.init.normal_(l.weight, 0, math.sqrt(2 / n))
        elif how == "default":
            continue                                           # 파이토치 기본값 그대로
        nn.init.zeros_(l.bias)


def mlp(hidden=128):
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def deep(act, depth=20, width=128):
    layers, d = [], 784
    for _ in range(depth - 1):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, 10))
    return nn.Sequential(*layers)


@torch.no_grad()
def signal(m, x):
    """층마다 활성값 표준편차, ±1에 붙은 비율(|h|>0.99), 0인 비율."""
    out = []
    h = x
    for l in m:
        h = l(h)
        if not isinstance(l, nn.Linear):
            out.append({"std": h.std().item(), "sat": (h.abs() > 0.99).float().mean().item(), "zero": (h == 0).float().mean().item()})
    return out


def grads(m, x, y):
    m.zero_grad()
    F.cross_entropy(m(x), y).backward()
    return [l.weight.grad.norm().item() for l in m if isinstance(l, nn.Linear)]


# ---------------------------------------------------------------- G1
def g1(xtr, ytr, xte, yte):
    log("G1. 대칭: 전부 0 / 전부 같은 값 / 랜덤")
    ep = 1 if QUICK else 3
    res = {}
    for how in ("zeros", "const", "default"):
        torch.manual_seed(0)
        m = mlp()
        init_(m, how)
        train(m, xtr, ytr, epochs=ep)
        W1 = m[0].weight.detach()
        distinct = torch.unique(W1, dim=0).shape[0]                 # 서로 다른 뉴런 수 (가중치 줄이 완전히 같으면 1종류)
        spread = (W1 - W1[0]).abs().max().item()                    # 0번 뉴런과의 최대 차이
        with torch.no_grad():
            pred = m(xte).argmax(1)
        res[how] = {"acc": acc(m, xte, yte), "distinct_neurons": distinct, "max_diff_vs_neuron0": spread,
                    "pred_counts": torch.bincount(pred, minlength=10).tolist()}
        log(" ", how, {k: v for k, v in res[how].items()})
    torch.manual_seed(0)
    m1 = mlp(hidden=1)
    train(m1, xtr, ytr, epochs=ep)
    res["one_neuron"] = {"acc": acc(m1, xte, yte)}
    res["test_counts"] = torch.bincount(yte, minlength=10).tolist()
    res["epochs"] = ep
    log("  뉴런 1개", res["one_neuron"], "시험 사진 숫자별", res["test_counts"])
    R["G1"] = res


# ---------------------------------------------------------------- G2
def g2(xtr, ytr, xte, yte):
    log("G2. 크기: 20층 tanh, 표준편차 0.01 / 자비에 / 1")
    res = {}
    for how in ("std0.01", "xavier", "std1"):
        torch.manual_seed(0)
        m = deep(nn.Tanh)
        init_(m, how)
        s = signal(m, xte[:1000])
        gn = grads(m, xtr[:128], ytr[:128])
        train(m, xtr, ytr, steps=100 if QUICK else None)
        res[how] = {"std_by_layer": [v["std"] for v in s], "sat_by_layer": [v["sat"] for v in s],
                    "grad_by_layer": gn, "first_over_last": gn[0] / gn[-1], "acc_after_1_epoch": acc(m, xte, yte)}
        log(" ", how, "1층 std", f"{s[0]['std']:.3g}", "19층 std", f"{s[-1]['std']:.3g}", "19층 ±1 비율", f"{s[-1]['sat']:.3f}",
            "기울기 1층/20층", f"{gn[0] / gn[-1]:.3g}", "정확도", res[how]["acc_after_1_epoch"])
    res["input_std"] = xte[:1000].std().item()
    R["G2"] = res


# ---------------------------------------------------------------- G3
def g3():
    log("G3. 왜 √n: 128개를 더하면")
    g = torch.Generator().manual_seed(0)
    n, T = 128, 100000
    coins = torch.randint(0, 2, (T, n), generator=g).float() * 2 - 1          # ±1 동전 128개 × 10만 번
    s = coins.sum(1)
    x = torch.randn(T, n, generator=g)
    w1 = torch.randn(T, n, generator=g)
    R["G3"] = {"n": n, "trials": T, "sqrt_n": math.sqrt(n),
               "coin_sum_std": s.std().item(), "coin_sum_abs_mean": s.abs().mean().item(), "coin_sum_max": s.abs().max().item(),
               "coin_sum_examples": s[:8].tolist(),
               "coin_hist": {str(int(v)): int(c) for v, c in zip(*torch.unique(s, return_counts=True))},   # 합이 v인 횟수 (10만 번)
               "dot_std_w1": (x * w1).sum(1).std().item(),                          # 가중치 표준편차 1
               "dot_std_wsqrt": (x * w1 / math.sqrt(n)).sum(1).std().item()}        # 가중치 표준편차 1/√128
    log(" ", R["G3"])


# ---------------------------------------------------------------- G4
def g4(xtr, ytr, xte, yte):
    log("G4. ReLU: 기본값 / 자비에 / He")
    res = {}
    for how in ("default", "xavier", "he"):
        torch.manual_seed(0)
        m = deep(nn.ReLU)
        init_(m, how)
        s = signal(m, xte[:1000])
        gn = grads(m, xtr[:128], ytr[:128])
        train(m, xtr, ytr, steps=100 if QUICK else None)
        res[how] = {"std_by_layer": [v["std"] for v in s], "zero_by_layer": [v["zero"] for v in s], "grad_by_layer": gn,
                    "first_over_last": gn[0] / gn[-1], "acc_after_1_epoch": acc(m, xte, yte)}
        log(" ", how, "1층 std", f"{s[0]['std']:.3g}", "19층 std", f"{s[-1]['std']:.3g}", "19층/1층", f"{s[-1]['std'] / s[0]['std']:.3g}",
            "0 비율", f"{s[-1]['zero']:.2f}", "기울기 1층/20층", f"{gn[0] / gn[-1]:.3g}", "정확도", res[how]["acc_after_1_epoch"])
    depth = {}
    for d in ((10, 20) if QUICK else (10, 20, 30, 50)):
        for how in ("xavier", "he"):
            torch.manual_seed(0)
            m = deep(nn.ReLU, depth=d)
            init_(m, how)
            s = signal(m, xte[:1000])
            train(m, xtr, ytr, steps=100 if QUICK else None)
            depth[f"{how}_{d}"] = {"last_std": s[-1]["std"], "first_std": s[0]["std"], "acc_after_1_epoch": acc(m, xte, yte)}
            log("  깊이", d, how, depth[f"{how}_{d}"])
    res["depth"] = depth
    R["G4"] = res


# ---------------------------------------------------------------- G5
ACTS = {"sigmoid": (nn.Sigmoid, "xavier"), "tanh": (nn.Tanh, "xavier"), "relu": (nn.ReLU, "he"),
        "leaky_relu": (lambda: nn.LeakyReLU(0.01), "he"), "gelu": (nn.GELU, "he"), "silu": (nn.SiLU, "he")}


def g5(xtr, ytr, xte, yte):
    log("G5. 활성 함수 대결: 20층, 각자 맞는 시작값 (+ 파이토치 기본값), 1에폭, 시드 3개")
    res = {}
    seeds = (0,) if QUICK else (0, 1, 2)
    for name, (act, how) in ACTS.items():
        for init in (how, "default"):
            accs = []
            for sd in seeds:
                torch.manual_seed(sd)
                m = deep(act)
                init_(m, init)
                train(m, xtr, ytr, seed=sd, steps=100 if QUICK else None)
                accs.append(acc(m, xte, yte))
            key = f"{name}_{'matched' if init == how else 'default'}"
            res[key] = {"init": init, "accs": accs, "mean": round(float(np.mean(accs)), 4), "min": min(accs), "max": max(accs)}
            log(" ", key, res[key])
    x = torch.linspace(-8, 8, 160001, requires_grad=True)
    slope = {}
    for name, (act, _) in ACTS.items():
        f = act()
        (dy,) = torch.autograd.grad(f(x).sum(), x)
        slope[name] = {"max": dy.max().item(), "at_x": x[dy.argmax()].item(), "at_0": dy[80000].item(), "at_minus3": dy[50000].item()}
    res["slope"] = slope
    log("  기울기 최댓값", {k: round(v["max"], 4) for k, v in slope.items()})
    R["G5"] = res


# ---------------------------------------------------------------- G6
def g6(xtr, ytr, xte, yte):
    log("G6. 죽은 ReLU: 학습률 0.1 / 1 / 2 (EP.04 G7과 같은 조건: 1에폭)")
    res = {}
    ep = 1
    for act_name, act in (("relu", nn.ReLU), ("leaky_relu", lambda: nn.LeakyReLU(0.01))):
        for lr in (0.1, 1.0, 2.0):
            torch.manual_seed(0)
            m = nn.Sequential(nn.Linear(784, 128), act(), nn.Linear(128, 10))
            train(m, xtr, ytr, epochs=ep, lr=lr)
            with torch.no_grad():
                z = m[0](xte)
            dead = int(((z > 0).sum(0) == 0).sum().item())         # 시험 사진 1만 장 내내 한 번도 안 켜진 뉴런
            res[f"{act_name}_lr{lr:g}"] = {"acc": acc(m, xte, yte), "dead": dead, "of": 128,
                                           "on_frac": (z > 0).float().mean().item()}
            log(" ", act_name, lr, res[f"{act_name}_lr{lr:g}"])
    res["epochs"] = ep
    R["G6"] = res


# ---------------------------------------------------------------- G7
def g7():
    log("G7. 파이토치 기본 시작값 크기")
    torch.manual_seed(0)
    l = nn.Linear(128, 128)
    w = torch.empty(128, 128)
    nn.init.kaiming_normal_(w, nonlinearity="relu")
    R["G7"] = {"default_std_x_sqrt_n": l.weight.std().item() * math.sqrt(128), "default_theory": 1 / math.sqrt(3),
               "he_std_x_sqrt_n": w.std().item() * math.sqrt(128), "he_theory": math.sqrt(2),
               "var_ratio_he_over_default": 6.0, "default_max_abs_x_sqrt_n": l.weight.abs().max().item() * math.sqrt(128)}
    log(" ", R["G7"])


# ---------------------------------------------------------------- G8
def g8(xtr, ytr, xte, yte):
    log("G8. G5 진단: 신호 크기 · 벌점 변화 · 죽은 뉴런")
    res = {}
    seeds = (0,) if QUICK else (0, 1, 2)
    for name, (act, how) in ACTS.items():
        for sd in seeds:
            torch.manual_seed(sd)
            m = deep(act)
            init_(m, how)
            s0 = signal(m, xte[:1000])
            gn = grads(m, xtr[:128], ytr[:128])
            opt = torch.optim.SGD(m.parameters(), lr=0.1)
            g = torch.Generator().manual_seed(sd)
            perm = torch.randperm(len(xtr), generator=g)
            curve = []
            for k, i in enumerate(range(0, len(xtr), 128)):
                if QUICK and k >= 100:
                    break
                idx = perm[i:i + 128]
                loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                if k in (0, 4, 9, 19, 49, 99, 199, 299, 399, 468):
                    curve.append([k + 1, round(loss.item(), 4)])
            with torch.no_grad():
                h, dead = xte, []
                for l in m:
                    h = l(h)
                    if not isinstance(l, nn.Linear):
                        dead.append(round(((h > 0).sum(0) == 0).float().mean().item(), 4))   # 시험 사진 1만 장 내내 0 이하인 뉴런 비율
            res[f"{name}_s{sd}"] = {"std_first": s0[0]["std"], "std_last": s0[-1]["std"], "std_by_layer": [v["std"] for v in s0],
                                    "grad_first_over_last": gn[0] / gn[-1], "loss_curve": curve, "dead_by_layer": dead,
                                    "dead_mean": round(float(np.mean(dead)), 4), "acc": acc(m, xte, yte)}
            log(" ", name, sd, "std 1층→19층", f"{s0[0]['std']:.3g}→{s0[-1]['std']:.3g}", "기울기 1층/20층", f"{gn[0] / gn[-1]:.3g}",
                "벌점", curve[:4], "…", curve[-1], "죽은 뉴런 평균", res[f"{name}_s{sd}"]["dead_mean"], "정확도", res[f"{name}_s{sd}"]["acc"])
    R["G8"] = res


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    g7(); g3()
    g1(xtr, ytr, xte, yte)
    g2(xtr, ytr, xte, yte)
    g4(xtr, ytr, xte, yte)
    g6(xtr, ytr, xte, yte)
    g5(xtr, ytr, xte, yte)
    g8(xtr, ytr, xte, yte)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
