"""EP.09 실험: 배치 정규화 — 층마다 값을 다시 맞추면 왜 빨라질까

 G1. EP.06의 20층 ReLU (파이토치 기본 시작값 11.3%, He 86.9%): 층마다 nn.BatchNorm1d 한 줄씩 넣으면? 1에폭 시험 정확도 곡선 (시드 0·1·2)
 G2. 학습률 0.01 ~ 3: 배치 정규화가 큰 학습률을 버티나 (1에폭, 시드 0·1·2)
 G3. 층별 값의 크기: 학습 전 1층 → 19층으로 갈수록 값이 얼마나 줄어드나 · 학습하면서 19층 값의 평균·표준편차가 얼마나 흔들리나
 G4. Santurkar et al. 2018 '시끄러운 배치 정규화': 정규화한 값에 매 걸음 바뀌는 잡음을 일부러 섞어 분포를 마구 흔들어도 빠를까
 G5. 손으로 짠 배치 정규화 vs nn.BatchNorm1d: 학습 모드 · 이동 평균 · 평가 모드
 G6. 평가 모드 함정: model.eval() 없이 시험 보면 · 시험 배치 크기별 · 한 장씩 넣으면
 G7. 시작값 크기 (표준편차 0.01 · 기본 · 1): 배치 정규화가 있으면 시작값을 덜 타나

학습 조건은 EP.04~06과 같음: MNIST, 784 → 128 × 19 → 10 (20층), SGD, 128장씩, 학습률 0.1, 1에폭(469걸음).
시드가 같으면 시작 가중치도 같음 (BatchNorm1d는 1과 0으로 시작해서 난수를 안 씀) → '한 줄 차이'만 비교.
영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 bn.py           # 전체
python3 bn.py --quick   # 동작 확인용
"""
import copy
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

SEEDS = (0,) if QUICK else (0, 1, 2)
STEPS = 60 if QUICK else None      # None = 1에폭 전부 (469걸음)
EVERY = 20                          # 시험 정확도 곡선 간격 (걸음)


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


# ---------------------------------------------------------------- 신경망 (영상에 나오는 코드)
class Noise(nn.Module):
    """Santurkar et al. 2018 부록 A.2.1 '시끄러운 배치 정규화'를 그대로: 걸음마다 뉴런별로 μ ~ U(-0.5, 0.5), σ ~ U(1, 1.25)를 새로 뽑고,
    사진 · 뉴런마다 m ~ U(μ-0.1, μ+0.1), s ~ N(σ, 0.1)로 a ← s·a + m (학습 때만)."""
    def __init__(self, n, n_mu=0.5, n_sigma=1.25, r=0.1):
        super().__init__()
        self.n, self.n_mu, self.n_sigma, self.r = n, n_mu, n_sigma, r

    def forward(self, x):
        if not self.training:
            return x
        mu = torch.empty(self.n).uniform_(-self.n_mu, self.n_mu)
        sg = torch.empty(self.n).uniform_(1, self.n_sigma)
        m = mu + torch.empty_like(x).uniform_(-self.r, self.r)
        s = sg + self.r * torch.randn_like(x)
        return x * s + m


def deep(depth=20, width=128, bn=False, noise=False, d_in=784, n_out=10):
    layers, d = [], d_in
    for _ in range(depth - 1):
        layers.append(nn.Linear(d, width))
        if bn:
            layers.append(nn.BatchNorm1d(width))        # 이 한 줄
        if noise:
            layers.append(Noise(width))
        layers.append(nn.ReLU())
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def init_(m, how):
    """EP.06과 같은 시작값."""
    for l in m.modules():
        if not isinstance(l, nn.Linear):
            continue
        if how == "default":
            continue                                    # 파이토치 기본값 그대로
        n = l.in_features
        if how == "he":
            nn.init.normal_(l.weight, 0, math.sqrt(2 / n))
        elif how == "std0.01":
            nn.init.normal_(l.weight, 0, 0.01)
        elif how == "std1":
            nn.init.normal_(l.weight, 0, 1.0)
        nn.init.zeros_(l.bias)


def make(seed, init="default", **kw):
    torch.manual_seed(seed)
    m = deep(**kw)
    init_(m, init)
    return m


@torch.no_grad()
def acc(m, x, y):
    m.eval()
    a = round((m(x).argmax(1) == y).float().mean().item(), 4)
    return a


def train(m, xtr, ytr, xte=None, yte=None, lr=0.1, seed=0, steps=STEPS, curve=False, hook=None):
    """EP.04~06과 같은 학습: SGD, 128장씩, 섞는 순서는 seed로 고정, 1에폭."""
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(xtr), generator=g)
    rows, k, losses, dts = [], 0, [], []
    if curve:
        rows.append([0, acc(m, xte, yte)])
    if hook:
        hook(m, 0)
    for i in range(0, len(xtr), 128):
        if steps and k >= steps:
            break
        m.train()
        idx = perm[i:i + 128]
        t0 = time.perf_counter()
        loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        dts.append(time.perf_counter() - t0)
        k += 1
        losses.append(loss.item())
        if curve and k % EVERY == 0:
            rows.append([k, acc(m, xte, yte)])
        if hook:
            hook(m, k)
    if curve and rows[-1][0] != k:
        rows.append([k, acc(m, xte, yte)])
    m.eval()
    fin = [l for l in losses if math.isfinite(l)]
    return {"steps": k, "curve": rows, "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4) if math.isfinite(losses[-1]) else None,
            "nan": not math.isfinite(losses[-1]), "ms_per_step": round(1000 * float(np.median(dts)), 3),
            "loss_min": round(min(fin), 4) if fin else None}


def first_reach(curve, th):
    return next((s for s, a in curve if a >= th), None)


# ---------------------------------------------------------------- G1
CFG = {"plain_default": {"init": "default"}, "plain_he": {"init": "he"}, "bn_default": {"init": "default", "bn": True}, "bn_he": {"init": "he", "bn": True}}


def g1(xtr, ytr, xte, yte):
    log("G1. 20층 ReLU, 1에폭: 배치 정규화 없음 vs 있음 (시드가 같으면 시작 가중치도 같음)")
    res = {}
    for name, c in CFG.items():
        runs = []
        for sd in SEEDS:
            m = make(sd, **c)
            r = train(m, xtr, ytr, xte, yte, seed=sd, curve=True)
            a = r["curve"][-1][1]
            runs.append({"seed": sd, "acc": a, "to90": first_reach(r["curve"], 0.9), "to95": first_reach(r["curve"], 0.95),
                         "curve": r["curve"], "ms_per_step": r["ms_per_step"], "loss_first": r["loss_first"], "loss_last": r["loss_last"]})
            log(" ", f"{name:14s}", sd, "정확도", a, "90% 도달", runs[-1]["to90"], "95% 도달", runs[-1]["to95"], f"{r['ms_per_step']}ms/걸음")
        accs = [q["acc"] for q in runs]
        res[name] = {"cfg": c, "runs": runs, "accs": accs, "mean": round(float(np.mean(accs)), 4),
                     "ms_per_step": round(float(np.median([q["ms_per_step"] for q in runs])), 3)}
        log("  평균", name, res[name]["mean"])
    m0 = make(0, init="default")
    m1 = make(0, init="default", bn=True)
    lin0 = [p for p in m0.parameters()]
    lin1 = [l for l in m1.modules() if isinstance(l, nn.Linear)]
    same = all(torch.equal(a.weight, b.weight) for a, b in zip([l for l in m0.modules() if isinstance(l, nn.Linear)], lin1))
    res["params"] = {"plain": sum(p.numel() for p in lin0), "bn": sum(p.numel() for p in m1.parameters()), "same_start_weights": same}
    log("  파라미터", res["params"])
    R["G1"] = res


# ---------------------------------------------------------------- G2
def g2(xtr, ytr, xte, yte):
    lrs = (0.1, 1.0) if QUICK else (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    log("G2. 학습률별 (20층, 1에폭): He 시작값(배치 정규화 없음) vs 기본 시작값 + 배치 정규화")
    res = {}
    for name in ("plain_he", "bn_default"):
        res[name] = {}
        for lr in lrs:
            accs, nans = [], 0
            for sd in SEEDS:
                m = make(sd, **CFG[name])
                r = train(m, xtr, ytr, lr=lr, seed=sd)
                a = acc(m, xte, yte) if not r["nan"] else None
                nans += r["nan"]
                accs.append(a if a is not None else 0.098)
            res[name][f"{lr:g}"] = {"accs": accs, "mean": round(float(np.mean(accs)), 4), "nan_runs": nans}
            log(" ", f"{name:12s}", f"lr {lr:<5g}", accs, "평균", res[name][f"{lr:g}"]["mean"], "발산", nans)
    R["G2"] = res


# ---------------------------------------------------------------- G3 · G4
def probe_stats(m, xp, where):
    """시험 사진 1,000장을 넣고, 층마다 ReLU 직전 값(다음 ReLU가 받는 값)의 평균·표준편차."""
    out = []
    hs = []
    m = copy.deepcopy(m)                                # 학습 모드로 넣어도 원래 모델의 이동 평균은 안 건드리게
    acts = [l for l in m if isinstance(l, nn.ReLU)]
    for l in acts:
        hs.append(l.register_forward_hook(lambda mod, inp, o: out.append(inp[0].detach())))
    with torch.no_grad():
        m.train(where == "train")
        m(xp)
    return out


def g3_g4(xtr, ytr, xte, yte):
    log("G3. 층별 값의 크기 · G4. 시끄러운 배치 정규화 (Santurkar et al. 2018)")
    xp = xte[:1000]
    res = {"G3": {}, "G4": {}}
    # 학습 전: 1층 → 19층 값의 표준편차
    for name in ("plain_default", "plain_he", "bn_default"):
        m = make(0, **CFG[name])
        hs = probe_stats(m, xp, "train" if "bn" in name else "eval")
        res["G3"].setdefault("start_std", {})[name] = [round(h.std().item(), 5) for h in hs]
    log("  학습 전 표준편차 1층·10층·19층", {k: (v[0], v[9], v[18]) for k, v in res["G3"]["start_std"].items()})
    # 학습하면서 19층 값이 얼마나 흔들리나: 10걸음마다 뉴런별 평균을 재서, 걸음 사이 변화량
    track = {}
    names = {"plain_he": CFG["plain_he"], "bn_default": CFG["bn_default"], "noisy_bn": {"init": "default", "bn": True, "noise": True},
             "noisy_plain_he": {"init": "he", "noise": True}}   # 같은 잡음을 배치 정규화 없는 쪽에 넣으면 (논문: 아예 학습이 안 됨)
    for name, c in names.items():
        runs = []
        for sd in SEEDS:
            m = make(sd, **c)
            snaps = []

            def hook(mm, k, snaps=snaps):
                if k % 10 == 0:
                    torch.manual_seed(10_000 + k)          # 시끄러운 쪽 잡음도 고정
                    h = probe_stats(mm, xp, "train")[-1]   # 학습 중에 19층 다음 ReLU가 실제로 받는 값 (잡음 포함)
                    snaps.append([k, h.mean(0), h.std(0)])
            r = train(m, xtr, ytr, xte, yte, seed=sd, curve=True, hook=hook)
            mu = torch.stack([s[1] for s in snaps]); sg = torch.stack([s[2] for s in snaps])
            drift_mu = (mu[1:] - mu[:-1]).abs().mean().item()          # 10걸음마다 뉴런별 평균이 움직인 양 (평균)
            drift_sd = ((sg[1:] + 1e-8) / (sg[:-1] + 1e-8)).log().abs().mean().exp().item()   # 표준편차가 바뀐 배율 (기하 평균)
            a = r["curve"][-1][1]
            run = {"seed": sd, "acc": a, "to90": first_reach(r["curve"], 0.9), "curve": r["curve"],
                   "drift_mean": round(drift_mu, 4), "drift_std_ratio": round(drift_sd, 4)}
            if sd == 0:
                run["unit0"] = [[s[0], round(s[1][0].item(), 4), round(s[2][0].item(), 4)] for s in snaps]   # 19층 뉴런 0의 평균·표준편차
                run["layer_mean_std"] = [[s[0], round(s[1].mean().item(), 4), round(s[2].mean().item(), 4)] for s in snaps]
            runs.append(run)
            log(" ", f"{name:12s}", sd, "정확도", a, "90% 도달", run["to90"], "평균 흔들림", run["drift_mean"], "표준편차 배율", run["drift_std_ratio"])
        track[name] = {"runs": runs, "mean_acc": round(float(np.mean([q["acc"] for q in runs])), 4),
                       "drift_mean": round(float(np.mean([q["drift_mean"] for q in runs])), 4),
                       "drift_std_ratio": round(float(np.mean([q["drift_std_ratio"] for q in runs])), 4)}
        log("  평균", name, track[name]["mean_acc"], "흔들림", track[name]["drift_mean"], track[name]["drift_std_ratio"])
    res["G4"] = track
    R["G3"], R["G4"] = res["G3"], res["G4"]


# ---------------------------------------------------------------- G5
def bn_train(x, gamma, beta, eps=1e-5):
    mu = x.mean(0)                          # 배치 평균 (뉴런마다)
    var = x.var(0, unbiased=False)          # 배치 분산
    xhat = (x - mu) / torch.sqrt(var + eps) # 평균 0, 크기 1로
    return gamma * xhat + beta              # 다시 늘이고 옮기기 (학습되는 γ, β)


def g5():
    log("G5. 손으로 짠 배치 정규화 vs nn.BatchNorm1d")
    torch.manual_seed(0)
    x = torch.randn(128, 64) * 3 + 5
    bn = nn.BatchNorm1d(64)
    with torch.no_grad():
        bn.weight.uniform_(0.5, 1.5); bn.bias.uniform_(-1, 1)
    bn.train()
    y = bn(x)
    mine = bn_train(x, bn.weight, bn.bias)
    rm = 0.9 * torch.zeros(64) + 0.1 * x.mean(0)                    # 이동 평균 (momentum 0.1)
    rv = 0.9 * torch.ones(64) + 0.1 * x.var(0, unbiased=True)       # 이동 분산은 n-1로 나눈 분산
    bn.eval()
    x2 = torch.randn(16, 64) * 3 + 5
    ye = bn(x2)
    mine_e = (x2 - rm) / torch.sqrt(rv + 1e-5) * bn.weight + bn.bias
    xhat = (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + 1e-5)
    R["G5"] = {"train_max_diff": (y - mine).abs().max().item(), "running_mean_diff": (bn.running_mean - rm).abs().max().item(),
               "running_var_diff": (bn.running_var - rv).abs().max().item(), "eval_max_diff": (ye - mine_e).abs().max().item(),
               "xhat_mean": round(xhat.mean(0).abs().max().item(), 8), "xhat_std": round(xhat.std(0, unbiased=False).mean().item(), 6),
               "x_mean": round(x.mean().item(), 4), "x_std": round(x.std().item(), 4),
               "defaults": {"eps": bn.eps, "momentum": bn.momentum}}
    log(" ", R["G5"])


# ---------------------------------------------------------------- G6
def g6(xtr, ytr, xte, yte):
    log("G6. 평가 모드 함정 (G1의 기본 시작값 + 배치 정규화, 시드 0)")
    m = make(0, **CFG["bn_default"])
    train(m, xtr, ytr, seed=0)
    res = {"eval": acc(m, xte, yte), "train_mode": {}}
    for bs in (10000, 100, 10, 2):
        mm = copy.deepcopy(m)
        mm.train()
        with torch.no_grad():
            pred = torch.cat([mm(xte[i:i + bs]).argmax(1) for i in range(0, len(xte), bs)])
        res["train_mode"][str(bs)] = round((pred == yte).float().mean().item(), 4)
    mm = copy.deepcopy(m)
    mm.train()
    try:
        mm(xte[:1])
        res["one_image_error"] = None
    except Exception as e:
        res["one_image_error"] = f"{type(e).__name__}: {e}"
    m.eval()
    with torch.no_grad():
        res["eval_one_by_one"] = round(float(np.mean([(m(xte[i:i + 1]).argmax(1) == yte[i]).item() for i in range(1000)])), 4)
        res["eval_first1000"] = round((m(xte[:1000]).argmax(1) == yte[:1000]).float().mean().item(), 4)
    log(" ", res)
    R["G6"] = res


# ---------------------------------------------------------------- G7
def g7(xtr, ytr, xte, yte):
    log("G7. 시작값 크기별 (20층, 1에폭)")
    res = {}
    for init in ("std0.01", "default", "he", "std1"):
        for bn in (False, True):
            accs = []
            for sd in SEEDS:
                m = make(sd, init=init, bn=bn)
                r = train(m, xtr, ytr, seed=sd)
                accs.append(acc(m, xte, yte) if not r["nan"] else 0.098)
            k = f"{init}_{'bn' if bn else 'plain'}"
            res[k] = {"accs": accs, "mean": round(float(np.mean(accs)), 4)}
            log(" ", f"{k:16s}", accs, res[k]["mean"])
    R["G7"] = res


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    if "--only" in sys.argv:                            # 일부 묶음만 다시 (나머지는 기존 results.json 그대로)
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
        R.update(json.loads((OUT / "results.json").read_text()))
        fn = {"g1": lambda: g1(xtr, ytr, xte, yte), "g2": lambda: g2(xtr, ytr, xte, yte), "g34": lambda: g3_g4(xtr, ytr, xte, yte),
              "g5": g5, "g6": lambda: g6(xtr, ytr, xte, yte), "g7": lambda: g7(xtr, ytr, xte, yte)}
        for k in only:
            fn[k]()
        (OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
        log("updated", only)
        return
    g5()
    g1(xtr, ytr, xte, yte)
    g6(xtr, ytr, xte, yte)
    g3_g4(xtr, ytr, xte, yte)
    g7(xtr, ytr, xte, yte)
    g2(xtr, ytr, xte, yte)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
