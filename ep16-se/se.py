"""EP.16 실험: 채널마다 점수 매기기 — Squeeze-and-Excitation (makeory v0.7, 넘파이만)

 SE 블록: 짜기(채널 지도마다 평균 하나) → 들뜨기(선형 C → C/4 → ReLU → 선형 C/4 → C → 시그모이드) = 채널 점수 0~1 → 채널마다 곱하기
          점수는 사진마다 다름 (그 사진에서 짜낸 평균들로 계산하니까)
 비교용 '고정 점수': 채널마다 점수 하나만 배움 → 모든 사진에 같은 점수 (사진마다 다르게 주는 게 쓸모 있는지 보려고)
 모델: 13 · 14 · 15편 지름길 CNN (채널 32). 입구 3×3 합성곱 → 2×2 풀링 → 블록 2개 → 2×2 풀링 → 블록 2개 → 전역 평균 풀링 → 선형 층
      그대로 블록 = 3×3 → BN → ReLU → 3×3 → BN → (+ 입력) → ReLU
      고정 점수 블록 = ... → BN → 고정 점수 곱하기 → (+ 입력) → ReLU
      SE 블록     = ... → BN → SE 점수 곱하기 → (+ 입력) → ReLU      (논문 SE-ResNet과 같은 자리)
 논문은 r = 16이지만 우리 채널은 32뿐이라 16이면 가운데가 2칸 → r = 4 (가운데 8칸)로 미리 정함.

 G0. 기울기 검사: 손으로 짠 SE · 고정 점수를 수치 미분 · 파이토치와 비교 (float64)
 G1. 블록 하나 계산값: 14×14 지도 · 128장, 채널 16 · 32 · 64 · 128에서 그대로 / 고정 점수 / SE 블록
     곱하기-더하기 · 가중치 · 앞뒤 한 번 시간 (넘파이 · 파이토치, 코어 1개, 가운데값)
 G2. 망 하나: 손글씨 망 셋의 곱하기-더하기 · 가중치 · 학습 한 걸음 시간 (코어 1개, 128장)
 T.  손글씨 28×28 원본: 학습 2만 장 · 검증 5천 장 · 시험 1만 장, Adam 0.001 · 128장씩 · 10에폭 고정 (13 · 14 · 15편과 같은 레시피)
     그대로 · 고정 점수 · SE, 시드 0 · 1 · 2
 A.  점수 들여다보기 (학습 끝난 SE 망 · 고정 점수 망, 시험 사진으로):
     A1 층마다 점수가 사진마다 얼마나 다른가 · 그 흔들림 중 '숫자 종류'로 설명되는 몫 (η² = 종류 사이 분산 ÷ 전체 분산, 채널 평균)
     A2 사진마다 다른 점수를 '채널 평균 점수'로 바꿔 끼우면 틀린 장수가 얼마나 느나 (층 하나씩 · 넷 다)
     A3 블록마다 점수 높은 채널 8개를 끄기 vs 낮은 8개 끄기 vs 아무 8개 끄기(10번 평균) → 틀린 장수
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST 64×64 판 · MedMNIST v3, 8종류, 공식 나눔)를 32×32로 줄여서 같은 망 셋 (같은 레시피, 10에폭)

 판정 규칙 (결과 보기 전에 정함, 15편과 같음): 두 망의 평균 틀린 장수 차이가 max(15장, 두 망 시드 표준편차 중 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
                                    혈액 세포는 정확도 차이가 max(1.0%p, 표준편차 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
 A3 판정: 높은 8개 끄기가 낮은 8개 끄기보다 위 기준만큼 더 틀리면 '점수 높은 채널이 더 중요', 기준 안이면 '구별 안 됨', 반대면 '거꾸로'

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 se.py --blood path/to/bloodmnist_64.npz                   # 전체
python3 se.py --quick                                            # 동작 확인용
python3 se.py --only g0,g1,g2                                    # 학습 없이 검사 · 계산값만
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")              # 작업마다 코어 1개 (결과도 늘 같게)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import makeory as mk

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
QUICK = "--quick" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
BLOOD = sys.argv[sys.argv.index("--blood") + 1] if "--blood" in sys.argv else None
SEEDS = (0,) if QUICK else (0, 1, 2)
EPOCHS = 1 if QUICK else 10
N_TR, N_VA = (2000, 500) if QUICK else (20000, 5000)
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서
C, RED, KILL = 32, 4, 8                                          # 채널 32 · SE 가운데 = 32 / 4 = 8칸 · 끄는 채널 8개
KINDS = ("base", "static", "se")
NAMES = {"base": "그대로", "static": "고정 점수", "se": "SE"}
G1_CHANNELS = (16, 32, 64, 128)
RULE = {"wrong": "max(15, 2 * max(sd_a, sd_b))", "blood": "max(1.0, 2 * max(sd_a, sd_b)) (%p)", "seeds_sd": "모표준편차 (np.std)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 모델
def gate(kind, c, rng):
    return [mk.SE(c, RED, rng)] if kind == "se" else [mk.ChannelScore(c)] if kind == "static" else []


def block(kind, c, rng):
    return [mk.Residual(mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c), mk.ReLU(),
                        mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c), *gate(kind, c, rng)), mk.ReLU()]


def build(kind, rng, R=28, c_in=1, n_out=10, n=2):
    L = [mk.Reshape((c_in, R, R)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block(kind, C, rng)
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block(kind, C, rng)
    L += [mk.GlobalAvgPool(), mk.Linear(C, n_out, rng)]
    return mk.Net(*L)


def gates_of(net):
    """블록 순서대로 점수 층 (SE 또는 고정 점수)."""
    return [q for l in net.layers if isinstance(l, mk.Residual) for q in l.layers if isinstance(q, (mk.SE, mk.ChannelScore))]


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def spec(kind, R, c_in, n_out):
    net = build(kind, np.random.default_rng(0), R, c_in, n_out)
    return {"kind": kind, "C": C, "R": R, "macs": mk.macs(net, (c_in * R * R,)), "params": n_params(net)}


# ---------------------------------------------------------------- 데이터
_cache = {}


def mnist():
    if "m" not in _cache:
        import torchvision
        tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
        te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
        x = (tr.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
        xte = (te.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
        y, yte = tr.targets.numpy(), te.targets.numpy()
        out = [x[:N_TR], y[:N_TR], x[-N_VA:], y[-N_VA:], xte, yte]
        if QUICK:
            out[4], out[5] = out[4][:1000], yte[:1000]
        _cache["m"] = out
    return _cache["m"]


def blood():
    d = np.load(BLOOD, allow_pickle=False)
    f = lambda k: mk.resize((d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32), 32, src=64, c=3)
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
    if QUICK:
        out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
    return out


def predict(net, x, batch=200):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G0. 기울기 검사
def numgrad(f, arr, idxs, eps=1e-6):
    out = {}
    for idx in idxs:
        v = arr[idx]
        arr[idx] = v + eps; a = f()
        arr[idx] = v - eps; b = f()
        arr[idx] = v
        out[idx] = (a - b) / (2 * eps)
    return out


def g0():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 8, 5, 5))
    out = {}
    for kind in ("se", "static"):
        L = mk.SE(8, 4, rng, dtype=np.float64) if kind == "se" else mk.ChannelScore(8, dtype=np.float64)
        if kind == "static":
            L.w.v[:] = rng.normal(size=8)                        # 0에서 시작하면 너무 쉬운 검사라 흔들어 둠
        y = L.forward(x, True)
        gy = rng.normal(size=y.shape)
        f = lambda: float((L.forward(x, True) * gy).sum())
        L.forward(x, True); dx = L.backward(gy)
        grads = {id(p): p.g.copy() for p in L.params()}
        err_w = 0.0
        for p in L.params():                                     # 무게는 전부
            num = numgrad(f, p.v, list(np.ndindex(p.v.shape)))
            err_w = max(err_w, max(abs(num[i] - grads[id(p)][i]) for i in num))
        idxs = [tuple(int(rng.integers(0, s)) for s in x.shape) for _ in range(40)]
        num = numgrad(f, x, idxs)
        err_x = max(abs(num[i] - dx[i]) for i in num)
        r = {"fd_dW": float(err_w), "fd_dx": float(err_x)}
        try:
            import torch
            xt = torch.tensor(x, requires_grad=True)
            if kind == "se":
                l1, l2 = L.layers[1], L.layers[3]
                ts = [torch.tensor(a, requires_grad=True) for a in (l1.W.v, l1.b.v, l2.W.v, l2.b.v)]
                s = torch.sigmoid(torch.relu(xt.mean((2, 3)) @ ts[0] + ts[1]) @ ts[2] + ts[3])
                ours = [l1.W.g, l1.b.g, l2.W.g, l2.b.g]
            else:
                ts = [torch.tensor(L.w.v, requires_grad=True)]
                s = torch.sigmoid(ts[0])[None].expand(3, 8)
                ours = [L.w.g]
            yt = xt * s[:, :, None, None]
            (yt * torch.tensor(gy)).sum().backward()
            r.update({"torch_y": float(np.abs(y - yt.detach().numpy()).max()), "torch_dx": float(np.abs(dx - xt.grad.numpy()).max()),
                      "torch_dW": float(max(np.abs(o - t.grad.numpy()).max() for o, t in zip(ours, ts))), "torch": torch.__version__})
        except ImportError:
            pass
        out[kind] = r
    log("  G0", out)
    return out


# ---------------------------------------------------------------- G1. 블록 하나 · G2. 망 하나
def timeit(fn, n):
    ts = []
    for _ in range(3 + n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return round(float(np.median(ts[3:])) * 1000, 2)             # 처음 3번은 버림 (데우기)


def torch_block(kind, c):
    import torch
    nn = torch.nn

    class SE(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(c, c // RED), nn.ReLU(), nn.Linear(c // RED, c), nn.Sigmoid())

        def forward(self, x):
            return x * self.f(x.mean((2, 3)))[:, :, None, None]

    class Static(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(c))

        def forward(self, x):
            return x * torch.sigmoid(self.w)[None, :, None, None]

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            g = [SE()] if kind == "se" else [Static()] if kind == "static" else []
            self.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), *g)

        def forward(self, x):
            return torch.relu(x + self.f(x))
    return Block()


def g1():
    out = {}
    rng = np.random.default_rng(0)
    n = 5 if QUICK else 20
    for c in G1_CHANNELS:
        x = rng.normal(size=(128, c, 14, 14)).astype(np.float32)
        row = {}
        for kind in KINDS:
            layers = block(kind, c, np.random.default_rng(1))
            net = mk.Net(mk.Reshape((c, 14, 14)), *layers)

            def step():
                z = x
                for l in layers:
                    z = l.forward(z, True)
                g = np.ones_like(z)
                for l in reversed(layers):
                    g = l.backward(g)
            row[kind] = {"macs": mk.macs(net, (c * 14 * 14,)), "params": n_params(net), "step_ms": timeit(step, n)}
            row[kind]["scale_mults"] = c * 14 * 14 if kind != "base" else 0      # 점수를 칸마다 곱하는 횟수 (macs엔 안 셈)
            try:
                import torch
                torch.set_num_threads(1)
                tb = torch_block(kind, c)
                xg = torch.tensor(x).requires_grad_(True)
                row[kind]["torch_step_ms"] = timeit(lambda: tb(xg).backward(torch.ones(128, c, 14, 14)), n)
            except ImportError:
                pass
        b = row["base"]
        for kind in ("static", "se"):
            r = row[kind]
            r["pct_macs"] = round(100 * (r["macs"] / b["macs"] - 1), 3)
            r["pct_params"] = round(100 * (r["params"] / b["params"] - 1), 2)
            r["pct_time"] = round(100 * (r["step_ms"] / b["step_ms"] - 1), 1)
            if "torch_step_ms" in r:
                r["pct_torch_time"] = round(100 * (r["torch_step_ms"] / b["torch_step_ms"] - 1), 1)
        out[str(c)] = row
        s = row["se"]
        log(f"  G1 채널 {c:3d} SE 곱셈 +{s['pct_macs']}% · 가중치 +{s['pct_params']}% · 앞뒤 {b['step_ms']} → {s['step_ms']} ms (+{s['pct_time']}%) · "
            f"파이토치 +{s.get('pct_torch_time')}% · 고정 점수 시간 +{row['static']['pct_time']}%")
    return out


def g2():
    out = {}
    xs, ys = mnist()[:2]
    for kind in KINDS:
        s = spec(kind, 28, 1, 10)
        net = build(kind, np.random.default_rng(0))
        opt = mk.Adam(net.params(), lr=1e-3)
        rng = np.random.default_rng(1)
        net.train()

        def step():
            idx = rng.choice(len(xs), 128, replace=False)
            loss, g = mk.cross_entropy(net(xs[idx]), ys[idx])
            net.backward(g)
            opt.step()
        s["step_ms"] = timeit(step, 5 if QUICK else 30)
        net.eval()
        x1 = xs[:1]
        s["fwd1_ms"] = timeit(lambda: net(x1), 20 if QUICK else 200)  # 사진 한 장 답하기 (앞으로만 · 논문 CPU 추론 비교용)
        out[kind] = s
        log(f"  G2 {kind:6s} 곱하기-더하기 {s['macs']:,} · 가중치 {s['params']:,} · 한 걸음 {s['step_ms']} ms · 한 장 {s['fwd1_ms']} ms")
    b = out["base"]
    for s in out.values():
        s["x_macs"], s["x_params"], s["x_time"] = round(s["macs"] / b["macs"], 4), round(s["params"] / b["params"], 4), round(s["step_ms"] / b["step_ms"], 3)
        s["x_fwd1"] = round(s["fwd1_ms"] / b["fwd1_ms"], 3)
    return out


# ---------------------------------------------------------------- A. 점수 들여다보기
def analyze(net, kind, x, y, n_cls, seed):
    gl = gates_of(net)
    base_wrong = int((predict(net, x) != y).sum())
    out = {"base_wrong": base_wrong}
    if kind == "se":
        rec = [[] for _ in gl]
        for i, g in enumerate(gl):
            g.hook = lambda s, i=i: (rec[i].append(s.copy()), s)[1]
        predict(net, x)
        for g in gl:
            g.hook = None
        S = [np.concatenate(r) for r in rec]                     # 층마다 (사진 수, 채널)
        mean = [s.mean(0) for s in S]
        a1 = []
        for s in S:
            tot = s.var(0)                                       # 채널마다 사진 사이 분산
            cm = np.stack([s[y == q].mean(0) for q in range(n_cls)])
            w = np.array([(y == q).mean() for q in range(n_cls)])
            between = (w[:, None] * (cm - s.mean(0)) ** 2).sum(0)
            a1.append({"mean": round(float(s.mean()), 4), "img_sd": round(float(np.sqrt(tot).mean()), 4),
                       "eta2": round(float(np.mean(between / np.maximum(tot, 1e-12))), 4),
                       "class_mean": [[round(float(v), 3) for v in row] for row in cm]})
        out["A1"] = a1

        def with_hooks(hooks):
            for g, h in zip(gl, hooks):
                g.hook = h
            w_ = int((predict(net, x) != y).sum())
            for g in gl:
                g.hook = None
            return w_
        avg = lambda m: (lambda s: np.broadcast_to(m, s.shape).astype(s.dtype))
        out["A2"] = {"each": [with_hooks([avg(mean[j]) if j == i else None for j in range(len(gl))]) for i in range(len(gl))],
                     "all": with_hooks([avg(m) for m in mean])}
        score = mean
    else:
        score = [g.s.copy() if hasattr(g, "s") else 1 / (1 + np.exp(-g.w.v)) for g in gl]
        out["scores"] = [[round(float(v), 3) for v in s] for s in score]

    def kill(sets):                                              # 블록마다 고른 채널의 점수를 0으로 → 그 채널은 지름길만 지나감
        for g, ch in zip(gl, sets):
            m = np.ones(C, np.float32); m[ch] = 0
            if kind == "se":
                g.hook = lambda s, m=m: s * m
            else:
                g.w_keep = g.w.v.copy(); g.w.v[ch] = -np.inf     # 시그모이드(-∞) = 0
        w_ = int((predict(net, x) != y).sum())
        for g in gl:
            if kind == "se":
                g.hook = None
            else:
                g.w.v[:] = g.w_keep
        return w_
    order = [np.argsort(s) for s in score]
    r = np.random.default_rng(100 + seed)
    rand = [kill([r.choice(C, KILL, replace=False) for _ in gl]) for _ in range(10)]
    out["A3"] = {"top": kill([o[-KILL:] for o in order]), "bottom": kill([o[:KILL] for o in order]),
                 "random_mean": round(float(np.mean(rand)), 1), "random": rand}
    return out


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind_d, kind, seed = job                                     # ("mnist" | "blood", "base" | "static" | "se", 시드)
    rng = np.random.default_rng(seed)
    if kind_d == "mnist":
        xs, ys, xv, yv, xte, yte = mnist()
        net, n_cls, s = build(kind, rng), 10, spec(kind, 28, 1, 10)
    else:
        xs, ys, xv, yv, xte, yte = blood()
        net, n_cls, s = build(kind, rng, 32, 3, 8), 8, spec(kind, 32, 3, 8)
    opt = mk.Adam(net.params(), lr=1e-3)
    losses, vals, secs = [], [], []
    for ep in range(EPOCHS):
        t0 = time.perf_counter()
        net.train()
        order = rng.permutation(len(xs))
        ls = []
        for i in range(0, len(xs), 128):
            idx = order[i:i + 128]
            loss, g = mk.cross_entropy(net(xs[idx]), ys[idx])
            net.backward(g)
            opt.step()
            ls.append(float(loss))
        secs.append(time.perf_counter() - t0)
        losses.append(round(float(np.mean(ls)), 4))
        vals.append(round(float((predict(net, xv) == yv).mean()), 4))
    pred_tr, pred = predict(net, xs), predict(net, xte)
    r = {"job": f"{kind_d}/{kind}/{seed}", "kind_d": kind_d, "key": kind, "seed": seed, **s,
         "train_loss": losses, "val": vals,
         "train_acc": round(float((pred_tr == ys).mean()), 4), "train_wrong": int((pred_tr != ys).sum()),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "n_test": int(len(yte)),
         "sec_per_epoch": round(float(np.mean(secs)), 1)}
    if kind_d == "blood":
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
    if kind != "base":
        r["A"] = analyze(net, kind, xte, yte, n_cls, seed)
    log(f"  {r['job']:18s} 벌점 {losses[0]} → {losses[-1]} · 학습 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']}) · {r['sec_per_epoch']}초/에폭"
        + (f" · 끄기 높은 {r['A']['A3']['top']} / 낮은 {r['A']['A3']['bottom']} / 아무 {r['A']['A3']['random_mean']}" if "A" in r else ""))
    return r


def summarize(runs):
    out = {}
    for r in runs:
        out.setdefault(r["key"], {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        for k in ("C", "R", "macs", "params", "n_test"):
            v[k] = rs[0][k]
        for k in ("train_loss", "val"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test"):
            v[k + "s"] = [q[k] for q in rs]
            v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
        v["test_sd"] = round(float(np.std(v["tests"])), 4)
        v["wrongs"] = [q["wrong"] for q in rs]
        v["wrong_mean"] = round(float(np.mean(v["wrongs"])), 1)
        v["wrong_sd"] = round(float(np.std(v["wrongs"])), 1)
        v["train_wrongs"] = [q["train_wrong"] for q in rs]
        v["sec_per_epoch_mean"] = round(float(np.mean([q["sec_per_epoch"] for q in rs])), 1)
        if rs[0]["kind_d"] == "blood":
            v["per_class_mean"] = [round(float(x), 4) for x in np.mean([q["per_class"] for q in rs], 0)]
        if "A" in rs[0]:
            A = [q["A"] for q in rs]
            v["A3_mean"] = {k: round(float(np.mean([a["A3"][k] for a in A])), 1) for k in ("top", "bottom", "random_mean")}
            v["A3_tops"], v["A3_bottoms"] = [a["A3"]["top"] for a in A], [a["A3"]["bottom"] for a in A]
            v["A_base_wrong_mean"] = round(float(np.mean([a["base_wrong"] for a in A])), 1)
            if "A1" in A[0]:
                v["A1_eta2_mean"] = [round(float(np.mean([a["A1"][i]["eta2"] for a in A])), 4) for i in range(len(A[0]["A1"]))]
                v["A1_img_sd_mean"] = [round(float(np.mean([a["A1"][i]["img_sd"] for a in A])), 4) for i in range(len(A[0]["A1"]))]
                v["A1_gate_mean"] = [round(float(np.mean([a["A1"][i]["mean"] for a in A])), 4) for i in range(len(A[0]["A1"]))]
                v["A2_each_mean"] = [round(float(np.mean([a["A2"]["each"][i] for a in A])), 1) for i in range(len(A[0]["A2"]["each"]))]
                v["A2_all_mean"] = round(float(np.mean([a["A2"]["all"] for a in A])), 1)
                v["A2_alls"] = [a["A2"]["all"] for a in A]
    return out


def verdict(a, b, blood=False):
    """미리 정한 판정: 0 = 시드 차이 안쪽, 1 = a가 덜 틀림(더 정확), -1 = a가 더 틀림."""
    if blood:
        d, tol = 100 * (a["test_mean"] - b["test_mean"]), max(1.0, 2 * 100 * max(a["test_sd"], b["test_sd"]))
        return {"diff_pp": round(d, 2), "tol_pp": round(tol, 2), "v": 0 if abs(d) <= tol else (1 if d > 0 else -1)}
    d, tol = a["wrong_mean"] - b["wrong_mean"], max(15.0, 2 * max(a["wrong_sd"], b["wrong_sd"]))
    return {"diff": round(d, 1), "tol": round(tol, 1), "v": 0 if abs(d) <= tol else (1 if d < 0 else -1)}


def verdicts(R):
    V = {}
    for name, S, bl in (("T", R.get("T"), False), ("B", R.get("B"), True)):
        if not S or any(len(S.get(k, {}).get("runs", [])) < len(SEEDS) for k in KINDS):
            continue
        V[name] = {"se_vs_base": verdict(S["se"], S["base"], bl), "static_vs_base": verdict(S["static"], S["base"], bl),
                   "se_vs_static": verdict(S["se"], S["static"], bl)}
        for k in ("se", "static"):                               # A3: 높은 8개 끄기 vs 낮은 8개 끄기 (틀린 장수, 시드 평균 · 표준편차)
            t, b = np.array(S[k]["A3_tops"], float), np.array(S[k]["A3_bottoms"], float)
            n = S[k]["n_test"]
            if bl:                                               # 혈액은 %p로
                d, tol = 100 * (t.mean() - b.mean()) / n, max(1.0, 2 * 100 * max(t.std(), b.std()) / n)
            else:
                d, tol = t.mean() - b.mean(), max(15.0, 2 * max(t.std(), b.std()))
            V[name][f"A3_{k}"] = {"diff": round(float(d), 2), "tol": round(float(tol), 2), "v": 0 if abs(d) <= tol else (1 if d > 0 else -1)}
    return V


def main():
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "C": C, "reduction": RED, "kill": KILL, "rule": RULE}
    R["spec"] = {"mnist": {k: spec(k, 28, 1, 10) for k in KINDS}}
    if BLOOD:
        R["spec"]["blood"] = {k: spec(k, 32, 3, 8) for k in KINDS}
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    if not ONLY or "g0" in ONLY:
        log("G0 기울기 검사")
        R["G0"] = g0()
    if not ONLY or "g1" in ONLY:
        log("G1 블록 하나 계산값 (코어 1개, 혼자)")
        R["G1"] = g1()
    if not ONLY or "g2" in ONLY:
        log("G2 망 하나 계산값 (코어 1개, 혼자)")
        R["G2"] = g2()
    save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", k, s) for k in KINDS for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", k, s) for k in KINDS for s in SEEDS]
        jobs.sort(key=lambda j: (j[0] != "mnist", -KINDS.index(j[1])))   # SE부터 (조금 더 오래 걸림)
        log(f"학습 {len(jobs)}개 (코어 4개 동시)")
        runs = []
        with Pool(4) as pool:
            for r in pool.imap_unordered(train_job, jobs):
                runs.append(r)
                R["T"] = summarize([q for q in runs if q["kind_d"] == "mnist"])
                if BLOOD:
                    R["B"] = summarize([q for q in runs if q["kind_d"] == "blood"])
                    R["B_classes"] = BLOOD_CLASSES
                R["V"] = verdicts(R)
                R["done_jobs"] = len(runs)
                R["total_jobs"] = len(jobs)
                save()                                           # 작업 하나 끝날 때마다 저장
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
