"""EP.15 실험: 합성곱 하나를 둘로 쪼개면 — 깊이별 분리 합성곱 (makeory v0.6, 넘파이만)

 일반 3×3 합성곱: 필터 하나가 모든 채널의 3×3 칸을 한꺼번에 봄 → 자리마다 곱하기-더하기 9 × C_in × C_out
 깊이별 분리 합성곱 = 깊이별 3×3 (채널마다 자기 필터 하나, 채널끼리 안 섞음) + 1×1 합성곱 (자리마다 채널만 섞음)
                    → 자리마다 9 × C_in + C_in × C_out  (일반의 1/C_out + 1/9)
 모델: 13 · 14편 지름길 CNN. 입구 3×3 합성곱(일반) → 2×2 풀링 → 블록 2개 → 2×2 풀링 → 블록 2개 → 전역 평균 풀링 → 선형 층
      일반 블록 = 3×3 → BN → ReLU → 3×3 → BN → (+ 입력) → ReLU
      분리 블록 = 같은 자리의 3×3 하나하나를 (깊이별 3×3 → 1×1)로 바꿈
 G0. 기울기 검사: 손으로 짠 DepthwiseConv2d를 수치 미분 · 파이토치 Conv2d(groups=C)와 비교 (float64)
 G1. 층 하나 계산값: 14×14 지도 · 128장, 채널 8 · 16 · 32 · 64 · 128에서 일반 3×3 vs 깊이별 3×3 + 1×1
     곱하기-더하기 · 가중치 · 앞뒤 한 번 시간 · 앞으로만 시간 · 사진 한 장 시간 (코어 1개, 가운데값)
     + 같은 층을 파이토치(코어 1개)로 잰 앞으로만 시간 (넘파이 구현 탓인지 확인용)
 G2. 망 하나 계산값: 아래 손글씨 망 넷의 곱하기-더하기 · 가중치 · 학습 한 걸음 시간 (코어 1개, 128장)
 G3. 쪼갠 층 안에서: 채널 32 · 14×14 · 128장, 깊이별 3×3과 1×1의 곱하기-더하기 비율 vs 시간 비율 (넘파이 · 파이토치, 코어 1개)
 T.  손글씨 28×28 원본: 학습 2만 장 · 검증 5천 장 · 시험 1만 장, Adam 0.001 · 128장씩 · 10에폭 고정 (13 · 14편과 같은 레시피)
     일반 채널 32 · 분리 채널 32 · 같은 계산이면 — 일반을 좁게(분리 32와 계산이 같은 채널) · 분리를 넓게(일반 32와 계산이 같은 채널)
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST 64×64 판 · MedMNIST v3, 8종류, 공식 나눔)를 32×32로 줄여서,
     일반 채널 32 · 분리 채널 32 · 분리를 넓게 (같은 레시피, 10에폭)

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 시드 0 · 1 · 2. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 separable.py --blood path/to/bloodmnist_64.npz                   # 전체
python3 separable.py --quick                                            # 동작 확인용
python3 separable.py --only g0,g1,g2,g3                                 # 학습 없이 검사 · 계산값만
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
G1_CHANNELS = (8, 16, 32, 64, 128)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 모델
def build(C, sep, rng, R=28, c_in=1, n_out=10, n=2):
    def conv(a, b):                                              # 3×3 하나 = 일반 합성곱 · 또는 깊이별 3×3 + 1×1
        return [mk.DepthwiseConv2d(a, 3, rng, pad=1), mk.Conv2d(a, b, 1, rng)] if sep else [mk.Conv2d(a, b, 3, rng, pad=1)]

    def block():
        return [mk.Residual(*conv(C, C), mk.BatchNorm2d(C), mk.ReLU(), *conv(C, C), mk.BatchNorm2d(C)), mk.ReLU()]
    L = [mk.Reshape((c_in, R, R)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block()
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block()
    L += [mk.GlobalAvgPool(), mk.Linear(C, n_out, rng)]
    return mk.Net(*L)


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def macs_of(C, sep, R, c_in, n_out):
    return mk.macs(build(C, sep, np.random.default_rng(0), R, c_in, n_out), (c_in * R * R,))


def match(target, sep, R, c_in, n_out):
    """곱하기-더하기 수가 target에 가장 가까운 채널 수."""
    return min(range(4, 161), key=lambda C: abs(macs_of(C, sep, R, c_in, n_out) - target))


def configs(kind):
    """이름: (채널 C, 분리?). 같은 계산 짝은 곱하기-더하기 수로 찾음."""
    R, c_in, n_out = (28, 1, 10) if kind == "mnist" else (32, 3, 8)
    std, sep = macs_of(32, False, R, c_in, n_out), macs_of(32, True, R, c_in, n_out)
    cfg = {"std32": (32, False), "sep32": (32, True)}
    if kind == "mnist":
        cfg["std_eq"] = (match(sep, False, R, c_in, n_out), False)   # 일반을 좁게: 분리 32와 계산이 같은 채널
    cfg["sep_eq"] = (match(std, True, R, c_in, n_out), True)         # 분리를 넓게: 일반 32와 계산이 같은 채널
    return cfg


MNIST, BLOODS = configs("mnist"), None


def spec(kind, key):
    cfg = MNIST if kind == "mnist" else BLOODS
    C, sep = cfg[key]
    R, c_in, n_out = (28, 1, 10) if kind == "mnist" else (32, 3, 8)
    net = build(C, sep, np.random.default_rng(0), R, c_in, n_out)
    return {"C": C, "sep": sep, "R": R, "macs": mk.macs(net, (c_in * R * R,)), "params": n_params(net)}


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
def g0():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4, 7, 7))
    L = mk.DepthwiseConv2d(4, 3, rng, pad=1, dtype=np.float64)
    y = L.forward(x, True)
    gy = rng.normal(size=y.shape)
    dx = L.backward(gy)
    f = lambda: float((L.forward(x, True) * gy).sum())
    eps, num_w, num_x = 1e-6, np.zeros_like(L.W.v), np.zeros_like(x)
    for idx in np.ndindex(L.W.v.shape):                          # 수치 미분: 무게 하나를 조금 올리고 내려서 기울기 재기
        v = L.W.v[idx]
        L.W.v[idx] = v + eps; a = f()
        L.W.v[idx] = v - eps; b = f()
        L.W.v[idx] = v
        num_w[idx] = (a - b) / (2 * eps)
    for idx in [tuple(rng.integers(0, s) for s in x.shape) for _ in range(40)]:
        v = x[idx]
        x[idx] = v + eps; a = f()
        x[idx] = v - eps; b = f()
        x[idx] = v
        num_x[idx] = (a - b) / (2 * eps)
    L.forward(x, True); dx = L.backward(gy)
    m = num_x != 0
    out = {"fd_dW": float(np.abs(num_w - L.W.g).max()), "fd_dx": float(np.abs(num_x[m] - dx[m]).max())}
    try:
        import torch
        xt = torch.tensor(x, requires_grad=True)
        Wt = torch.tensor(L.W.v[:, None], requires_grad=True)
        bt = torch.tensor(L.b.v, requires_grad=True)
        yt = torch.nn.functional.conv2d(xt, Wt, bt, padding=1, groups=4)
        (yt * torch.tensor(gy)).sum().backward()
        out.update({"torch_y": float(np.abs(y - yt.detach().numpy()).max()), "torch_dx": float(np.abs(dx - xt.grad.numpy()).max()),
                    "torch_dW": float(np.abs(L.W.g - Wt.grad.numpy()[:, 0]).max()), "torch_db": float(np.abs(L.b.g - bt.grad.numpy()).max()),
                    "torch": torch.__version__})
    except ImportError:
        pass
    log("  G0", out)
    return out


# ---------------------------------------------------------------- G1. 층 하나 · G2. 망 하나
def timeit(fn, n):
    ts = []
    for _ in range(3 + n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return round(float(np.median(ts[3:])) * 1000, 2)             # 처음 3번은 버림 (데우기)


def g1():
    out = {}
    rng = np.random.default_rng(0)
    for C in G1_CHANNELS:
        x = rng.normal(size=(128, C, 14, 14)).astype(np.float32)
        x1 = x[:1]
        row = {}
        for kind in ("std", "sep"):
            r = np.random.default_rng(1)
            layers = [mk.DepthwiseConv2d(C, 3, r, pad=1), mk.Conv2d(C, C, 1, r)] if kind == "sep" else [mk.Conv2d(C, C, 3, r, pad=1)]

            def fwd(z):
                for l in layers:
                    z = l.forward(z, True)
                return z

            def step():
                y = fwd(x)
                g = np.ones_like(y)
                for l in reversed(layers):
                    g = l.backward(g)
            net = mk.Net(mk.Reshape((C, 14, 14)), *layers)
            row[kind] = {"macs": mk.macs(net, (C * 14 * 14,)), "params": n_params(net),
                         "step_ms": timeit(step, 5 if QUICK else 20), "fwd_ms": timeit(lambda: fwd(x), 5 if QUICK else 20),
                         "fwd1_ms": timeit(lambda: fwd(x1), 20 if QUICK else 200)}
        try:                                                     # 넘파이 구현 탓인지 보려고: 같은 층을 파이토치로 (코어 1개, 앞으로만)
            import torch
            torch.set_num_threads(1)
            xt = torch.tensor(x)
            std = torch.nn.Conv2d(C, C, 3, padding=1)
            dw, pw = torch.nn.Conv2d(C, C, 3, padding=1, groups=C), torch.nn.Conv2d(C, C, 1)
            with torch.no_grad():
                row["std"]["torch_fwd_ms"] = timeit(lambda: std(xt), 5 if QUICK else 20)
                row["sep"]["torch_fwd_ms"] = timeit(lambda: pw(dw(xt)), 5 if QUICK else 20)
            xg = xt.clone().requires_grad_(True)                 # 넘파이 '앞뒤'와 같은 기준: 앞으로 + 거꾸로 (입력 · 무게 기울기 다)
            row["std"]["torch_step_ms"] = timeit(lambda: std(xg).backward(torch.ones(128, C, 14, 14)), 5 if QUICK else 20)
            row["sep"]["torch_step_ms"] = timeit(lambda: pw(dw(xg)).backward(torch.ones(128, C, 14, 14)), 5 if QUICK else 20)
            row["x_torch_fwd"] = round(row["std"]["torch_fwd_ms"] / row["sep"]["torch_fwd_ms"], 2)
            row["x_torch_step"] = round(row["std"]["torch_step_ms"] / row["sep"]["torch_step_ms"], 2)
        except ImportError:
            pass
        s, d = row["std"], row["sep"]
        row["x_macs"], row["x_params"] = round(s["macs"] / d["macs"], 2), round(s["params"] / d["params"], 2)
        row["x_step"], row["x_fwd"], row["x_fwd1"] = round(s["step_ms"] / d["step_ms"], 2), round(s["fwd_ms"] / d["fwd_ms"], 2), round(s["fwd1_ms"] / d["fwd1_ms"], 2)
        row["theory"] = round(1 / (1 / C + 1 / 9), 2)                # 일반 ÷ 분리 = 1 / (1/C + 1/9)
        out[str(C)] = row
        log(f"  G1 채널 {C:3d} 곱셈 ×{row['x_macs']} (이론 ×{row['theory']}) · 가중치 ×{row['x_params']} · 앞뒤 {s['step_ms']} → {d['step_ms']} ms (×{row['x_step']}) · "
            f"앞만 ×{row['x_fwd']} · 한 장 {s['fwd1_ms']} → {d['fwd1_ms']} ms (×{row['x_fwd1']}) · 파이토치 앞만 ×{row.get('x_torch_fwd')} · 앞뒤 ×{row.get('x_torch_step')}")
    return out


def g2():
    out = {}
    xs, ys = mnist()[:2]
    for key in MNIST:
        s = spec("mnist", key)
        net = build(s["C"], s["sep"], np.random.default_rng(0))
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
        s["fwd1_ms"] = timeit(lambda: net(x1), 20 if QUICK else 200)  # 사진 한 장 답하기 (앞으로만)
        out[key] = s
        log(f"  G2 {key:6s} 채널 {s['C']:3d} {'분리' if s['sep'] else '일반'} · 곱하기-더하기 {s['macs']:,} · 가중치 {s['params']:,} · 한 걸음 {s['step_ms']} ms · 한 장 {s['fwd1_ms']} ms")
    b = out["std32"]
    for s in out.values():
        s["x_macs"], s["x_params"], s["x_time"], s["x_fwd1"] = (round(s["macs"] / b["macs"], 3), round(s["params"] / b["params"], 3),
                                                                 round(s["step_ms"] / b["step_ms"], 3), round(s["fwd1_ms"] / b["fwd1_ms"], 3))
    return out


def g3():
    """쪼갠 층 안에서 시간은 어디에 드나: 채널 32 · 14×14 · 128장, 깊이별 3×3과 1×1을 따로 (곱하기-더하기 비율 vs 시간 비율)."""
    C, out = 32, {}
    rng = np.random.default_rng(0)
    x = rng.normal(size=(128, C, 14, 14)).astype(np.float32)
    r = np.random.default_rng(1)
    dw, pw = mk.DepthwiseConv2d(C, 3, r, pad=1), mk.Conv2d(C, C, 1, r)
    y = dw.forward(x, True)
    n = 5 if QUICK else 30
    out["dw_macs"], out["pw_macs"] = C * 14 * 14 * 9, C * C * 14 * 14
    out["dw_fwd_ms"], out["pw_fwd_ms"] = timeit(lambda: dw.forward(x, True), n), timeit(lambda: pw.forward(y, True), n)
    g = np.ones_like(y)
    pw.forward(y, True); dw.forward(x, True)
    out["dw_bwd_ms"], out["pw_bwd_ms"] = timeit(lambda: dw.backward(g), n), timeit(lambda: pw.backward(g), n)
    try:
        import torch
        torch.set_num_threads(1)
        xt = torch.tensor(x)
        tdw, tpw = torch.nn.Conv2d(C, C, 3, padding=1, groups=C), torch.nn.Conv2d(C, C, 1)
        with torch.no_grad():
            yt = tdw(xt)
            out["torch_dw_fwd_ms"], out["torch_pw_fwd_ms"] = timeit(lambda: tdw(xt), n), timeit(lambda: tpw(yt), n)
        xg, yg = xt.clone().requires_grad_(True), yt.clone().requires_grad_(True)   # 앞으로 + 거꾸로 (넘파이 쪽과 같은 기준)
        out["torch_dw_step_ms"] = timeit(lambda: tdw(xg).backward(torch.ones_like(yt)), n)
        out["torch_pw_step_ms"] = timeit(lambda: tpw(yg).backward(torch.ones_like(yt)), n)
    except ImportError:
        pass
    out["pw_macs_share"] = round(out["pw_macs"] / (out["pw_macs"] + out["dw_macs"]), 4)
    pws, dws = out["pw_fwd_ms"] + out["pw_bwd_ms"], out["dw_fwd_ms"] + out["dw_bwd_ms"]
    out["pw_time_share"] = round(pws / (pws + dws), 4)                                  # 앞으로 + 거꾸로
    out["pw_fwd_time_share"] = round(out["pw_fwd_ms"] / (out["pw_fwd_ms"] + out["dw_fwd_ms"]), 4)
    if "torch_pw_step_ms" in out:
        out["torch_pw_time_share"] = round(out["torch_pw_step_ms"] / (out["torch_pw_step_ms"] + out["torch_dw_step_ms"]), 4)
        out["torch_pw_fwd_time_share"] = round(out["torch_pw_fwd_ms"] / (out["torch_pw_fwd_ms"] + out["torch_dw_fwd_ms"]), 4)
    log("  G3", out)
    return out


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind, key, seed = job                                        # ("mnist" | "blood", 이름, 시드)
    global BLOODS
    if kind == "blood" and BLOODS is None:
        BLOODS = configs("blood")
    s = spec(kind, key)
    rng = np.random.default_rng(seed)
    if kind == "mnist":
        xs, ys, xv, yv, xte, yte = mnist()
        net = build(s["C"], s["sep"], rng)
    else:
        xs, ys, xv, yv, xte, yte = blood()
        net = build(s["C"], s["sep"], rng, 32, 3, 8)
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
    r = {"job": f"{kind}/{key}/{seed}", "kind": kind, "key": key, "seed": seed, **s,
         "train_loss": losses, "val": vals,
         "train_acc": round(float((pred_tr == ys).mean()), 4), "train_wrong": int((pred_tr != ys).sum()),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "n_test": int(len(yte)),
         "sec_per_epoch": round(float(np.mean(secs)), 1)}
    if kind == "blood":
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
    log(f"  {r['job']:18s} 채널 {s['C']} {'분리' if s['sep'] else '일반'} · 곱셈 {s['macs']:,} · 벌점 {losses[0]} → {losses[-1]} · 학습 {r['train_acc']:.4f} · "
        f"시험 {r['test']:.4f} (틀림 {r['wrong']}) · {r['sec_per_epoch']}초/에폭")
    return r


def summarize(runs, base_macs):
    out = {}
    for r in runs:
        out.setdefault(r["key"], {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        for k in ("C", "sep", "R", "macs", "params", "n_test"):
            v[k] = rs[0][k]
        v["x_macs"] = round(v["macs"] / base_macs, 3)
        for k in ("train_loss", "val"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test"):
            v[k + "s"] = [q[k] for q in rs]
            v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
        v["wrongs"] = [q["wrong"] for q in rs]
        v["wrong_mean"] = round(float(np.mean(v["wrongs"])), 1)
        v["wrong_sd"] = round(float(np.std(v["wrongs"])), 1)
        v["train_wrongs"] = [q["train_wrong"] for q in rs]
        v["sec_per_epoch_mean"] = round(float(np.mean([q["sec_per_epoch"] for q in rs])), 1)
        if rs[0]["kind"] == "blood":
            v["per_class_mean"] = [round(float(x), 4) for x in np.mean([q["per_class"] for q in rs], 0)]
    return out


def main():
    global BLOODS
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    if BLOOD:
        BLOODS = configs("blood")
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "mnist": MNIST, "blood": BLOODS}
    R["spec"] = {"mnist": {k: spec("mnist", k) for k in MNIST}}
    if BLOOD:
        R["spec"]["blood"] = {k: spec("blood", k) for k in BLOODS}
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    if not ONLY or "g0" in ONLY:
        log("G0 기울기 검사")
        R["G0"] = g0()
    if not ONLY or "g1" in ONLY:
        log("G1 층 하나 계산값 (코어 1개, 혼자)")
        R["G1"] = g1()
    if not ONLY or "g2" in ONLY:
        log("G2 망 하나 계산값 (코어 1개, 혼자)")
        R["G2"] = g2()
    if not ONLY or "g3" in ONLY:
        log("G3 쪼갠 층 안의 시간 나눔 (코어 1개, 혼자)")
        R["G3"] = g3()
    save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", k, s) for k in MNIST for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", k, s) for k in BLOODS for s in SEEDS]
        # 오래 걸리는 작업부터 (끝에 혼자 남는 작업 줄이기) · 깊이별 합성곱은 계산값보다 느려서 G2 시간 비율로 어림
        cost = lambda j: R["spec"][j[0]][j[1]]["macs"] * (3.0 if R["spec"][j[0]][j[1]]["sep"] else 1.0) * (11959 if j[0] == "blood" else N_TR)
        jobs.sort(key=lambda j: -cost(j))
        log(f"학습 {len(jobs)}개 (코어 4개 동시)")
        runs = []
        with Pool(4) as pool:
            for r in pool.imap_unordered(train_job, jobs):
                runs.append(r)
                R["T"] = summarize([q for q in runs if q["kind"] == "mnist"], R["spec"]["mnist"]["std32"]["macs"])
                if BLOOD:
                    R["B"] = summarize([q for q in runs if q["kind"] == "blood"], R["spec"]["blood"]["std32"]["macs"])
                    R["B_classes"] = BLOOD_CLASSES
                R["done_jobs"] = len(runs)
                R["total_jobs"] = len(jobs)
                save()                                           # 작업 하나 끝날 때마다 저장
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
