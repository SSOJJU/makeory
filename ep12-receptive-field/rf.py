"""EP.12 실험: 합성곱을 여러 층 쌓으면 — 칸 하나가 보는 범위 (수용 영역, makeory v0.3, 넘파이만)

 G1. 수용 영역 실측: 3×3 합성곱을 L층 쌓은 망(가중치 전부 1)에서 맨 끝 가운데 칸의 기울기가 닿는 입력 칸 → 가로세로 2L+1칸인지,
     칸마다 '길의 수'(가중치 1이면 기울기 = 그 입력 칸에서 가운데 칸까지 가는 길의 수) · 풀링을 섞으면 (공식 vs 실측, 무작위 입력 200장의 합집합)
 G2. 유효 수용 영역: 3×3 합성곱 6층(채널 16, ReLU, He 시작값)에서 가운데 칸 기울기 크기가 13×13 안에 어떻게 퍼지나 (무작위 입력 200장 평균)
 G3. 가중치 수: 3×3 두 겹 vs 5×5 한 겹 · 3×3 세 겹 vs 7×7 한 겹 (채널 16) · 실험 모델들
 T.  같은 숫자일까? 손글씨 두 장을 나란히 붙인 28×56 사진 → 왼쪽 숫자와 오른쪽 숫자가 같은가 (같음 · 다름 반반)
     모델 5개: 3×3 합성곱 4층(채널 16) + 전역 평균 풀링 + 선형 층 — 가중치 수 똑같이 7,154개, 앞에서부터 풀링을 k개(0~4) 넣은 것만 다름
     → 맨 끝 칸 하나가 보는 범위 9 · 16 · 26 · 38 · 46칸 (풀링 없으면 9×9)
     레시피: He 시작값 · Adam 0.001 · 128장씩 · 조기 종료(검증 5에폭, 최대 15에폭) · 학습 3만 쌍 · 검증 5천 쌍 · 시험 1만 쌍(시험 사진으로만 만듦)
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST, 28×28 컬러, 8종류)에 3×3 합성곱 6층(채널 16) + 전역 평균 풀링, 풀링 3개 넣은 것(36칸) vs 뺀 것(13칸) — 가중치 수 같음

데이터: MNIST 학습 6만 장(앞 5만 5천 장으로 학습 쌍 · 뒤 5천 장으로 검증 쌍), 시험 1만 장(시험 쌍) · BloodMNIST 공식 나눔(학습 11,959 · 검증 1,712 · 시험 3,421).
학습은 CPU 코어 1개짜리 작업 4개를 동시에. 시드 0 · 1 · 2. 쌍 만들기는 시드 12로 고정 (모든 모델이 같은 쌍).
영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 rf.py --blood ../../lab/bloodmnist/data/bloodmnist.npz          # 전체 (4코어 CPU 약 2시간 반)
python3 rf.py --quick                                                   # 동작 확인용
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
EPOCHS_T, EPOCHS_B, PATIENCE = (2, 2, 5) if QUICK else (15, 30, 5)
PAIR_SEED = 12                                                   # 쌍 만들기 (하나로 고정)
N_TR, N_VA, N_TE = (2000, 500, 1000) if QUICK else (30000, 5000, 10000)
C = 16                                                           # 합성곱 채널 수
POOLS = (0, 1, 2, 3, 4)                                          # 앞에서부터 풀링을 몇 개 넣나
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 데이터
def mnist():
    import torchvision
    tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
    te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
    f = lambda d: (d.data.numpy() / 255).astype(np.float32)
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


def make_pairs(X, Y, n, rng):
    """왼쪽 사진 a, 오른쪽 사진 b (a와 다른 장) — 반은 같은 숫자, 반은 다른 숫자. → (n, 28×56 한 줄), 정답(같음 1 · 다름 0), 숫자 두 개"""
    idx = [np.flatnonzero(Y == c) for c in range(10)]
    a = rng.integers(0, len(X), n)
    same = rng.random(n) < 0.5
    cb = np.where(same, Y[a], (Y[a] + rng.integers(1, 10, n)) % 10)  # 다르면 나머지 9개 숫자 중 하나
    b = np.array([idx[c][rng.integers(len(idx[c]))] for c in cb])
    clash = b == a                                               # 같은 장을 뽑았으면 다시
    while clash.any():
        b[clash] = [idx[c][rng.integers(len(idx[c]))] for c in cb[clash]]
        clash = b == a
    x = np.concatenate([X[a], X[b]], axis=2).reshape(n, -1)      # 28 × (28 + 28)
    return x, same.astype(np.int64), np.stack([Y[a], Y[b]], 1)


def pair_data():
    X, Y, Xte, Yte = mnist()
    rng = np.random.default_rng(PAIR_SEED)
    tr = make_pairs(X[:55000], Y[:55000], N_TR, rng)
    va = make_pairs(X[55000:], Y[55000:], N_VA, rng)
    te = make_pairs(Xte, Yte, N_TE, rng)
    return tr, va, te


def blood():
    d = np.load(BLOOD, allow_pickle=False)
    f = lambda k: (d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32)   # 색 3장 × 28 × 28
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
    if QUICK:
        out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
    return out


# ---------------------------------------------------------------- 모델 · 수용 영역
def rf_of(spec, k=3):
    """층 목록('c' = 3×3 합성곱, 'p' = 2×2 풀링)의 수용 영역 공식: r ← r + (k-1)·j (합성곱), r ← r + j · j ← 2j (풀링)."""
    r, j = 1, 1
    for s in spec:
        if s == "c":
            r += (k - 1) * j
        else:
            r, j = r + j, j * 2
    return r


def spec_pair(n_pool, L=4):
    return "".join("c" + ("p" if l < n_pool else "") for l in range(L))   # 앞에서부터 풀링 n_pool개


def build(spec, rng, c_in, n_out, shape, ch=C, gap=True, dtype=np.float32):
    layers, cin = [mk.Reshape(shape)], c_in
    for s in spec:
        if s == "c":
            layers += [mk.Conv2d(cin, ch, 3, rng, pad=1, dtype=dtype), mk.ReLU()]
            cin = ch
        else:
            layers.append(mk.MaxPool2d())
    if gap:
        layers += [mk.GlobalAvgPool(), mk.Linear(ch, n_out, rng, dtype=dtype)]
    return mk.Net(*layers)


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def input_grad(net, x, where=None):
    """맨 끝 지도의 한 칸(기본: 가운데)에 대한 입력 기울기 (채널 합) — 0이 아닌 칸 = 그 칸이 보는 범위. 전역 평균 풀링 · 선형 층이 붙어 있으면 그 앞(합성곱 줄기)까지만."""
    layers = [l for l in net.layers if not isinstance(l, (mk.GlobalAvgPool, mk.Linear))]
    net.eval()
    for l in layers:
        x = l.forward(x, False)
    g = np.zeros_like(x)
    H, W = x.shape[2:]
    i, j = where or (H // 2, W // 2)
    g[:, :, i, j] = 1
    for l in reversed(layers[1:]):                               # 맨 앞 Reshape(한 줄 → 사진)는 빼고 → 사진 모양 그대로 (N, 채널, 세로, 가로)
        g = l.backward(g)
    return g


def extent(mask):
    nz = np.argwhere(mask)
    return int(nz[:, 0].max() - nz[:, 0].min() + 1), int(nz[:, 1].max() - nz[:, 1].min() + 1)


def predict(net, x, batch=1000):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G1 · G2 · G3
def g1():
    rng = np.random.default_rng(0)
    out = {"stack": []}
    for L in range(1, 7):                                        # 3×3 합성곱 L층, 가중치 전부 1 · 편향 0 · ReLU 없음
        net = build("c" * L, rng, 1, 0, (1, 41, 41), ch=1, gap=False, dtype=np.float64)
        for l in net.layers:
            if isinstance(l, mk.Conv2d):
                l.W.v[...], l.b.v[...] = 1, 0
        g = input_grad(net, np.ones((1, 41 * 41)))[0, 0]         # 기울기 = 입력 칸 → 가운데 칸 길의 수
        h, w = extent(g != 0)
        c = 20
        out["stack"].append({"layers": L, "rf_measured": [h, w], "rf_formula": rf_of("c" * L), "paths_center": int(g[c, c]), "paths_corner": int(g[c - L, c - L]),
                             "paths_1d": [int(round(v)) for v in g[c, c - L:c + L + 1] / g[c - L, c]],   # 가운데 줄 ÷ (맨 위 가운데) = 한 줄(1차원)만 볼 때 길의 수
                             "paths_total": int(g.sum())})
    out["pool"] = []
    for name, spec, shape in [("pair_k%d" % k, spec_pair(k), (1, 28, 56)) for k in POOLS] + [("ep11_cnn", "CpCp", (1, 28, 28))]:
        if name == "ep11_cnn":                                   # 11편 작은 CNN: 5×5 합성곱 → 풀링 → 5×5 → 풀링
            net = mk.Net(mk.Reshape(shape), mk.Conv2d(1, 2, 5, rng, pad=2, dtype=np.float64), mk.ReLU(), mk.MaxPool2d(),
                         mk.Conv2d(2, 2, 5, rng, pad=2, dtype=np.float64), mk.ReLU(), mk.MaxPool2d())
            formula = rf_of("cpcp", k=5)
        else:
            net = build(spec, rng, 1, 0, shape, ch=2, gap=False, dtype=np.float64)
            formula = rf_of(spec)
        net = mk.Net(*[l for l in net.layers if not isinstance(l, mk.ReLU)])   # 구조만 보려고 ReLU는 뺌 (꺼진 칸 때문에 기울기가 끊기지 않게)
        H, W = shape[1:]
        seen = np.zeros((H, W), bool)
        for _ in range(4 if QUICK else 40):                      # 최댓값 풀링은 기울기가 제일 큰 칸으로만 가니까 → 무작위 입력 여러 장의 합집합
            x = rng.standard_normal((5, H * W))
            g = input_grad(net, x)
            seen |= (np.abs(g).sum((0, 1)) > 0)
        out["pool"].append({"name": name, "spec": spec, "rf_formula": formula, "rf_measured": list(extent(seen)), "input": [H, W]})
        log("G1", name, spec, "공식", formula, "실측", extent(seen))
    for s in out["stack"]:
        log("G1 합성곱", s["layers"], "층 →", s["rf_measured"], "가운데 길", s["paths_center"], "모서리", s["paths_corner"])
    return out


def g2():
    """유효 수용 영역 (Luo et al. 2016 방식): 가운데 칸 기울기 크기의 분포."""
    rng = np.random.default_rng(0)
    out = {}
    for name in ("relu_he", "ones_linear"):
        net = build("c" * 6, rng, 1, 0, (1, 33, 33), ch=1 if name == "ones_linear" else C, gap=False, dtype=np.float64)
        if name == "ones_linear":
            net = mk.Net(*[l for l in net.layers if not isinstance(l, mk.ReLU)])
            for l in net.layers:
                if isinstance(l, mk.Conv2d):
                    l.W.v[...], l.b.v[...] = 1, 0
        n = 20 if QUICK else 200
        g = np.abs(input_grad(net, rng.standard_normal((n, 33 * 33)))).sum((0, 1))
        c = 16
        win = g[c - 6:c + 7, c - 6:c + 7]                        # 이론상 수용 영역 13×13
        tot = win.sum()
        frac = {f"{k}x{k}": round(float(win[6 - k // 2:6 + k // 2 + 1, 6 - k // 2:6 + k // 2 + 1].sum() / tot), 4) for k in (1, 3, 5, 7, 9, 11, 13)}
        out[name] = {"frac_inside": frac, "map": np.round(win / win.max(), 4).tolist(), "outside_13": float(g.sum() - tot)}
        log("G2", name, frac)
    return out


def g3():
    rng = np.random.default_rng(0)
    conv = lambda k: k * k * C * C + C                           # 채널 16 → 16, 편향 포함
    out = {"two_3x3": 2 * conv(3), "one_5x5": conv(5), "three_3x3": 3 * conv(3), "one_7x7": conv(7),
           "pair_models": {f"k{k}": n_params(build(spec_pair(k), rng, 1, 2, (1, 28, 56))) for k in POOLS},
           "blood": {name: n_params(build(spec, rng, 3, 8, (3, 28, 28))) for name, spec in (("pool", "ccpccpccp"), ("nopool", "cccccc"))}}
    log("G3", out)
    return out


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind, var, seed = job                                        # ("pair", 풀링 개수) | ("blood", "pool" | "nopool")
    rng = np.random.default_rng(seed)
    if kind == "pair":
        (xs, ys, ds), (xv, yv, _), (xte, yte, dte) = pair_data()
        spec = spec_pair(var)
        net = build(spec, rng, 1, 2, (1, 28, 56))
        epochs = EPOCHS_T
    else:
        xs, ys, xv, yv, xte, yte = blood()
        spec = "ccpccpccp" if var == "pool" else "cccccc"
        net = build(spec, rng, 3, 8, (3, 28, 28))
        epochs = EPOCHS_B
    opt = mk.Adam(net.params(), lr=1e-3)
    t0 = time.perf_counter()
    hist = mk.fit(net, opt, xs, ys, xv, yv, rng, epochs=epochs, patience=PATIENCE)
    sec = time.perf_counter() - t0
    pred = predict(net, xte)
    r = {"job": f"{kind}/{var}/{seed}", "seed": seed, "spec": spec, "rf": rf_of(spec), "params": n_params(net),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "val_best": max(hist), "best_epoch": int(np.argmax(hist)) + 1,
         "epochs_run": len(hist), "sec_per_epoch": round(sec / len(hist), 1), "val_curve": hist, "pred_same_rate": None}
    if kind == "pair":
        r["acc_same"] = round(float((pred[yte == 1] == 1).mean()), 4)   # 같은 쌍을 '같음'이라고 맞힌 비율
        r["acc_diff"] = round(float((pred[yte == 0] == 0).mean()), 4)
        r["pred_same_rate"] = round(float(pred.mean()), 4)
        if seed == 0:                                            # 그림용: 시험 쌍 앞 16개의 예측
            r["examples"] = {"digits": dte[:16].tolist(), "truth": yte[:16].tolist(), "pred": pred[:16].tolist()}
        if seed == 0 and var in (0, 4):                          # 학습된 모델의 유효 수용 영역 (가운데 칸 기울기 크기, 시험 쌍 200개 평균)
            g = np.abs(input_grad(net, xte[:200])).sum((0, 1))
            r["erf_map"] = np.round(g / g.max(), 4).tolist()
    else:
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
    log(f"  {r['job']:16s} 칸 하나가 {r['rf']:2d}칸 · 시험 {r['test']:.4f} (틀림 {r['wrong']}) · 검증 최고 {r['val_best']:.4f} ({r['best_epoch']}/{r['epochs_run']}에폭, {r['sec_per_epoch']}초/에폭)"
        + (f" · 같음 {r['acc_same']} 다름 {r['acc_diff']}" if kind == "pair" else ""))
    return r


def summarize(runs):
    out = {}
    for r in runs:
        key = r["job"].rsplit("/", 1)[0]
        out.setdefault(key, {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"], v["rf"], v["params"] = rs, rs[0]["rf"], rs[0]["params"]
        v["tests"] = [q["test"] for q in rs]
        v["mean"] = round(float(np.mean(v["tests"])), 4)
        v["wrong_mean"] = round(float(np.mean([q["wrong"] for q in rs])), 1)
        if "acc_same" in rs[0]:
            v["acc_same_mean"] = round(float(np.mean([q["acc_same"] for q in rs])), 4)
            v["acc_diff_mean"] = round(float(np.mean([q["acc_diff"] for q in rs])), 4)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs_max_pair": EPOCHS_T, "epochs_max_blood": EPOCHS_B,
                "patience": PATIENCE, "pair_seed": PAIR_SEED, "pairs": [N_TR, N_VA, N_TE], "channels": C}
    want = lambda g: ONLY is None or g in ONLY
    t = time.perf_counter()
    if want("g1"):
        R["G1"] = g1()
    if want("g2"):
        R["G2"] = g2()
    if want("g3"):
        R["G3"] = g3()
    if want("t") or want("b"):
        if want("t"):                                            # 그림용 쌍 예시 (시험 쌍 앞 16개, 학습 job들과 같은 쌍)
            (_, _, _), (_, _, _), (xte, yte, dte) = pair_data()
            R["pairs_example"] = {"x": np.round(xte[:16], 3).tolist(), "same": yte[:16].tolist(), "digits": dte[:16].tolist(),
                                  "same_rate_test": round(float(yte.mean()), 4)}
        jobs = []
        if want("t"):
            jobs += [("pair", k, s) for k in POOLS for s in SEEDS]
        if want("b") and BLOOD:
            jobs += [("blood", v, s) for v in ("nopool", "pool") for s in SEEDS]
        cost = {("pair", 0): 0, ("pair", 1): 1, ("blood", "nopool"): 2, ("pair", 2): 3, ("pair", 3): 4, ("pair", 4): 5, ("blood", "pool"): 6}
        jobs.sort(key=lambda j: cost[j[:2]])                     # 오래 걸리는 것부터
        with Pool(min(len(jobs), os.cpu_count())) as pool:
            runs = pool.map(train_job, jobs, chunksize=1)
        S = summarize(runs)
        for key, v in S.items():
            log(f"평균 {key:14s} 칸 하나가 {v['rf']}칸 · {v['mean']:.4f} (틀림 {v['wrong_mean']})")
        R.setdefault("T", {}).update({k: v for k, v in S.items() if k.startswith("pair")})
        if BLOOD:
            R.setdefault("B", {}).update({k: v for k, v in S.items() if k.startswith("blood")})
            R["B"]["classes"] = BLOOD_CLASSES
    R["total_s" if ONLY is None else "total_s_" + "_".join(ONLY)] = round(time.perf_counter() - t, 1)
    (OUT / name).write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", name)


if __name__ == "__main__":
    main()
