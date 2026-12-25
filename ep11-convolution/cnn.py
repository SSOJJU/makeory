"""EP.11 실험: 합성곱 — 사진을 사진으로 보는 법 (makeory v0.2, 넘파이만)

 G1. 손으로 짠 합성곱 · 풀링 점검: forward · backward를 파이토치(F.conv2d · F.max_pool2d)와 수치 미분(4편)에 맞춰 보기 (float64)
 G2. 4중 for문 합성곱 vs im2col(필터 자리마다 한 줄로 펴서 행렬곱 한 번): 손글씨 128장 × 5×5 필터 8개, 걸린 시간 · 결과 차이
 G3. 파라미터 수: 5×5 필터 8개 vs 같은 크기 출력을 완전 연결 층으로 만들 때 · 모델 전체 (MLP vs CNN)
 G4. 사진을 3칸 위 · 3칸 오른쪽으로 밀기 → 합성곱 출력도 그대로 밀리나 (손으로 만든 세로 · 가로 획 필터)
 T.  학습: MLP 784 → 256 → 256 → 10 vs 작은 CNN (합성곱 5×5 8장 → 풀링 → 5×5 16장 → 풀링 → 784 → 10)
     같은 레시피: He 시작값 · Adam 0.001 · 128장씩 · 조기 종료(검증 정확도 5에폭 안 오르면 멈추고 제일 좋았던 때로, 최대 30에폭) · 사진 밀기 없음
     · orig = 원래 사진 · perm = 784칸을 한 가지 순서로 뒤섞은 사진 (학습 · 검증 · 시험 모두 같은 순서)
     · orig 모델은 시험 사진을 1~4칸 밀어서(위 · 아래 · 왼쪽 · 오른쪽 평균) 다시 채점
 G5. 학습된 첫 층 필터 8장(시드 0 CNN)이 어디에 켜지나: 시험 사진 2천 장에서 필터 지도(ReLU 전)와 '획 자체' · 소벨 지도의 네 가장자리(왼 · 오른 · 위 · 아래) 상관
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST, 28×28 컬러, 8종류)에 같은 CNN(입력만 색 3장) vs 같은 레시피 MLP

데이터: MNIST 학습 6만 장(앞 5만 5천 장 학습 · 뒤 5천 장 검증), 시험 1만 장 · BloodMNIST 공식 나눔(학습 11,959 · 검증 1,712 · 시험 3,421).
학습은 CPU 코어 1개짜리 작업 여러 개를 동시에 돌림 (넘파이 원소 연산은 어차피 코어 1개라서). 시드 0 · 1 · 2.
영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 cnn.py --blood ../../lab/bloodmnist/data/bloodmnist.npz          # 전체 (4코어 CPU 약 40분)
python3 cnn.py --quick                                                   # 동작 확인용
python3 cnn.py --only g5                                                 # 학습된 필터 분석만 (results.json에 더함)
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
EPOCHS, PATIENCE = (2, 1) if QUICK else (30, 5)
PERM_SEED = 11                                                   # 뒤섞는 순서 (하나로 고정)
SHIFTS = (1, 2, 3, 4)
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서


def log(*a):
    print(*a, flush=True)


def mnist():
    import torchvision
    tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
    te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
    f = lambda d: (d.data.numpy().reshape(-1, 784) / 255).astype(np.float32)
    x, y, xte, yte = f(tr), tr.targets.numpy(), f(te), te.targets.numpy()
    if QUICK:
        x, y, xte, yte = np.concatenate([x[:5000], x[-1000:]]), np.concatenate([y[:5000], y[-1000:]]), xte[:2000], yte[:2000]
    return x[:-5000], y[:-5000], x[-5000:], y[-5000:], xte, yte


def blood():
    d = np.load(BLOOD, allow_pickle=False)
    f = lambda k: (d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32)   # 색 3장 × 28 × 28 = 2,352
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    return f("train"), g("train"), f("val"), g("val"), f("test"), g("test")


# ---------------------------------------------------------------- 모델
def mlp(rng, d_in=784, n_out=10):
    return mk.Net(mk.Linear(d_in, 256, rng), mk.ReLU(), mk.Linear(256, 256, rng), mk.ReLU(), mk.Linear(256, n_out, rng))


def cnn(rng, c_in=1, n_out=10):
    return mk.Net(mk.Reshape((c_in, 28, 28)),
                  mk.Conv2d(c_in, 8, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(),   # 28×28 × 8장 → 14×14
                  mk.Conv2d(8, 16, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(),     # 14×14 × 16장 → 7×7
                  mk.Reshape((-1,)), mk.Linear(16 * 7 * 7, n_out, rng))


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def shift_img(x, dy, dx, c=1):
    """사진을 dy칸 아래 · dx칸 오른쪽으로 밀기 (빈 곳은 0)."""
    img = x.reshape(len(x), c, 28, 28)
    out = np.zeros_like(img)
    ys, yd = (slice(0, 28 - dy), slice(dy, 28)) if dy >= 0 else (slice(-dy, 28), slice(0, 28 + dy))
    xs, xd = (slice(0, 28 - dx), slice(dx, 28)) if dx >= 0 else (slice(-dx, 28), slice(0, 28 + dx))
    out[:, :, yd, xd] = img[:, :, ys, xs]
    return out.reshape(len(x), -1)


def predict(net, x, batch=1000):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G1 점검
def numgrad(f, a, h=1e-6):
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        o = a[i]
        a[i] = o + h; lp = f()
        a[i] = o - h; lm = f()
        a[i] = o
        g[i] = (lp - lm) / (2 * h)
    return g


def g1():
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(0)
    R = {}
    # 합성곱 한 층: 사진 2장 · 채널 2 · 6×6 · 필터 3장 3×3 · 테두리 1
    c = mk.Conv2d(2, 3, 3, rng, pad=1, dtype=np.float64)
    x = rng.normal(size=(2, 2, 6, 6))
    w = rng.normal(size=(2, 3, 6, 6))                            # 벌점 = Σ 출력 × w
    loss = lambda: float((c.forward(x, True) * w).sum())
    y = c.forward(x, True)
    dx = c.backward(w)
    dW, db = c.W.g.copy(), c.b.g.copy()
    xt, Wt, bt = (torch.tensor(a, requires_grad=True) for a in (x, c.W.v, c.b.v))
    yt = F.conv2d(xt, Wt, bt, padding=1)
    (yt * torch.tensor(w)).sum().backward()
    ndx, ndW, ndb = numgrad(loss, x), numgrad(loss, c.W.v), numgrad(loss, c.b.v)
    flip = F.conv2d(xt, torch.flip(Wt, (2, 3)), bt, padding=1).detach().numpy()   # 수학책 합성곱 (필터를 뒤집음)
    R["Conv2d"] = {"fwd_torch": float(np.abs(y - yt.detach().numpy()).max()),
                   "torch_max_diff": float(max(np.abs(dx - xt.grad.numpy()).max(), np.abs(dW - Wt.grad.numpy()).max(), np.abs(db - bt.grad.numpy()).max())),
                   "num_max_diff": float(max(np.abs(dx - ndx).max(), np.abs(dW - ndW).max(), np.abs(db - ndb).max())),
                   "flipped_kernel_diff": float(np.abs(y - flip).max())}
    # 풀링
    m = mk.MaxPool2d()
    x2 = rng.normal(size=(2, 3, 6, 6))
    w2 = rng.normal(size=(2, 3, 3, 3))
    y2 = m.forward(x2, True)
    d2 = m.backward(w2)
    x2t = torch.tensor(x2, requires_grad=True)
    y2t = F.max_pool2d(x2t, 2)
    (y2t * torch.tensor(w2)).sum().backward()
    nd2 = numgrad(lambda: float((m.forward(x2, True) * w2).sum()), x2)
    R["MaxPool2d"] = {"fwd_torch": float(np.abs(y2 - y2t.detach().numpy()).max()), "torch_max_diff": float(np.abs(d2 - x2t.grad.numpy()).max()),
                      "num_max_diff": float(np.abs(d2 - nd2).max())}
    # 작은 CNN 통째 (8×8 사진 · 합성곱 → ReLU → 풀링 → 합성곱 → ReLU → 풀링 → 선형 → 벌점)
    net = mk.Net(mk.Reshape((1, 8, 8)), mk.Conv2d(1, 2, 3, rng, pad=1, dtype=np.float64), mk.ReLU(), mk.MaxPool2d(),
                 mk.Conv2d(2, 3, 3, rng, pad=1, dtype=np.float64), mk.ReLU(), mk.MaxPool2d(), mk.Reshape((-1,)), mk.Linear(12, 4, rng, dtype=np.float64))
    xs, ys = rng.normal(size=(5, 64)), rng.integers(0, 4, 5)
    lf = lambda: mk.cross_entropy(net(xs), ys)[0]
    _, g = mk.cross_entropy(net(xs), ys)
    net.backward(g)
    R["Net"] = {"num_max_diff": float(max(np.abs(p.g - numgrad(lf, p.v)).max() for p in net.params()))}
    log("G1", R)
    return R


# ---------------------------------------------------------------- G2 for문 vs im2col
def conv_loop(x, W, b, pad):
    """4중 for문: 사진마다, 필터마다, 세로 · 가로 자리마다 5×5 칸을 곱해서 더하기."""
    N, C, H, Wd = x.shape
    F, _, k, _ = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((N, F, H, Wd), x.dtype)
    for n in range(N):
        for f in range(F):
            for i in range(H):
                for j in range(Wd):
                    out[n, f, i, j] = (xp[n, :, i:i + k, j:j + k] * W[f]).sum() + b[f]
    return out


def g2(x):
    rng = np.random.default_rng(0)
    c = mk.Conv2d(1, 8, 5, rng, pad=2)
    xb = x[:128].reshape(128, 1, 28, 28)
    t = time.perf_counter(); a = conv_loop(xb, c.W.v, c.b.v, 2); t_loop = time.perf_counter() - t
    ts = []
    for _ in range(20):
        t = time.perf_counter(); bb = c.forward(xb, False); ts.append(time.perf_counter() - t)
    R = {"n_img": 128, "filters": "8 × 5×5", "loop_s": round(t_loop, 3), "im2col_s": float(np.median(ts)), "speedup": round(t_loop / float(np.median(ts))),
         "max_diff": float(np.abs(a - bb).max()), "n_windows": 128 * 8 * 28 * 28}
    log("G2", R)
    return R


# ---------------------------------------------------------------- G3 파라미터 수 · G4 밀어도 그대로
def g3():
    rng = np.random.default_rng(0)
    conv1 = 8 * 1 * 5 * 5 + 8
    dense = 784 * (8 * 28 * 28) + 8 * 28 * 28                    # 같은 크기 출력(28×28 × 8장)을 완전 연결로
    R = {"conv1": conv1, "dense_same_out": dense, "ratio": round(dense / conv1), "mlp": n_params(mlp(rng)), "cnn": n_params(cnn(rng)),
         "cnn_by_layer": [n_params(mk.Net(l)) for l in cnn(rng).layers if l.params()], "blood_cnn": n_params(cnn(rng, 3, 8)), "blood_mlp": n_params(mlp(rng, 2352, 8))}
    log("G3", R)
    return R


HAND = {"세로 획": np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], np.float32),     # 소벨 필터: 왼쪽이 밝고 오른쪽이 어두우면 +
        "가로 획": np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)}


def g4(xte, yte):
    rng = np.random.default_rng(0)
    c = mk.Conv2d(1, 2, 3, rng, pad=1)
    c.W.v[:] = np.stack(list(HAND.values()))[:, None]
    c.b.v[:] = 0
    i0 = 0                                                       # 시험 사진 0번
    x = xte[i0:i0 + 1].reshape(1, 1, 28, 28)
    xs = shift_img(xte[i0:i0 + 1], -3, 3).reshape(1, 1, 28, 28)  # 3칸 위 · 3칸 오른쪽 (글씨가 사진 밖으로 안 나가게)
    a, b = c.forward(x, False), c.forward(xs, False)
    a_sh = shift_img(a.reshape(1, -1), -3, 3, c=2).reshape(a.shape)
    R = {"index": i0, "label": int(yte[i0]), "shift": [-3, 3], "max_diff": float(np.abs(b - a_sh).max()),
         "ink_rows": [int(np.where(x[0, 0].max(1) > 0)[0][[0, -1]][k]) for k in (0, 1)], "ink_cols": [int(np.where(x[0, 0].max(0) > 0)[0][[0, -1]][k]) for k in (0, 1)],
         "maps": {k: np.round(a[0, j], 3).tolist() for j, k in enumerate(HAND)}, "maps_shifted": {k: np.round(b[0, j], 3).tolist() for j, k in enumerate(HAND)}}
    log("G4", {k: v for k, v in R.items() if not k.startswith("maps")})
    return R


def g5(xte, R):
    """G5: 학습된 필터 지도 vs 획 · 가장자리 (상관은 편향과 상관없어서 W만으로 · ReLU 전)."""
    W = np.array(R["T"]["mnist/cnn/orig"]["runs"][0]["first_layer"], np.float64)   # 시드 0, (8, 1, 5, 5)
    x = xte[:2000].reshape(-1, 1, 28, 28).astype(np.float64)
    c = mk.Conv2d(1, 8, 5, np.random.default_rng(0), pad=2, dtype=np.float64)
    c.W.v[:] = W
    c.b.v[:] = 0
    m = c.forward(x, False)
    s = mk.Conv2d(1, 2, 3, np.random.default_rng(0), pad=1, dtype=np.float64)
    s.W.v[:] = np.stack(list(HAND.values()))[:, None]
    s.b.v[:] = 0
    e = s.forward(x, False)
    ref = {"획": x[:, 0], "왼쪽 가장자리": np.maximum(-e[:, 0], 0), "오른쪽 가장자리": np.maximum(e[:, 0], 0),   # 세로 획 필터: 왼쪽이 밝으면 + → 획의 오른쪽 가장자리
           "위쪽 가장자리": np.maximum(-e[:, 1], 0), "아래쪽 가장자리": np.maximum(e[:, 1], 0)}             # 가로 획 필터: 위가 밝으면 + → 획의 아래쪽 가장자리

    def corr(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(a @ b / np.sqrt((a @ a) * (b @ b)))
    out = []
    for k in range(len(W)):
        cs = {n: round(corr(m[:, k], r), 3) for n, r in ref.items()}
        best = max(cs, key=cs.get)
        out.append({"filter": k + 1, "corr": cs, "best": best, "best_corr": cs[best]})
    log("G5", [(o["filter"], o["best"], o["best_corr"]) for o in out])
    return {"n_img": len(x), "filters": out}


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind, model, data, seed = job                                # ("mnist" | "blood", "mlp" | "cnn", "orig" | "perm", 시드)
    xs, ys, xv, yv, xte, yte = mnist() if kind == "mnist" else blood()
    c, n_out = (1, 10) if kind == "mnist" else (3, 8)
    if data == "perm":                                           # 칸 순서를 한 가지로 뒤섞기 (색 3장이면 장마다 같은 순서)
        perm = np.random.default_rng(PERM_SEED).permutation(784)
        mix = lambda a: a.reshape(len(a), c, 784)[:, :, perm].reshape(len(a), -1)
        xs, xv, xte = mix(xs), mix(xv), mix(xte)
    rng = np.random.default_rng(seed)
    net = mlp(rng, 784 * c, n_out) if model == "mlp" else cnn(rng, c, n_out)
    opt = mk.Adam(net.params(), lr=1e-3)
    t0 = time.perf_counter()
    hist = mk.fit(net, opt, xs, ys, xv, yv, rng, epochs=EPOCHS, patience=PATIENCE)
    sec = time.perf_counter() - t0
    pred = predict(net, xte)
    r = {"job": "/".join(map(str, job)), "seed": seed, "params": n_params(net), "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()),
         "val_best": max(hist), "best_epoch": int(np.argmax(hist)) + 1, "epochs_run": len(hist), "sec_per_epoch": round(sec / len(hist), 1), "val_curve": hist}
    if data == "orig":                                           # 밀기 시험: 학습 때 한 번도 안 민 사진을 k칸 밀어서
        r["shift"] = {}
        for k in SHIFTS:
            accs = [float((predict(net, shift_img(xte, dy, dx, c)) == yte).mean()) for dy, dx in ((-k, 0), (k, 0), (0, -k), (0, k))]
            r["shift"][str(k)] = round(float(np.mean(accs)), 4)
    if kind == "blood":
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(n_out)]
    if seed == 0 and data == "orig":                             # 시드 0 모델 들여다보기용
        lay = [l for l in net.layers if l.params()][0]
        r["first_layer"] = np.round(lay.W.v, 4).tolist() if model == "cnn" else np.round(lay.W.v[:, :16].T, 4).tolist()
        if model == "cnn":
            x0 = xte[:1].reshape(1, c, 28, 28)
            r["maps0"] = np.round(np.maximum(lay.forward(x0, False), 0)[0], 3).tolist()
    log(f"  {r['job']:18s} 시험 {r['test']:.4f} (틀림 {r['wrong']}) · 검증 최고 {r['val_best']:.4f} ({r['best_epoch']}/{r['epochs_run']}에폭, {r['sec_per_epoch']}초/에폭)"
        + (f" · 밀기 {r['shift']}" if "shift" in r else ""))
    return r


def summarize(runs):
    out = {}
    for r in runs:
        key = r["job"].rsplit("/", 1)[0]
        out.setdefault(key, {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        v["tests"] = [q["test"] for q in rs]
        v["mean"] = round(float(np.mean(v["tests"])), 4)
        v["wrong_mean"] = round(float(np.mean([q["wrong"] for q in rs])), 1)
        if "shift" in rs[0]:
            v["shift_mean"] = {k: round(float(np.mean([q["shift"][k] for q in rs])), 4) for k in rs[0]["shift"]}
    return out


def main():
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs_max": EPOCHS, "patience": PATIENCE, "perm_seed": PERM_SEED}
    want = lambda g: ONLY is None or g in ONLY
    xs, ys, xv, yv, xte, yte = mnist()
    t = time.perf_counter()
    if want("g1"):
        R["G1"] = g1()
    if want("g2"):
        R["G2"] = g2(xte)
    if want("g3"):
        R["G3"] = g3()
    if want("g4"):
        R["G4"] = g4(xte, yte)
    if want("g5") and "T" in R:                                  # 학습이 끝난 뒤 (--only g5로 따로 돌려도 됨)
        R["G5"] = g5(xte, R)
    jobs = []
    if want("t"):
        jobs += [("mnist", m, d, s) for m in ("cnn", "mlp") for d in ("orig", "perm") for s in SEEDS]
    if want("b") and BLOOD:
        jobs += [("blood", m, d, s) for m in ("cnn", "mlp") for d in ("orig", "perm") for s in SEEDS]
    if jobs:
        jobs.sort(key=lambda j: (j[1] != "cnn", j[0] != "mnist"))   # 오래 걸리는 CNN부터
        with Pool(min(len(jobs), os.cpu_count())) as pool:
            runs = pool.map(train_job, jobs, chunksize=1)
        S = summarize(runs)
        for key, v in S.items():
            log(f"평균 {key:12s} {v['mean']:.4f} (틀림 {v['wrong_mean']})" + (f" · 밀기 {v['shift_mean']}" if "shift_mean" in v else ""))
        R.setdefault("T", {}).update({k: v for k, v in S.items() if k.startswith("mnist")})
        if BLOOD:
            R.setdefault("B", {}).update({k: v for k, v in S.items() if k.startswith("blood")})
            R["B"]["classes"] = BLOOD_CLASSES
    if want("g5") and "G5" not in R and "T" in R:
        R["G5"] = g5(xte, R)
    R["total_s" if ONLY is None else "total_s_" + "_".join(ONLY)] = round(time.perf_counter() - t, 1)   # --only로 일부만 다시 돌리면 전체 시간은 그대로 둠
    (OUT / name).write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", name, R["total_s"], "s")


if __name__ == "__main__":
    main()
