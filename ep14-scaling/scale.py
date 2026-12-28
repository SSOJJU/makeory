"""EP.14 실험: 깊이 말고 폭이랑 사진 크기도 — 같은 계산량이면 어디를 키울까 (makeory v0.5, 넘파이만)

 모델: 13편 지름길 CNN 그대로. 입구 합성곱 → 2×2 풀링 → 블록 n개 → 2×2 풀링 → 블록 n개 → 전역 평균 풀링 → 선형 층
      블록 = 합성곱 → BN → ReLU → 합성곱 → BN → (+ 입력) → ReLU, 합성곱은 전부 3×3
 키우는 손잡이 세 개
      깊이 = 단계마다 블록 수 n (무게 있는 층 4n + 2)
      폭   = 합성곱 채널 수 C
      사진 크기 = 입력 사진 한 변 R (원래 28×28 손글씨를 겹치는 넓이만큼 평균 내서 줄임)
 출발점: n 2 (10층) · C 8 · R 14 (14×14로 줄인 손글씨)
 G1. 계산값: 출발점에서 깊이 2배 · 폭 2배 · 사진 2배씩 키우면 곱하기-더하기 수(macs)와 가중치 수, 학습 한 걸음 시간이 몇 배가 되나 (코어 1개, 한 걸음 128장)
 T.  손글씨 학습: 학습 2만 장(앞 2만 장) · 검증 5천 장(뒤 5천 장) · 시험 1만 장, Adam 0.001 · 128장씩 · 10에폭 고정 (13편과 같은 레시피)
     출발점 · 계산 약 2배(깊이만 · 폭만 · 사진만) · 계산 약 4배(깊이만 · 폭만 · 사진만 · 셋 다 조금씩)
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST 64×64 판 · MedMNIST v3, 8종류, 공식 나눔). 출발점 R 32(64를 반으로) · C 16 · n 2,
     계산 약 4배로 깊이만 · 폭만 · 사진만(64 그대로) · 셋 다 조금씩 (같은 레시피, 10에폭)

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 시드 0 · 1 · 2. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 scale.py --blood path/to/bloodmnist_64.npz                      # 전체 (4코어 CPU 실측 약 1시간 40분)
python3 scale.py --quick                                               # 동작 확인용
python3 scale.py --only g1                                             # 학습 없이 계산값만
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

# 이름: (단계마다 블록 수 n, 채널 C, 사진 한 변 R)
MNIST = {
    "base": (2, 8, 14),                                          # 출발점: 10층 · 채널 8 · 14×14
    "d2": (4, 8, 14), "w2": (2, 11, 14), "r2": (2, 8, 20),        # 계산 약 2배
    "d4": (8, 8, 14), "w4": (2, 16, 14), "r4": (2, 8, 28),        # 계산 약 4배: 깊이 4배(34층) · 폭 2배 · 사진 2배(28×28 원본)
    "mix4": (3, 10, 18),                                         # 계산 약 4배: 깊이 1.5배 · 폭 1.25배 · 사진 약 1.3배
}
BLOODS = {
    "base": (2, 16, 32),                                         # 64×64 판(MedMNIST v3)을 반으로 줄인 32×32
    "d4": (8, 16, 32), "w4": (2, 32, 32), "r4": (2, 16, 64),     # r4 = 64×64 판 그대로
    "mix4": (3, 20, 42),
}
G1_KEYS = ["base", "d2", "w4", "r4"]                              # 출발점 · 깊이 2배 · 폭 2배 · 사진 2배


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def depth(n):
    return 4 * n + 2


# ---------------------------------------------------------------- 데이터
_cache = {}


def mnist(R):
    if R not in _cache:
        import torchvision
        tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
        te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
        x = (tr.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
        xte = (te.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
        y, yte = tr.targets.numpy(), te.targets.numpy()
        out = [mk.resize(x[:N_TR], R), y[:N_TR], mk.resize(x[-N_VA:], R), y[-N_VA:], mk.resize(xte, R), yte]
        if QUICK:
            out[4], out[5] = out[4][:1000], yte[:1000]
        _cache[R] = out
    return _cache[R]


def blood(R):
    d = np.load(BLOOD, allow_pickle=False)
    f = lambda k: mk.resize((d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32), R, src=64, c=3)
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
    if QUICK:
        out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
    return out


# ---------------------------------------------------------------- 모델
def build(n, C, R, rng, c_in=1, n_out=10):
    def block():
        return [mk.Residual(mk.Conv2d(C, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.Conv2d(C, C, 3, rng, pad=1), mk.BatchNorm2d(C)), mk.ReLU()]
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


def predict(net, x, batch=200):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


def spec(kind, key):
    n, C, R = (MNIST if kind == "mnist" else BLOODS)[key]
    c_in, n_out = (1, 10) if kind == "mnist" else (3, 8)
    net = build(n, C, R, np.random.default_rng(0), c_in, n_out)
    return {"n": n, "layers": depth(n), "C": C, "R": R, "macs": mk.macs(net, (c_in * R * R,)), "params": n_params(net)}


# ---------------------------------------------------------------- G1. 계산값
def g1():
    out = {}
    for key in G1_KEYS:
        s = spec("mnist", key)
        xs, ys = mnist(s["R"])[:2]
        net = build(s["n"], s["C"], s["R"], np.random.default_rng(0))
        opt = mk.Adam(net.params(), lr=1e-3)
        rng = np.random.default_rng(1)
        net.train()
        ts = []
        for step in range(5 + (5 if QUICK else 40)):
            idx = rng.choice(len(xs), 128, replace=False)
            t0 = time.perf_counter()
            loss, g = mk.cross_entropy(net(xs[idx]), ys[idx])
            net.backward(g)
            opt.step()
            ts.append(time.perf_counter() - t0)
        s["step_ms"] = round(float(np.median(ts[5:])) * 1000, 2)   # 처음 5걸음은 버림 (데우기)
        out[key] = s
        log(f"  G1 {key:5s} 층 {s['layers']:2d} · 채널 {s['C']:2d} · {s['R']}×{s['R']} · 곱하기-더하기 {s['macs']:,} · 가중치 {s['params']:,} · 한 걸음 {s['step_ms']} ms")
    b = out["base"]
    for s in out.values():
        s["x_macs"], s["x_params"], s["x_time"] = round(s["macs"] / b["macs"], 2), round(s["params"] / b["params"], 2), round(s["step_ms"] / b["step_ms"], 2)
    return out


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind, key, seed = job                                        # ("mnist" | "blood", 이름, 시드)
    s = spec(kind, key)
    rng = np.random.default_rng(seed)
    if kind == "mnist":
        xs, ys, xv, yv, xte, yte = mnist(s["R"])
        net = build(s["n"], s["C"], s["R"], rng)
    else:
        xs, ys, xv, yv, xte, yte = blood(s["R"])
        net = build(s["n"], s["C"], s["R"], rng, 3, 8)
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
    log(f"  {r['job']:16s} 층 {s['layers']} · 채널 {s['C']} · {s['R']}×{s['R']} · 곱셈 {s['macs']:,} · 벌점 {losses[0]} → {losses[-1]} · 학습 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']}) · {r['sec_per_epoch']}초/에폭")
    return r


def summarize(runs, base_macs):
    out = {}
    for r in runs:
        key = r["key"]
        out.setdefault(key, {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        for k in ("n", "layers", "C", "R", "macs", "params", "n_test"):
            v[k] = rs[0][k]
        v["x_macs"] = round(v["macs"] / base_macs, 2)
        for k in ("train_loss", "val"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test"):
            v[k + "s"] = [q[k] for q in rs]
            v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
        v["wrongs"] = [q["wrong"] for q in rs]
        v["wrong_mean"] = round(float(np.mean(v["wrongs"])), 1)
        v["wrong_sd"] = round(float(np.std(v["wrongs"])), 1)
        v["sec_per_epoch_mean"] = round(float(np.mean([q["sec_per_epoch"] for q in rs])), 1)
        if rs[0]["kind"] == "blood":
            v["per_class_mean"] = [round(float(x), 4) for x in np.mean([q["per_class"] for q in rs], 0)]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "mnist": MNIST, "blood": BLOODS}
    R["spec"] = {"mnist": {k: spec("mnist", k) for k in MNIST}}
    if BLOOD:
        R["spec"]["blood"] = {k: spec("blood", k) for k in BLOODS}
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    if not ONLY or "g1" in ONLY:
        log("G1 계산값 (코어 1개, 혼자)")
        R["G1"] = g1()
    save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", k, s) for k in MNIST for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", k, s) for k in BLOODS for s in SEEDS]
        cost = lambda j: R["spec"][j[0]][j[1]]["macs"] * (11959 if j[0] == "blood" else N_TR)
        jobs.sort(key=lambda j: -cost(j))                        # 오래 걸리는 작업부터 (끝에 혼자 남는 작업 줄이기)
        log(f"학습 {len(jobs)}개 (코어 4개 동시)")
        runs = []
        with Pool(4) as pool:
            for r in pool.imap_unordered(train_job, jobs):
                runs.append(r)
                R["T"] = summarize([q for q in runs if q["kind"] == "mnist"], R["spec"]["mnist"]["base"]["macs"])
                if BLOOD:
                    R["B"] = summarize([q for q in runs if q["kind"] == "blood"], R["spec"]["blood"]["base"]["macs"])
                    R["B_classes"] = BLOOD_CLASSES
                R["done_jobs"] = len(runs)
                R["total_jobs"] = len(jobs)
                save()                                           # 작업 하나 끝날 때마다 저장 (중간 결과로 장면 만들기)
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
