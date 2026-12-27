"""EP.13 실험: 층을 더 깊게 쌓으면 — 깊을수록 오히려 못 배운다? 지름길(잔차 연결) 하나 (makeory v0.4, 넘파이만)

 모델: 3×3 합성곱(채널 16) + 배치 정규화 + ReLU 블록을 쌓은 CNN.
     입구 합성곱 1층 → 2×2 풀링(14×14) → 블록 n개 → 2×2 풀링(7×7) → 블록 n개 → 전역 평균 풀링 → 선형 층
     블록 = 합성곱 → BN → ReLU → 합성곱 → BN (→ 지름길이면 입력을 더함) → ReLU
     무게 있는 층 수 = 4n + 2 → n = 2 · 5 · 8 · 14 이면 10 · 22 · 34 · 58층. 지름길 있는 망과 없는 망은 가중치 수가 똑같음 (더하기엔 가중치가 없음)
 G1. 시작하자마자(학습 전) 첫 합성곱 층까지 오는 기울기 크기: 층마다 가중치 기울기의 RMS (MNIST 128장 한 묶음, 시드 3개 평균)
 T.  MNIST 학습: 학습 2만 장(앞 2만 장) · 검증 5천 장(뒤 5천 장) · 시험 1만 장, Adam 0.001 · 128장씩 · 10에폭 고정(조기 종료 없음, 학습 오차를 보려고)
     에폭마다 학습 벌점(그 에폭 묶음 벌점의 평균) · 검증 정확도, 끝나고 학습 2만 장 정확도 · 시험 정확도
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST, 28×28 컬러, 8종류, 공식 나눔) 34층, 지름길 있음 vs 없음 (같은 레시피, 10에폭)

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 시드 0 · 1 · 2. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 deep.py --blood ../../lab/bloodmnist/data/bloodmnist.npz        # 전체 (4코어 CPU 약 3시간)
python3 deep.py --quick                                                 # 동작 확인용
python3 deep.py --only g1                                               # 학습 없이 기울기만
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
NS = (2, 5) if QUICK else (2, 5, 8, 14)                          # 블록 수 n → 층 수 4n + 2
EPOCHS = 1 if QUICK else 10
N_TR, N_VA = (2000, 500) if QUICK else (20000, 5000)
C = 16                                                           # 채널 수
N_BLOOD = 8                                                      # 혈액 세포: 34층
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def depth(n):
    return 4 * n + 2


# ---------------------------------------------------------------- 데이터
def mnist():
    import torchvision
    tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
    te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
    x = (tr.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
    xte = (te.data.numpy() / 255).astype(np.float32).reshape(-1, 784)
    y, yte = tr.targets.numpy(), te.targets.numpy()
    out = [x[:N_TR], y[:N_TR], x[-N_VA:], y[-N_VA:], xte, yte]
    if QUICK:
        out[4], out[5] = xte[:1000], yte[:1000]
    return out


def blood():
    d = np.load(BLOOD, allow_pickle=False)
    f = lambda k: (d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32)   # 색 3장 × 28 × 28
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
    if QUICK:
        out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
    return out


# ---------------------------------------------------------------- 모델
def build(n, res, rng, c_in=1, n_out=10):
    """n = 단계마다 블록 수, res = 지름길 유무. 두 망의 가중치는 같은 rng 순서로 만들어서 시작값도 똑같음."""
    def block():
        f = [mk.Conv2d(C, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.Conv2d(C, C, 3, rng, pad=1), mk.BatchNorm2d(C)]
        return [mk.Residual(*f), mk.ReLU()] if res else f + [mk.ReLU()]
    L = [mk.Reshape((c_in, 28, 28)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block()
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block()
    L += [mk.GlobalAvgPool(), mk.Linear(C, n_out, rng)]
    return mk.Net(*L)


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def convs(net):
    return [l for l in mk.flat(net.layers) if isinstance(l, mk.Conv2d)]


def predict(net, x, batch=200):                                  # 200장씩: 합성곱마다 im2col을 들고 있어서 1000장이면 58층 하나에 4.6GB (4개 동시 → 메모리 부족)
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G1. 시작 기울기
def g1():
    x, y = mnist()[:2]
    out = {}
    for n in NS:
        for res in (0, 1):
            per = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                net = build(n, res, rng)
                idx = np.random.default_rng(100 + seed).choice(len(x), 128, replace=False)
                net.train()
                loss, g = mk.cross_entropy(net(x[idx]), y[idx])
                net.backward(g)
                per.append([float(np.sqrt(np.mean(l.params()[0].g ** 2))) for l in convs(net)])   # 합성곱 필터 가중치 기울기의 RMS
            rms = np.mean(per, 0)
            key = f"{'res' if res else 'plain'}/{depth(n)}"
            out[key] = {"depth": depth(n), "res": res, "conv_grad_rms": [round(float(v), 8) for v in rms],
                        "first_over_last": round(float(rms[0] / rms[-1]), 4)}
            log(f"  G1 {key:9s} 첫 합성곱 기울기 / 마지막 합성곱 기울기 = {out[key]['first_over_last']}")
    return out


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind, n, res, seed = job                                     # ("mnist" | "blood", 블록 수, 지름길, 시드)
    rng = np.random.default_rng(seed)
    if kind == "mnist":
        xs, ys, xv, yv, xte, yte = mnist()
        net = build(n, res, rng)
    else:
        xs, ys, xv, yv, xte, yte = blood()
        net = build(n, res, rng, 3, 8)
    opt = mk.Adam(net.params(), lr=1e-3)
    losses, vals, secs, batch_acc = [], [], [], []
    for ep in range(EPOCHS):
        t0 = time.perf_counter()
        net.train()
        order = rng.permutation(len(xs))
        ls, hit = [], 0
        for i in range(0, len(xs), 128):
            idx = order[i:i + 128]
            z = net(xs[idx])
            loss, g = mk.cross_entropy(z, ys[idx])
            net.backward(g)
            opt.step()
            ls.append(float(loss))
            hit += int((z.argmax(1) == ys[idx]).sum())
        secs.append(time.perf_counter() - t0)
        losses.append(round(float(np.mean(ls)), 4))
        batch_acc.append(round(hit / len(xs), 4))
        vals.append(round(float((predict(net, xv) == yv).mean()), 4))
    pred_tr, pred = predict(net, xs), predict(net, xte)
    r = {"job": f"{kind}/{'res' if res else 'plain'}/{depth(n)}/{seed}", "kind": kind, "depth": depth(n), "res": res, "seed": seed,
         "params": n_params(net), "train_loss": losses, "train_batch_acc": batch_acc, "val": vals,
         "train_acc": round(float((pred_tr == ys).mean()), 4), "train_wrong": int((pred_tr != ys).sum()),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "sec_per_epoch": round(float(np.mean(secs)), 1)}
    if kind == "blood":
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
    log(f"  {r['job']:22s} 가중치 {r['params']:,} · 학습 벌점 {losses[0]} → {losses[-1]} · 학습 정확도 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']}) · {r['sec_per_epoch']}초/에폭")
    return r


def summarize(runs):
    out = {}
    for r in runs:
        key = r["job"].rsplit("/", 1)[0]
        out.setdefault(key, {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"], v["depth"], v["res"], v["params"] = rs, rs[0]["depth"], rs[0]["res"], rs[0]["params"]
        for k in ("train_loss", "val", "train_batch_acc"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test"):
            v[k + "s"] = [q[k] for q in rs]
            v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
        v["wrong_mean"] = round(float(np.mean([q["wrong"] for q in rs])), 1)
        v["train_wrong_mean"] = round(float(np.mean([q["train_wrong"] for q in rs])), 1)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    name = "results_quick.json" if QUICK else "results.json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "channels": C, "depths": [depth(n) for n in NS], "blood_depth": depth(N_BLOOD)}
    t0 = time.perf_counter()
    if not ONLY or "g1" in ONLY:
        log("G1 시작 기울기")
        R["G1"] = g1()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", n, res, s) for n in NS for res in (0, 1) for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", N_BLOOD, res, s) for res in (0, 1) for s in SEEDS]
        jobs.sort(key=lambda j: -j[1])                           # 오래 걸리는 깊은 망부터 (끝에 혼자 남는 작업 줄이기)
        log(f"학습 {len(jobs)}개 (코어 4개 동시)")
        runs = []
        with Pool(4) as pool:
            for r in pool.imap_unordered(train_job, jobs):
                runs.append(r)
                R["T"] = summarize([q for q in runs if q["kind"] == "mnist"])
                R["B"] = summarize([q for q in runs if q["kind"] == "blood"])
                R["B_classes"] = BLOOD_CLASSES
                R["done_jobs"] = len(runs)
                save()                                           # 작업 하나 끝날 때마다 저장 (중간 결과로 장면 만들기)
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
