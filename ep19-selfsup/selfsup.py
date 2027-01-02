"""EP.19 실험: 자기 지도 학습 — 정답 없이 사진만 보고 배우기 (makeory v0.10, 넘파이만)

 상황: 손글씨 사진 2만 장이 있는데 정답은 100장(숫자마다 10장) 또는 1,000장에만 적혀 있음.
 1단계 (정답 안 봄): 사진 2만 장으로 '공짜 정답' 문제를 풀며 미리 배움.
   rot     몇 번 돌렸게? 사진을 0 · 90 · 180 · 270도 중 하나로 돌리고 맞히기 (RotNet, Gidaris et al. 2018)
   simclr  짝 찾기: 사진 한 장을 두 가지로 바꿔 놓고, 섞인 256장 중 내 짝 고르기 (SimCLR, Chen et al. 2020 · 온도 0.5 · 128장씩)
   두 방법 모두 망이 사진을 20만 번 봄 (rot 20만 장 × 1 · simclr 10만 장 × 2) → 계산량을 맞춤
 2단계 (정답 조금): 마지막 층만 새로 달고, 정답 있는 100장 · 1,000장으로 망 전체를 이어서 배움.
   scratch 1단계 없이 처음부터 (비교 기준)
 망: 13~18편 지름길 CNN (채널 32, 블록 4개, 75,210개). 레시피: 17 · 18편 그대로 (Adam 0.001 · 절반 · 4분의 3 지점에서 ÷10 · 128장씩).
   1,000장은 본 사진 20만 장 (18편의 1,000장 합성곱 망과 같은 시드 · 같은 순서 → 같은 숫자가 나와야 함) · 100장은 5만 장(500걸음)
   100장은 시드마다 다른 100장 (같은 시드면 모든 방법이 같은 100장) · 1,000장은 18편과 같은 앞 1,000장
 none = 2단계에 증강 없음 · combo = 17편 섞어 쓰기 (simclr는 1단계에서 이미 사진을 바꿔 보므로, 증강을 쓴 scratch와도 꼭 비교)

 G1. 정확성: nt_xent 기울기 vs 수치 미분 · 파이토치 자동 미분, rotate4가 np.rot90과 같은지
 G2. 이웃 찾기 (정답으로 배운 적 없음): 시험 2,000장마다 학습 2만 장 중 가장 비슷한 5장이 같은 숫자인 비율 — 픽셀 그대로 · 학습 안 한 망 · rot · simclr
 G3. 얼린 특징: 망은 그대로 두고 마지막 선형 층만 배움 (100장 · 1,000장) — 학습 안 한 망 · rot · simclr
 G4. 이어서 배우기: {scratch, rot, simclr} × {none, combo} × {100, 1,000장} × 시드 3개 · 시험지 둘 (원래 · 밀린 ±3칸, 17편과 같은 난수)
 G5. 한 걸음 시간: 정답으로 · rot · simclr (코어 1개)
 B.  앙코르 · 바이오 실전: 혈액 세포 (BloodMNIST 64×64 → 32×32) 정답은 종류마다 50장(400장)만 · {scratch, rot, simclr} × 시드 3개
     세포는 위아래가 없어서 '몇 번 돌렸게?'가 통할지 (결과 전 질문)

 판정 규칙 (결과 보기 전에 정함, 15~18편과 같음): 평균 틀린 장수 차이가 max(15장, 두 조건 시드 표준편차 중 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
                                     혈액 세포는 정확도 차이가 max(1.0%p, 표준편차 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
 판정하는 짝: rot vs scratch · simclr vs scratch · simclr vs rot (같은 사진 수 · 같은 증강) · simclr/none vs scratch/combo

python3 selfsup.py --blood path/to/bloodmnist_64.npz    # 전체
python3 selfsup.py --quick                              # 동작 확인용
python3 selfsup.py --only g1,g5                         # 학습 없이 검사 · 시간만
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
PRE = HERE / "data" / ("pre_quick" if QUICK else "pre")          # 1단계가 끝난 망 (공개 저장소엔 안 올림)
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
BLOOD = sys.argv[sys.argv.index("--blood") + 1] if "--blood" in sys.argv else None
SEEDS = (0,) if QUICK else (0, 1, 2)
N_TR, N_VA = (2000, 1000) if QUICK else (20000, 5000)
PRE_SEEN = 2 * N_TR if QUICK else 200_000                        # 1단계에서 망이 사진을 본 횟수
SEEN = {100: 2000, 1000: 4000} if QUICK else {100: 50_000, 1000: 200_000}   # 2단계
B_PER, B_SEEN = 50, (2000 if QUICK else 40_000)                  # 혈액 세포: 종류마다 정답 50장
C, TAU, TEST_SHIFT = 32, 0.5, 3
INITS = {"scratch": "처음부터", "rot": "몇 번 돌렸게?", "simclr": "짝 찾기"}
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서
RULE = {"wrong": "max(15, 2 * max(sd_a, sd_b))", "blood": "max(1.0, 2 * max(sd_a, sd_b)) (%p)", "seeds_sd": "모표준편차 (np.std)"}
COMBO = lambda x, r: mk.affine(x, r, rot=15, scale=(0.9, 1.1), move=2)           # 17편 섞어 쓰기 그대로 (2단계 증강)


def view(x, rng, c=1):
    """simclr 1단계에서 사진 한 장을 바꾸는 법 (결과 보기 전에 정한 한 가지만 씀)."""
    if c == 3:                                                   # 세포: 위아래가 없으니 90° 돌리기 · 뒤집기 + 색 밝기 ±20%
        x = mk.dihedral(x, rng, c)
        x = np.clip(x.reshape(len(x), c, -1) * rng.uniform(0.8, 1.2, (len(x), c, 1)).astype(x.dtype), 0, 1).reshape(len(x), -1)
    return mk.cutout(mk.affine(x, rng, rot=20, scale=(0.8, 1.2), move=3, c=c), rng, 8, c)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 모델
def block(c, rng):                                               # 13~18편 지름길 블록
    return [mk.Residual(mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c), mk.ReLU(),
                        mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c)), mk.ReLU()]


def body(rng, R=28, c_in=1, n=2):                                # 사진 → 특징 32개
    L = [mk.Reshape((c_in, R, R)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    return L + [mk.GlobalAvgPool()]


def head(task, rng, n_out=10):                                   # 특징 32개 → 답
    if task == "simclr":                                         # 짝 찾기용 작은 머리 (1단계가 끝나면 버림)
        return [mk.Linear(C, 64, rng), mk.ReLU(), mk.Linear(64, 32, rng)]
    return [mk.Linear(C, 4 if task == "rot" else n_out, rng)]


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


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
        if QUICK:
            xte, yte = xte[:1000], yte[:1000]
        xsh = mk.affine(xte, np.random.default_rng(2026), move=TEST_SHIFT)       # 밀린 시험지 (17 · 18편과 같은 난수)
        _cache["m"] = (x[:N_TR], y[:N_TR], x[-N_VA:], y[-N_VA:], xte, yte, xsh)
    return _cache["m"]


def blood():
    if "b" not in _cache:
        d = np.load(BLOOD, allow_pickle=False)
        f = lambda k: mk.resize((d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32), 32, src=64, c=3)
        g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
        out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
        if QUICK:
            out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
        _cache["b"] = out
    return _cache["b"]


def data(kind):
    return (mnist()[:6], 28, 1, 10) if kind == "mnist" else (blood(), 32, 3, 8)


def pick(y, per, n_cls, seed):
    """종류마다 per장씩 (시드마다 다른 사진 · 같은 시드면 모든 방법이 같은 사진)."""
    r = np.random.default_rng(500 + seed)
    return np.concatenate([r.choice(np.flatnonzero(y == c), per, replace=False) for c in range(n_cls)])


def run(net, x, batch=200):
    net.eval()
    return np.concatenate([net(x[i:i + batch]) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G1 정확성 · G5 시간
def g1():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (12, 7))
    loss, g = mk.nt_xent(z, TAU)
    worst = 0.0
    for i in np.ndindex(z.shape):
        o = z[i]
        z[i] = o + 1e-6; a = mk.nt_xent(z, TAU)[0]
        z[i] = o - 1e-6; b = mk.nt_xent(z, TAU)[0]
        z[i] = o
        num = (a - b) / 2e-6
        worst = max(worst, abs(num - g[i]) / max(1e-12, abs(num) + abs(g[i])))
    out = {"fd_checked": int(z.size), "fd_max_rel": float(f"{worst:.3g}")}
    x = mnist()[4][:64]
    xr, k = mk.rotate4(x, np.random.default_rng(1))
    out["rot_ok"] = bool(all(np.array_equal(xr[i].reshape(28, 28), np.rot90(x[i].reshape(28, 28), k[i])) for i in range(64)))
    try:
        import torch
        import torch.nn.functional as F
        z = rng.normal(0, 1, (256, 32))
        loss, g = mk.nt_xent(z, TAU)
        t = torch.tensor(z, requires_grad=True)
        u = F.normalize(t, dim=1)
        s = (u @ u.T / TAU).masked_fill(torch.eye(256, dtype=torch.bool), float("-inf"))
        lt = F.cross_entropy(s, torch.tensor((np.arange(256) + 128) % 256))
        lt.backward()
        out["torch"] = {"loss": float(f"{abs(lt.item() - loss):.3g}"), "grad": float(f"{np.abs(t.grad.numpy() - g).max():.3g}")}
        out["torch_version"] = torch.__version__
    except ImportError:
        out["torch"] = None
    log("  ", out)
    return out


def g5():
    xs, ys = mnist()[:2]
    out = {}
    for task in ("label", "rot", "simclr"):
        rng = np.random.default_rng(0)
        net = mk.Net(*body(rng), *head(task, rng))
        opt = mk.Adam(net.params(), lr=1e-3)
        ts = []
        for _ in range(3 if QUICK else 12):
            t0 = time.perf_counter()
            pre_step(net, opt, task, xs[:128], ys[:128], rng, 1)
            ts.append(time.perf_counter() - t0)
        out[task] = {"step_ms": round(1000 * float(np.median(ts)), 1), "params": n_params(net)}
    log("  ", out)
    return out


# ---------------------------------------------------------------- 1단계: 정답 없이
def pre_step(net, opt, task, xb, yb, rng, c):
    net.train()
    if task == "rot":
        xr, k = mk.rotate4(xb, rng, c)
        loss, g = mk.cross_entropy(net(xr), k)
    elif task == "simclr":
        loss, g = mk.nt_xent(net(np.concatenate([view(xb, rng, c), view(xb, rng, c)])), TAU)
    else:
        loss, g = mk.cross_entropy(net(xb), yb)
    net.backward(g)
    opt.step()
    return float(loss)


def probe(ftr, ytr, fte, yte, n_cls, steps=1000):
    """얼린 특징 위에 선형 층 하나만 (한꺼번에 · Adam 0.01 · 1,000걸음)."""
    lin = mk.Linear(ftr.shape[1], n_cls, np.random.default_rng(0))
    opt = mk.Adam([lin.W, lin.b], lr=1e-2)
    for _ in range(steps):
        _, g = mk.cross_entropy(lin.forward(ftr, True), ytr)
        lin.backward(g)
        opt.step()
    return int((lin.forward(fte, False).argmax(1) != yte).sum())


def neighbors(ftr, ytr, fte, yte, k=5):
    """시험 사진마다 코사인으로 가장 비슷한 학습 사진 k장 → (같은 종류 비율, 첫 이웃이 같은 종류인 비율, 이웃 번호)."""
    a = ftr / (np.linalg.norm(ftr, axis=1, keepdims=True) + 1e-12)
    b = fte / (np.linalg.norm(fte, axis=1, keepdims=True) + 1e-12)
    top = np.concatenate([np.argsort(-(b[i:i + 500] @ a.T), axis=1)[:, :k] for i in range(0, len(b), 500)])
    same = ytr[top] == yte[:, None]
    return round(float(same.mean()), 4), round(float(same[:, 0].mean()), 4), top


def look(ftr, fte, kind, seed, show):
    """특징만 보고: 이웃 찾기 + 얼린 특징 (1단계가 끝난 망 · 학습 안 한 망 · 픽셀 그대로 공통)."""
    (xs, ys, _, _, _, yte), _, _, n_cls = data(kind)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6                      # 정답 없이 구하는 평균 · 퍼짐
    zt, ze = (ftr - mu) / sd, (fte - mu) / sd
    nn5, nn1, top = neighbors(ftr, ys, fte[:2000], yte[:2000])
    r = {"nn5": nn5, "nn1": nn1}
    sets = {"100": pick(ys, 10, 10, seed), "1000": np.arange(1000)} if kind == "mnist" else {"400": pick(ys, B_PER, 8, seed)}
    r["probe"] = {k: probe(zt[i].astype(np.float32), ys[i], ze.astype(np.float32), yte, n_cls) for k, i in sets.items()}
    if show:                                                     # 그림용 (시드 0): 점 지도(주성분 2개) · 이웃 예시
        m = slice(0, 600)
        u, s, vt = np.linalg.svd(zt[:4000] - zt[:4000].mean(0), full_matrices=False)
        r["pca"] = np.round((ze[m] - zt[:4000].mean(0)) @ vt[:2].T, 3).tolist()
        r["pca_y"] = yte[m].tolist()
        ex = [int(np.flatnonzero(yte[:2000] == c)[0]) for c in range(n_cls)]
        r["ex"] = {"idx": ex, "top": top[ex].tolist(), "top_y": ys[top[ex]].tolist()}
    return r


def pre_job(job):
    _, kind, task, seed = job
    (xs, ys, xv, yv, xte, yte), R, c, n_cls = data(kind)
    t0 = time.perf_counter()
    r = {"job": f"pre/{kind}/{task}/{seed}", "stage": "pre", "kind_d": kind, "task": task, "seed": seed}
    if task == "pixel":
        ftr, fte = xs, xte
    else:
        rng = np.random.default_rng(1000 + seed)
        net = mk.Net(*body(rng, R, c), *head("rot" if task == "random" else task, rng))
        enc = mk.Net(*net.layers[:5 + 4 + 1 + 4 + 1])
        if task == "random":                                     # 가중치는 안 배움 · 배치 정규화 평균만 맞춤
            net.train()
            for i in range(0, 50 * 128, 128):
                net(xs[i % (len(xs) - 128):][:128])
        else:
            n, views = len(xs), 2 if task == "simclr" else 1
            total = (PRE_SEEN if kind == "mnist" else 10 * n if not QUICK else n) // (128 * views)
            opt, step, losses = mk.Adam(net.params(), lr=1e-3), 0, []
            while step < total:
                order = rng.permutation(n)
                for i in range(0, n - 127, 128):                 # 128장이 꽉 찬 묶음만
                    if step >= total:
                        break
                    opt.lr = 1e-3 * (0.1 if step >= total // 2 else 1) * (0.1 if step >= total * 3 // 4 else 1)
                    losses.append(pre_step(net, opt, task, xs[order[i:i + 128]], None, rng, c))   # 정답 자리는 None
                    step += 1
            q = max(1, total // 10)
            r.update(steps=total, seen=total * 128 * views, loss=[round(float(np.mean(losses[i:i + q])), 4) for i in range(0, total, q)])
            PRE.mkdir(parents=True, exist_ok=True)
            np.savez(PRE / f"{kind}_{task}_{seed}.npz", *enc.state())
            if task == "rot":                                    # 시험 사진을 네 방향으로 다 돌려서: 종류마다 얼마나 맞히나
                hit = np.zeros((n_cls, 4, 4), int)
                img = xte.reshape(len(xte), c, R, R)
                for k in range(4):
                    p = run(net, np.rot90(img, k, axes=(2, 3)).reshape(len(xte), -1)).argmax(1)
                    np.add.at(hit, (yte, k, p), 1)
                r["rot_conf"] = hit.tolist()
                r["rot_acc"] = round(float(hit[:, range(4), range(4)].sum() / hit.sum()), 4)
                r["rot_acc_cls"] = [round(float(np.trace(h) / h.sum()), 4) for h in hit]
            else:                                                # 검증 사진으로 짝 찾기: 256장 중 내 짝을 첫째로 고른 비율
                rv, ok, m = np.random.default_rng(77), 0, 0
                for i in range(0, min(len(xv), 1280) - 127, 128):
                    z = run(net, np.concatenate([view(xv[i:i + 128], rv, c), view(xv[i:i + 128], rv, c)]))
                    z /= np.linalg.norm(z, axis=1, keepdims=True)
                    s = z @ z.T
                    np.fill_diagonal(s, -9)
                    ok += int((s.argmax(1) == (np.arange(256) + 128) % 256).sum()); m += 256
                r["pair_acc"] = round(ok / m, 4)
        ftr, fte = run(enc, xs), run(enc, xte)
    r.update(look(ftr, fte, kind, seed, seed == 0))
    r["sec"] = round(time.perf_counter() - t0, 1)
    log(f"  {r['job']:28s} " + (f"벌점 {r['loss'][0]} → {r['loss'][-1]} · " if "loss" in r else "") + "".join(f"{k} {r[k]} · " for k in ("rot_acc", "pair_acc") if k in r)
        + f"이웃 5장 {r['nn5']} · 얼린 특징 틀림 {r['probe']} · {r['sec']}초")
    return r


# ---------------------------------------------------------------- 2단계: 정답 조금으로 이어서
def fit_job(job):
    _, kind, n, init, aug, seed = job
    (xs, ys, _, _, xte, yte), R, c, n_cls = data(kind)
    rng, rng_aug = np.random.default_rng(seed), np.random.default_rng(10_000 + seed)
    idx = np.arange(n) if n == 1000 else pick(ys, n // n_cls, n_cls, seed)
    xs, ys = xs[idx], ys[idx]
    b = body(rng, R, c)
    net = mk.Net(*b, *head("label", rng, n_cls))
    if init != "scratch":
        with np.load(PRE / f"{kind}_{init}_{seed}.npz") as f:
            mk.Net(*b).load([f[k] for k in f.files])             # 몸통만 이어받고 마지막 층은 새것
    opt = mk.Adam(net.params(), lr=1e-3)
    passes = (SEEN[n] if kind == "mnist" else B_SEEN) // n
    total, step, t0, losses = passes * -(-n // 128), 0, time.perf_counter(), []
    for _ in range(passes):
        net.train()
        order = rng.permutation(n)
        for i in range(0, n, 128):
            j = order[i:i + 128]
            opt.lr = 1e-3 * (0.1 if step >= total // 2 else 1) * (0.1 if step >= total * 3 // 4 else 1)
            step += 1
            loss, g = mk.cross_entropy(net(COMBO(xs[j], rng_aug) if aug == "combo" else xs[j]), ys[j])
            net.backward(g)
            opt.step()
            losses.append(float(loss))
    pred = run(net, xte).argmax(1)
    conf = np.zeros((n_cls, n_cls), int)
    np.add.at(conf, (yte, pred), 1)
    q = max(1, total // 10)
    r = {"job": f"{kind}/{n}/{init}/{aug}/{seed}", "stage": "fit", "kind_d": kind, "n": n, "init": init, "aug": aug, "seed": seed, "params": n_params(net),
         "steps": total, "seen": passes * n, "loss": [round(float(np.mean(losses[i:i + q])), 4) for i in range(0, total, q)],
         "train_acc": round(float((run(net, xs).argmax(1) == ys).mean()), 4), "test": round(float((pred == yte).mean()), 4),
         "wrong": int((pred != yte).sum()), "n_test": len(yte), "conf": conf.tolist()}
    if kind == "mnist":
        r["wrong_shift"] = int((run(net, mnist()[6]).argmax(1) != yte).sum())
    else:
        r["per_class"] = [round(float((pred[yte == k] == k).mean()), 4) for k in range(n_cls)]
    r["sec"] = round(time.perf_counter() - t0, 1)
    log(f"  {r['job']:28s} 학습 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']})" + (f" · 밀린 {r['wrong_shift']}" if "wrong_shift" in r else "") + f" · {r['sec']}초")
    return r


def work(job):
    return pre_job(job) if job[0] == "pre" else fit_job(job)


def summarize(runs):
    P, T = {}, {}
    for r in sorted(runs, key=lambda q: q["seed"]):
        key = f"{r['kind_d']}/{r['task']}" if r["stage"] == "pre" else f"{r['kind_d']}/{r['n']}/{r['init']}/{r['aug']}"
        (P if r["stage"] == "pre" else T).setdefault(key, {"runs": []})["runs"].append(r)
    for D, ks in ((P, ("nn5", "nn1", "rot_acc", "pair_acc")), (T, ("wrong", "wrong_shift", "test", "train_acc"))):
        for v in D.values():
            for k in ks:
                if k in v["runs"][0]:
                    a = [q[k] for q in v["runs"]]
                    v[k + "s"], v[k + "_mean"], v[k + "_sd"] = a, round(float(np.mean(a)), 4), round(float(np.std(a)), 4)
            if "probe" in v["runs"][0]:
                v["probe"] = {n: {"wrongs": [q["probe"][n] for q in v["runs"]], "wrong_mean": round(float(np.mean([q["probe"][n] for q in v["runs"]])), 1),
                                  "wrong_sd": round(float(np.std([q["probe"][n] for q in v["runs"]])), 1)} for n in v["runs"][0]["probe"]}
            for k in ("rot_acc_cls", "per_class"):
                if k in v["runs"][0]:
                    v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in v["runs"]], 0)]
    return P, T


def verdict(a, b, f="wrong"):
    """미리 정한 판정: 0 = 시드 차이 안쪽, 1 = a가 덜 틀림(더 정확), -1 = a가 더 틀림."""
    if f == "test":
        d, tol = 100 * (a["test_mean"] - b["test_mean"]), max(1.0, 200 * max(a["test_sd"], b["test_sd"]))
        return {"diff_pp": round(d, 2), "tol_pp": round(tol, 2), "v": 0 if abs(d) <= tol else (1 if d > 0 else -1)}
    d, tol = a[f + "_mean"] - b[f + "_mean"], max(15.0, 2 * max(a[f + "_sd"], b[f + "_sd"]))
    return {"diff": round(d, 1), "tol": round(tol, 1), "v": 0 if abs(d) <= tol else (1 if d < 0 else -1)}


def verdicts(P, T):
    V = {}
    ok = lambda D, *ks: all(k in D and len(D[k]["runs"]) == len(SEEDS) for k in ks)
    for n in (100, 1000):
        pairs = [(a, g, b, g) for g in ("none", "combo") for a, b in (("rot", "scratch"), ("simclr", "scratch"), ("simclr", "rot"))] + [("simclr", "none", "scratch", "combo")]
        for a, ga, b, gb in pairs:
            ka, kb = f"mnist/{n}/{a}/{ga}", f"mnist/{n}/{b}/{gb}"
            if ok(T, ka, kb):
                V[f"{n}:{a}/{ga} vs {b}/{gb}"] = {f: verdict(T[ka], T[kb], f) for f in ("wrong", "wrong_shift")}
        for a, b in (("rot", "random"), ("simclr", "random"), ("simclr", "rot")):
            if ok(P, f"mnist/{a}", f"mnist/{b}"):
                V[f"probe {n}:{a} vs {b}"] = {"wrong": verdict(P[f"mnist/{a}"]["probe"][str(n)], P[f"mnist/{b}"]["probe"][str(n)])}
    for a, b in (("rot", "scratch"), ("simclr", "scratch"), ("simclr", "rot")):
        ka, kb = f"blood/400/{a}/none", f"blood/400/{b}/none"
        if ok(T, ka, kb):
            V[f"blood:{a} vs {b}"] = {"test": verdict(T[ka], T[kb], "test")}
    return V


def main():
    OUT.mkdir(exist_ok=True)
    name = ("results_quick" if QUICK else "results") + ".json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(), "seeds": list(SEEDS),
                "train_val": [N_TR, N_VA], "pre_seen": PRE_SEEN, "seen": {str(k): v for k, v in SEEN.items()}, "blood": {"per_class": B_PER, "seen": B_SEEN},
                "C": C, "tau": TAU, "test_shift": TEST_SHIFT, "rule": RULE, "inits": INITS, "blood_classes": BLOOD_CLASSES}
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    for g, fn in (("g1", g1), ("g5", g5)):
        if not ONLY or g in ONLY:
            log(g.upper())
            R[g.upper()] = fn()
            save()
    if not ONLY:
        kinds = ["mnist"] + (["blood"] if BLOOD else [])
        pre = [("pre", k, t, s) for k in kinds for t in ("rot", "simclr") for s in SEEDS]
        scr = [("fit", "mnist", n, "scratch", a, s) for n in (1000, 100) for a in ("none", "combo") for s in SEEDS]
        base = [("pre", k, "random", s) for k in kinds for s in SEEDS] + [("pre", k, "pixel", s) for k in kinds for s in SEEDS]
        fit = [("fit", "mnist", n, i, a, s) for n in (1000, 100) for i in ("rot", "simclr") for a in ("none", "combo") for s in SEEDS]
        if BLOOD:
            scr += [("fit", "blood", 400, "scratch", "none", s) for s in SEEDS]
            fit += [("fit", "blood", 400, i, "none", s) for i in ("rot", "simclr") for s in SEEDS]
        runs, total = [], len(pre + scr + base + fit)
        log(f"작업 {total}개 (코어 4개 동시) · 1단계가 다 끝난 뒤 이어서 배우기")
        with Pool(4) as pool:
            for phase in (pre + scr + base, fit):
                for r in pool.imap_unordered(work, phase):
                    runs.append(r)
                    R["P"], R["T"] = summarize(runs)
                    R["V"] = verdicts(R["P"], R["T"])
                    R["done_jobs"], R["total_jobs"] = len(runs), total
                    save()
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
