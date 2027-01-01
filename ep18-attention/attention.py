"""EP.18 실험: 어텐션 — 사진 조각끼리 서로 보기 (비전 트랜스포머 첫걸음, makeory v0.9, 넘파이만)

 비전 트랜스포머(ViT, Dosovitskiy et al. 2020): 사진을 p×p 조각으로 잘라 조각 하나를 '단어' 하나처럼 다룸.
   조각 → 선형 층으로 특징 d개 → (자리 벡터 더하기) → [층 정규화 → 셀프 어텐션 → 더하기] → [층 정규화 → 선형 · ReLU · 선형 → 더하기] × 블록 수
   → 층 정규화 → 조각 평균 → 선형 층 10개.  (원 논문은 GELU · 분류용 토큰을 쓰지만 여기선 지금까지 만든 ReLU · 평균을 씀)
 셀프 어텐션: 조각마다 q(질문) · k(열쇠) · v(내용) → 조각 i가 조각 j를 보는 점수 = softmax(q_i · k_j / √dh) → 출력 i = Σ 점수 × v_j.
   합성곱은 첫 층에서 3×3 이웃만 보지만, 어텐션은 첫 층부터 모든 조각을 볼 수 있음 (얼마나 볼지는 배워서 정함).

 모델 (손글씨, 가중치 수를 맞춤):
   cnn        13~17편 지름길 CNN (채널 32, 블록 4개) — 75,210개
   vit        조각 4×4 → 49개 · 특징 64 · 머리 4 · 블록 2 · 가운데 층 140 — 75,042개
   vit_nopos  vit에서 자리 벡터(PosEmbed)만 뺌 — 71,906개
 레시피: 17편 그대로 (Adam 0.001 · 128장씩 · 절반 · 4분의 3 지점에서 학습률 ÷10 · 모든 작업이 사진 20만 장을 봄).

 G1. 정확성: 손으로 짠 기울기 vs 수치 미분 (float64) · 어텐션 블록 앞으로 · 거꾸로를 파이토치 자동 미분과 비교
 G2. 자리 표시: 학습 전 망에서 조각 순서를 섞으면 출력이 얼마나 바뀌나 (자리 벡터 없음 · 있음)
 G3. 데이터 양: 사진 1,000장 · 2만 장 × cnn · vit · vit_nopos × 시드 3개 (+ 1,000장 · 17편 섞어 쓰기 증강 × cnn · vit)
     시험지 셋: 원래 시험 1만 장 · 밀린 시험지(±3칸, 17편과 같은 난수) · 조각 섞은 시험지(장마다 4×4 조각 49개 순서를 무작위로, 난수 고정)
 G4. 어텐션 거리: 학습한 vit(2만 장)의 블록 · 머리마다 '점수로 가중한 조각 사이 평균 거리(칸)' (Dosovitskiy et al. 2020 그림 7) · 예시 점수표
 G5. 비용: 조각 7×7 · 4×4 · 2×2 (조각 16 · 49 · 196개) — 곱하기-더하기 중 어텐션 점수 몫 · 128장 한 걸음 시간 (코어 1개)
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST 64×64 판 → 32×32, 8종류) cnn vs vit(조각 4×4 → 64개) × 시드 3개 (10에폭)

 판정 규칙 (결과 보기 전에 정함, 15~17편과 같음): 평균 틀린 장수 차이가 max(15장, 두 조건 시드 표준편차 중 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
                                     혈액 세포는 정확도 차이가 max(1.0%p, 표준편차 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
 판정하는 짝: G3 vit vs cnn (1,000 · 2만 장, 시험지 셋) · vit_nopos vs vit (같은 사진 수) · 섞어 쓰기 vs 없음 (1,000장, cnn · vit 각각) · B vit vs cnn

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 attention.py --blood path/to/bloodmnist_64.npz    # 전체
python3 attention.py --quick                             # 동작 확인용
python3 attention.py --only g1,g2,g5                     # 학습 없이 검사 · 비용만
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
EPOCHS = 1 if QUICK else 10                                      # 2만 장 기준 에폭 → 본 사진 수 = EPOCHS × 2만 장
N_TR, N_VA = (2000, 1000) if QUICK else (20000, 5000)
SMALL = 200 if QUICK else 1000
C = 32                                                           # cnn 채널
D, H, DEPTH, MLP, PATCH = 64, 4, 2, 140, 4                       # vit
TEST_SHIFT = 3
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서
MODELS = {"cnn": "합성곱 (지름길 CNN)", "vit": "어텐션 (비전 트랜스포머)", "vit_nopos": "어텐션 · 자리 표시 없음"}
RULE = {"wrong": "max(15, 2 * max(sd_a, sd_b))", "blood": "max(1.0, 2 * max(sd_a, sd_b)) (%p)", "seeds_sd": "모표준편차 (np.std)"}
COMBO = lambda x, r, c=1: mk.affine(x, r, rot=15, scale=(0.9, 1.1), move=2, c=c)   # 17편 섞어 쓰기 그대로


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 모델
def block(c, rng):                                               # 13~17편 지름길 블록
    return [mk.Residual(mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c), mk.ReLU(),
                        mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c)), mk.ReLU()]


def cnn(rng, R=28, c_in=1, n_out=10, n=2):
    L = [mk.Reshape((c_in, R, R)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    L += [mk.GlobalAvgPool(), mk.Linear(C, n_out, rng)]
    return mk.Net(*L)


def vit(rng, R=28, c_in=1, n_out=10, pos=True, p=PATCH, d=D, h=H, depth=DEPTH, m=MLP, dtype=np.float32):
    N = (R // p) ** 2
    L = [mk.Patchify(p, c_in), mk.Linear(c_in * p * p, d, rng, init="torch", dtype=dtype)]
    if pos:
        L += [mk.PosEmbed(N, d, rng, dtype=dtype)]
    for _ in range(depth):
        L += [mk.Residual(mk.LayerNorm(d, dtype=dtype), mk.Attention(d, h, rng, dtype=dtype)),
              mk.Residual(mk.LayerNorm(d, dtype=dtype), mk.Linear(d, m, rng, dtype=dtype), mk.ReLU(), mk.Linear(m, d, rng, init="torch", dtype=dtype))]
    L += [mk.LayerNorm(d, dtype=dtype), mk.TokenMean(), mk.Linear(d, n_out, rng, init="torch", dtype=dtype)]
    return mk.Net(*L)


def build(model, rng, R=28, c_in=1, n_out=10):
    return cnn(rng, R, c_in, n_out) if model == "cnn" else vit(rng, R, c_in, n_out, pos=(model == "vit"))


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def spec(R, c_in, n_out):
    out = {}
    for m in MODELS:
        net = build(m, np.random.default_rng(0), R, c_in, n_out)
        out[m] = {"params": n_params(net), "macs": mk.macs(net, (c_in * R * R,))}
    return out


def attns(net):
    return [l for l in mk.flat(net.layers) if isinstance(l, mk.Attention)]


# ---------------------------------------------------------------- 데이터
_cache = {}


def patch_shuffle(x, rng, p=PATCH, c=1):
    """장마다 p×p 조각들의 순서를 무작위로 섞은 사진 (조각 안쪽은 그대로)."""
    pf = mk.Patchify(p, c)
    t = pf.forward(x, False)
    perm = np.argsort(rng.random((len(x), t.shape[1])), axis=1)
    return pf.backward(t[np.arange(len(x))[:, None], perm])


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
        xsh = mk.affine(xte, np.random.default_rng(2026), move=TEST_SHIFT)       # 밀린 시험지 (17편과 같은 난수)
        xps = patch_shuffle(xte, np.random.default_rng(2029))                    # 조각 섞은 시험지
        _cache["m"] = (x[:N_TR], y[:N_TR], x[-N_VA:], y[-N_VA:], xte, yte, xsh, xps)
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


def predict(net, x, batch=200):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------- G1 정확성
def g1():
    f64 = np.float64
    rng = np.random.default_rng(0)
    net = vit(rng, depth=1, d=16, h=4, m=32, p=7, dtype=f64)
    for p in net.params():
        p.v[...] += rng.normal(0, 0.05, p.v.shape)                # 층 정규화 1 · 0 같은 대칭을 깸
    x, y = rng.random((5, 784)), rng.integers(0, 10, 5)
    loss_of = lambda: mk.cross_entropy(net(x), y)[0]
    net.train()
    _, g = mk.cross_entropy(net(x), y)
    net.backward(g)
    grads = [p.g.copy() for p in net.params()]
    worst_abs, worst_rel, n_chk = 0.0, 0.0, 0
    for p, gp in zip(net.params(), grads):
        for _ in range(8):
            i = tuple(rng.integers(0, s) for s in p.v.shape)
            o = p.v[i]
            p.v[i] = o + 1e-6; a = loss_of()
            p.v[i] = o - 1e-6; b = loss_of()
            p.v[i] = o
            num = (a - b) / 2e-6
            worst_abs = max(worst_abs, abs(num - gp[i]))
            worst_rel = max(worst_rel, abs(num - gp[i]) / max(1e-12, abs(num) + abs(gp[i])))
            n_chk += 1
    out = {"fd_checked": n_chk, "fd_max_abs": float(f"{worst_abs:.3g}"), "fd_max_rel": float(f"{worst_rel:.3g}"), "fd_params": n_params(net)}
    try:                                                         # 파이토치 자동 미분과 비교 (블록 하나: 층 정규화 → 어텐션 → 더하기)
        import torch
        d, h, N, n = 64, 4, 49, 8
        ln, at = mk.LayerNorm(d, dtype=f64), mk.Attention(d, h, rng, dtype=f64)
        ln.gamma.v[...] = rng.normal(1, 0.1, d); ln.beta.v[...] = rng.normal(0, 0.1, d)
        blk = mk.Residual(ln, at)
        xx = rng.normal(0, 1, (n, N, d))
        gy = rng.normal(0, 1, (n, N, d))
        yy = blk.forward(xx, True)
        gx = blk.backward(gy)
        T = lambda a: torch.tensor(a, dtype=torch.float64, requires_grad=True)
        tx, tg, tb = T(xx), T(ln.gamma.v), T(ln.beta.v)
        tW, tbq, tWo, tbo = T(at.qkv.W.v), T(at.qkv.b.v), T(at.out.W.v), T(at.out.b.v)
        u = torch.nn.functional.layer_norm(tx, (d,), tg, tb, eps=1e-5)
        q, k, v = (u @ tW + tbq).reshape(n, N, 3, h, d // h).permute(2, 0, 3, 1, 4)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(n, N, d)
        ty = tx + o @ tWo + tbo
        ty.backward(torch.tensor(gy))
        diffs = {"forward": np.abs(ty.detach().numpy() - yy).max(), "grad_x": np.abs(tx.grad.numpy() - gx).max(),
                 "grad_qkv_W": np.abs(tW.grad.numpy() - at.qkv.W.g).max(), "grad_out_W": np.abs(tWo.grad.numpy() - at.out.W.g).max(),
                 "grad_gamma": np.abs(tg.grad.numpy() - ln.gamma.g).max()}
        out["torch"] = {k_: float(f"{v_:.3g}") for k_, v_ in diffs.items()}
        out["torch_version"] = torch.__version__
    except ImportError:
        out["torch"] = None
    log("  ", out)
    return out


# ---------------------------------------------------------------- G2 자리 표시
def g2():
    xte = mnist()[4][:256]
    perm = np.random.default_rng(7).permutation((28 // PATCH) ** 2)
    pf = mk.Patchify(PATCH)
    xp = pf.backward(pf.forward(xte, False)[:, perm])               # 모든 사진에 같은 순서로 조각 섞기
    out = {}
    for m in ("vit_nopos", "vit"):
        net = build(m, np.random.default_rng(0))
        net.eval()
        za, zb = net(xte), net(xp)
        out[m] = {"max_abs_diff": float(f"{np.abs(za - zb).max():.3g}"), "mean_abs_logit": float(f"{np.abs(za).mean():.3g}"),
                  "same_pred": int((za.argmax(1) == zb.argmax(1)).sum()), "n": len(xte)}
    log("  ", out)
    return out


# ---------------------------------------------------------------- G5 비용
def timeit(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def g5():
    xs, ys = mnist()[:2]
    xb, yb = xs[:128], ys[:128]
    out = {}
    for name, mkf in [("cnn", lambda r: cnn(r))] + [(f"vit_p{p}", (lambda p_: lambda r: vit(r, p=p_))(p)) for p in (7, 4, 2)]:
        net = mkf(np.random.default_rng(0))
        tot = mk.macs(net, (784,))
        att = sum(2 * a.h * a.q.shape[2] ** 2 * a.dh for a in attns(net))
        opt = mk.Adam(net.params(), lr=1e-3)
        net.train()

        def step():
            loss, g = mk.cross_entropy(net(xb), yb)
            net.backward(g)
            opt.step()
        step()
        r = {"params": n_params(net), "macs": tot, "attn_score_macs": att, "step_ms": round(1000 * timeit(step, 5 if name == "vit_p2" else 15), 1)}
        if attns(net):
            r["tokens"] = int(attns(net)[0].q.shape[2])
        out[name] = r
        log("  ", name, r)
    return out


# ---------------------------------------------------------------- G4 어텐션 거리 (학습 뒤)
def attn_distance(net, x, p=PATCH, R=28, batch=200):
    """블록 · 머리마다: 점수로 가중한 '보는 조각까지의 거리(칸, 조각 가운데끼리)' 평균. 자기 자신은 거리 0."""
    k = R // p
    yx = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="ij"), -1).reshape(-1, 2) * p
    dist = np.sqrt(((yx[:, None] - yx[None]) ** 2).sum(-1))       # (N, N) 칸
    acc, self_w = None, None
    net.eval()
    for i in range(0, len(x), batch):
        net(x[i:i + batch])
        ds = np.stack([(a.A * dist).sum(-1).mean((0, 2)) for a in attns(net)]) * len(x[i:i + batch])   # (블록, 머리)
        sw = np.stack([np.diagonal(a.A, axis1=2, axis2=3).mean((0, 2)) for a in attns(net)]) * len(x[i:i + batch])
        acc = ds if acc is None else acc + ds
        self_w = sw if self_w is None else self_w + sw
    return {"dist": np.round(acc / len(x), 2).tolist(), "self": np.round(self_w / len(x), 3).tolist(),
            "uniform_dist": round(float(dist.mean()), 2), "patch": p}


def attn_maps(net, x, idx, q):
    """예시: 사진 idx마다 조각 q가 블록 · 머리별로 어디를 보나 (7×7 점수표)."""
    net.eval()
    net(x[idx])
    k = int(round(attns(net)[0].A.shape[-1] ** 0.5))
    return [[[np.round(a.A[j, hh, q].reshape(k, k), 4).tolist() for hh in range(a.h)] for a in attns(net)] for j in range(len(idx))]


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind_d, n, model, aug, seed = job                            # ("mnist" | "blood", 학습 사진 수, 모델, 증강, 시드)
    rng = np.random.default_rng(seed)
    rng_aug = np.random.default_rng(10_000 + seed)
    if kind_d == "mnist":
        xs, ys, xv, yv, xte, yte, xsh, xps = mnist()
        xs, ys = xs[:n], ys[:n]
        net, n_cls = build(model, rng), 10
        f = COMBO if aug == "combo" else None
    else:
        xs, ys, xv, yv, xte, yte = blood()
        n = len(xs)
        net, n_cls, f = build(model, rng, 32, 3, 8), 8, None
    opt = mk.Adam(net.params(), lr=1e-3)
    per = N_TR // n if kind_d == "mnist" else 1
    losses, vals, secs, ls, t0 = [], [], [], [], time.perf_counter()
    total, step = EPOCHS * per * -(-n // 128), 0
    for p in range(EPOCHS * per):
        net.train()
        order = rng.permutation(n)
        for i in range(0, n, 128):
            idx = order[i:i + 128]
            opt.lr = 1e-3 * (0.1 if step >= total // 2 else 1) * (0.1 if step >= total * 3 // 4 else 1)
            step += 1
            xb = f(xs[idx], rng_aug) if f else xs[idx]
            loss, g = mk.cross_entropy(net(xb), ys[idx])
            net.backward(g)
            opt.step()
            ls.append(float(loss))
        if (p + 1) % per == 0:
            secs.append(time.perf_counter() - t0)
            losses.append(round(float(np.mean(ls)), 4))
            vals.append(round(float((predict(net, xv) == yv).mean()), 4))
            ls, t0 = [], time.perf_counter()
    pred_tr, pred = predict(net, xs), predict(net, xte)
    conf = np.zeros((n_cls, n_cls), int)
    np.add.at(conf, (yte, pred), 1)
    r = {"job": f"{kind_d}/{n}/{model}/{aug}/{seed}", "kind_d": kind_d, "n": n, "model": model, "aug": aug, "seed": seed,
         "params": n_params(net), "train_loss": losses, "val": vals, "passes": EPOCHS * per, "seen": EPOCHS * per * n,
         "train_acc": round(float((pred_tr == ys).mean()), 4), "train_wrong": int((pred_tr != ys).sum()),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "n_test": int(len(yte)),
         "conf": conf.tolist(), "sec_per_check": round(float(np.mean(secs)), 1)}
    if kind_d == "mnist":
        psh, pps = predict(net, xsh), predict(net, xps)
        r["test_shift"], r["wrong_shift"] = round(float((psh == yte).mean()), 4), int((psh != yte).sum())
        r["test_pshuf"], r["wrong_pshuf"] = round(float((pps == yte).mean()), 4), int((pps != yte).sum())
        if model.startswith("vit"):
            r["attn"] = attn_distance(net, xte[:2000])
            if seed == 0 and n == N_TR and aug == "none":
                ex = [int(np.flatnonzero(yte == c)[0]) for c in (7, 3, 5)]   # 7 · 3 · 5 첫 장
                r["attn_maps"] = {"idx": ex, "q": 24, "maps": attn_maps(net, xte, ex, 24)}   # 조각 24 = 가운데
    else:
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
        if model.startswith("vit"):
            r["attn"] = attn_distance(net, xte[:2000], R=32)
    log(f"  {r['job']:28s} 벌점 {losses[0]} → {losses[-1]} · 학습 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']})"
        + (f" · 밀린 {r['wrong_shift']} · 조각 섞음 {r['wrong_pshuf']}" if "wrong_shift" in r else "") + f" · {r['sec_per_check']}초/확인")
    return r


def summarize(runs):
    out = {}
    for r in runs:
        out.setdefault(f"{r['n']}/{r['model']}/{r['aug']}", {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        for k in ("n", "model", "aug", "n_test", "passes", "seen", "params"):
            v[k] = rs[0][k]
        for k in ("train_loss", "val"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test", "test_shift", "test_pshuf"):
            if k in rs[0]:
                v[k + "s"] = [q[k] for q in rs]
                v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
                v[k + "_sd"] = round(float(np.std(v[k + "s"])), 4)
        for k in ("wrong", "wrong_shift", "wrong_pshuf", "train_wrong"):
            if k in rs[0]:
                v[k + "s"] = [q[k] for q in rs]
                v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 1)
                v[k + "_sd"] = round(float(np.std(v[k + "s"])), 1)
        v["conf_sum"] = np.sum([q["conf"] for q in rs], 0).tolist()
        v["sec_per_check_mean"] = round(float(np.mean([q["sec_per_check"] for q in rs])), 1)
        if "attn" in rs[0]:
            v["attn_dist_mean"] = np.round(np.mean([q["attn"]["dist"] for q in rs], 0), 2).tolist()
            v["attn_self_mean"] = np.round(np.mean([q["attn"]["self"] for q in rs], 0), 3).tolist()
            v["attn_uniform_dist"] = rs[0]["attn"]["uniform_dist"]
        if "per_class" in rs[0]:
            v["per_class_mean"] = [round(float(x), 4) for x in np.mean([q["per_class"] for q in rs], 0)]
    return out


def verdict(a, b, field="wrong", blood=False):
    """미리 정한 판정: 0 = 시드 차이 안쪽, 1 = a가 덜 틀림(더 정확), -1 = a가 더 틀림."""
    if blood:
        d, tol = 100 * (a[field + "_mean"] - b[field + "_mean"]), max(1.0, 2 * 100 * max(a[field + "_sd"], b[field + "_sd"]))
        return {"diff_pp": round(d, 2), "tol_pp": round(tol, 2), "v": 0 if abs(d) <= tol else (1 if d > 0 else -1)}
    d, tol = a[field + "_mean"] - b[field + "_mean"], max(15.0, 2 * max(a[field + "_sd"], b[field + "_sd"]))
    return {"diff": round(d, 1), "tol": round(tol, 1), "v": 0 if abs(d) <= tol else (1 if d < 0 else -1)}


def verdicts(R):
    T, B, V = R.get("T", {}), R.get("B", {}), {}
    full = lambda k: k in T and len(T[k]["runs"]) == len(SEEDS)
    F3 = ("wrong", "wrong_shift", "wrong_pshuf")
    for n in (SMALL, N_TR):
        if full(f"{n}/vit/none") and full(f"{n}/cnn/none"):
            V.setdefault("VC", {})[str(n)] = {f: verdict(T[f"{n}/vit/none"], T[f"{n}/cnn/none"], f) for f in F3}
        if full(f"{n}/vit_nopos/none") and full(f"{n}/vit/none"):
            V.setdefault("NP", {})[str(n)] = {f: verdict(T[f"{n}/vit_nopos/none"], T[f"{n}/vit/none"], f) for f in F3}
    for m in ("cnn", "vit"):
        if full(f"{SMALL}/{m}/combo") and full(f"{SMALL}/{m}/none"):
            V.setdefault("AUG", {})[m] = {f: verdict(T[f"{SMALL}/{m}/combo"], T[f"{SMALL}/{m}/none"], f) for f in F3}
    if full(f"{SMALL}/vit/combo") and full(f"{SMALL}/cnn/combo"):
        V["VC_AUG"] = {f: verdict(T[f"{SMALL}/vit/combo"], T[f"{SMALL}/cnn/combo"], f) for f in F3}
    bk = {m: [k for k in B if k.split("/")[1] == m] for m in ("cnn", "vit")}
    if all(bk.values()) and all(len(B[bk[m][0]]["runs"]) == len(SEEDS) for m in bk):
        V["B"] = {"test": verdict(B[bk["vit"][0]], B[bk["cnn"][0]], "test", True)}
    return V


def main():
    OUT.mkdir(exist_ok=True)
    name = ("results_quick" if QUICK else "results") + ".json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    ys = mnist()[1]
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "small": SMALL, "C": C, "vit": {"d": D, "heads": H, "depth": DEPTH, "mlp": MLP, "patch": PATCH}, "test_shift": TEST_SHIFT,
                "rule": RULE, "models": MODELS, "class_counts": {str(n): np.bincount(ys[:n], minlength=10).tolist() for n in (SMALL, N_TR)}}
    R["spec"] = {"mnist": spec(28, 1, 10)}
    if BLOOD:
        R["spec"]["blood"] = spec(32, 3, 8)
    log("가중치 · 곱하기-더하기", R["spec"])
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    for g, fn, title in (("g1", g1, "G1 정확성"), ("g2", g2, "G2 자리 표시 (학습 전)"), ("g5", g5, "G5 비용 (코어 1개, 혼자)")):
        if not ONLY or g in ONLY:
            log(title)
            R[g.upper()] = fn()
            save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", n, m, "none", s) for n in (SMALL, N_TR) for m in MODELS for s in SEEDS]
            jobs += [("mnist", SMALL, m, "combo", s) for m in ("cnn", "vit") for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", None, m, "none", s) for m in ("cnn", "vit") for s in SEEDS]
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
                save()
    R["total_s"] = round(time.perf_counter() - t0)
    save()
    log("끝", round(R["total_s"] / 60, 1), "분 →", OUT / name)


if __name__ == "__main__":
    main()
