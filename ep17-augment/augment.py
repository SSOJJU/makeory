"""EP.17 실험: 데이터 증강 — 같은 사진으로 더 많이 배우기 (makeory v0.8, 넘파이만)

 증강 = 학습할 때마다 사진을 살짝 바꿔서 보여 주기 (정답은 그대로). 사진 수는 그대로인데 볼 때마다 조금씩 다른 사진이 됨.
 모델: 13 · 14 · 15 · 16편 지름길 CNN (채널 32, 블록 4개) 그대로. Adam 0.001 · 128장씩 + 학습률 일정 (--sched step, 기본):
   전체 걸음의 절반 지점과 4분의 3 지점에서 10분의 1씩 (He et al. 2016 CIFAR-10: 0.1에서 시작, 32k · 48k 걸음에서 ÷10, 64k에서 끝 — 같은 시점 · 같은 비율).
   첫 판(--sched const = 학습률 0.001 끝까지, 13~16편 레시피)은 학습 도중 검증 정확도가 뚝 떨어지는 망이 많아 끝 한 번 시험이 시드마다 튐
   → 학습률 일정만 더해 36개를 전부 다시 돌림. 두 판 다 공개: out/results.json(첫 판) · out/results_step.json(영상 숫자).
 '본 사진 수'를 모든 작업에서 20만 장으로 맞춤 (= 2만 장 × 10에폭, 13~16편과 같은 양). 사진이 1,000장이면 같은 사진을 200번씩 봄.
 첫 판의 사진 2만 장 · 증강 없음은 16편 '그대로' 망과 코드 · 시드까지 똑같음 → 시드별 틀린 장수 205 · 111 · 169장 그대로 (증강용 난수는 따로 써서 섞이지 않게).

 증강 (학습 사진에만, 시험 사진은 그대로):
   없음
   밀기       ±2칸 (8편 shift 그대로)
   돌리기     ±15° (affine, 이웃 4칸 섞기)
   지우기     한 변 14칸 네모 하나를 0으로 (Cutout, DeVries & Taylor 2017: CIFAR-10에선 32칸 사진에 16칸 = 한 변의 절반 → 28칸 사진엔 14칸)
   좌우 뒤집기  반반 확률 (숫자엔 맞지 않는 증강 — 일부러 넣음)
   섞어 쓰기   돌리기 ±15° + 키우기 0.9~1.1배 + 밀기 ±2칸 한 번에

 G0. 증강 함수 검사: 아무것도 안 바꾸는 affine = 원본 그대로 · 90° affine = np.rot90 · 뒤집기 8가지가 다 다른가 · 지우기가 평균 몇 %를 지우나
 G1. 시간: 128장 증강 한 번 vs 학습 한 걸음 (코어 1개, 가운데값)
 S.  작은 데이터: 손글씨 학습 사진 1,000장 (2만 장 중 앞 1,000장, 시드와 무관하게 고정) × 증강 6가지 × 시드 3개
 D.  진짜 사진을 늘리면: 증강 없이 2,000 · 5,000 · 20,000장 × 시드 3개 (S의 1,000장 · 없음과 이어서 곡선)
 F.  사진이 많을 때도: 20,000장 + 섞어 쓰기 × 시드 3개 (vs D의 20,000장 · 없음)
     모든 손글씨 망은 시험지 셋으로 채점: 원래 시험 1만 장 · 밀린 시험지(장마다 ±3칸 안에서 무작위로 밀기) · 돌린 시험지(장마다 ±25° 안에서 무작위로 돌리기)
     밀린 · 돌린 시험지는 난수를 고정해서 한 번만 만듦 → 모든 망이 같은 시험지를 받음
 B.  앙코르 · 바이오 실전: 혈액 세포(BloodMNIST 64×64 판 · MedMNIST v3, 8종류, 공식 나눔)를 32×32로 줄여서
     증강 없음 vs 90° 돌리기 × 뒤집기 8가지 중 하나 (세포 사진엔 위아래가 없으니까). 레시피는 16편 앙코르와 같음 (10에폭).
     시험지 둘: 원래 시험 사진 · 8가지 중 하나로 돌리거나 뒤집은 시험 사진 (난수 고정)

 판정 규칙 (결과 보기 전에 정함, 15 · 16편과 같음): 두 조건의 평균 틀린 장수 차이가 max(15장, 두 조건 시드 표준편차 중 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
                                    혈액 세포는 정확도 차이가 max(1.0%p, 표준편차 큰 쪽 × 2) 안이면 '시드 차이 안쪽'
 판정하는 짝: S 증강 다섯 가지 각각 vs 없음 (시험지 셋 다) · D 1,000장 + 섞어 쓰기 vs 증강 없는 2,000 · 5,000 · 20,000장 (원래 시험지)
             F 20,000장 섞어 쓰기 vs 없음 (시험지 셋 다) · B 8가지 vs 없음 (시험지 둘 다)

학습은 CPU 코어 1개짜리 작업 4개를 동시에. 영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 augment.py --blood path/to/bloodmnist_64.npz             # 전체 (학습률 일정 = 영상 숫자 → out/results_step.json)
python3 augment.py --sched const --blood path/to/bloodmnist_64.npz   # 첫 판 (학습률 0.001 끝까지 → out/results.json)
python3 augment.py --quick                                      # 동작 확인용
python3 augment.py --only g0,g1                                 # 학습 없이 검사 · 시간만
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
# 학습률 일정: const = 0.001 끝까지 (13~16편 레시피, 첫 판) · step = 전체 걸음의 절반과 4분의 3 지점에서 10분의 1씩 (He et al. 2016 CIFAR-10: 32k · 48k / 64k 걸음)
SCHED = sys.argv[sys.argv.index("--sched") + 1] if "--sched" in sys.argv else "step"
assert SCHED in ("const", "step")
SEEDS = (0,) if QUICK else (0, 1, 2)
EPOCHS = 1 if QUICK else 10                                      # 2만 장 기준 에폭 → 본 사진 수 = EPOCHS × 2만 장
C, N_TR, N_VA = 32, 20000, 5000
SMALL, SIZES = 1000, (2000, 5000, 20000)
BLOOD_CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # MedMNIST info.py 순서
AUGS = {   # 이름: (화면 이름, 손글씨용 함수)
    "none": ("없음", None),
    "shift": ("밀기 ±2칸", lambda x, r: mk.shift(x, r, 2)),
    "rot": ("돌리기 ±15°", lambda x, r: mk.affine(x, r, rot=15)),
    "cutout": ("지우기 14칸", lambda x, r: mk.cutout(x, r, 14)),
    "hflip": ("좌우 뒤집기", lambda x, r: mk.hflip(x, r)),
    "combo": ("섞어 쓰기", lambda x, r: mk.affine(x, r, rot=15, scale=(0.9, 1.1), move=2)),
}
BAUGS = {"none": ("없음", None), "dihedral": ("돌리기 · 뒤집기 8가지", lambda x, r: mk.dihedral(x, r, c=3))}
TEST_SHIFT, TEST_ROT = 3, 25                                     # 밀린 시험지 ±3칸 · 돌린 시험지 ±25°
RULE = {"wrong": "max(15, 2 * max(sd_a, sd_b))", "blood": "max(1.0, 2 * max(sd_a, sd_b)) (%p)", "seeds_sd": "모표준편차 (np.std)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 모델 (16편 '그대로' 망과 똑같음)
def block(c, rng):
    return [mk.Residual(mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c), mk.ReLU(),
                        mk.Conv2d(c, c, 3, rng, pad=1), mk.BatchNorm2d(c)), mk.ReLU()]


def build(rng, R=28, c_in=1, n_out=10, n=2):
    L = [mk.Reshape((c_in, R, R)), mk.Conv2d(c_in, C, 3, rng, pad=1), mk.BatchNorm2d(C), mk.ReLU(), mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    L += [mk.MaxPool2d()]
    for _ in range(n):
        L += block(C, rng)
    L += [mk.GlobalAvgPool(), mk.Linear(C, n_out, rng)]
    return mk.Net(*L)


def n_params(net):
    return int(sum(p.v.size for p in net.params()))


def spec(R, c_in, n_out):
    net = build(np.random.default_rng(0), R, c_in, n_out)
    return {"C": C, "R": R, "macs": mk.macs(net, (c_in * R * R,)), "params": n_params(net)}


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
        xsh = mk.affine(xte, np.random.default_rng(2026), move=TEST_SHIFT)       # 밀린 시험지 (한 번만, 난수 고정)
        xro = mk.affine(xte, np.random.default_rng(2027), rot=TEST_ROT)          # 돌린 시험지
        _cache["m"] = (x[:N_TR], y[:N_TR], x[-N_VA:], y[-N_VA:], xte, yte, xsh, xro)
    return _cache["m"]


def blood():
    if "b" not in _cache:
        d = np.load(BLOOD, allow_pickle=False)
        f = lambda k: mk.resize((d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32), 32, src=64, c=3)
        g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
        out = [f("train"), g("train"), f("val"), g("val"), f("test"), g("test")]
        if QUICK:
            out = [out[0][:2000], out[1][:2000], out[2][:500], out[3][:500], out[4][:1000], out[5][:1000]]
        out.append(mk.dihedral(out[4], np.random.default_rng(2028), c=3))       # 돌리거나 뒤집은 시험 사진 (난수 고정)
        _cache["b"] = out
    return _cache["b"]


def predict(net, x, batch=200):
    net.eval()
    return np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


def u8(a):
    return np.clip(np.round(np.asarray(a) * 255), 0, 255).astype(int).tolist()


# ---------------------------------------------------------------- G0 · G1
def g0():
    rng = np.random.default_rng(0)
    xs = mnist()[0][:64]
    class Fixed:                                                 # 각도를 정확히 90°로
        def uniform(self, lo, hi, n):
            return np.full(n, 90.0)
    img = xs.reshape(-1, 1, 28, 28)
    r90 = mk.affine(xs, Fixed(), rot=90).reshape(-1, 1, 28, 28)
    xb = rng.random((256, 3 * 32 * 32)).astype(np.float32)
    seen = set()
    for i in range(256):                                         # 같은 사진 하나를 8가지로 → 서로 다른 모양 수
        one = mk.dihedral(np.repeat(xb[:1], 1, 0), np.random.default_rng(i), c=3)
        seen.add(one.tobytes())
    cut = mk.cutout(np.ones((20000, 784), np.float32), np.random.default_rng(1), 14)
    return {"affine_identity_maxdiff": float(np.abs(mk.affine(xs, rng) - xs).max()),
            "affine_rot90_vs_np_rot90_maxdiff": float(min(np.abs(r90 - np.rot90(img, 1, axes=(2, 3))).max(), np.abs(r90 - np.rot90(img, -1, axes=(2, 3))).max())),
            "dihedral_distinct": len(seen),
            "cutout14_erased_frac": round(float(1 - cut.mean()), 4)}


def timeit(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def g1():
    xs, ys = mnist()[:2]
    rng = np.random.default_rng(0)
    xb, yb = xs[:128], ys[:128]
    out = {"aug_ms": {k: round(1000 * timeit(lambda: f(xb, rng), 50), 3) for k, (_, f) in AUGS.items() if f}}
    net = build(np.random.default_rng(0))
    opt = mk.Adam(net.params(), lr=1e-3)
    net.train()

    def step():
        loss, g = mk.cross_entropy(net(xb), yb)
        net.backward(g)
        opt.step()
    step()
    out["train_step_ms"] = round(1000 * timeit(step, 20), 2)
    log("  ", out)
    return out


def samples():
    """화면용 예시: 학습 사진 하나를 증강마다 8번 · 숫자마다 원본과 좌우 뒤집기 · 밀린/돌린 시험지 앞 8장 · 혈액 세포 하나를 8가지로."""
    xs, ys, _, _, xte, yte, xsh, xro = mnist()
    i7 = int(np.where(ys[:SMALL] == 7)[0][0])
    S = {"i7": i7, "aug": {}}
    for k, (_, f) in AUGS.items():
        if f:
            S["aug"][k] = [u8(f(xs[i7:i7 + 1], np.random.default_rng(100 + j))[0]) for j in range(8)]
    S["orig"] = u8(xs[i7])
    idx = [int(np.where(ys[:SMALL] == d)[0][0]) for d in range(10)]
    S["digits"] = {"idx": idx, "orig": [u8(xs[i]) for i in idx], "flip": [u8(xs[i].reshape(28, 28)[:, ::-1].ravel()) for i in idx]}
    S["test"] = {"orig": [u8(v) for v in xte[:8]], "shift": [u8(v) for v in xsh[:8]], "rot": [u8(v) for v in xro[:8]], "y": yte[:8].tolist()}
    if BLOOD:
        b = blood()
        S["blood"] = {"y": int(b[5][0]), "orig": u8(b[4][0]),
                      "dihedral": [u8(np.rot90(b[4][0].reshape(3, 32, 32), k, axes=(1, 2))[..., ::-1 if f else 1].ravel()) for f in (0, 1) for k in range(4)]}
    return S


# ---------------------------------------------------------------- 학습
def train_job(job):
    kind_d, n, aug, seed = job                                   # ("mnist" | "blood", 학습 사진 수, 증강 이름, 시드)
    rng = np.random.default_rng(seed)                            # 시작값 · 섞기 (16편과 같은 순서로 씀)
    rng_aug = np.random.default_rng(10_000 + seed)               # 증강 전용 (없음이면 안 씀)
    if kind_d == "mnist":
        xs, ys, xv, yv, xte, yte, xsh, xro = mnist()
        xs, ys = xs[:n], ys[:n]
        net, n_cls, f = build(rng), 10, AUGS[aug][1]
    else:
        xs, ys, xv, yv, xte, yte, xro = blood()
        n = len(xs)
        net, n_cls, f = build(rng, 32, 3, 8), 8, BAUGS[aug][1]
    opt = mk.Adam(net.params(), lr=1e-3)
    per = N_TR // n if kind_d == "mnist" else 1                  # 확인 한 번까지 몇 바퀴 (본 사진 2만 장마다 · 혈액은 바퀴마다)
    losses, vals, secs, ls, t0 = [], [], [], [], time.perf_counter()
    total, step = EPOCHS * per * -(-n // 128), 0                 # 전체 걸음 수 (학습률 일정용)
    for p in range(EPOCHS * per):
        net.train()
        order = rng.permutation(n)
        for i in range(0, n, 128):
            idx = order[i:i + 128]
            if SCHED == "step":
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
    r = {"job": f"{kind_d}/{n}/{aug}/{seed}", "kind_d": kind_d, "n": n, "aug": aug, "seed": seed,
         "train_loss": losses, "val": vals, "passes": EPOCHS * per, "seen": EPOCHS * per * n,
         "train_acc": round(float((pred_tr == ys).mean()), 4), "train_wrong": int((pred_tr != ys).sum()),
         "test": round(float((pred == yte).mean()), 4), "wrong": int((pred != yte).sum()), "n_test": int(len(yte)),
         "conf": conf.tolist(), "sec_per_check": round(float(np.mean(secs)), 1)}
    pro = predict(net, xro)
    r["test_rot"], r["wrong_rot"] = round(float((pro == yte).mean()), 4), int((pro != yte).sum())
    if kind_d == "mnist":
        psh = predict(net, xsh)
        r["test_shift"], r["wrong_shift"] = round(float((psh == yte).mean()), 4), int((psh != yte).sum())
    else:
        r["per_class"] = [round(float((pred[yte == q] == q).mean()), 4) for q in range(8)]
        r["per_class_rot"] = [round(float((pro[yte == q] == q).mean()), 4) for q in range(8)]
    log(f"  {r['job']:24s} 벌점 {losses[0]} → {losses[-1]} · 학습 {r['train_acc']:.4f} · 시험 {r['test']:.4f} (틀림 {r['wrong']})"
        + (f" · 밀린 {r['wrong_shift']}" if "wrong_shift" in r else "") + f" · 돌린 {r['wrong_rot']} · {r['sec_per_check']}초/확인")
    return r


def summarize(runs):
    out = {}
    for r in runs:
        out.setdefault(f"{r['n']}/{r['aug']}", {"runs": []})["runs"].append(r)
    for key, v in out.items():
        rs = sorted(v["runs"], key=lambda q: q["seed"])
        v["runs"] = rs
        for k in ("n", "aug", "n_test", "passes", "seen"):
            v[k] = rs[0][k]
        for k in ("train_loss", "val"):
            v[k + "_mean"] = [round(float(x), 4) for x in np.mean([q[k] for q in rs], 0)]
        for k in ("train_acc", "test", "test_rot", "test_shift"):
            if k in rs[0]:
                v[k + "s"] = [q[k] for q in rs]
                v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 4)
                v[k + "_sd"] = round(float(np.std(v[k + "s"])), 4)
        for k in ("wrong", "wrong_rot", "wrong_shift", "train_wrong"):
            if k in rs[0]:
                v[k + "s"] = [q[k] for q in rs]
                v[k + "_mean"] = round(float(np.mean(v[k + "s"])), 1)
                v[k + "_sd"] = round(float(np.std(v[k + "s"])), 1)
        v["conf_sum"] = np.sum([q["conf"] for q in rs], 0).tolist()
        v["sec_per_check_mean"] = round(float(np.mean([q["sec_per_check"] for q in rs])), 1)
        if "per_class" in rs[0]:
            v["per_class_mean"] = [round(float(x), 4) for x in np.mean([q["per_class"] for q in rs], 0)]
            v["per_class_rot_mean"] = [round(float(x), 4) for x in np.mean([q["per_class_rot"] for q in rs], 0)]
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
    none_s = f"{SMALL}/none"
    if full(none_s):
        V["S"] = {a: {f: verdict(T[f"{SMALL}/{a}"], T[none_s], f) for f in ("wrong", "wrong_shift", "wrong_rot")}
                  for a in AUGS if a != "none" and full(f"{SMALL}/{a}")}
    if full(f"{SMALL}/combo"):
        V["D"] = {str(n): verdict(T[f"{SMALL}/combo"], T[f"{n}/none"]) for n in SIZES if full(f"{n}/none")}
    if full(f"{N_TR}/combo") and full(f"{N_TR}/none"):
        V["F"] = {f: verdict(T[f"{N_TR}/combo"], T[f"{N_TR}/none"], f) for f in ("wrong", "wrong_shift", "wrong_rot")}
    bn = [k for k in B if k.endswith("/none")]
    bd = [k for k in B if k.endswith("/dihedral")]
    if bn and bd and len(B[bn[0]]["runs"]) == len(SEEDS) and len(B[bd[0]]["runs"]) == len(SEEDS):
        V["B"] = {f: verdict(B[bd[0]], B[bn[0]], f, True) for f in ("test", "test_rot")}
    return V


def main():
    OUT.mkdir(exist_ok=True)
    name = ("results_quick" if QUICK else "results") + ("_step" if SCHED == "step" else "") + ".json"
    R = json.loads((OUT / name).read_text()) if ONLY and (OUT / name).exists() else {}
    ys = mnist()[1]
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
                "threads_per_job": os.environ["OPENBLAS_NUM_THREADS"], "seeds": list(SEEDS), "epochs": EPOCHS, "train_val": [N_TR, N_VA],
                "small": SMALL, "sizes": list(SIZES), "C": C, "sched": SCHED, "test_shift": TEST_SHIFT, "test_rot": TEST_ROT, "rule": RULE,
                "augs": {k: v[0] for k, v in AUGS.items()}, "baugs": {k: v[0] for k, v in BAUGS.items()},
                "class_counts": {str(n): np.bincount(ys[:n], minlength=10).tolist() for n in (SMALL, *SIZES)}}
    R["spec"] = {"mnist": spec(28, 1, 10)}
    if BLOOD:
        R["spec"]["blood"] = spec(32, 3, 8)
    t0 = time.perf_counter()
    save = lambda: (OUT / name).write_text(json.dumps(R, ensure_ascii=False))
    if not ONLY or "g0" in ONLY:
        log("G0 증강 함수 검사")
        R["G0"] = g0()
        log("  ", R["G0"])
    if not ONLY or "g1" in ONLY:
        log("G1 시간 (코어 1개, 혼자)")
        R["G1"] = g1()
    if not ONLY or "samples" in ONLY or "g0" in ONLY:
        R["samples"] = samples()
    save()
    if not ONLY or "t" in ONLY or "b" in ONLY:
        jobs = []
        if not ONLY or "t" in ONLY:
            jobs += [("mnist", SMALL, a, s) for a in AUGS for s in SEEDS]
            jobs += [("mnist", n, "none", s) for n in SIZES for s in SEEDS]
            jobs += [("mnist", N_TR, "combo", s) for s in SEEDS]
        if BLOOD and (not ONLY or "b" in ONLY):
            jobs += [("blood", None, a, s) for a in BAUGS for s in SEEDS]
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
