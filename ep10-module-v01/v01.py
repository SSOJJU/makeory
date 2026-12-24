"""EP.10 실험: 우리만의 학습 모듈 makeory v0.1 (넘파이만) — 제대로 만들었나, 얼마나 쓸 만한가

 G1. 부품 검사: 부품마다 손으로 짠 backward vs 수치 미분(4편) vs 파이토치 자동 미분 (float64) · 일부러 버그 한 줄 심으면 잡히나
 G2. 같은 출발, 같은 순서: 784 → 128 → 128 → 10 (배치 정규화) + Adam 1에폭을 makeory와 파이토치로 똑같이 → 정확도 · 예측 일치 · 가중치 차이
 G3. 시즌 1 조립: 6편의 죽은 20층(128칸 × 19층, SGD 0.1, 1에폭)에 부품을 회차 순서대로 하나씩 켜기 (시드 0·1·2) · G3b 같은 조합 5에폭
 G4. 졸업 시험: 784 → 256 → 256 → 10에 부품 전부(He · 배치 정규화 · 드롭아웃 · Adam · 사진 밀기) vs 부품 없이(SGD 0.1) · 같은 레시피를 파이토치로
     (셋 다 조기 종료: 검증 정확도가 5에폭 동안 안 오르면 멈추고 제일 좋았던 때로, 최대 100에폭)
 G5. 줄 수: makeory.py가 몇 줄인가

데이터: MNIST 학습 6만 장 (G4는 앞 5만 5천 장 학습 · 뒤 5천 장 검증), 시험 1만 장.
영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀.

python3 v01.py           # 전체 (약 20분, 4코어 CPU)
python3 v01.py --quick   # 동작 확인용
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import makeory as mk

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
QUICK = "--quick" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
SEEDS = (0,) if QUICK else (0, 1, 2)
R = {}
torch.set_num_threads(4)


def log(*a):
    print(*a, flush=True)


def load():
    tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
    te = torchvision.datasets.MNIST(HERE / "data", train=False, download=True)
    f = lambda d: (d.data.numpy().reshape(-1, 784) / 255).astype(np.float32)
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


# ---------------------------------------------------------------- G1 부품 검사
def numgrad(f, a, h=1e-6):
    """4편 수치 미분: 값 하나씩 ±h 밀어 보기."""
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        o = a[i]
        a[i] = o + h; lp = f()
        a[i] = o - h; lm = f()
        a[i] = o
        g[i] = (lp - lm) / (2 * h)
    return g


class BuggyBatchNorm(mk.BatchNorm):
    """일부러 한 줄 틀린 배치 정규화: 분산도 x에 따라 바뀐다는 항을 빼먹음."""
    def backward(self, g):
        self.gamma.g, self.beta.g = (g * self.xh).sum(0), g.sum(0)
        d = g * self.gamma.v
        return self.s * (d - d.mean(0))


def check_layer(name, layer, x, rng, torch_fn=None, mask_seed=None):
    """출력에 무작위 가중 R을 곱해 더한 값을 벌점으로 → 입력 · 파라미터 기울기를 세 방법으로."""
    def fwd():
        if mask_seed is not None:
            layer.rng = np.random.default_rng(mask_seed)
        return layer.forward(x, True)
    out = fwd()
    Rw = rng.normal(size=out.shape)
    f = lambda: float((fwd() * Rw).sum())
    fwd()
    dx = layer.backward(Rw)
    ours = {"x": dx, **{f"p{i}": p.g.copy() for i, p in enumerate(layer.params())}}
    num = {"x": numgrad(f, x), **{f"p{i}": numgrad(f, p.v) for i, p in enumerate(layer.params())}}
    r = {"num_max_diff": max(float(np.abs(ours[k] - num[k]).max()) for k in ours),
         "grad_max_abs": max(float(np.abs(ours[k]).max()) for k in ours)}
    if torch_fn:
        xt = torch.tensor(x, requires_grad=True)
        pt = [torch.tensor(p.v, requires_grad=True) for p in layer.params()]
        (torch_fn(xt, *pt) * torch.tensor(Rw)).sum().backward()
        tg = {"x": xt.grad.numpy(), **{f"p{i}": t.grad.numpy() for i, t in enumerate(pt)}}
        r["torch_max_diff"] = max(float(np.abs(ours[k] - tg[k]).max()) for k in ours)
    log(f"  {name:12s}", r)
    return r


def g1():
    log("G1. 부품 검사 (float64)")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 12))
    res = {}
    res["Linear"] = check_layer("Linear", mk.Linear(12, 8, rng, dtype=np.float64), x.copy(), rng,
                                lambda xt, W, b: xt @ W + b)
    res["ReLU"] = check_layer("ReLU", mk.ReLU(), x.copy(), rng, lambda xt: F.relu(xt))
    bn = mk.BatchNorm(12, dtype=np.float64)
    bn.gamma.v[:] = rng.uniform(0.5, 1.5, 12); bn.beta.v[:] = rng.normal(size=12)
    res["BatchNorm"] = check_layer("BatchNorm", bn, x.copy(), rng,
                                   lambda xt, g, b: F.batch_norm(xt, None, None, g, b, training=True, eps=1e-5))
    res["Dropout"] = check_layer("Dropout", mk.Dropout(0.3, None), x.copy(), rng, mask_seed=7)
    # 벌점(소프트맥스 + 교차 엔트로피)
    z, y = rng.normal(size=(16, 10)), rng.integers(0, 10, 16)
    loss, g = mk.cross_entropy(z, y)
    num = numgrad(lambda: mk.cross_entropy(z, y)[0], z)
    zt = torch.tensor(z, requires_grad=True)
    lt = F.cross_entropy(zt, torch.tensor(y))
    lt.backward()
    res["CrossEntropy"] = {"num_max_diff": float(np.abs(g - num).max()), "torch_max_diff": float(np.abs(g - zt.grad.numpy()).max()),
                           "loss_diff": abs(loss - lt.item()), "grad_max_abs": float(np.abs(g).max())}
    log("  CrossEntropy", res["CrossEntropy"])
    # 신경망 통째로 (Linear → BatchNorm → ReLU → Dropout → Linear → 벌점)
    net = mk.Net(mk.Linear(12, 8, rng, dtype=np.float64), mk.BatchNorm(8, dtype=np.float64), mk.ReLU(), mk.Dropout(0.3, None),
                 mk.Linear(8, 10, rng, dtype=np.float64))
    drop = net.layers[3]

    def lossf():
        drop.rng = np.random.default_rng(7)
        return mk.cross_entropy(net(x), y)[0]
    net.train()
    drop.rng = np.random.default_rng(7)
    loss, g = mk.cross_entropy(net(x), y)
    net.backward(g)
    ours = [p.g.copy() for p in net.params()]
    nums = [numgrad(lossf, p.v) for p in net.params()]
    res["Net"] = {"num_max_diff": max(float(np.abs(a - b).max()) for a, b in zip(ours, nums)), "n_params": int(sum(p.v.size for p in net.params()))}
    log("  Net", res["Net"])
    # 일부러 버그 한 줄
    bb = BuggyBatchNorm(12, dtype=np.float64)
    bb.gamma.v[:] = bn.gamma.v; bb.beta.v[:] = bn.beta.v
    res["BuggyBatchNorm"] = check_layer("BuggyBN", bb, x.copy(), np.random.default_rng(1),
                                        lambda xt, g, b: F.batch_norm(xt, None, None, g, b, training=True, eps=1e-5))
    R["G1"] = res


def g1b(xtr, ytr, xte, yte):
    """버그 심은 배치 정규화로도 학습이 돌아가나: G2와 같은 신경망 · Adam 0.001 · 1에폭 (float32, 시드 0·1·2)."""
    log("G1b. 버그 심은 배치 정규화로 학습하면 (784 → 128 → 128 → 10, Adam 0.001, 1에폭)")
    res = {}
    for name, BN in (("correct", mk.BatchNorm), ("buggy", BuggyBatchNorm)):
        accs = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            net = mk.Net(mk.Linear(784, 128, rng), BN(128), mk.ReLU(), mk.Linear(128, 128, rng), BN(128), mk.ReLU(), mk.Linear(128, 10, rng))
            opt = mk.Adam(net.params(), lr=1e-3)
            order = rng.permutation(len(xtr))
            for i in range(0, len(xtr), 128):
                idx = order[i:i + 128]
                net.train()
                loss, g = mk.cross_entropy(net(xtr[idx]), ytr[idx]); net.backward(g); opt.step()
            accs.append(mk.accuracy(net, xte, yte))
        res[name] = {"accs": accs, "mean": round(float(np.mean(accs)), 4)}
        log(" ", name, res[name])
    R["G1b"] = res


# ---------------------------------------------------------------- G2 같은 출발, 같은 순서
def to_torch(net):
    """makeory 신경망과 똑같은 값으로 시작하는 파이토치 신경망."""
    mods = []
    for l in net.layers:
        if isinstance(l, mk.Linear):
            t = nn.Linear(*l.W.v.shape)
            t.weight.data = torch.tensor(l.W.v.T.copy()); t.bias.data = torch.tensor(l.b.v.copy())
        elif isinstance(l, mk.BatchNorm):
            t = nn.BatchNorm1d(len(l.gamma.v))
        elif isinstance(l, mk.ReLU):
            t = nn.ReLU()
        mods.append(t)
    m = nn.Sequential(*mods)
    return m.double() if net.layers[0].W.v.dtype == np.float64 else m


def g2(xtr, ytr, xte, yte):
    log("G2. 같은 출발 · 같은 순서 (784 → 128 → 128 → 10, 배치 정규화, Adam 0.001, 128장씩 1에폭)")
    res = {}
    for dt in (np.float64, np.float32):
        rng = np.random.default_rng(0)
        net = mk.Net(mk.Linear(784, 128, rng, dtype=dt), mk.BatchNorm(128, dtype=dt), mk.ReLU(),
                     mk.Linear(128, 128, rng, dtype=dt), mk.BatchNorm(128, dtype=dt), mk.ReLU(), mk.Linear(128, 10, rng, dtype=dt))
        tm = to_torch(net)
        opt, topt = mk.Adam(net.params(), lr=1e-3), torch.optim.Adam(tm.parameters(), lr=1e-3)
        xa, xb = xtr.astype(dt), xte.astype(dt)
        xt, yt = torch.tensor(xa), torch.tensor(ytr)
        order = np.random.default_rng(100).permutation(len(xa))
        steps, ldiff, t_ours, t_torch = 0, 0.0, 0.0, 0.0
        for i in range(0, len(xa), 128):
            idx = order[i:i + 128]
            t0 = time.perf_counter()
            net.train()
            loss, g = mk.cross_entropy(net(xa[idx]), ytr[idx]); net.backward(g); opt.step()
            t1 = time.perf_counter()
            tm.train()
            ti = torch.from_numpy(idx)
            tl = F.cross_entropy(tm(xt[ti]), yt[ti]); topt.zero_grad(); tl.backward(); topt.step()
            t2 = time.perf_counter()
            t_ours += t1 - t0; t_torch += t2 - t1
            ldiff = max(ldiff, abs(float(loss) - tl.item()))
            steps += 1
        net.eval(); tm.eval()
        p_ours = net(xb).argmax(1)
        with torch.no_grad():
            p_torch = tm(torch.tensor(xb)).argmax(1).numpy()
        wd = max(float(np.abs(l.W.v - t.weight.detach().numpy().T).max()) for l, t in zip(net.layers, tm) if isinstance(l, mk.Linear))
        r = {"steps": steps, "acc_ours": float((p_ours == yte).mean()), "acc_torch": float((p_torch == yte).mean()),
             "same_pred": int((p_ours == p_torch).sum()), "n_test": len(yte), "max_loss_diff": ldiff, "max_weight_diff": wd,
             "ms_ours": round(1000 * t_ours / steps, 2), "ms_torch": round(1000 * t_torch / steps, 2)}
        res[np.dtype(dt).name] = r
        log(" ", np.dtype(dt).name, r)
    R["G2"] = res


# ---------------------------------------------------------------- G3 시즌 1 조립 (20층)
def deep20(rng, init, bn):
    layers, d = [], 784
    for _ in range(19):
        layers.append(mk.Linear(d, 128, rng, init=init))
        if bn:
            layers.append(mk.BatchNorm(128))
        layers.append(mk.ReLU())
        d = 128
    layers.append(mk.Linear(d, 10, rng, init=init))
    return mk.Net(*layers)


G3_CFG = {   # 회차 순서대로 하나씩 켜기
    "ep05": {"init": "torch", "opt": "sgd", "bn": False, "aug": False},    # 5편까지: 행렬곱 · 경사 하강 · 역전파 (+ 파이토치 기본값 분포)
    "ep06": {"init": "he", "opt": "sgd", "bn": False, "aug": False},       # + 6편 He 시작값
    "ep07": {"init": "he", "opt": "adam", "bn": False, "aug": False},      # + 7편 Adam
    "ep08": {"init": "he", "opt": "adam", "bn": False, "aug": True},       # + 8편 사진 밀기
    "ep09": {"init": "he", "opt": "adam", "bn": True, "aug": True},        # + 9편 배치 정규화
    "ep09_only_bn": {"init": "torch", "opt": "sgd", "bn": True, "aug": False},   # (9편 재현: 기본값 분포 + 배치 정규화만)
}


def g3(xtr, ytr, xte, yte, epochs=1, names=None, key="G3"):
    log(f"{key}. 시즌 1 조립: 20층 (128 × 19), 128장씩 {epochs}에폭 ({469 * epochs}걸음)")
    res = {}
    for name, c in G3_CFG.items():
        if names and name not in names:
            continue
        runs = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            net = deep20(rng, c["init"], c["bn"])
            opt = mk.SGD(net.params(), lr=0.1) if c["opt"] == "sgd" else mk.Adam(net.params(), lr=1e-3)
            curve, k, nan = [[0, mk.accuracy(net, xte, yte)]], 0, False
            t0 = time.perf_counter()
            batches = [o[i:i + 128] for o in (rng.permutation(len(xtr)) for _ in range(epochs)) for i in range(0, len(xtr), 128)]
            for bi, idx in enumerate(batches):
                if QUICK and k >= 60:
                    break
                xb = mk.shift(xtr[idx], rng) if c["aug"] else xtr[idx]
                net.train()
                with np.errstate(all="ignore"):
                    loss, g = mk.cross_entropy(net(xb), ytr[idx]); net.backward(g); opt.step()
                k += 1
                if k % (20 * epochs) == 0 or bi == len(batches) - 1:
                    with np.errstate(all="ignore"):
                        curve.append([k, mk.accuracy(net, xte, yte)])
            nan = not np.isfinite(loss)
            runs.append({"seed": sd, "acc": curve[-1][1], "nan": bool(nan), "curve": curve, "sec": round(time.perf_counter() - t0, 1)})
            log(f"  {name:13s} 시드 {sd} 시험 {curve[-1][1]:.4f}{' NaN' if nan else ''}")
        res[name] = {"cfg": c, "runs": runs, "accs": [q["acc"] for q in runs], "mean": round(float(np.mean([q["acc"] for q in runs])), 4)}
        log("  평균", name, res[name]["mean"])
    R[key] = res


def g3b(xtr, ytr, xte, yte):
    """G3에서 7편 → 9편 부품을 켜자 1에폭 정확도가 떨어진 조합들을 5에폭까지 (오래 돌리면 순서가 바뀌나)."""
    g3(xtr, ytr, xte, yte, epochs=5, names=("ep07", "ep08", "ep09", "ep09_only_bn"), key="G3b")


# ---------------------------------------------------------------- G4 졸업 시험
def mlp(rng, full, d_in=784, n_out=10, dtype=np.float32):
    if full:
        return mk.Net(mk.Linear(d_in, 256, rng), mk.BatchNorm(256), mk.ReLU(), mk.Dropout(0.1, rng),
                      mk.Linear(256, 256, rng), mk.BatchNorm(256), mk.ReLU(), mk.Dropout(0.1, rng), mk.Linear(256, n_out, rng))
    return mk.Net(mk.Linear(d_in, 256, rng, init="torch"), mk.ReLU(), mk.Linear(256, 256, rng, init="torch"), mk.ReLU(),
                  mk.Linear(256, n_out, rng, init="torch"))


EPOCHS, PATIENCE = (3, 2) if QUICK else (100, 5)


def run_ours(full, seed, xs, ys, xv, yv, xte, yte, d_in=784, n_out=10):
    rng = np.random.default_rng(seed)
    net = mlp(rng, full, d_in, n_out)
    opt = mk.Adam(net.params(), lr=1e-3) if full else mk.SGD(net.params(), lr=0.1)
    t0 = time.perf_counter()
    hist = mk.fit(net, opt, xs, ys, xv, yv, rng, epochs=EPOCHS, aug=mk.shift if full else None, patience=PATIENCE)   # 조기 종료는 둘 다 똑같이
    sec = time.perf_counter() - t0
    best = int(np.argmax(hist)) + 1
    pred = np.concatenate([net(xte[i:i + 1000]).argmax(1) for i in range(0, len(xte), 1000)])
    return {"seed": seed, "test": float((pred == yte).mean()), "val_best": max(hist), "best_epoch": best, "epochs_run": len(hist),
            "sec": round(sec, 1), "sec_per_epoch": round(sec / len(hist), 2), "val_curve": hist, "pred": pred}


class TorchMLP(nn.Module):
    """G4 같은 레시피를 파이토치로: He 시작값 · BatchNorm1d · Dropout 0.1 · Adam · 사진 밀기(같은 함수) · 조기 종료."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                               nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 10))
        for l in self.f:
            if isinstance(l, nn.Linear):
                nn.init.kaiming_normal_(l.weight, nonlinearity="relu"); nn.init.zeros_(l.bias)

    def forward(self, x):
        return self.f(x)


def run_torch(seed, xs, ys, xv, yv, xte, yte):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = TorchMLP()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    tv, tte, yst = torch.tensor(xv), torch.tensor(xte), torch.tensor(ys)
    best, bad, keep, hist = -1, 0, None, []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        m.train()
        order = rng.permutation(len(xs))
        for i in range(0, len(xs), 128):
            idx = order[i:i + 128]
            loss = F.cross_entropy(m(torch.from_numpy(mk.shift(xs[idx], rng))), yst[torch.from_numpy(idx)])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            a = float((m(tv).argmax(1).numpy() == yv).mean())
        hist.append(a)
        if a > best:
            best, bad, keep = a, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    sec = time.perf_counter() - t0
    m.load_state_dict(keep); m.eval()
    with torch.no_grad():
        pred = m(tte).argmax(1).numpy()
    return {"seed": seed, "test": float((pred == yte).mean()), "val_best": best, "best_epoch": int(np.argmax(hist)) + 1, "epochs_run": len(hist),
            "sec": round(sec, 1), "sec_per_epoch": round(sec / len(hist), 2), "val_curve": hist}


def summary(runs):
    t = [q["test"] for q in runs]
    return {"runs": runs, "tests": t, "mean": round(float(np.mean(t)), 4), "sec_per_epoch": round(float(np.mean([q["sec_per_epoch"] for q in runs])), 2)}


def g4(xtr, ytr, xte, yte):
    log(f"G4. 졸업 시험: 784 → 256 → 256 → 10, 학습 55,000 · 검증 5,000 · 시험 10,000, 최대 {EPOCHS}에폭")
    xs, ys, xv, yv = xtr[:55000], ytr[:55000], xtr[55000:], ytr[55000:]
    res = {}
    for name, fn in (("plain", lambda sd: run_ours(False, sd, xs, ys, xv, yv, xte, yte)),
                     ("full", lambda sd: run_ours(True, sd, xs, ys, xv, yv, xte, yte)),
                     ("torch_full", lambda sd: run_torch(sd, xs, ys, xv, yv, xte, yte))):
        runs = []
        for sd in SEEDS:
            r = fn(sd)
            log(f"  {name:10s} 시드 {sd} 시험 {r['test']:.4f} · 검증 최고 {r['val_best']:.4f} ({r['best_epoch']}에폭, {r['epochs_run']}에폭 돌림) · 에폭당 {r['sec_per_epoch']}초")
            runs.append(r)
        res[name] = summary(runs)
        log("  평균", name, res[name]["mean"])
    # 틀린 사진 (full, 시드 0)
    p0 = res["full"]["runs"][0].pop("pred")
    wrong = np.nonzero(p0 != yte)[0]
    res["full"]["wrong_seed0"] = {"n": int(len(wrong)), "idx": wrong[:40].tolist(), "pred": p0[wrong[:40]].tolist(), "true": yte[wrong[:40]].tolist()}
    for k in ("plain", "full"):
        for q in res[k]["runs"]:
            q.pop("pred", None)
    R["G4"] = res


# ---------------------------------------------------------------- G5 줄 수
def g5():
    src = (HERE / "makeory.py").read_text().splitlines()
    code, in_doc = [], False
    for s in src:
        t = s.strip()
        if t.startswith('"""'):
            if not (t.count('"""') == 2 and len(t) > 3):
                in_doc = not in_doc
            continue
        if in_doc or not t or t.startswith("#"):
            continue
        code.append(s)
    R["G5"] = {"total_lines": len(src), "code_lines": len(code),
               "classes": [s.split()[1].split("(")[0].rstrip(":") for s in src if s.startswith("class ")],
               "functions": [s.split()[1].split("(")[0] for s in src if s.startswith("def ")]}
    log("G5.", R["G5"])


def main():
    t0 = time.perf_counter()
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "machine": platform.machine(),
                "threads": torch.get_num_threads()}
    log("env", R["env"])
    xtr, ytr, xte, yte = load()
    for k, f in (("g1", g1), ("g5", g5)):
        if not ONLY or k in ONLY:
            f()
    for k, f in (("g1b", g1b), ("g2", g2), ("g3", g3), ("g4", g4), ("g3b", g3b)):
        if not ONLY or k in ONLY:
            f(xtr, ytr, xte, yte)
    R["total_s"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(exist_ok=True)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    if ONLY and p.exists():
        old = json.loads(p.read_text())
        old.update(R)
        R.update(old)
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
