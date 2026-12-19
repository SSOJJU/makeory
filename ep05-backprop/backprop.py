"""EP.05 실험: 역전파 해부 — 기울기 101,770개를 어떻게 1000분의 1.4초 만에 구할까?

 G1. 연쇄 법칙 (톱니 한 줄): y = (2x + 1)², x = 1 → 손계산 · 수치 미분 · 파이토치 자동 미분
 G2. 뉴런 하나 계산 그래프: L = (relu(w·x + b) − t)², w=2, x=3, b=−1, t=4 → 앞으로 값, 거꾸로 기울기 (손계산 = 자동 미분)
 G3. 넘파이로 직접 짠 역전파 (784→128→10, EP.04 G6과 같은 신경망·같은 사진 128장·float64) vs loss.backward()
     → 기울기 101,770개 최대 차이, 코드 줄 수
 G4. 비용: 앞으로 계산(forward) vs 거꾸로 계산(backward) 시간 · 행렬곱 수 · 곱셈 수 (파이토치·넘파이, float32·float64)
 G5. 직접 짠 넘파이 역전파로 학습 (EP.04 G1과 같은 설정: 학습률 0.1, 128장씩, 3에폭, 같은 초기값·같은 순서) vs 파이토치
 G6. 약점: 깊게 쌓으면 기울기가 사라짐 — 20층 시그모이드 vs 20층 ReLU (층마다 기울기 크기, 1에폭 뒤 정확도)

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀. 시간은 반복 측정 중앙값.

python3 backprop.py           # 전체 (4코어 ARM CPU에서 약 3분)
python3 backprop.py --quick   # 동작 확인용
"""
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
QUICK = "--quick" in sys.argv
R = {}
torch.set_num_threads(4)


def log(*a):
    print(*a, flush=True)


def timeit(fn, reps=50, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def env():
    R["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                "machine": platform.machine(), "threads": torch.get_num_threads()}
    log("env", R["env"])


def load():
    tr = torchvision.datasets.MNIST(DATA, train=True, download=True)
    te = torchvision.datasets.MNIST(DATA, train=False, download=True)
    f = lambda d: d.data.float().view(-1, 784) / 255
    return f(tr), tr.targets.clone(), f(te), te.targets.clone()


class MLP(nn.Module):  # EP.03·EP.04와 같은 신경망
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


# ---------------------------------------------------------------- 넘파이 역전파 (영상에 나오는 코드)
def forward(x, W1, b1, W2, b2):
    z1 = x @ W1.T + b1                         # 1층: 행렬곱
    h = np.maximum(z1, 0)                      # ReLU
    z2 = h @ W2.T + b2                         # 2층: 행렬곱 → 점수 10개
    p = np.exp(z2 - z2.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)               # 소프트맥스 → 확률
    return z1, h, p


def backward(x, y, z1, h, p, W2):
    n = len(y)
    dz2 = p.copy(); dz2[np.arange(n), y] -= 1; dz2 /= n   # 벌점 → 점수: (확률 − 정답) / 장 수
    dW2 = dz2.T @ h; db2 = dz2.sum(0)          # 2층 가중치
    dh = dz2 @ W2                              # 1층 출력으로 거꾸로
    dz1 = dh * (z1 > 0)                        # ReLU: 켜진 칸만 통과
    dW1 = dz1.T @ x; db1 = dz1.sum(0)          # 1층 가중치
    return dW1, db1, dW2, db2


def np_params(m, dtype):
    return [p.detach().numpy().astype(dtype).copy() for p in (m.l1.weight, m.l1.bias, m.l2.weight, m.l2.bias)]


# ---------------------------------------------------------------- G1
def g1():
    log("G1. 연쇄 법칙: y = (2x + 1)², x = 1")
    x0 = 1.0
    u = 2 * x0 + 1
    hand = {"u": u, "y": u ** 2, "dy_du": 2 * u, "du_dx": 2.0, "dy_dx": 2 * u * 2}
    f = lambda x: (2 * x + 1) ** 2
    h = 1e-6
    num = (f(x0 + h) - f(x0 - h)) / (2 * h)
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    ((2 * x + 1) ** 2).backward()
    R["G1"] = {"hand": hand, "numerical": num, "autograd": x.grad.item()}
    log(" ", R["G1"])


# ---------------------------------------------------------------- G2
def g2():
    log("G2. 뉴런 하나: L = (relu(w·x + b) − t)²")
    w0, x0, b0, t0 = 2.0, 3.0, -1.0, 4.0
    z = w0 * x0 + b0; a = max(z, 0.0); L = (a - t0) ** 2
    dL_da = 2 * (a - t0); da_dz = 1.0 if z > 0 else 0.0
    hand = {"z": z, "a": a, "L": L, "dL_da": dL_da, "da_dz": da_dz,
            "dL_dz": dL_da * da_dz, "dL_dw": dL_da * da_dz * x0, "dL_db": dL_da * da_dz * 1.0, "dL_dx": dL_da * da_dz * w0}
    w, x, b = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (w0, x0, b0))
    ((F.relu(w * x + b) - t0) ** 2).backward()
    R["G2"] = {"in": {"w": w0, "x": x0, "b": b0, "t": t0}, "hand": hand,
               "autograd": {"dL_dw": w.grad.item(), "dL_db": b.grad.item(), "dL_dx": x.grad.item()}}
    log(" ", R["G2"])


# ---------------------------------------------------------------- G3
def g3(xtr, ytr):
    log("G3. 넘파이 역전파 vs loss.backward() (EP.04 G6과 같은 조건: seed 0, float64, 사진 128장)")
    torch.manual_seed(0)
    m = MLP().double()
    xt, yt = xtr[:128].double(), ytr[:128]
    m.zero_grad()
    loss = F.cross_entropy(m(xt), yt)
    loss.backward()
    g_t = [p.grad.numpy() for p in (m.l1.weight, m.l1.bias, m.l2.weight, m.l2.bias)]
    W1, b1, W2, b2 = np_params(m, np.float64)
    x, y = xt.numpy(), yt.numpy()
    z1, h, p = forward(x, W1, b1, W2, b2)
    loss_np = float(-np.log(p[np.arange(len(y)), y]).mean())
    g_n = backward(x, y, z1, h, p, W2)
    names = ["W1", "b1", "W2", "b2"]
    diffs = {k: float(np.abs(a - b).max()) for k, a, b in zip(names, g_n, g_t)}
    mags = {k: float(np.abs(b).max()) for k, b in zip(names, g_t)}
    n = sum(a.size for a in g_n)
    import inspect
    src = inspect.getsource(backward).strip().split("\n")
    body = [l for l in src[1:] if l.strip() and not l.strip().startswith("return")]
    k0 = int(np.argmin(p[np.arange(len(y)), y]))  # 정답 확률을 제일 낮게 준 사진 하나 (대사 예시)
    ex = {"idx": k0, "label": int(y[k0]), "p_true": float(p[k0, y[k0]]), "grad_true": float(p[k0, y[k0]] - 1),
          "p_all": [round(float(v), 4) for v in p[k0]]}
    R["G3"] = {"ex": ex, "n_grads": n, "loss_torch": loss.item(), "loss_numpy": loss_np, "max_abs_diff": max(diffs.values()),
               "diff_by_param": diffs, "max_abs_grad": mags, "backward_lines": len(body),
               "relu_on_frac": float((z1 > 0).mean()), "dtype": "float64"}
    log(" ", R["G3"])


# ---------------------------------------------------------------- G4
def g4(xtr, ytr):
    log("G4. 비용: 앞으로 vs 거꾸로")
    res = {}
    for dt_name, tdt, ndt in (("float32", torch.float32, np.float32), ("float64", torch.float64, np.float64)):
        torch.manual_seed(0)
        m = MLP().to(tdt)
        xt, yt = xtr[:128].to(tdt), ytr[:128]

        def fwd():
            return F.cross_entropy(m(xt), yt)

        def fwd_bwd():
            m.zero_grad(set_to_none=False)
            fwd().backward()
        reps = 20 if QUICK else 300
        for _ in range(100):  # 스레드 풀·메모리 몸풀기 (첫 측정이 튀지 않게)
            fwd_bwd()
        t_f = timeit(lambda: fwd().item(), reps=reps, warm=20)
        t_fb = timeit(fwd_bwd, reps=reps, warm=20)
        loss = fwd()
        t_b = timeit(lambda: loss.backward(retain_graph=True), reps=reps, warm=20)  # 거꾸로만 따로
        W1, b1, W2, b2 = np_params(m, ndt)
        x, y = xt.numpy(), yt.numpy()
        z1, h, p = forward(x, W1, b1, W2, b2)
        n_f = timeit(lambda: forward(x, W1, b1, W2, b2), reps=reps)
        n_b = timeit(lambda: backward(x, y, z1, h, p, W2), reps=reps)
        res[dt_name] = {"torch_forward_s": t_f, "torch_forward_backward_s": t_fb, "torch_backward_s": t_b,
                        "numpy_forward_s": n_f, "numpy_backward_s": n_b}
        log(" ", dt_name, res[dt_name])
    B, I, H, O = 128, 784, 128, 10
    res["macs"] = {"forward": B * I * H + B * H * O, "backward": H * B * O + B * O * H + H * B * I,
                   "forward_matmuls": 2, "backward_matmuls": 3, "dx_skipped": B * H * I}
    res["numerical_forwards"] = 2 * (I * H + H + H * O + O)
    R["G4"] = res
    log(" ", res["macs"], "수치 미분 벌점 계산", res["numerical_forwards"])


# ---------------------------------------------------------------- G5
def g5(xtr, ytr, xte, yte):
    log("G5. 직접 짠 넘파이 역전파로 학습 vs 파이토치 (EP.04 G1과 같은 설정)")
    epochs = 1 if QUICK else 3
    # 파이토치 (EP.04 G1 그대로)
    torch.manual_seed(0)
    m = MLP()
    W1, b1, W2, b2 = np_params(m, np.float32)   # 같은 초기값을 넘파이로
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(0)
    perms = [torch.randperm(len(xtr), generator=g) for _ in range(epochs)]
    t0 = time.perf_counter()
    for perm in perms:
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    t_torch = time.perf_counter() - t0
    with torch.no_grad():
        acc_t = (m(xte).argmax(1) == yte).float().mean().item()
    # 넘파이 (같은 순서)
    X, Y, Xte, Yte = xtr.numpy(), ytr.numpy(), xte.numpy(), yte.numpy()
    lr, step, curve = np.float32(0.1), 0, []
    t0 = time.perf_counter()
    for perm in perms:
        pn = perm.numpy()
        for i in range(0, len(X), 128):
            idx = pn[i:i + 128]
            x, y = X[idx], Y[idx]
            z1, h, p = forward(x, W1, b1, W2, b2)
            dW1, db1, dW2, db2 = backward(x, y, z1, h, p, W2)
            W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
            step += 1
            if step % 50 == 0 or step == 1:
                curve.append([step, round(float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), 4)])
    t_np = time.perf_counter() - t0
    acc_n = float((forward(Xte, W1, b1, W2, b2)[2].argmax(1) == Yte).mean())
    wdiff = max(float(np.abs(a - b.detach().numpy()).max()) for a, b in zip((W1, b1, W2, b2), (m.l1.weight, m.l1.bias, m.l2.weight, m.l2.bias)))
    agree = float((forward(Xte, W1, b1, W2, b2)[2].argmax(1) == m(xte).argmax(1).numpy()).mean())
    R["G5"] = {"epochs": epochs, "steps": step, "acc_torch": round(acc_t, 4), "acc_numpy": round(acc_n, 4), "sec_torch": round(t_torch, 2),
               "sec_numpy": round(t_np, 2), "max_weight_diff": wdiff, "pred_agree": agree, "curve_numpy": curve}
    log(" ", {k: v for k, v in R["G5"].items() if k != "curve_numpy"})


# ---------------------------------------------------------------- G6
def deep(act, depth=20, width=128, he=False):
    layers, d = [], 784
    for _ in range(depth - 1):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, 10))
    m = nn.Sequential(*layers)
    if he:  # He 초기화 (He et al. 2015): ReLU에 맞춘 시작값
        for l in m:
            if isinstance(l, nn.Linear):
                nn.init.kaiming_normal_(l.weight, nonlinearity="relu"); nn.init.zeros_(l.bias)
    return m


def g6(xtr, ytr, xte, yte):
    log("G6. 깊게 쌓으면: 20층 시그모이드 vs 20층 ReLU (파이토치 기본 초기값) vs 20층 ReLU + He 초기화")
    res = {}
    for name, act, he in (("sigmoid", nn.Sigmoid, False), ("relu", nn.ReLU, False), ("relu_he", nn.ReLU, True)):
        torch.manual_seed(0)
        m = deep(act, he=he)
        lin = [l for l in m if isinstance(l, nn.Linear)]
        m.zero_grad()
        F.cross_entropy(m(xtr[:128]), ytr[:128]).backward()
        gn = [l.weight.grad.norm().item() for l in lin]      # 층마다 기울기 크기 (1층 = 입력 쪽)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(xtr), generator=g)
        steps = 100 if QUICK else len(xtr) // 128 + 1
        for k, i in enumerate(range(0, len(xtr), 128)):
            if k >= steps:
                break
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            a = (m(xte).argmax(1) == yte).float().mean().item()
        res[name] = {"grad_norm_by_layer": gn, "first_over_last": gn[0] / gn[-1], "acc_after_1_epoch": round(a, 4)}
        log(" ", name, "1층/20층 기울기 비", gn[0] / gn[-1], "정확도", a)
        log("   ", [f"{v:.2e}" for v in gn])
    res["sigmoid_max_slope"] = 0.25
    R["G6"] = res


def main():
    OUT.mkdir(exist_ok=True)
    env()
    t = time.perf_counter()
    xtr, ytr, xte, yte = load()
    g1(); g2()
    g3(xtr, ytr)
    g4(xtr, ytr)
    g5(xtr, ytr, xte, yte)
    g6(xtr, ytr, xte, yte)
    R["total_s"] = round(time.perf_counter() - t, 1)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p.name, R["total_s"], "s")


if __name__ == "__main__":
    main()
