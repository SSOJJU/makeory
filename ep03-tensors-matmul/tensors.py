"""EP.03 실험: 텐서와 행렬 연산 — 딥러닝은 숫자 덩어리를 어떻게 굴릴까?

 T1. 텐서 = 모양(shape)이 붙은 숫자 덩어리. 데이터셋·사진·묶음(batch)의 모양과 메모리 크기
 T2. 메모리에선 한 줄: view(모양만 바꾸기)는 복사 안 함, transpose는 읽는 순서(stride)만 바꿈
 T3. 신경망 한 층 = 행렬곱. MNIST 시험 사진 1만 장을 784→128 한 층에 통과시키기:
     (a) 파이썬 for문 3겹  (b) 사진마다 NumPy 내적  (c) NumPy 행렬곱 한 번  (d) PyTorch 행렬곱 (스레드 1개 / 4개)
 T4. 행렬 크기별 속도 (N×N @ N×N), 초당 연산 수
 T5. 파이썬 숫자 하나 곱하고 더하는 데 드는 시간 vs NumPy
 T6. 브로드캐스팅: 채널별 정규화(실측 평균·표준편차), 모양 실수 하나로 정확도가 엉뚱하게 나오는 버그
 T7. 합성곱도 행렬곱이다 (im2col / unfold), EP.02 CNN이 사진 한 장에 하는 곱셈-덧셈 수

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀. 시간 측정은 반복해서 중앙값.

python3 tensors.py           # 전체 (4코어 ARM CPU에서 약 10분. 대부분 T3(a) 파이썬 for문)
python3 tensors.py --quick   # 동작 확인용 (for문은 사진 일부만)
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


def log(*a):
    print(*a, flush=True)


def timeit(fn, reps=5, warm=1):
    """fn을 warm번 미리 돌리고 reps번 재서 중앙값(초)."""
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
                "machine": platform.machine(), "cpus": torch.get_num_threads(),
                "numpy_blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"].get("name", "?")}
    log("env", R["env"])


# ---------------------------------------------------------------- 데이터
def load():
    mtr = torchvision.datasets.MNIST(DATA, train=True, download=True)
    mte = torchvision.datasets.MNIST(DATA, train=False, download=True)
    ctr = torchvision.datasets.CIFAR10(DATA, train=True, download=True)
    cte = torchvision.datasets.CIFAR10(DATA, train=False, download=True)
    return (mtr.data.numpy(), mtr.targets.numpy(), mte.data.numpy(), mte.targets.numpy(),
            ctr.data, np.array(ctr.targets), cte.data, np.array(cte.targets))


# ---------------------------------------------------------------- T1
def t1(mtr, mte, ctr, cte):
    log("T1. 모양과 메모리")
    q = torch.from_numpy(cte[6542]).permute(2, 0, 1)  # EP.02 콜드 오픈 트럭 (3, 32, 32)
    batch = torch.from_numpy(ctr[:64]).permute(0, 3, 1, 2).float() / 255
    R["T1"] = {
        "scalar": {"shape": [], "ndim": 0}, "mnist_one": {"shape": list(mte[0].shape), "size": int(mte[0].size)},
        "cifar_one": {"shape": list(q.shape), "size": int(q.numel())},
        "cifar_batch64": {"shape": list(batch.shape), "size": int(batch.numel())},
        "mnist_train": {"shape": list(mtr.shape), "dtype": str(mtr.dtype), "bytes": int(mtr.nbytes)},
        "cifar_train_u8": {"shape": list(ctr.shape), "dtype": str(ctr.dtype), "bytes": int(ctr.nbytes)},
        "cifar_train_f32_bytes": int(ctr.astype(np.float32).nbytes),
        "video_1s_1080p30": {"shape": [30, 3, 1080, 1920], "size": 30 * 3 * 1080 * 1920},  # 계산값 (모양 예시)
        "q_pixel_0_0": q[:, 0, 0].tolist(),
    }
    log(" ", R["T1"])


# ---------------------------------------------------------------- T2
def t2(ctr):
    log("T2. view / transpose / contiguous")
    x = torch.arange(12.)
    v = x.view(3, 4)
    t = v.t()
    c = t.contiguous()
    v[0, 0] = 100.
    big = torch.from_numpy(ctr).permute(0, 3, 1, 2).float()  # (50000, 3, 32, 32) float32
    R["T2"] = {
        "x": x.tolist(), "view_shape": list(v.shape), "view_stride": list(v.stride()), "view_same_memory": v.data_ptr() == x.data_ptr(),
        "x0_after_view_write": x[0].item(),
        "t_shape": list(t.shape), "t_stride": list(t.stride()), "t_contiguous": t.is_contiguous(), "t_same_memory": t.data_ptr() == x.data_ptr(),
        "c_same_memory": c.data_ptr() == x.data_ptr(), "c_stride": list(c.stride()),
        "big_shape": list(big.shape), "big_bytes": big.numel() * 4,
        "big_view_s": timeit(lambda: big.view(50000, -1), reps=20),
        "big_clone_s": timeit(lambda: big.clone(), reps=3),
    }
    log(" ", R["T2"])


# ---------------------------------------------------------------- T3
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


def train_mlp(mtr, ytr, mte, yte):
    torch.manual_seed(0)
    xtr = torch.from_numpy(mtr).float().view(-1, 784) / 255
    xte = torch.from_numpy(mte).float().view(-1, 784) / 255
    m = MLP()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for ep in range(1 if QUICK else 3):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(m(xtr[idx]), torch.from_numpy(ytr)[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = m(xte).argmax(1).numpy()
    return m, xte, pred


def t3(mtr, ytr, mte, yte):
    log("T3. 신경망 한 층 = 행렬곱 (MNIST 시험 사진 1만 장, 784 → 128)")
    t = time.time()
    m, xte, pred = train_mlp(mtr, ytr, mte, yte)
    acc = float((pred == yte).mean())
    log(f"  MLP 784-128-10 정확도 {acc:.4f} ({time.time() - t:.0f}s)")
    X = xte.numpy().astype(np.float32)                     # (10000, 784)
    W = m.l1.weight.detach().numpy().T.copy()              # (784, 128)
    b = m.l1.bias.detach().numpy().copy()                  # (128,)
    ref = X.astype(np.float64) @ W.astype(np.float64) + b  # 기준값 (float64)
    n_loop = 500 if QUICK else len(X)
    # (a) 파이썬 for문 3겹 (리스트, 0도 그대로 곱함)
    Xl, Wl, bl = X[:n_loop].tolist(), W.tolist(), b.tolist()

    def loops():
        out = []
        for i in range(len(Xl)):
            xi, row = Xl[i], []
            for j in range(128):
                s = bl[j]
                for k in range(784):
                    s += xi[k] * Wl[k][j]
                row.append(s)
            out.append(row)
        return out
    t = time.perf_counter()
    Ya = np.array(loops())
    sec_a = time.perf_counter() - t
    log(f"  (a) 파이썬 for문 {n_loop}장: {sec_a:.1f}s")
    # (b) 사진마다 NumPy 내적
    sec_b = timeit(lambda: np.stack([X[i] @ W + b for i in range(len(X))]), reps=3)
    Yb = np.stack([X[i] @ W + b for i in range(len(X))])
    # (c) NumPy 행렬곱 한 번
    sec_c = timeit(lambda: X @ W + b, reps=20)
    Yc = X @ W + b
    # (d) PyTorch
    Xt, Wt, bt = torch.from_numpy(X), torch.from_numpy(W), torch.from_numpy(b)
    torch.set_num_threads(1)
    sec_d1 = timeit(lambda: Xt @ Wt + bt, reps=20)
    torch.set_num_threads(4)
    sec_d4 = timeit(lambda: Xt @ Wt + bt, reps=20)
    Yd = (Xt @ Wt + bt).numpy()
    macs = len(X) * 784 * 128
    R["T3"] = {
        "mlp_acc": acc, "n_images": len(X), "in": 784, "out": 128, "macs": macs, "loop_images": n_loop,
        "sec": {"python_loops": sec_a, "python_loops_full_est": sec_a * len(X) / n_loop, "numpy_per_image": sec_b,
                "numpy_matmul": sec_c, "torch_1thread": sec_d1, "torch_4threads": sec_d4},
        "max_abs_diff_vs_float64": {"python_loops": float(np.abs(Ya - ref[:n_loop]).max()), "numpy_per_image": float(np.abs(Yb - ref).max()),
                                    "numpy_matmul": float(np.abs(Yc - ref).max()), "torch": float(np.abs(Yd - ref).max())},
        "y0_first5": ref[0, :5].tolist(),
    }
    full_a = sec_a * len(X) / n_loop
    R["T3"]["speedup_vs_loops"] = {k: full_a / v for k, v in R["T3"]["sec"].items() if k not in ("python_loops", "python_loops_full_est")}
    log(" ", R["T3"])
    return m, xte, pred


# ---------------------------------------------------------------- T4
def t4():
    """NumPy(OpenBLAS)만으로 잼: 스레드 1개 vs 4개 (threadpoolctl로 묶음). 파이썬 for문은 작은 크기만."""
    log("T4. 행렬 크기별 속도")
    from threadpoolctl import threadpool_limits
    rows = []
    rng = np.random.default_rng(0)
    for n in [64, 128, 256, 512, 1024, 2048]:
        A = rng.standard_normal((n, n), dtype=np.float32)
        B = rng.standard_normal((n, n), dtype=np.float32)
        r = {"n": n, "flop": 2 * n ** 3}
        reps = 20 if n <= 512 else 5
        with threadpool_limits(1):
            r["numpy_1"] = timeit(lambda: A @ B, reps=reps)
        with threadpool_limits(4):
            r["numpy_4"] = timeit(lambda: A @ B, reps=reps)
        if n <= (128 if QUICK else 256):
            Al, Bl = A.tolist(), B.tolist()

            def py():
                return [[sum(Al[i][k] * Bl[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
            r["python"] = timeit(py, reps=1, warm=0)
        for k in ("numpy_1", "numpy_4", "python"):
            if k in r:
                r[k + "_gflops"] = r["flop"] / r[k] / 1e9
        rows.append(r)
        log(" ", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    R["T4"] = rows


# ---------------------------------------------------------------- T5
def t5():
    log("T5. 곱셈-덧셈 한 번에 드는 시간")
    n = 1_000_000
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n, dtype=np.float32)
    b = rng.standard_normal(n, dtype=np.float32)
    al, bl = a.tolist(), b.tolist()

    def py():
        s = 0.0
        for i in range(n):
            s += al[i] * bl[i]
        return s
    sp = timeit(py, reps=3)
    sn = timeit(lambda: a @ b, reps=50)
    R["T5"] = {"n": n, "python_s": sp, "numpy_s": sn, "python_ns_per": sp / n * 1e9, "numpy_ns_per": sn / n * 1e9,
               "python_float_bytes": sys.getsizeof(1.5), "numpy_float32_bytes": int(a.itemsize)}
    log(" ", R["T5"])


# ---------------------------------------------------------------- T6
def t6(ctr, pred, yte):
    log("T6. 브로드캐스팅")
    x = ctr.astype(np.float32) / 255                       # (50000, 32, 32, 3)
    mean = x.mean(axis=(0, 1, 2)); std = x.std(axis=(0, 1, 2))
    xt = torch.from_numpy(x).permute(0, 3, 1, 2)           # (N, 3, 32, 32)
    m3 = torch.from_numpy(mean).view(3, 1, 1)              # (3, 1, 1) → 모든 사진·칸으로 늘어나 빼짐
    z = (xt[:64] - m3) / torch.from_numpy(std).view(3, 1, 1)
    # 버그: 정답을 (N, 1)로 들고 있으면 (N,) == (N, 1) → (N, N) 표가 됨
    y_col = yte.reshape(-1, 1)
    eq_bug = (pred == y_col)
    R["T6"] = {
        "mean_rgb": mean.tolist(), "std_rgb": std.tolist(), "norm_batch_shape": list(z.shape),
        "norm_batch_mean": z.mean(dim=(0, 2, 3)).tolist(),
        "acc_right": float((pred == yte).mean()), "acc_bug": float(eq_bug.mean()),
        "bug_shape": list(eq_bug.shape), "bug_cells": int(eq_bug.size), "bug_bytes_f32": int(eq_bug.size * 4),
        "class_share_test": np.bincount(yte, minlength=10).tolist(),
    }
    log(" ", R["T6"])


# ---------------------------------------------------------------- T7
def blk(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class SmallCNN(nn.Module):
    """EP.02와 같은 구조 (합성곱 6층 + 완전연결 2층). 여기선 속도·연산 수만 보므로 학습 안 한 가중치."""

    def __init__(self):
        super().__init__()
        self.b1 = nn.Sequential(*blk(3, 32), *blk(32, 32), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(*blk(32, 64), *blk(64, 64), nn.MaxPool2d(2))
        self.b3 = nn.Sequential(*blk(64, 128), *blk(128, 128), nn.MaxPool2d(2))
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(self.b3(self.b2(self.b1(x))).flatten(1))))


def t7(cte):
    log("T7. 합성곱 = 행렬곱 (im2col)")
    torch.manual_seed(0)
    x = torch.from_numpy(cte[:64]).permute(0, 3, 1, 2).float() / 255   # (64, 3, 32, 32)
    w = torch.randn(32, 3, 3, 3)
    y_conv = F.conv2d(x, w, padding=1)                                 # (64, 32, 32, 32)
    cols = F.unfold(x, 3, padding=1)                                   # (64, 27, 1024): 칸마다 3×3×3 조각을 한 줄로
    y_mm = (w.view(32, -1) @ cols).view(64, 32, 32, 32)
    s_conv = timeit(lambda: F.conv2d(x, w, padding=1), reps=20)
    s_mm = timeit(lambda: (w.view(32, -1) @ F.unfold(x, 3, padding=1)).view(64, 32, 32, 32), reps=20)
    # EP.02 CNN이 사진 한 장에 하는 곱셈-덧셈 수 (층 모양으로 셈)
    net = SmallCNN().eval()
    per = []

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            per.append(("conv", mod.in_channels, mod.out_channels, out.shape[-1], mod.out_channels * mod.in_channels * 9 * out.shape[-2] * out.shape[-1]))
        elif isinstance(mod, nn.Linear):
            per.append(("fc", mod.in_features, mod.out_features, 1, mod.in_features * mod.out_features))
    hs = [mm.register_forward_hook(hook) for mm in net.modules() if isinstance(mm, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        net(x[:1])
    for h in hs:
        h.remove()
    tot = sum(p[-1] for p in per)
    xs = torch.from_numpy(cte).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        s_net = timeit(lambda: [net(xs[i:i + 500]) for i in range(0, len(xs), 500)], reps=3)
    R["T7"] = {
        "x_shape": list(x.shape), "w_shape": list(w.shape), "cols_shape": list(cols.shape), "out_shape": list(y_conv.shape),
        "max_abs_diff": float((y_conv - y_mm).abs().max()), "conv_s": s_conv, "unfold_matmul_s": s_mm,
        "cols_vs_input_numbers": cols.numel() / x.numel(),
        "cnn_layers": [list(p) for p in per], "cnn_macs_per_image": tot,
        "cnn_conv_share": sum(p[-1] for p in per if p[0] == "conv") / tot,
        "cnn_params": sum(p.numel() for p in net.parameters()),
        "cnn_10000_forward_s": s_net, "cnn_10000_macs": tot * len(xs),
    }
    log(" ", R["T7"])


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(4)
    env()
    mtr, ytr, mte, yte, ctr, cytr, cte, cyte = load()
    t1(mtr, mte, ctr, cte)
    t2(ctr)
    m, xte, pred = t3(mtr, ytr, mte, yte)
    t4()
    t5()
    t6(ctr, pred, yte)
    t7(cte)
    R["total_s"] = time.time() - t0
    OUT.mkdir(exist_ok=True)
    p = OUT / ("results_quick.json" if QUICK else "results.json")
    p.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("saved", p, f"{R['total_s']:.0f}s")
