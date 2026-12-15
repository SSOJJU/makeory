"""EP.01 심화: 로지스틱 회귀(소프트맥스 회귀)를 수식 → NumPy 코드 → scikit-learn 결과로 잇는다.

1. 수식 확인: 손실 L = -log p_y 의 기울기 ∂L/∂W = x (p - onehot(y)) 를 수치 미분과 비교 (기울기 검사)
2. NumPy로 직접 구현: 미니배치 경사하강법, 규제 없음 → 시험 정확도·손실 곡선
3. scikit-learn(three_ways.py에서 검증으로 고른 C) 모델로 시험용 첫 장('7')의 점수 z, 확률 p, 픽셀별 기여 w·x 를 기록

python3 logreg_math.py   # 약 1분, out/logreg_math.json · logreg_math_arrays.npz
"""
import json
import time
from pathlib import Path

import numpy as np
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

HERE = Path(__file__).resolve().parent
OUT, DATA = HERE / "out", HERE / "data"


def softmax(z):
    z = z - z.max(1, keepdims=True)  # 지수가 넘치지 않게 (결과는 같음)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def loss_grad(W, b, X, y):
    """평균 교차 엔트로피와 기울기. X: (n,784), W: (784,10), b: (10,)"""
    P = softmax(X @ W + b)
    n = len(y)
    loss = -np.log(P[np.arange(n), y] + 1e-12).mean()
    G = P.copy()
    G[np.arange(n), y] -= 1          # p - onehot(y): '틀린 만큼'
    return loss, X.T @ G / n, G.mean(0)


def main():
    tr = torchvision.datasets.MNIST(DATA, train=True)
    te = torchvision.datasets.MNIST(DATA, train=False)
    Xtr = tr.data.numpy().reshape(-1, 784).astype(np.float64) / 255
    Xte = te.data.numpy().reshape(-1, 784).astype(np.float64) / 255
    ytr, yte = tr.targets.numpy(), te.targets.numpy()
    R = {}

    # 1. 기울기 검사: 작은 무작위 W에서 해석적 기울기 vs 중앙 차분
    rng = np.random.default_rng(0)
    W0, b0 = rng.normal(0, 0.01, (784, 10)), np.zeros(10)
    Xs, ys = Xtr[:64], ytr[:64]
    _, G, _ = loss_grad(W0, b0, Xs, ys)
    errs = []
    for _ in range(20):
        i, k = rng.integers(784), rng.integers(10)
        if Xs[:, i].sum() == 0:
            continue
        h = 1e-5
        Wp, Wm = W0.copy(), W0.copy()
        Wp[i, k] += h
        Wm[i, k] -= h
        num = (loss_grad(Wp, b0, Xs, ys)[0] - loss_grad(Wm, b0, Xs, ys)[0]) / (2 * h)
        errs.append(abs(num - G[i, k]) / max(1e-12, abs(num) + abs(G[i, k])))
    R["grad_check"] = {"checked": len(errs), "max_rel_err": float(max(errs))}
    print("gradient check", R["grad_check"], flush=True)

    # 2. NumPy 미니배치 경사하강법
    W, b = np.zeros((784, 10)), np.zeros(10)
    lr, bs, epochs = 0.5, 128, 5
    curve, accs, t0 = [], [], time.perf_counter()
    first_loss = loss_grad(W, b, Xtr[:1000], ytr[:1000])[0]  # W=0이면 모든 확률 0.1 → -log 0.1
    step = 0
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            loss, gW, gb = loss_grad(W, b, Xtr[idx], ytr[idx])
            W -= lr * gW
            b -= lr * gb
            if step % 50 == 0:
                curve.append([step, float(loss)])
            step += 1
        acc = float(((Xte @ W + b).argmax(1) == yte).mean())
        accs.append(acc)
        print(f"  numpy epoch{ep + 1} acc={acc:.4f}", flush=True)
    R["numpy_sgd"] = {"lr": lr, "batch": bs, "epochs": epochs, "steps": step, "regularization": None,
                      "initial_loss": float(first_loss), "test_acc_per_epoch": accs, "test_acc": accs[-1],
                      "train_s": time.perf_counter() - t0, "loss_curve_every50": curve,
                      "test_logloss": float(log_loss(yte, softmax(Xte @ W + b), labels=list(range(10))))}

    # 3. scikit-learn 모델로 한 장 해부
    C = json.loads((OUT / "results.json").read_text())["B1_logreg_pixels"]["C"]
    m = LogisticRegression(C=C, max_iter=300).fit(Xtr, ytr)
    x = Xte[0]
    z = m.decision_function(x[None])[0]
    p = m.predict_proba(x[None])[0]
    k = int(yte[0])
    contrib = (m.coef_[k] * x).reshape(28, 28)
    R["sklearn_one_sample"] = {"C": C, "label": k, "z": z.tolist(), "p": p.tolist(), "pred": int(p.argmax()),
                               "bias_k": float(m.intercept_[k]), "sum_wx_k": float(contrib.sum()),
                               "loss_this_sample": float(-np.log(p[k]))}
    R["sklearn_logloss"] = {"train": float(log_loss(ytr, m.predict_proba(Xtr))),
                            "test": float(log_loss(yte, m.predict_proba(Xte))),
                            "test_acc": float((m.predict(Xte) == yte).mean())}
    print("sklearn sample", {k2: v for k2, v in R["sklearn_one_sample"].items() if k2 not in ("z", "p")},
          "p_max", float(p.max()), flush=True)
    print("sklearn logloss", R["sklearn_logloss"], flush=True)
    (OUT / "logreg_math.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    np.savez_compressed(OUT / "logreg_math_arrays.npz", numpy_W=W.T.reshape(10, 28, 28).astype(np.float32),
                        contrib_k=contrib.astype(np.float32), sample=x.reshape(28, 28).astype(np.float32))
    print("saved", OUT / "logreg_math.json")


if __name__ == "__main__":
    main()
