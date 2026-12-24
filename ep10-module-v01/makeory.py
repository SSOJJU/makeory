"""makeory v0.1 — 시즌 1(EP.03~09)에서 하나씩 만든 부품을 모은 학습 모듈. 넘파이만 씀 (파이토치 없음).

    import makeory as mk
    rng = np.random.default_rng(0)
    net = mk.Net(mk.Linear(784, 256, rng), mk.BatchNorm(256), mk.ReLU(), mk.Dropout(0.1, rng), mk.Linear(256, 10, rng))
    opt = mk.Adam(net.params(), lr=1e-3)
    mk.fit(net, opt, xtr, ytr, xval, yval, rng, epochs=30, aug=mk.shift, patience=5)
    mk.accuracy(net, xte, yte)

부품마다 forward(앞으로)와 backward(거꾸로)를 손으로 짰음. 자동 미분은 없음 (v0.1).
"""
import numpy as np


class P:
    """파라미터 하나: 값 v와 기울기 g를 한 쌍으로."""
    def __init__(self, v):
        self.v, self.g = v, np.zeros_like(v)


class Linear:                                                    # 3편 행렬곱 · 6편 시작값
    def __init__(self, n_in, n_out, rng, init="he", dtype=np.float32):
        if init == "he":
            W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))  # He: 표준편차 √(2/n)
            b = np.zeros(n_out)
        else:                                                    # "torch": 파이토치 기본값과 같은 분포 U(-1/√n, 1/√n)
            k = 1 / np.sqrt(n_in)
            W, b = rng.uniform(-k, k, (n_in, n_out)), rng.uniform(-k, k, n_out)
        self.W, self.b = P(W.astype(dtype)), P(b.astype(dtype))

    def forward(self, x, train):
        self.x = x
        return x @ self.W.v + self.b.v

    def backward(self, g):                                       # 5편 역전파
        self.W.g, self.b.g = self.x.T @ g, g.sum(0)
        return g @ self.W.v.T

    def params(self):
        return [self.W, self.b]


class ReLU:                                                      # 6편
    def forward(self, x, train):
        self.on = x > 0
        return x * self.on

    def backward(self, g):
        return g * self.on

    def params(self):
        return []


class BatchNorm:                                                 # 9편 배치 정규화
    def __init__(self, n, momentum=0.1, eps=1e-5, dtype=np.float32):
        self.gamma, self.beta = P(np.ones(n, dtype)), P(np.zeros(n, dtype))
        self.mean, self.var = np.zeros(n, dtype), np.ones(n, dtype)   # 이동 평균 (시험 때 씀)
        self.m, self.eps = momentum, eps

    def forward(self, x, train):
        if train:
            mu, var = x.mean(0), x.var(0)
            self.mean += self.m * (mu - self.mean)
            self.var += self.m * (var * len(x) / (len(x) - 1) - self.var)
        else:
            mu, var = self.mean, self.var
        self.s = 1 / np.sqrt(var + self.eps)
        self.xh = (x - mu) * self.s                              # 평균 0 · 크기 1
        return self.gamma.v * self.xh + self.beta.v              # 배율 γ · 이동 β

    def backward(self, g):
        self.gamma.g, self.beta.g = (g * self.xh).sum(0), g.sum(0)
        d = g * self.gamma.v
        return self.s * (d - d.mean(0) - self.xh * (d * self.xh).mean(0))

    def params(self):
        return [self.gamma, self.beta]


class Dropout:                                                   # 8편 드롭아웃
    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def forward(self, x, train):
        if not train or self.p == 0:
            self.keep = 1
            return x
        self.keep = ((self.rng.random(x.shape) >= self.p) / (1 - self.p)).astype(x.dtype)
        return x * self.keep

    def backward(self, g):
        return g * self.keep

    def params(self):
        return []


class Net:
    def __init__(self, *layers):
        self.layers, self.training = layers, True

    def __call__(self, x):
        for l in self.layers:
            x = l.forward(x, self.training)
        return x

    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def train(self):
        self.training = True

    def eval(self):                                              # 8 · 9편: 시험 땐 꼭
        self.training = False

    def state(self):
        return [a.copy() for l in self.layers for a in [p.v for p in l.params()] + ([l.mean, l.var] if isinstance(l, BatchNorm) else [])]

    def load(self, s):
        it = iter(s)
        for l in self.layers:
            for a in [p.v for p in l.params()] + ([l.mean, l.var] if isinstance(l, BatchNorm) else []):
                a[...] = next(it)


def cross_entropy(z, y):                                         # 4편 벌점 · 5편 첫 기울기
    z = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    loss = (lse - z[np.arange(len(y)), y]).mean()
    g = np.exp(z - lse[:, None])
    g[np.arange(len(y)), y] -= 1
    return loss, g / len(y)


class SGD:                                                       # 4편 경사 하강 · 7편 모멘텀
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.ps, self.lr, self.mom, self.wd = params, lr, momentum, weight_decay
        self.v = [np.zeros_like(p.v) for p in params]

    def step(self):
        for p, v in zip(self.ps, self.v):
            g = p.g + self.wd * p.v                              # 8편 L2
            v *= self.mom
            v += g
            p.v -= self.lr * v


class Adam:                                                      # 7편 Adam
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.ps, self.lr, (self.b1, self.b2), self.eps, self.wd = params, lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p.v) for p in params]
        self.s = [np.zeros_like(p.v) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, s in zip(self.ps, self.m, self.s):
            g = p.g + self.wd * p.v
            m += (1 - self.b1) * (g - m)                         # 기울기 평균 (모멘텀)
            s += (1 - self.b2) * (g * g - s)                     # 기울기 제곱 평균 (RMSprop)
            mh, sh = m / (1 - self.b1 ** self.t), s / (1 - self.b2 ** self.t)
            p.v -= self.lr * mh / (np.sqrt(sh) + self.eps)


def shift(x, rng, k=2):                                          # 8편 사진 ±2칸 밀기
    n, c = len(x), x.shape[1] // 784
    img = np.pad(x.reshape(n, c, 28, 28), ((0, 0), (0, 0), (k, k), (k, k)))
    dy, dx = rng.integers(0, 2 * k + 1, (2, n))
    r = np.arange(28)
    out = img[np.arange(n)[:, None, None, None], np.arange(c)[None, :, None, None],
              (dy[:, None] + r)[:, None, :, None], (dx[:, None] + r)[:, None, None, :]]
    return out.reshape(n, -1)


def accuracy(net, x, y, batch=1000):
    net.eval()
    return float(np.mean(np.concatenate([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)]) == y))


def fit(net, opt, xtr, ytr, xval, yval, rng, epochs=30, batch=128, aug=None, patience=None, log=None):
    """섞어서 batch장씩 학습 → 에폭마다 검증 정확도 → 제일 좋았던 때로 되돌림 (8편 조기 종료)."""
    best, bad, keep, hist = -1.0, 0, None, []
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(xtr))
        for i in range(0, len(xtr), batch):
            idx = order[i:i + batch]
            xb = aug(xtr[idx], rng) if aug else xtr[idx]
            loss, g = cross_entropy(net(xb), ytr[idx])
            net.backward(g)
            opt.step()
        a = accuracy(net, xval, yval)
        hist.append(a)
        if log:
            log(ep, round(float(loss), 4), a)
        if a > best:
            best, bad, keep = a, 0, net.state()
        else:
            bad += 1
            if patience and bad >= patience:
                break
    net.load(keep)
    return hist
