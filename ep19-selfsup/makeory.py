"""makeory v0.10 — 시즌 1(EP.03~09)에서 하나씩 만든 부품을 모은 학습 모듈(v0.1, EP.10) + 합성곱 층 (v0.2, EP.11) + 전역 평균 풀링 (v0.3, EP.12) + 지름길 (v0.4, EP.13) + 계산량 세기 · 사진 크기 바꾸기 (v0.5, EP.14) + 깊이별 합성곱 (v0.6, EP.15) + 채널 점수 (v0.7, EP.16) + 데이터 증강 (v0.8, EP.17) + 어텐션 (v0.9, EP.18) + 자기 지도 학습 (v0.10, EP.19). 넘파이만 씀 (파이토치 없음).

    import makeory as mk
    rng = np.random.default_rng(0)
    net = mk.Net(mk.Reshape((1, 28, 28)), mk.Conv2d(1, 8, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(),
                 mk.Conv2d(8, 16, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(), mk.Reshape((-1,)), mk.Linear(784, 10, rng))
    opt = mk.Adam(net.params(), lr=1e-3)
    mk.fit(net, opt, xtr, ytr, xval, yval, rng, epochs=30, aug=mk.shift, patience=5)
    mk.accuracy(net, xte, yte)

부품마다 forward(앞으로)와 backward(거꾸로)를 손으로 짰음. 자동 미분은 없음.
v0.2에서 더한 것: Conv2d(합성곱, im2col → 행렬곱 한 번) · MaxPool2d(2×2 최댓값) · Reshape(한 줄 ↔ 사진 모양).
v0.3에서 더한 것: GlobalAvgPool(지도마다 평균 하나) · MaxPool2d가 홀수 칸도 받음(마지막 줄 버림).
v0.4에서 더한 것: BatchNorm2d(채널마다 배치 정규화) · Residual(지름길: 출력 = 입력 + 안쪽 층들의 출력) · Net.state/load가 Residual 안쪽까지 봄.
v0.5에서 더한 것: macs(사진 한 장에 곱하고 더하기를 몇 번 하나 세기) · resize(사진 크기 바꾸기: 겹치는 넓이만큼 평균).
v0.6에서 더한 것: DepthwiseConv2d(깊이별 합성곱: 채널마다 자기 필터 하나만) · macs가 깊이별 합성곱도 셈. 1×1 합성곱은 원래 Conv2d(k=1) 그대로.
v0.7에서 더한 것: Sigmoid · SE(채널마다 점수: 짜기 → 들뜨기 → 곱하기, 사진마다 점수가 다름) · ChannelScore(비교용: 채널마다 점수 하나, 모든 사진에 같음) · flat이 SE 안쪽까지 봄.
v0.8에서 더한 것: affine(돌리기 · 키우기 · 밀기를 한 번에, 거꾸로 따라가서 이웃 4칸 섞기) · cutout(네모 하나 지우기) · hflip(좌우 뒤집기) · dihedral(90° 돌리기 × 뒤집기 8가지) — 모두 (사진 수, c × R × R) 한 줄 모양 그대로 받고 돌려줌, 크기 R은 알아서 셈.
v0.9에서 더한 것: Patchify(사진을 p×p 조각 N개로 → (사진 수, N, c·p·p)) · PosEmbed(조각 자리마다 배우는 벡터를 더함) · LayerNorm(조각 하나의 특징들로 평균 · 분산) ·
    Attention(멀티헤드 셀프 어텐션: 조각마다 질문 q · 열쇠 k · 내용 v → 점수 softmax(q·k/√d) 만큼 v를 섞음, Vaswani et al. 2017) · TokenMean(조각 평균) ·
    Linear가 (사진 수, 조각 수, 특징) 모양도 받음 · macs가 조각 수와 어텐션 점수 계산도 셈.
v0.10에서 더한 것: rotate4(사진마다 0 · 90 · 180 · 270도 중 하나로 돌리고, 돌린 횟수를 '공짜 정답'으로 돌려줌, Gidaris et al. 2018) · nt_xent(같은 사진에서 나온 짝끼리 가깝게 · 나머지는 멀게, Chen et al. 2020 SimCLR의 벌점).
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

    def backward(self, g):                                       # 5편 역전파 (18편: 조각 모양 (사진, 조각, 특징)이면 사진 × 조각을 한 줄로 펴서)
        x2, g2 = self.x.reshape(-1, self.x.shape[-1]), g.reshape(-1, g.shape[-1])
        self.W.g, self.b.g = x2.T @ g2, g2.sum(0)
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


class BatchNorm2d(BatchNorm):                                    # 13편: 합성곱 지도용 — 채널마다 (사진 수 × 세로 × 가로) 칸 전체로 평균 · 분산
    def forward(self, x, train):
        n, c, h, w = x.shape
        y = super().forward(x.transpose(0, 2, 3, 1).reshape(-1, c), train)
        return y.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def backward(self, g):
        n, c, h, w = g.shape
        d = super().backward(g.transpose(0, 2, 3, 1).reshape(-1, c))
        return d.reshape(n, h, w, c).transpose(0, 3, 1, 2)


class Residual:                                                  # 13편 지름길: 출력 = 입력 + F(입력)  (He et al. 2016)
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x, train):
        y = x
        for l in self.layers:
            y = l.forward(y, train)
        return x + y                                             # 안쪽이 0을 내면 그대로 통과 (항등)

    def backward(self, g):
        d = g
        for l in reversed(self.layers):
            d = l.backward(d)
        return g + d                                             # 기울기도 지름길로 그대로 한 줄 더

    def params(self):
        return [p for l in self.layers for p in l.params()]


class Sigmoid:                                                   # 16편: 0~1 사이 점수로 (4편 로지스틱과 같은 함수)
    def forward(self, x, train):
        self.y = 1 / (1 + np.exp(-x))
        return self.y

    def backward(self, g):
        return g * self.y * (1 - self.y)

    def params(self):
        return []


class SE:                                                        # 16편 채널마다 점수 (Hu et al. 2018, Squeeze-and-Excitation)
    """짜기(squeeze): 지도마다 평균 하나 → 들뜨기(excitation): 선형(C → C/r) → ReLU → 선형(C/r → C) → 시그모이드 = 채널 점수 0~1
    → 채널마다 점수를 곱함. 점수는 사진마다 다름 (그 사진의 평균들로 계산하니까)."""
    def __init__(self, c, r, rng, dtype=np.float32):
        self.layers = [GlobalAvgPool(), Linear(c, c // r, rng, init="torch", dtype=dtype), ReLU(),
                       Linear(c // r, c, rng, init="torch", dtype=dtype), Sigmoid()]
        self.hook = None                                         # 분석용: 점수를 바꿔 끼우는 함수 (점수 → 점수). 학습엔 안 씀

    def forward(self, x, train):
        s = x
        for l in self.layers:
            s = l.forward(s, train)                              # s: (사진 수, 채널) 점수
        if self.hook is not None:
            s = self.hook(s)
        self.x, self.s = x, s
        return x * s[:, :, None, None]

    def backward(self, g):
        ds = (g * self.x).sum((2, 3))                            # 점수 쪽 기울기: 그 채널 지도와 기울기를 곱해 칸 전체 합
        for l in reversed(self.layers):
            ds = l.backward(ds)                                  # 들뜨기 · 짜기를 거꾸로 → 입력 칸마다 나눠 줌
        return g * self.s[:, :, None, None] + ds                 # 곱하기로 가는 길 + 점수를 거쳐 가는 길

    def params(self):
        return [p for l in self.layers for p in l.params()]


class ChannelScore:                                              # 16편 비교용: 채널마다 점수 하나만 배움 (모든 사진에 같은 점수)
    def __init__(self, c, dtype=np.float32):
        self.w = P(np.zeros(c, dtype))                           # 시그모이드(0) = 0.5에서 시작 (SE 처음 점수와 비슷하게)

    def forward(self, x, train):
        self.x, self.s = x, 1 / (1 + np.exp(-self.w.v))
        return x * self.s[None, :, None, None]

    def backward(self, g):
        self.w.g = (g * self.x).sum((0, 2, 3)) * self.s * (1 - self.s)
        return g * self.s[None, :, None, None]

    def params(self):
        return [self.w]


class Patchify:                                                  # 18편: 사진 → 조각 N개 (Dosovitskiy et al. 2020, ViT의 '16×16 단어')
    """(사진 수, c × R × R) → (사진 수, N, c·p·p). 조각 순서는 왼쪽 위부터 가로로 (행 우선). 자리 정보는 여기서 사라짐 → PosEmbed가 다시 넣음."""
    def __init__(self, p, c=1):
        self.p, self.c = p, c

    def forward(self, x, train):
        n, R = len(x), int(round((x.shape[1] // self.c) ** 0.5))
        k = R // self.p
        self.shape = (n, self.c, R, R)
        return x.reshape(n, self.c, k, self.p, k, self.p).transpose(0, 2, 4, 1, 3, 5).reshape(n, k * k, self.c * self.p * self.p)

    def backward(self, g):
        n, c, R, _ = self.shape
        k = R // self.p
        return g.reshape(n, k, k, c, self.p, self.p).transpose(0, 3, 1, 4, 2, 5).reshape(n, -1)

    def params(self):
        return []


class PosEmbed:                                                  # 18편: 조각 자리마다 배우는 벡터 하나 (빼면 조각 순서를 모름)
    def __init__(self, N, d, rng, dtype=np.float32):
        self.E = P((rng.normal(0, 0.02, (N, d))).astype(dtype))

    def forward(self, x, train):
        return x + self.E.v

    def backward(self, g):
        self.E.g = g.sum(0)
        return g

    def params(self):
        return [self.E]


class LayerNorm:                                                 # 18편 층 정규화: 조각 하나의 특징 d개로 평균 0 · 분산 1 (Ba et al. 2016) — 배치와 무관
    def __init__(self, d, eps=1e-5, dtype=np.float32):
        self.gamma, self.beta, self.eps = P(np.ones(d, dtype)), P(np.zeros(d, dtype)), eps

    def forward(self, x, train):
        mu = x.mean(-1, keepdims=True)
        self.xc = x - mu
        self.inv = 1 / np.sqrt((self.xc ** 2).mean(-1, keepdims=True) + self.eps)
        self.xh = self.xc * self.inv
        return self.xh * self.gamma.v + self.beta.v

    def backward(self, g):
        d = g.shape[-1]
        self.gamma.g = (g * self.xh).reshape(-1, d).sum(0)
        self.beta.g = g.reshape(-1, d).sum(0)
        gx = g * self.gamma.v
        return self.inv * (gx - gx.mean(-1, keepdims=True) - self.xh * (gx * self.xh).mean(-1, keepdims=True))

    def params(self):
        return [self.gamma, self.beta]


class Attention:                                                 # 18편 멀티헤드 셀프 어텐션 (Vaswani et al. 2017)
    """조각마다 q(질문) · k(열쇠) · v(내용)를 만들고, 조각 i가 조각 j를 보는 점수 = softmax_j(q_i · k_j / √dh).
    출력 i = Σ_j 점수 × v_j. 머리 h개가 따로 점수를 내고 이어 붙인 뒤 선형 층 하나. 점수표(self.A: 사진, 머리, N, N)는 들여다보기용으로 남김."""
    def __init__(self, d, h, rng, dtype=np.float32):
        assert d % h == 0
        self.h, self.dh = h, d // h
        self.qkv, self.out = Linear(d, 3 * d, rng, init="torch", dtype=dtype), Linear(d, d, rng, init="torch", dtype=dtype)

    def forward(self, x, train):
        n, N, d = x.shape
        qkv = self.qkv.forward(x, train).reshape(n, N, 3, self.h, self.dh).transpose(2, 0, 3, 1, 4)   # (3, 사진, 머리, N, dh)
        self.q, self.k, self.v = qkv[0], qkv[1], qkv[2]
        s = self.q @ self.k.transpose(0, 1, 3, 2) / np.sqrt(self.dh)                               # (사진, 머리, N, N)
        s = np.exp(s - s.max(-1, keepdims=True))
        self.A = s / s.sum(-1, keepdims=True)
        o = (self.A @ self.v).transpose(0, 2, 1, 3).reshape(n, N, d)                               # 머리들을 이어 붙임
        return self.out.forward(o, train)

    def backward(self, g):
        n, N, d = g.shape
        go = self.out.backward(g).reshape(n, N, self.h, self.dh).transpose(0, 2, 1, 3)             # (사진, 머리, N, dh)
        gA = go @ self.v.transpose(0, 1, 3, 2)
        gv = self.A.transpose(0, 1, 3, 2) @ go
        gs = self.A * (gA - (gA * self.A).sum(-1, keepdims=True)) / np.sqrt(self.dh)               # softmax 거꾸로
        gq, gk = gs @ self.k, gs.transpose(0, 1, 3, 2) @ self.q
        gqkv = np.stack([gq, gk, gv]).transpose(1, 3, 0, 2, 4).reshape(n, N, 3 * d)
        return self.qkv.backward(gqkv)

    def params(self):
        return self.qkv.params() + self.out.params()


class TokenMean:                                                 # 18편: 조각 N개의 평균 하나 (12편 전역 평균 풀링의 조각판)
    def forward(self, x, train):
        self.N = x.shape[1]
        return x.mean(1)

    def backward(self, g):
        return np.repeat(g[:, None, :] / self.N, self.N, axis=1)

    def params(self):
        return []


def flat(layers):
    """Residual · SE 안쪽까지 펼친 층 목록 (state · load · macs용)."""
    return [q for l in layers for q in ([l] if not isinstance(l, (Residual, SE)) else flat(l.layers))]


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


class Conv2d:                                                    # 11편 합성곱: 작은 필터를 사진 위로 밀며 곱해서 더하기
    def __init__(self, c_in, c_out, k, rng, pad=0, init="he", dtype=np.float32):
        n = c_in * k * k                                         # 필터 하나가 보는 칸 수
        if init == "he":
            W, b = rng.normal(0, np.sqrt(2 / n), (c_out, c_in, k, k)), np.zeros(c_out)
        else:                                                    # "torch": 파이토치 기본값과 같은 분포 U(-1/√n, 1/√n)
            W, b = rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (c_out, c_in, k, k)), rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), c_out)
        self.W, self.b = P(W.astype(dtype)), P(b.astype(dtype))
        self.k, self.pad = k, pad

    def forward(self, x, train):                                 # x: (사진 수, 채널, 세로, 가로)
        p, k = self.pad, self.k
        self.shape = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))   # (N, C, 세로, 가로, k, k)
        N, C, Ho, Wo = win.shape[:4]
        self.cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * Ho * Wo, C * k * k)   # im2col: 필터 자리마다 한 줄
        out = self.cols @ self.W.v.reshape(len(self.W.v), -1).T + self.b.v        # 3편 행렬곱 한 번
        return out.reshape(N, Ho, Wo, -1).transpose(0, 3, 1, 2)

    def backward(self, g):
        N, C, H, W = self.shape
        p, k, F = self.pad, self.k, len(self.W.v)
        gf = g.transpose(0, 2, 3, 1).reshape(-1, F)
        self.W.g, self.b.g = (gf.T @ self.cols).reshape(self.W.v.shape), gf.sum(0)
        Ho, Wo = g.shape[2:]
        d = np.ascontiguousarray((gf @ self.W.v.reshape(F, -1)).reshape(N, Ho, Wo, C, k, k).transpose(4, 5, 0, 3, 1, 2))
        dx = np.zeros((N, C, H + 2 * p, W + 2 * p), g.dtype)
        for i in range(k):                                       # col2im: 필터 칸마다 제자리에 되돌려 더하기
            for j in range(k):
                dx[:, :, i:i + Ho, j:j + Wo] += d[i, j]
        return dx[:, :, p:p + H, p:p + W]

    def params(self):
        return [self.W, self.b]


class DepthwiseConv2d:                                           # 15편 깊이별 합성곱: 채널마다 k×k 필터 하나씩, 채널끼리는 안 섞음
    def __init__(self, c, k, rng, pad=0, init="he", dtype=np.float32):
        n = k * k                                                # 필터 하나가 보는 칸 수 (자기 채널 하나만)
        if init == "he":
            W, b = rng.normal(0, np.sqrt(2 / n), (c, k, k)), np.zeros(c)
        else:                                                    # "torch": 파이토치 Conv2d(groups=c) 기본값과 같은 분포
            W, b = rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (c, k, k)), rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), c)
        self.W, self.b = P(W.astype(dtype)), P(b.astype(dtype))
        self.k, self.pad = k, pad

    def forward(self, x, train):                                 # x: (사진 수, 채널, 세로, 가로)
        p, k = self.pad, self.k
        self.shape = x.shape
        self.xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        Ho, Wo = x.shape[2] + 2 * p - k + 1, x.shape[3] + 2 * p - k + 1
        out = np.zeros((x.shape[0], x.shape[1], Ho, Wo), x.dtype)
        for i in range(k):                                       # 필터 칸 k×k개마다: 그만큼 밀린 사진 × 그 칸의 값 (채널마다 따로)
            for j in range(k):
                out += self.xp[:, :, i:i + Ho, j:j + Wo] * self.W.v[None, :, i, j, None, None]
        return out + self.b.v[None, :, None, None]

    def backward(self, g):
        N, C, H, W = self.shape
        p, k = self.pad, self.k
        Ho, Wo = g.shape[2:]
        self.W.g = np.zeros_like(self.W.v)
        dx = np.zeros_like(self.xp)
        for i in range(k):
            for j in range(k):
                self.W.g[:, i, j] = np.einsum("nchw,nchw->c", g, self.xp[:, :, i:i + Ho, j:j + Wo])
                dx[:, :, i:i + Ho, j:j + Wo] += g * self.W.v[None, :, i, j, None, None]
        self.b.g = g.sum((0, 2, 3))
        return dx[:, :, p:p + H, p:p + W]

    def params(self):
        return [self.W, self.b]


class MaxPool2d:                                                 # 11편 풀링: 2×2 중 제일 큰 값만
    def forward(self, x, train):
        self.shape = x.shape
        H, W = x.shape[2] // 2 * 2, x.shape[3] // 2 * 2          # 12편: 칸 수가 홀수면 마지막 줄은 버림 (파이토치와 같음)
        q = [x[:, :, i:H:2, j:W:2] for i in (0, 1) for j in (0, 1)]   # 2×2 칸의 왼위 · 오위 · 왼아래 · 오아래
        out = np.maximum(np.maximum(q[0], q[1]), np.maximum(q[2], q[3]))
        self.m, left = [], np.ones(out.shape, bool)
        for a in q:                                              # 제일 큰 칸 (같으면 앞 칸)
            hit = left & (a == out)
            self.m.append(hit)
            left &= ~hit
        return out

    def backward(self, g):
        d = np.zeros(self.shape, g.dtype)
        H, W = self.shape[2] // 2 * 2, self.shape[3] // 2 * 2
        for (i, j), m in zip(((0, 0), (0, 1), (1, 0), (1, 1)), self.m):
            d[:, :, i:H:2, j:W:2] = g * m                        # 기울기는 제일 컸던 칸으로만 (버린 줄은 0)
        return d

    def params(self):
        return []


class GlobalAvgPool:                                             # 12편 전역 평균 풀링: 지도마다 칸 전체의 평균 하나 (자리는 버림)
    def forward(self, x, train):
        self.shape = x.shape
        return x.mean((2, 3))

    def backward(self, g):
        N, C, H, W = self.shape
        return np.broadcast_to(g[:, :, None, None] / (H * W), self.shape).copy()   # 모든 칸에 똑같이 나눠 줌

    def params(self):
        return []


class Reshape:                                                   # 한 줄(784) ↔ 사진 모양(1, 28, 28)
    def __init__(self, shape):
        self.to = shape

    def forward(self, x, train):
        self.shape = x.shape
        return x.reshape(len(x), *self.to)

    def backward(self, g):
        return g.reshape(self.shape)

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
        return [a.copy() for l in flat(self.layers) for a in [p.v for p in l.params()] + ([l.mean, l.var] if isinstance(l, BatchNorm) else [])]

    def load(self, s):
        it = iter(s)
        for l in flat(self.layers):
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


def _img(x, c):
    R = int(round((x.shape[1] // c) ** 0.5))
    return x.reshape(len(x), c, R, R), R


def affine(x, rng, rot=0.0, scale=(1.0, 1.0), move=0, c=1):      # 17편 돌리기 · 키우기 · 밀기 한 번에
    """사진마다 각도(±rot도) · 배율(scale 사이) · 밀기(±move칸, 정수)를 무작위로 골라 변환.
    새 사진의 칸마다 '원래 사진 어디서 왔나'를 거꾸로 계산하고, 그 자리 이웃 4칸을 거리만큼 섞음 (양선형 보간). 밖은 0."""
    img, R = _img(x, c)
    n = len(x)
    a = np.deg2rad(rng.uniform(-rot, rot, n)) if rot else np.zeros(n)
    s = rng.uniform(scale[0], scale[1], n) if scale[0] != scale[1] else np.full(n, float(scale[0]))
    t = rng.integers(-move, move + 1, (2, n)) if move else np.zeros((2, n), int)
    m = (R - 1) / 2
    yy, xx = np.meshgrid(np.arange(R, dtype=np.float64), np.arange(R, dtype=np.float64), indexing="ij")
    py, px = yy[None] - m - t[0][:, None, None], xx[None] - m - t[1][:, None, None]
    co, si, s = np.cos(a)[:, None, None], np.sin(a)[:, None, None], s[:, None, None]
    sy = np.clip((co * py + si * px) / s + m, -1.5, R + 0.5)       # 거꾸로 돌리고 줄이면 원래 자리
    sx = np.clip((-si * py + co * px) / s + m, -1.5, R + 0.5)
    y0, x0 = np.floor(sy).astype(int), np.floor(sx).astype(int)
    wy, wx = (sy - y0)[:, None], (sx - x0)[:, None]
    p = np.pad(img, ((0, 0), (0, 0), (2, 2), (2, 2)))             # 밖은 0 (테두리 2칸)
    N, C = np.arange(n)[:, None, None, None], np.arange(c)[None, :, None, None]
    g = lambda yi, xi: p[N, C, (yi + 2)[:, None], (xi + 2)[:, None]]
    out = (g(y0, x0) * (1 - wy) * (1 - wx) + g(y0, x0 + 1) * (1 - wy) * wx
           + g(y0 + 1, x0) * wy * (1 - wx) + g(y0 + 1, x0 + 1) * wy * wx)
    return out.reshape(n, -1).astype(x.dtype)


def cutout(x, rng, size, c=1):                                   # 17편 네모 하나 지우기 (DeVries & Taylor 2017)
    """사진마다 가운데 점을 사진 안 아무 데나 고르고, 한 변 size인 네모를 0으로 (네모가 사진 밖으로 삐져나가도 됨)."""
    img, R = _img(x, c)
    n = len(x)
    cy, cx = rng.integers(0, R, (2, n))
    r = np.arange(R)
    my = (r[None] >= (cy - size // 2)[:, None]) & (r[None] < (cy - size // 2 + size)[:, None])
    mx = (r[None] >= (cx - size // 2)[:, None]) & (r[None] < (cx - size // 2 + size)[:, None])
    keep = ~(my[:, :, None] & mx[:, None, :])
    return (img * keep[:, None]).reshape(n, -1)


def hflip(x, rng, c=1):                                          # 17편 좌우 뒤집기 (반반 확률)
    img, R = _img(x, c)
    f = rng.random(len(x)) < 0.5
    out = img.copy()
    out[f] = img[f][..., ::-1]
    return out.reshape(len(x), -1)


def dihedral(x, rng, c=1):                                       # 17편 90° 돌리기 4가지 × 뒤집기 2가지 = 8가지 중 하나
    img, R = _img(x, c)
    k, f = rng.integers(0, 4, len(x)), rng.integers(0, 2, len(x))
    out = np.empty_like(img)
    for kk in range(4):
        for ff in range(2):
            m = (k == kk) & (f == ff)
            if m.any():
                v = np.rot90(img[m], kk, axes=(2, 3))
                out[m] = v[..., ::-1] if ff else v
    return out.reshape(len(x), -1)


def rotate4(x, rng, c=1):                                        # 19편 공짜 정답 1: 몇 번 돌렸게? (Gidaris et al. 2018)
    """사진마다 90도씩 0~3번 중 무작위로 돌림 → (돌린 사진, 돌린 횟수). 사람이 적은 정답은 안 씀."""
    img, R = _img(x, c)
    k = rng.integers(0, 4, len(x))
    out = np.empty_like(img)
    for kk in range(4):
        out[k == kk] = np.rot90(img[k == kk], kk, axes=(2, 3))
    return out.reshape(len(x), -1), k


def nt_xent(z, tau=0.5):                                         # 19편 공짜 정답 2: 같은 사진에서 나온 짝 찾기 (Chen et al. 2020)
    """z: (2n, d). i번과 i+n번이 같은 사진을 다르게 바꾼 짝. 벌점 = 나머지 2n-1장 중 내 짝을 고르는 교차 엔트로피. (벌점, z의 기울기)"""
    m, n = len(z), len(z) // 2
    L = np.sqrt((z * z).sum(1, keepdims=True)) + 1e-12
    u = z / L                                                    # 길이 1로 → 곱하면 코사인 비슷함
    s = u @ u.T / tau
    np.fill_diagonal(s, -np.inf)                                 # 자기 자신은 후보에서 뺌
    loss, g = cross_entropy(s, (np.arange(m) + n) % m)           # 4편 벌점 그대로
    du = (g + g.T) @ u / tau
    return loss, (du - u * (u * du).sum(1, keepdims=True)) / L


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


def macs(net, shape):                                            # 14편 계산량: 사진 한 장이 지나갈 때 곱하고 더하기 몇 번
    """shape = 사진 한 장의 모양 (예: (784,)). 합성곱과 선형 층의 곱하기-더하기만 셈 (BN · ReLU · 풀링은 뺌)."""
    net.eval()
    net(np.zeros((1, *shape), np.float32))
    n = 0
    for l in flat(net.layers):
        if isinstance(l, Conv2d):
            n += l.cols.size * len(l.W.v)                        # 필터 자리 수 × 필터 하나 칸 수 × 필터 수
        elif isinstance(l, DepthwiseConv2d):
            n += l.xp.shape[1] * (l.xp.shape[2] - l.k + 1) * (l.xp.shape[3] - l.k + 1) * l.k * l.k   # 15편: 채널 × 필터 자리 수 × 필터 칸 수
        elif isinstance(l, Linear):
            n += l.W.v.size * (l.x.shape[1] if l.x.ndim == 3 else 1)   # 18편: 조각마다 한 번씩
        elif isinstance(l, Attention):
            N = l.q.shape[2]
            n += (l.qkv.W.v.size + l.out.W.v.size) * N + 2 * l.h * N * N * l.dh   # 18편: q·k·v · 출력 선형 층 (조각마다) + 점수 q·k와 섞기 점수 × v (N × N × dh, 머리마다)
    return int(n)


def area_matrix(n_in, n_out):
    """크기 바꾸기 표: 새 칸 하나 = 원래 칸들을 겹치는 넓이만큼 평균."""
    A = np.zeros((n_out, n_in))
    for i in range(n_out):
        s, e = i * n_in / n_out, (i + 1) * n_in / n_out
        for j in range(int(np.floor(s)), int(np.ceil(e))):
            A[i, j] = max(0.0, min(e, j + 1) - max(s, j))
    return A / A.sum(1, keepdims=True)


def resize(x, size, src=28, c=1):                                # 14편 사진 크기: (사진 수, c × src × src) → (사진 수, c × size × size)
    if size == src:
        return x
    A = area_matrix(src, size).astype(np.float32)
    img = x.reshape(len(x), c, src, src)
    return (A @ img @ A.T).reshape(len(x), -1).astype(np.float32)   # 세로로 한 번, 가로로 한 번 평균
