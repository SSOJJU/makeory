# EP.04 미분과 경사 하강법 — 신경망은 벌점을 어떻게 줄일까?

EP.03의 손글씨 신경망(784 → 128 → 10)을 무작위 값에서 다시 키우면서, 미분(기울기)이 뭔지, 경사 하강법이 어떻게 걷는지, 기울기 101,770개를 어떻게 한 번에 구하는지, 학습률과 묶음 크기가 왜 중요한지 직접 잽니다.

## 결과 (실측)

### 처음부터 학습 (SGD, 학습률 0.1, 128장씩, 3에폭, 2.6초)

| 걸음 | 학습 벌점 (학습 사진 1만 장) | 시험 정확도 |
|---|---|---|
| 0 | 2.302 | 10.4% |
| 1 | 2.283 | 12.7% |
| 10 | 2.085 | 54.9% |
| 50 | 0.977 | 79.7% |
| 100 | 0.593 | 84.7% |
| 469 | 0.316 | 90.8% |
| 938 | 0.253 | 92.5% |
| 1,407 | 0.210 | 93.9% |

- 학습 전 신경망은 시험 사진 1만 장 중 4,026장을 1, 3,846장을 7이라고 답함. 첫 벌점 2.3024 ≈ ln 10 = 2.3026 (열 칸에 거의 고르게 10%씩).

### 미분 = 기울기: f(x) = x², x = 3 (참값 6), (f(x+h) − f(x)) / h

| h | float64 | float32 |
|---|---|---|
| 1e-0 | 7.0000000000 | 7.0000000 |
| 1e-1 | 6.1000000000 | 6.0999966 |
| 1e-2 | 6.0100000000 | 6.0099602 |
| 1e-4 | 6.0001000000 | 5.9986115 |
| 1e-6 | 6.0000010009 | 5.7220459 |
| 1e-7 | 6.0000000879 | 0.0000000 |
| 1e-8 | 5.9999999635 | 0.0000000 |
| 1e-10 | 6.0000004964 | 0.0000000 |
| 1e-12 | 6.0005334035 | 0.0000000 |
| 1e-14 | 6.2172489379 | 0.0000000 |
| 1e-15 | 5.3290705182 | 0.0000000 |

- float64는 h = 1e-8에서 오차가 가장 작고(3.6e-08), 더 줄이면 반올림 때문에 다시 틀려짐. float32는 h = 1e-7에서 3 + h = 3이 되어 기울기 0.

### 1차원 경사 하강법: f(w) = (w − 3)², w = 0에서 출발 (|w − 3| < 0.001까지)

| 학습률 | 결과 |
|---|---|
| 0.01 | 397걸음 |
| 0.1 | 36걸음 |
| 0.3 | 9걸음 |
| 0.5 | 1걸음 |
| 0.9 | 36걸음 |
| 1.0 | 0 ↔ 6 영원히 왕복 |
| 1.1 | 발산 |

- 길쭉한 골짜기 f = x² + 10y², (−9, 2.4)에서 출발: 학습률 0.01 → 337걸음, 0.05 → 65걸음, 0.09 → 35걸음, 0.1 → 세로로 영원히 튕김, 0.11 → 발산.
- 골짜기 둘 f(w) = w⁴ − 3w² + w (학습률 0.01, 2000걸음): w0 = −2, −0.5, 0 → w = -1.3008 (f = -3.5139), w0 = 0.5, 2 → w = 1.1309 (f = -1.0702).

### 기울기 101,770개: 수치 미분 vs 역전파 (float64, 사진 128장)

- 중앙 차분(h = 1e-6)으로 파라미터마다 두 번씩: 벌점 계산 203,540번, 126.8초
- `loss.backward()` 한 번: 1.37 ms → 약 92,319배 · 두 기울기 최대 차이 7.0e-10

### 학습률 바꿔 보기 (SGD 1에폭, 128장씩, 시험 정확도)

| 학습률 | 정확도 |
|---|---|
| 0.0001 | 14.3% |
| 0.001 | 41.8% |
| 0.01 | 81.5% |
| 0.1 | 90.8% |
| 0.5 | 94.9% |
| 1.0 | 95.5% |
| 2.0 | 20.5% |
| 5.0 | 9.8% |
| 10.0 | 10.1% |

### 묶음 크기: 시험 정확도 90%까지

| 묶음 | 학습률 | 걸음 | 본 사진 | 시간 |
|---|---|---|---|---|
| 60,000장 | 0.5 | 58 | 3,480,000 | 13.11 s |
| 1,024장 | 0.5 | 65 | 66,560 | 0.51 s |
| 128장 | 0.1 | 280 | 35,840 | 0.88 s |
| 1장 | 0.01 | 6,000 | 6,000 | 4.86 s |

### 출발점 → 도착점 직선 위의 벌점 (Goodfellow · Vinyals · Saxe 2015 방식)

- α = 0(학습 전) 2.302 → α = 1(학습 후) 0.210, 그 사이 한 번도 안 올라감 (단조 감소: True).

## 실행

```bash
pip install -r ../requirements.txt
python3 descent.py           # 약 3분 (대부분 G6 수치 미분 2분). MNIST는 처음 실행 때 data/에 내려받음
python3 descent.py --quick   # 동작 확인용
python3 numgrad_vs_backward.py   # 4장의 전/후 코드만 (하나씩 밀어 보기 vs backward() 한 줄), 내려받기 없이 2~3분
```

`numgrad_vs_backward.py`는 descent.py `g6()`의 '하나씩 밀어 보기' 코드와 `backward()` 한 줄을 그대로 떼어 낸 파일이에요(데이터 대신 같은 모양의 무작위 숫자). 이 서버에서 하나씩 밀어 보기 약 130초 vs `backward()` 0.0013초(약 10만 배), 두 기울기 최대 차이 7.9e-10.

결과는 `out/results.json`. 시간은 반복 측정의 중앙값이고, 하드웨어에 따라 크게 달라요.
실행 환경: ARM Neoverse-N1 ×4 (Oracle Cloud), GPU 없음, Python 3.12.3, NumPy 2.4.3, PyTorch 2.11.0+cu130 (2026-12-17).

## 참고 자료

- Cauchy, A. (1847). Méthode générale pour la résolution des systèmes d'équations simultanées. *Comptes rendus* 25, 536–538 · Lemaréchal, C. (2012). Cauchy and the Gradient Method. *Documenta Math.* Extra Vol. ISMP, 251–254.
- Robbins, H. & Monro, S. (1951). A Stochastic Approximation Method. *Ann. Math. Statist.* 22(3).
- Linnainmaa, S. (1970). The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors. 헬싱키대 석사 논문 · Rumelhart, Hinton & Williams (1986). Learning representations by back-propagating errors. *Nature* 323.
- Tieleman, T. & Hinton, G. (2012). Lecture 6.5 (6e) — rmsprop. Coursera: Neural Networks for Machine Learning.
- Goodfellow, I., Vinyals, O. & Saxe, A. (2015). Qualitatively characterizing neural network optimization problems. *ICLR*. [arXiv:1412.6544](https://arxiv.org/abs/1412.6544)
- PyTorch 문서: [torch.autograd](https://pytorch.org/docs/stable/autograd.html) · torch.optim.SGD · torch.nn.functional.cross_entropy
