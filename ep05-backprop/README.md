# EP.05 역전파 해부 — 기울기 101,770개를 어떻게 1000분의 1.4초 만에 구할까?

EP.04에서 파이토치 `loss.backward()` 한 줄이 기울기 101,770개를 구했어요. 이번엔 그 한 줄을 넘파이로 직접 짜서(거꾸로 계산 6줄) 파이토치와 맞대 보고, 그걸로 학습까지 시켜 봅니다. 마지막으로 층을 20개 쌓으면 기울기가 왜 사라지는지 잽니다.

## 결과 (실측)

### 연쇄 법칙: y = (2x + 1)², x = 1
- 손계산: 안쪽 u = 3, 바깥 기울기 2u = 6, 안쪽 기울기 2 → **12**
- 수치 미분(중앙 차분 h = 1e-6): 11.9999999999 · 파이토치 자동 미분: 12

### 뉴런 하나: L = (relu(w·x + b) − t)², w = 2, x = 3, b = -1, t = 4
- 앞으로: z = 5, relu = 5, 벌점 = 1
- 거꾸로: ∂L/∂a = 2 → ∂L/∂z = 2 → ∂L/∂w = **6**, ∂L/∂b = **2**, ∂L/∂x = **4** (파이토치 backward와 같음)

### 넘파이로 직접 짠 역전파 vs `loss.backward()` (784 → 128 → 10, EP.04 G6과 같은 신경망·사진 128장, float64)
- 기울기 101,770개 최대 차이 **2.1e-17** (float64 마지막 자리 반올림 수준) · 벌점도 같음 (2.292639)
- 거꾸로 계산 코드: `backprop.py`의 `backward()` — 6줄
- 대사 예시: 학습 사진 #55 (정답 8)에 정답 확률 0.082 → 그 칸 기울기 -0.918 (확률 − 정답)

### 비용: 앞으로 vs 거꾸로 (사진 128장)
| | float32 | float64 |
|---|---|---|
| 파이토치 앞으로 | 0.52 ms | 0.56 ms |
| 파이토치 거꾸로 (backward만) | 0.49 ms | 0.71 ms |
| 넘파이 앞으로 | 0.26 ms | 0.50 ms |
| 넘파이 거꾸로 | 0.28 ms | 0.53 ms |

- 곱셈(곱하고 더하기 한 쌍) 수: 앞으로 13,008,896 · 거꾸로 13,172,736 (입력 쪽 기울기 12,845,056번은 필요 없어서 안 함)
- 수치 미분(EP.04)은 벌점 계산 203,540번 → 역전파는 앞으로 1번 + 거꾸로 1번

### 직접 짠 넘파이 역전파로 학습 (EP.04 G1과 같은 설정: 학습률 0.1, 128장씩, 3에폭, 같은 초기값·같은 순서)
- 시험 정확도: 파이토치 **93.91%** · 넘파이 **93.91%** · 시험 사진 1만 장 예측 일치율 100%
- 학습 시간(이 서버): 넘파이 1.18초 · 파이토치 2.27초 · 학습 뒤 가중치 최대 차이 8.2e-04 (float32 덧셈 순서 차이)

### 깊게 쌓으면: 20층, 너비 128, 1에폭 (SGD 학습률 0.1)
| | 1층 기울기 ÷ 20층 기울기 | 1에폭 뒤 정확도 |
|---|---|---|
| 시그모이드 (파이토치 기본 초기값) | 9.8e-17 | 9.8% |
| ReLU (파이토치 기본 초기값) | 8.7e-07 | 11.3% |
| ReLU + He 초기화 | 1.10 | 86.9% |

- 시그모이드의 기울기는 최대 0.25 → 층을 거꾸로 지날 때마다 줄어듦. ReLU라도 시작값이 작으면 같은 문제. 층별 값은 `out/results.json`의 `grad_norm_by_layer`.

## 실행

```bash
pip install -r ../requirements.txt
python3 backprop.py           # 약 20초. MNIST는 처음 실행 때 data/에 내려받음
python3 backprop.py --quick   # 동작 확인용
```

결과는 `out/results.json`. 시간은 반복 측정의 중앙값이고, 하드웨어에 따라 크게 달라요.
실행 환경: ARM Neoverse-N1 ×4 (Oracle Cloud), GPU 없음, Python 3.12.3, NumPy 2.4.3, PyTorch 2.11.0+cu130 (2026-12-18).

## 참고 자료
- Rumelhart, Hinton & Williams (1986). Learning representations by back-propagating errors. Nature 323, 533–536.
- Baydin et al. (2018). Automatic differentiation in machine learning: a survey. JMLR 18(153).
- He et al. (2015). Delving Deep into Rectifiers. ICCV.
- Rosenblatt (1962). Principles of Neurodynamics, §13.3 Back-Propagating Error Correction Procedures.
- Karpathy (2020). micrograd — github.com/karpathy/micrograd
- Hochreiter (1991). Untersuchungen zu dynamischen neuronalen Netzen. Diplomarbeit, TU München · Hochreiter & Schmidhuber (1997). Long Short-Term Memory.
