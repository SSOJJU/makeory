# EP.11 합성곱 — 사진을 사진으로 보는 법 (시즌 2 첫 화)

EP.10의 넘파이 학습 모듈에 **합성곱 층**을 직접 짜 넣은 `makeory.py` v0.2와, 그걸로 돌린 실험 `cnn.py`예요. 파이토치는 기울기 점검(비교)에만 씁니다.

v0.2에서 더한 부품:
| 부품 | makeory | 하는 일 |
|---|---|---|
| 합성곱 | `Conv2d(c_in, c_out, k, rng, pad)` | im2col(필터 자리마다 겹친 칸을 한 줄로 펴서 쌓기) → 행렬곱 한 번 · backward는 col2im(제자리로 되돌려 더하기) |
| 최댓값 풀링 | `MaxPool2d()` | 2×2 중 제일 큰 값만 · 기울기도 그 칸으로만 (같으면 앞 칸, 파이토치와 같음) |
| 모양 바꾸기 | `Reshape(shape)` | 한 줄(784) ↔ 사진 모양(1, 28, 28) |

```python
import numpy as np
import makeory as mk

rng = np.random.default_rng(0)
net = mk.Net(mk.Reshape((1, 28, 28)),
             mk.Conv2d(1, 8, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(),    # 28×28 × 8장 → 14×14
             mk.Conv2d(8, 16, 5, rng, pad=2), mk.ReLU(), mk.MaxPool2d(),   # 14×14 × 16장 → 7×7
             mk.Reshape((-1,)), mk.Linear(16 * 7 * 7, 10, rng))            # 가중치 11,274개
opt = mk.Adam(net.params(), lr=1e-3)
mk.fit(net, opt, xtr, ytr, xval, yval, rng, epochs=30, patience=5)
```

## 결과 (실측, `cnn.py` → `out/results.json`)
실행 환경: ARM Neoverse-N1 4코어 (그래픽카드 없음), Python 3.12.3, NumPy 2.4.3. 학습은 CPU 코어 1개짜리 작업 4개를 동시에 (전체 약 39분). 시드 0 · 1 · 2.

### G1. 손으로 짠 합성곱 · 풀링 점검 (float64)
| | 수치 미분과 최대 차이 | 파이토치와 최대 차이 |
|---|---|---|
| Conv2d (forward 차이 0) | 2.7e-09 | 7.1e-15 |
| MaxPool2d | 1.6e-09 | 0 |
| 작은 CNN 통째 | 5.5e-10 | — |

필터를 180도 뒤집어(수학책 합성곱) `F.conv2d`와 비교하면 차이 **3.44** — 파이토치(와 우리 v0.2)의 합성곱은 교차 상관(필터를 안 뒤집음).

### G2. for문 네 겹 vs im2col (손글씨 128장 × 5×5 필터 8장, CPU 코어 1개)
| 방법 | 시간 |
|---|---|
| `conv_loop` (사진 · 필터 · 세로 · 가로 for문, 자리 802,816개) | 3.92초 |
| `Conv2d.forward` (im2col + 행렬곱 한 번, 20번 중 중앙값) | 7.1밀리초 |
| 빠르기 | **550배** · 결과 차이 5.4e-07 (float32 반올림) |

### G3. 가중치 수
- 5×5 필터 8장: **208개** · 같은 크기 출력(28×28 × 8장)을 완전 연결 층으로: **4,923,520개** (23,671배)
- 모델 전체: MLP 784 → 256 → 256 → 10 **269,322개** vs 작은 CNN **11,274개** (층별 208 + 3,216 + 7,850) · 혈액 세포용 MLP 670,216개 vs CNN 10,104개

### G4. 사진을 밀면 지도도 그대로 밀림
시험 사진 0번('7')을 3칸 위 · 3칸 오른쪽으로 밀고 소벨 세로 · 가로 필터를 대면, '민 사진의 지도'와 '지도를 민 것'의 최대 차이 **0** (글씨가 사진 밖으로 안 나가는 범위: 잉크 7~26행 · 6~21열).

### 학습: MLP vs 작은 CNN (손글씨, 학습 55,000 · 검증 5,000 · 시험 10,000)
같은 레시피: He 시작값 · Adam 0.001 · 128장씩 · 조기 종료(검증 정확도가 5에폭 동안 안 오르면 멈추고 제일 좋았던 때로, 최대 30에폭) · 사진 밀기 없음.
`perm` = 784칸을 `np.random.default_rng(11).permutation(784)` 한 가지 순서로 섞은 사진 (학습 · 검증 · 시험 모두 같은 순서).

| 모델 · 사진 | 시험 정확도 (시드별) | 틀린 사진 (평균) | 멈춘 에폭 |
|---|---|---|---|
| MLP · 원래 | 98.05% (98.15 / 98.01 / 97.99) | 195.0 | 16 / 15 / 10 |
| MLP · 뒤섞음 | 98.07% (98.25 / 98.04 / 97.92) | 193.0 | 16 / 20 / 14 |
| CNN · 원래 | 98.83% (98.79 / 98.86 / 98.85) | 116.7 | 20 / 23 / 19 |
| CNN · 뒤섞음 | 95.71% (95.71 / 95.65 / 95.78) | 428.7 | 22 / 13 / 14 |

**밀기 시험** — 원래 사진으로 학습한 모델에 시험 사진을 k칸 밀어서 (위 · 아래 · 왼쪽 · 오른쪽 평균, 시드 3개 평균):
| | 1칸 | 2칸 | 3칸 | 4칸 |
|---|---|---|---|---|
| MLP | 96.07% | 84.10% | 57.84% | 33.09% |
| CNN | 98.28% | 95.17% | 85.17% | 65.47% |

### G5. 학습된 첫 층 필터 (시드 0 CNN) — 어디에 켜지나
시험 사진 2,000장에서 필터 지도(ReLU 전)와 '획 자체' · 소벨 지도의 네 가장자리 사이 상관:
| 필터 | 제일 닮은 것 | 상관 |
|---|---|---|
| 1 | (뚜렷하지 않음) | -0.071 |
| 2 | 왼쪽 가장자리 | 0.673 |
| 3 | 획 | 0.731 |
| 4 | (뚜렷하지 않음) | 0.326 |
| 5 | 위쪽 가장자리 | 0.736 |
| 6 | 획 | 0.502 |
| 7 | 위쪽 가장자리 | 0.587 |
| 8 | (뚜렷하지 않음) | 0.367 |

### 앙코르 · 바이오 실전: 혈액 세포 (BloodMNIST, 28×28 컬러, 8종류, 공식 나눔 11,959 / 1,712 / 3,421)
같은 CNN(입력만 색 3장) · 같은 레시피. EP.10 MLP(He · 배치 정규화 · 드롭아웃 · Adam · 사진 밀기 전부)는 83.4%였어요.

| 모델 · 사진 | 시험 정확도 (시드별) | 틀린 사진 (평균) | 멈춘 에폭 |
|---|---|---|---|
| MLP · 원래 | 83.17% (83.54 / 83.95 / 82.02) | 575.7 | 29 / 30 / 29 |
| MLP · 뒤섞음 | 80.87% (79.57 / 81.26 / 81.79) | 654.3 | 15 / 18 / 21 |
| CNN · 원래 | 86.42% (87.43 / 87.11 / 84.71) | 464.7 | 30 / 30 / 19 |
| CNN · 뒤섞음 | 80.43% (79.16 / 79.25 / 82.87) | 669.7 | 15 / 24 / 26 |

※ 혈액 세포 CNN은 시드 0 · 1이 최대 30에폭까지 검증 정확도가 계속 올라서 조기 종료 전에 멈췄어요 (더 돌리면 더 오를 수 있음). 혈액 세포는 시드마다 편차가 커서, MLP도 섞은 쪽이 2포인트쯤 낮게 나왔어요 (이론상 MLP는 칸 순서와 상관없는 문제라 시드 편차로 봄).

## 실행
```bash
python3 cnn.py --quick                                        # 동작 확인 (약 1분)
python3 cnn.py --blood path/to/bloodmnist.npz                 # 영상 속 실험 전부 (4코어 약 40분)
python3 cnn.py --only g5                                      # 학습된 필터 분석만 다시
```
데이터: MNIST (torchvision이 `data/`에 받음) · BloodMNIST `bloodmnist.npz` (MedMNIST v2, Zenodo 10519652, CC BY 4.0).

## 참고
- Fukushima (1980) Neocognitron, Biological Cybernetics 36:193–202
- LeCun et al. (1989) Backpropagation Applied to Handwritten Zip Code Recognition, Neural Computation 1(4):541–551
- LeCun, Bottou, Bengio & Haffner (1998) Gradient-Based Learning Applied to Document Recognition, Proc. IEEE 86(11)
- Yangqing Jia (2014) Convolution in Caffe: a memo · PyTorch docs torch.nn.Conv2d (cross-correlation)
- Goodfellow et al. (2013) Maxout Networks · Srivastava et al. (2014) Dropout (permutation-invariant MNIST)
- Acevedo et al. (2020) Data in Brief 30:105474 · Yang et al. (2023) MedMNIST v2, Scientific Data 10:41
