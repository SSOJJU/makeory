# EP.07 옵티마이저 — 모멘텀과 Adam은 왜 빠를까?

경사 하강법은 '학습률 × 기울기'만큼 내려가요. 옵티마이저는 그 한 걸음을 어떻게 내디딜지 정하는 규칙이에요. EP.04의 길쭉한 골짜기를 더 길쭉하게 만들어 SGD · 모멘텀 · RMSprop · Adam을 넘파이로 직접 한 걸음씩 굴려 보고, 손글씨(MNIST)와 EP.06의 20층 신경망에서도 비교합니다.

## 결과 (실측)

### G1. 길쭉한 골짜기 f = x² + k·y², 출발 (-9, 2.4), 원점 0.01 안이면 도착 (학습률 62개 중 가장 빠른 것)
| 옵티마이저 | k = 10 (EP.04) | k = 100 | k = 1000 | k = 100, 45도 회전 |
|---|---|---|---|---|
| SGD | 35 (lr 0.09) | 388 (lr 0.00871) | 3,641 (lr 0.000933) | 350 (lr 0.00871) |
| 모멘텀 (β 0.9) | 75 (lr 0.00186) | 88 (lr 0.00311) | 115 (lr 0.00156) | 101 (lr 0.00262) |
| 네스테로프 (β 0.9) | 34 (lr 0.0123) | 21 (lr 0.00618) | 457 (lr 0.000662) | 21 (lr 0.00618) |
| RMSprop (ρ 0.9) | 17 (lr 0.901) | 17 (lr 0.901) | 17 (lr 0.901) | 983 (lr 0.0123) |
| Adam (0.9, 0.999) | 72 (lr 1.51) | 72 (lr 1.51) | 72 (lr 1.51) | 149 (lr 3) |

- k = 10의 SGD 35걸음(학습률 0.09)은 EP.04 G4와 같아요. RMSprop·Adam은 축마다 따로 보폭을 재서 축에 나란한 골짜기에선 k와 상관없이 같지만, 45도 돌리면 그 이점이 사라져요.

### G2. 784 → 128 → 10, 1에폭, 시드 0·1·2 (시험 사진 1만 장)
| 옵티마이저 | 시드별 정확도 | 평균 | 90%를 처음 넘은 걸음 (25걸음마다 시험 사진 2,000장) |
|---|---|---|---|
| sgd | 90.8% / 91.4% / 91.0% | **91.1%** | -, -, - |
| momentum | 95.6% / 95.7% / 95.9% | **95.7%** | 150, 125, 125 |
| rmsprop | 93.9% / 94.1% / 93.7% | **93.9%** | 250, 225, 225 |
| adam | 93.4% / 93.2% / 93.3% | **93.3%** | 300, 375, 300 |
| adamw | 93.4% / 93.2% / 93.3% | **93.3%** | 300, 375, 300 |

설정: SGD 학습률 0.1 · 모멘텀 0.1 + 0.9 · RMSprop 0.001 · Adam 0.001 · AdamW 0.001 (가중치 감쇠 0.01)

### G3. 학습률 민감도 (1에폭, 시드 0)
| 학습률 | SGD | Adam |
|---|---|---|
| 1e-05 | 10.8% | 63.5% |
| 0.0001 | 14.3% | 87.8% |
| 0.001 | 41.8% | 93.4% |
| 0.01 | 81.5% | 96.2% |
| 0.03 | 88.2% | 94.2% |
| 0.1 | 90.8% | 76.4% |
| 0.3 | 93.7% | 27.3% |
| 1 | 95.5% | 14.7% |
| 3 | 9.8% | 10.5% |
| 10 | 10.1% | 10.6% |

85% 이상인 학습률 범위: SGD 0.03~1 (약 33배) · Adam 0.0001~0.03 (300배)

### G4. EP.06 20층 ReLU + He (시드 0·1·2, 1에폭)
- SGD (학습률 0.1): 86.9% / 86.9% / 29.5% (EP.06과 같은 판)
- Adam (학습률 0.001): 94.5% / 94.1% / 94.3%

### G5. Adam 편향 보정: 첫 걸음 (학습률 0.001, 기울기 0.001 · 1 · 1000)
- 보정 있음: 0.001000, 0.001000, 0.001000 · 보정 없음: 0.003161, 0.003162, 0.003162 (= 0.1 / √0.001 ≈ 3.16배)

### G6. 옵티마이저가 기억하는 숫자 (가중치 101,770개)
- SGD 0 · 모멘텀 101,770 · RMSprop 101,770 · Adam 203,540 · AdamW 203,540

## 실행

```bash
pip install -r ../requirements.txt
python3 optim.py           # 약 3분 (4코어 CPU). MNIST는 처음 실행 때 data/에 내려받음
python3 optim.py --quick   # 동작 확인용 (약 10초)
```

결과는 `out/results.json`. 골짜기 실험(G1·G5)은 넘파이로 직접 짠 `step_sgd` · `step_momentum` · `step_nesterov` · `step_rmsprop` · `step_adam`을, 손글씨 실험(G2~G4·G6)은 `torch.optim`을 씁니다.
실행 환경: ARM Neoverse-N1 ×4 (Oracle Cloud), GPU 없음, Python 3.12.3, NumPy 2.4.3, PyTorch 2.11.0+cu130 (2026-12-20).

## 참고 자료
- Polyak (1964). Some methods of speeding up the convergence of iteration methods. USSR Comp. Math. Math. Phys. 4(5):1–17.
- Rumelhart, Hinton & Williams (1986). Learning representations by back-propagating errors. Nature 323, 533–536 (식 9).
- Hinton (2012). Neural Networks for Machine Learning, Lecture 6e (rmsprop).
- Kingma & Ba (2014). Adam: A Method for Stochastic Optimization. arXiv:1412.6980 · ICLR 2015.
- Reddi, Kale & Kumar (2018). On the Convergence of Adam and Beyond. ICLR 2018.
- Loshchilov & Hutter (2019). Decoupled Weight Decay Regularization. ICLR (AdamW).
