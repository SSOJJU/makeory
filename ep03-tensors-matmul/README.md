# EP.03 텐서와 행렬 연산 — 딥러닝은 숫자 덩어리를 어떻게 굴릴까?

텐서(모양이 붙은 숫자 덩어리)가 메모리에서 어떻게 생겼는지, 신경망 한 층이 왜 행렬곱 하나인지, for문 대신 한 번에 계산하면 왜 수천 배 빠른지, 합성곱까지 행렬곱으로 바뀌는지 직접 잽니다.

## 결과 (실측)

### 신경망 한 층 = 행렬곱 (MNIST 시험 사진 10,000장, 784 → 128)

| 방법 | 시간 | for문 대비 |
|---|---|---|
| 파이썬 for문 3겹 (리스트) | 80.8 s | 1× |
| 사진마다 NumPy (`x @ W + b` 1만 번) | 0.155 s | 522× |
| NumPy 행렬곱 한 번 (`X @ W + b`) | 0.0149 s | 5,431× |
| PyTorch 행렬곱 · 스레드 1개 | 0.0499 s | 1,619× |
| PyTorch 행렬곱 · 스레드 4개 | 0.0134 s | 6,019× |

- 곱하고 더하기 1,003,520,000번. float64 기준값과의 최대 차이: NumPy 5.5e-06, PyTorch 7.9e-06 (float32 반올림 수준).
- 이 신경망(784 → 128 → 10, 3에폭)의 MNIST 시험 정확도: 96.53%

### 행렬 크기별 (N×N @ N×N, float32, NumPy/OpenBLAS)

| N | 스레드 1개 | 스레드 4개 | GFLOP/s (4개) | 파이썬 for문 |
|---|---|---|---|---|
| 64 | 0.02 ms | 0.02 ms | 34 | 0.02 s (24 MFLOP/s) |
| 128 | 0.11 ms | 0.04 ms | 118 | 0.17 s (24 MFLOP/s) |
| 256 | 0.88 ms | 0.24 ms | 141 | 1.51 s (22 MFLOP/s) |
| 512 | 6.91 ms | 1.86 ms | 145 | — |
| 1024 | 55.32 ms | 14.53 ms | 148 | — |
| 2048 | 439.93 ms | 115.19 ms | 149 | — |

### 그 밖에

- 곱하고 더하기 한 번 (숫자 100만 쌍): 파이썬 for문 59.3 ns, NumPy 0.066 ns. 파이썬 소수 하나 = 24바이트 객체 (`sys.getsizeof(1.5)`), float32 = 4바이트.
- 메모리: CIFAR-10 학습 사진 uint8 153,600,000 B → float32 614,400,000 B.
- `view`는 복사 안 함: 같은 메모리(`data_ptr` 같음), 3×4 view의 stride (4, 1), transpose하면 (1, 4) · contiguous 아님. 614 MB 텐서 view 2.5 µs vs clone 0.345 s.
- 브로드캐스팅: CIFAR-10 학습 사진 채널 평균 (0~1) R 0.4914 · G 0.4822 · B 0.4465, 표준편차 0.2470 · 0.2435 · 0.2616.
- 모양 실수: 예측 `(10000,)`와 정답 `(10000, 1)`을 비교하면 `(10000, 10000)` 표가 생겨 정확도 96.53% → 10.04%로 계산됨 (에러 없음).
- 합성곱 = 펼치기(unfold/im2col) + 행렬곱: 최대 차이 4.8e-06, 펼친 표는 입력보다 숫자 9배. EP.02 CNN 구조는 사진 한 장에 곱하고 더하기 39,160,320번 (합성곱 98.7%), 시험 사진 10,000장 7.8 s.

## 실행

```bash
pip install -r ../requirements.txt threadpoolctl
python3 tensors.py           # 약 2분 (대부분 T3 파이썬 for문 80초). MNIST·CIFAR-10은 처음 실행 때 data/에 내려받음
python3 tensors.py --quick   # 동작 확인용
python3 for_vs_matmul.py     # 콜드 오픈의 전/후 코드만 (for문 3겹 vs X @ W + b), 내려받기 없이 1~2분
```

`for_vs_matmul.py`는 tensors.py `t3()`의 for문 코드와 행렬곱 한 줄을 그대로 떼어 낸 파일이에요(데이터 대신 같은 모양의 무작위 숫자). 이 서버에서 for문 약 88초 vs 행렬곱 0.016초(약 5,600배), 두 결과 차이 2.9e-06.
for문을 함수 밖(파일 맨 바깥)에 두면 전역 변수 찾기 때문에 같은 코드가 192초까지 느려져요.

결과는 `out/results.json`. 시간은 반복 측정의 중앙값이고, 하드웨어에 따라 크게 달라요.
실행 환경: ARM Neoverse-N1 ×4 (Oracle Cloud), GPU 없음, Python 3.12.3, NumPy 2.4.3 (scipy-openblas), PyTorch 2.11.0+cu130 (2026-12-17).

## 참고 자료

- PyTorch 문서: [torch.Tensor](https://pytorch.org/docs/stable/tensors.html) · `Tensor.view` · `Tensor.stride` · `Tensor.contiguous`
- NumPy 문서: [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) · Harris et al. (2020). Array programming with NumPy. *Nature* 585.
- Voigt, W. (1898). *Die fundamentalen physikalischen Eigenschaften der Krystalle in elementarer Darstellung.* ('tensor'의 현대적 뜻)
- Chellapilla, Puri & Simard (2006). High Performance Convolutional Neural Networks for Document Processing. *IWFHR*.
- Jouppi et al. (2017). In-Datacenter Performance Analysis of a Tensor Processing Unit. *ISCA*. [arXiv:1704.04760](https://arxiv.org/abs/1704.04760)
- NVIDIA (2017). Tesla V100 GPU Architecture (Volta whitepaper) — Tensor Cores.
