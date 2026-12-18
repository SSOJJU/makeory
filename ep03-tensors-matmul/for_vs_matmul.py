"""EP.03 콜드 오픈의 '전/후' 코드만 떼어 낸 파일: 신경망 한 층(784 → 128)을 for문 3겹 vs 행렬곱 한 줄로.

    python3 for_vs_matmul.py     # 약 1~2분 (거의 다 for문)

영상 속 숫자(80.8초 vs 0.015초)는 tensors.py의 t3()에서 MNIST 시험 사진 1만 장과 학습한 가중치로 잰 값.
이 파일은 데이터 내려받기 없이 바로 돌려 볼 수 있게 같은 모양의 무작위 숫자를 씀. 계산 양이 같아서 시간도 비슷하게 나옴
(시간은 컴퓨터마다 다름).
"""
import time

import numpy as np

rng = np.random.default_rng(0)
X = rng.random((10000, 784), dtype=np.float32)                 # 사진 1만 장 × 픽셀 784개
W = rng.standard_normal((784, 128), dtype=np.float32) * 0.05   # 가중치 784 × 128
b = rng.standard_normal(128, dtype=np.float32) * 0.05          # 편향 128개

# ---------- 전: 파이썬 for문 3겹 ----------
# tensors.py t3()와 똑같은 코드. 파이썬 리스트로 바꿔서 돌림 (NumPy 배열에서 한 칸씩 꺼내면 오히려 더 느림)
# 함수 안에 넣는 것도 tensors.py와 같음 (밖에 두면 전역 변수 찾기가 느려서 이 서버에선 192초까지 늘어남)
Xl, Wl, bl = X.tolist(), W.tolist(), b.tolist()


def loops():
    out = []
    for i in range(10000):            # 사진마다
        xi, row = Xl[i], []
        for j in range(128):          # 가중치 줄마다
            s = bl[j]
            for k in range(784):      # 칸마다
                s += xi[k] * Wl[k][j]
            row.append(s)
        out.append(row)
    return out


t = time.perf_counter()
out = loops()
t_loop = time.perf_counter() - t

# ---------- 후: 행렬곱 한 줄 ----------
Y = X @ W + b                     # (10000, 784) @ (784, 128) + (128,) → (10000, 128)

# 한 줄짜리는 너무 빨라서 20번 재고 가운데 값을 씀
ts = []
for _ in range(20):
    t = time.perf_counter()
    Y = X @ W + b
    ts.append(time.perf_counter() - t)
t_mm = float(np.median(ts))

diff = float(np.abs(np.array(out, dtype=np.float32) - Y).max())
print(f"for문 3겹     {t_loop:8.2f}초")
print(f"행렬곱 한 줄  {t_mm:8.4f}초   ({t_loop / t_mm:,.0f}배 빠름)")
print(f"두 결과의 최대 차이 {diff:.1e}  (같은 답, float32 반올림 차이만)")
