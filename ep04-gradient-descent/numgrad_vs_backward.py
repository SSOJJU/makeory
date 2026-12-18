"""EP.04 '하나씩 밀어 보기 vs loss.backward() 한 줄'만 떼어 낸 파일: 신경망 기울기 101,770개를 두 방법으로 구해 시간·차이 비교.

    python3 numgrad_vs_backward.py     # 약 2~3분 (거의 다 하나씩 밀어 보기)

영상 속 숫자(127초 vs 0.0014초)는 descent.py의 g6()에서 MNIST 학습 사진 128장으로 잰 값.
이 파일은 데이터 내려받기 없이 바로 돌려 볼 수 있게 같은 모양의 무작위 숫자를 씀. 계산 양이 같아서 시간도 비슷하게 나옴
(시간은 컴퓨터마다 다름).
"""
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0)


class MLP(nn.Module):  # EP.03·EP.04와 같은 신경망 (784 → 128 → 10)
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


m = MLP().double()                                  # float64 (반올림 오차를 줄이려고)
x = torch.rand(128, 784, dtype=torch.float64)       # 사진 128장 × 픽셀 784개
y = torch.randint(0, 10, (128,))                    # 정답 128개
params = list(m.parameters())
n = sum(p.numel() for p in params)                  # 101,770

# ---------- 후: 역전파 한 줄 ----------
# descent.py g6()의 auto()와 같은 코드. 너무 빨라서 20번 재고 가운데 값을 씀
ts = []
for _ in range(23):
    m.zero_grad()
    t = time.perf_counter()
    F.cross_entropy(m(x), y).backward()             # 기울기 101,770개가 각 p.grad에 한 번에
    ts.append(time.perf_counter() - t)
t_auto = statistics.median(ts[3:])                  # 앞 3번은 몸풀기
g_auto = torch.cat([p.grad.flatten() for p in params])

# ---------- 전: 가중치를 하나씩 밀어 보기 (수치 미분) ----------
# descent.py g6()와 같은 코드. 위로 h 밀고 벌점, 아래로 h 밀고 벌점 → 차이 ÷ 2h = 그 가중치의 기울기
h = 1e-6
g_num, k = torch.zeros(n, dtype=torch.float64), 0
t = time.perf_counter()
with torch.no_grad():
    for p in params:
        flat = p.view(-1)
        for i in range(flat.numel()):
            old = flat[i].item()
            flat[i] = old + h; lp = F.cross_entropy(m(x), y).item()
            flat[i] = old - h; lm = F.cross_entropy(m(x), y).item()
            flat[i] = old
            g_num[k] = (lp - lm) / (2 * h)
            k += 1
t_num = time.perf_counter() - t

diff = (g_num - g_auto).abs().max().item()
print(f"하나씩 밀어 보기   {t_num:9.2f}초   (벌점 계산 {2 * n:,}번)")
print(f"loss.backward()   {t_auto:9.5f}초   ({t_num / t_auto:,.0f}배 빠름)")
print(f"두 기울기의 최대 차이 {diff:.1e}  (같은 답, 반올림 차이만)")
