"""results.json / results_arrays.npz → 기획서·콘티 검토용 그림 (out/fig_*.png). 영상용 애니메이션은 엔진이 같은 데이터를 직접 읽음."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "out"
R = json.loads((OUT / "results.json").read_text())
A = np.load(OUT / "results_arrays.npz")
NAVY, CREAM, YEL, LAV, ORA = "#141a33", "#fff7e8", "#ffc94a", "#9d8cff", "#ff9f43"
from matplotlib import font_manager

# 한글 라벨용 글꼴: 설치된 것 중 첫 번째 (없으면 기본 글꼴 → 한글이 네모로 보일 수 있음)
KO_FONTS = ["NanumBarunGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic"]
for f in font_manager.findSystemFonts():
    if "Nanum" in f or "NotoSansCJK" in f or "NotoSansKR" in f:
        font_manager.fontManager.addfont(f)
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in KO_FONTS if f in have), plt.rcParams["font.family"])
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"figure.facecolor": NAVY, "axes.facecolor": NAVY, "savefig.facecolor": NAVY,
                     "text.color": CREAM, "axes.labelcolor": CREAM, "xtick.color": CREAM, "ytick.color": CREAM,
                     "axes.edgecolor": "#3a4170", "font.size": 11})


def save(fig, name):
    fig.savefig(OUT / f"fig_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# 1. 규칙 개수 vs 정확도
rules = [(v["rules"], v["test_acc"]) for k, v in R["A_rules"].items() if k.startswith("v")]
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot([r for r, _ in rules], [a * 100 for _, a in rules], "-o", color=YEL, lw=2.5)
for r, a in rules:
    ax.annotate(f"{a * 100:.1f}%", (r, a * 100), textcoords="offset points", xytext=(0, 9), ha="center", color=YEL)
ax.set_xlabel("if 분기 수 (규칙)")
ax.set_ylabel("시험 정확도 (%)")
ax.set_ylim(0, 100)
ax.grid(alpha=0.15)
save(fig, "rules_curve")

# 2. 로지스틱 회귀 가중치 지도
W = A["logreg_coef"]
fig, axs = plt.subplots(1, 10, figsize=(10, 1.4))
for d in range(10):
    m = np.percentile(np.abs(W[d]), 99)  # 가장자리 몇 픽셀의 큰 값에 색이 묻히지 않게 상위 1%에서 자름
    axs[d].imshow(W[d], cmap="RdBu_r", vmin=-m, vmax=m)
    axs[d].set_title(str(d), color=CREAM)
    axs[d].axis("off")
save(fig, "logreg_weights")

# 3. CNN 첫 층 필터 16개 (학습된 실제 가중치)
K = A["cnn_conv1_w"]
fig, axs = plt.subplots(2, 8, figsize=(8, 2.2))
for i, ax in enumerate(axs.flat):
    k = K[i]
    ax.imshow(k, cmap="RdBu_r", vmin=-np.abs(k).max(), vmax=np.abs(k).max())
    ax.axis("off")
save(fig, "cnn_filters")

# 4. 특징맵: 시험 첫 장 → conv1 16장
fig, axs = plt.subplots(2, 9, figsize=(9, 2.2))
axs.flat[0].imshow(A["sample_img"], cmap="gray")
axs.flat[0].set_title(f"입력 ({R['sample_label']})", color=CREAM, fontsize=9)
for i, ax in enumerate(list(axs.flat)[1:17]):
    ax.imshow(A["cnn_conv1_act"][i], cmap="magma")
for ax in axs.flat:
    ax.axis("off")
save(fig, "cnn_featuremaps")

# 5. 방법별 틀린 예시 (앞 12장)
y = A["y_test"]
rows = [("규칙 v4", "pred_rules", "wrong_idx_rules"), ("로지스틱 회귀", "pred_logreg", "wrong_idx_logreg"),
        ("HOG+SVM", "pred_hog_svm", "wrong_idx_hog_svm"), ("CNN", "pred_cnn", "wrong_idx_cnn")]
import torchvision
xte = torchvision.datasets.MNIST(Path(__file__).resolve().parent / "data", train=False).data.numpy()
fig, axs = plt.subplots(4, 12, figsize=(12, 4.8))
for r, (label, pk, wk) in enumerate(rows):
    idx = A[wk][:12]
    for c in range(12):
        ax = axs[r, c]
        ax.axis("off")
        if c < len(idx):
            i = idx[c]
            ax.imshow(xte[i], cmap="gray")
            ax.set_title(f"{y[i]}→{A[pk][i]}", color=ORA, fontsize=9)
    axs[r, 0].text(-40, 14, label, color=CREAM, ha="right", va="center", fontsize=10)
save(fig, "wrong_examples")
print("figures saved")
