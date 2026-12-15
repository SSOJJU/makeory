"""EP.01 2장 '고백' 장면용: 규칙의 기준값을 사람이 손으로 바꾸면 학습용 정확도가 어떻게 변하나.

규칙 v4에서 '구멍이 위쪽 몇 % 안에 있으면 9' 기준(기본 0.42)만 바꿔 가며 학습용 6만 장 정확도를 잼.
(시험용은 보지 않음 — 기준값 고르기는 학습용으로만)

python3 threshold_sweep.py   # 약 1분, out/threshold_sweep.json
"""
import json
from pathlib import Path

import numpy as np
import torchvision

from three_ways import shape_features

HERE = Path(__file__).resolve().parent


def rule_v4_with(f, top):
    """three_ways.rule_v4와 같고, 9/6을 가르는 위쪽 기준값만 바꿀 수 있게 함."""
    if f["holes"] >= 2:
        return 8
    if f["holes"] == 1:
        return 9 if f["hole_y"] < top else 6 if f["hole_y"] > 0.58 else 0
    if f["aspect"] < 0.5:
        return 1
    if f["bottom_bar"] > 0.6:
        return 2
    if f["top_bar"] > 0.6 and f["top_mass"] > 0.55:
        return 7 if f["topleft_mass"] < 0.3 else 5
    if f["left_mass"] < 0.4:
        return 3
    return 4


def main():
    tr = torchvision.datasets.MNIST(HERE / "data", train=True, download=True)
    X, Y = tr.data.numpy().astype(np.float32) / 255, tr.targets.numpy()
    feats = [shape_features(im) for im in X]
    out = []
    for top in [0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54]:
        pred = np.array([rule_v4_with(f, top) if f else 1 for f in feats])
        out.append({"top": top, "train_acc": float((pred == Y).mean())})
        print(top, out[-1]["train_acc"], flush=True)
    (HERE / "out" / "threshold_sweep.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
