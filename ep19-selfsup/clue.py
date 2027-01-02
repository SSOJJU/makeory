"""EP.19 덧붙임: 혈액 세포는 위아래가 없는데, 망은 돌린 방향을 어떻게 맞혔을까? (selfsup.py가 끝난 뒤 실행)

 selfsup.py의 1단계 'rot'(몇 번 돌렸게?)과 똑같은 망 · 걸음 수 · 시드로, 사진에서 단서를 하나씩 없애고 처음부터 다시 배움.
   spin   배우기 전에 사진마다 방향을 무작위로 섞어 둠 (원래 방향 정보가 없으니 25%가 나와야 정상 → 정답이 새는지 검사)
   gray   색을 없앰 (세 색의 평균을 세 겹 모두에)
   cell   가운데 원(반지름 11칸) 안만 남김 — 바깥은 같은 회색
   edge   가운데 원을 가리고 바깥만 남김
 가리개는 원이라 90° 돌려도 모양이 같음 (가리개 자체는 단서가 아님).
 결과는 '그 안에 방향 단서가 남아 있는가'만 말해 줌. 단서가 정확히 무엇인지(조명 · 렌즈 · 염색 …)는 알 수 없음.

python3 clue.py --blood path/to/bloodmnist_64.npz
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")              # 작업마다 코어 1개 (넘파이를 부르기 전에 정해야 함)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import makeory as mk
import selfsup as S

MODES = ("spin", "gray", "cell", "edge")
RAD = 11


def change(x, mode):
    im = x.reshape(-1, 3, 32, 32)
    g = np.arange(32) - 15.5
    disc = (g[:, None] ** 2 + g[None] ** 2) <= RAD ** 2
    if mode == "spin":
        return mk.dihedral(x, np.random.default_rng(4242), 3)
    if mode == "gray":
        return np.repeat(im.mean(1, keepdims=True), 3, 1).reshape(len(x), -1).astype(np.float32)
    return np.where(disc if mode == "cell" else ~disc, im, np.float32(0.8)).reshape(len(x), -1).astype(np.float32)


def work(job):
    mode, seed = job
    b = S.blood()                                                # [학습 x, y, 검증 x, y, 시험 x, y]
    S._cache["b"] = [change(a, mode) if i % 2 == 0 else a for i, a in enumerate(b)]
    S.PRE = S.HERE / "data" / f"pre_clue_{mode}"                 # 본 실험이 저장한 망을 덮어쓰지 않게
    try:
        r = S.pre_job(("pre", "blood", "rot", seed))
    finally:
        S._cache["b"] = b
    return {"mode": mode, "seed": seed, **{k: r[k] for k in ("steps", "loss", "rot_acc", "rot_acc_cls", "nn5", "probe", "sec")}}


if __name__ == "__main__":
    t0 = time.perf_counter()
    name = "results_clue_quick.json" if S.QUICK else "results_clue.json"
    S.blood()                                                    # 작업자들이 같이 쓰게 미리 읽음
    runs = []
    with Pool(1 if S.QUICK else 4) as p:
        for r in p.imap_unordered(work, [(m, s) for s in S.SEEDS for m in MODES]):
            runs.append(r)
            out = {"rad": RAD, "modes": {m: {"rot_accs": [q["rot_acc"] for q in sorted(runs, key=lambda q: q["seed"]) if q["mode"] == m]} for m in MODES}, "runs": runs,
                   "sec": round(time.perf_counter() - t0, 1)}
            for v in out["modes"].values():
                if v["rot_accs"]:
                    v.update(mean=round(float(np.mean(v["rot_accs"])), 4), sd=round(float(np.std(v["rot_accs"])), 4))
            (S.OUT / name).write_text(json.dumps(out, ensure_ascii=False))
            print(r["mode"], r["seed"], r["rot_acc"], flush=True)
