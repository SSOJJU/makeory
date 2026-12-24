"""EP.10 앙코르 · 바이오 실전: makeory v0.1 그대로 혈액 세포 사진에 (BloodMNIST, 28×28 컬러, 8종류).

v01.py G4와 같은 코드 · 같은 레시피(784 대신 2,352 입력 · 8 출력만 다름): He · 배치 정규화 · 드롭아웃 0.1 · Adam 0.001 · 사진 ±2칸 밀기 (조기 종료는 부품 없는 쪽도 똑같이: 참을성 5, 최대 100에폭).
공식 나눔 그대로: 학습 11,959장 · 검증 1,712장 · 시험 3,421장. 시드 0·1·2.
덤: fit()의 aug 자리에 함수만 바꿔 끼우기 — 세포는 위아래가 없으니 '뒤집기 · 90도 돌리기 8가지 중 무작위' (EP.08 번외에서 제일 잘 들은 증강).

데이터: BloodMNIST (MedMNIST v2, Yang et al. 2023) bloodmnist.npz — Zenodo 10519652, CC BY 4.0, md5 7053d0359d879ad8a5505303e11de1dc
원본: Acevedo et al. 2020 Data in Brief 30:105474 (바르셀로나 병원 검사실 CellaVision DM96으로 찍은 정상 말초혈액 세포 17,092장)

python3 blood_v01.py --data bloodmnist.npz   # → out/blood_v01.json (4코어 CPU 약 10분)
"""
import json
import sys
import time

import numpy as np

import makeory as mk
import v01 as V

DATA = sys.argv[sys.argv.index("--data") + 1]
CLASSES = ["호염기구", "호산구", "적혈모구", "미성숙 과립구", "림프구", "단핵구", "호중구", "혈소판"]   # 라벨 0~7 순서 = MedMNIST info.py (basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet)


def load():
    d = np.load(DATA, allow_pickle=False)
    f = lambda k: (d[k + "_images"].transpose(0, 3, 1, 2).reshape(len(d[k + "_images"]), -1) / 255).astype(np.float32)   # 색 3장 × 28 × 28 = 2,352
    g = lambda k: d[k + "_labels"].ravel().astype(np.int64)
    return f("train"), g("train"), f("val"), g("val"), f("test"), g("test")


def flip_rot(x, rng):
    """뒤집기 · 90도 돌리기 8가지 중 하나를 사진마다 무작위로 (세포는 위아래가 없어서 돌려도 같은 세포)."""
    n = len(x)
    img = x.reshape(n, 3, 28, 28)
    k, f = rng.integers(0, 4, n), rng.integers(0, 2, n)
    out = np.empty_like(img)
    for kk in range(4):
        for ff in range(2):
            s = (k == kk) & (f == ff)
            a = np.rot90(img[s], kk, axes=(2, 3))
            out[s] = a[..., ::-1] if ff else a
    return out.reshape(n, -1)


def run(name, seed, xs, ys, xv, yv, xte, yte):
    rng = np.random.default_rng(seed)
    full = name != "plain"
    net = V.mlp(rng, full, d_in=2352, n_out=8)
    opt = mk.Adam(net.params(), lr=1e-3) if full else mk.SGD(net.params(), lr=0.1)
    aug = {"plain": None, "full": mk.shift, "full_fliprot": flip_rot}[name]
    t0 = time.perf_counter()
    hist = mk.fit(net, opt, xs, ys, xv, yv, rng, epochs=V.EPOCHS, aug=aug, patience=V.PATIENCE)   # 조기 종료는 셋 다 똑같이
    pred = np.concatenate([net(xte[i:i + 1000]).argmax(1) for i in range(0, len(xte), 1000)])
    per = [round(float((pred[yte == c] == c).mean()), 4) for c in range(8)]
    conf = np.zeros((8, 8), int)
    np.add.at(conf, (yte, pred), 1)
    return {"seed": seed, "test": round(float((pred == yte).mean()), 4), "val_best": max(hist), "best_epoch": int(np.argmax(hist)) + 1,
            "epochs_run": len(hist), "sec": round(time.perf_counter() - t0, 1), "per_class": per, "confusion": conf.tolist(), "val_curve": hist}


def main():
    xs, ys, xv, yv, xte, yte = load()
    R = {"data": {"train": len(xs), "val": len(xv), "test": len(xte), "classes": CLASSES,
                  "test_counts": np.bincount(yte, minlength=8).tolist(), "train_counts": np.bincount(ys, minlength=8).tolist()}}
    print("data", R["data"], flush=True)
    t = time.perf_counter()
    for name in ("plain", "full", "full_fliprot"):
        runs = []
        for sd in V.SEEDS:
            r = run(name, sd, xs, ys, xv, yv, xte, yte)
            print(f"  {name:13s} 시드 {sd} 시험 {r['test']:.4f} · 검증 최고 {r['val_best']:.4f} ({r['best_epoch']}/{r['epochs_run']}에폭) · 종류별 {r['per_class']}", flush=True)
            runs.append(r)
        R[name] = {"runs": runs, "tests": [q["test"] for q in runs], "mean": round(float(np.mean([q["test"] for q in runs])), 4)}
        print("  평균", name, R[name]["mean"], flush=True)
    R["total_s"] = round(time.perf_counter() - t, 1)
    V.OUT.mkdir(exist_ok=True)
    (V.OUT / "blood_v01.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print("saved blood_v01.json", R["total_s"], "s")


if __name__ == "__main__":
    main()
