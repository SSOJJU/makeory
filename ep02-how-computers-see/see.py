"""EP.02 실험: 컴퓨터는 이미지를 어떻게 '이해'할까?

판정 방식은 하나로 고정한다 — '제일 닮은 사진 한 장 찾아서 그 이름표 따라 하기' (1-최근접 이웃, 거리 = 유클리드).
바꾸는 건 사진을 무슨 숫자로 바꿔서 비교하느냐(= 컴퓨터의 '눈')뿐.

 P0. MNIST 픽셀 그대로 (784개)                       — 비교용: 숫자 그림은 픽셀 비교로도 될까?
 P.  CIFAR-10 픽셀 그대로 (3072개)
 H1. 색 히스토그램 (사람이 설계, 512개)
 H2. HOG (사람이 설계, 324개)
 L1. 작은 CNN이 CIFAR-10 학습용 5만 장으로 배운 특징 (256개). 시드 3개
 L2. ResNet-18이 ImageNet 120만 장으로 배운 특징 (512개, torchvision 사전학습 가중치, 32→224 확대)

덤1. 시험 사진을 어둡게(밝기 ×0.6) 해서 다시 잼
덤2. CNN 속이기: FGSM 적대적 노이즈 vs 같은 세기의 무작위 노이즈
덤3. 화면용 자료: 닮은 사진 예시(번호만 저장), t-SNE 지도, 필터·특징 맵

영상에 나오는 숫자는 전부 여기서 나온 out/results.json을 그대로 씀 (손으로 옮겨 적지 않음).

python3 see.py            # 전체 (4코어 ARM CPU에서 약 2시간 30분. 대부분 CNN 학습과 ResNet 특징 뽑기)
python3 see.py --quick    # 동작 확인용 (데이터 일부)
중간 결과는 data/cache/에 저장돼서, 끊겨도 다시 돌리면 이어서 함.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import skimage
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
QUICK = "--quick" in sys.argv
CACHE = DATA / ("cache_quick" if QUICK else "cache")
SEEDS = [0, 1, 2]
EPOCHS = 2 if QUICK else 10
DARK = 0.6
EPS = [1, 2, 4, 8]  # /255
TSNE_N = 500 if QUICK else 2000
CLASSES_KO = ["비행기", "자동차", "새", "고양이", "사슴", "개", "개구리", "말", "배", "트럭"]
torch.set_num_threads(4)
R = {}


def log(*a):
    print(*a, flush=True)


def cached(name, fn):
    """data/cache/name.npz 가 있으면 읽고, 없으면 계산해서 저장."""
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return {k: z[k] for k in z.files}
    t = time.time()
    d = fn()
    d["_sec"] = np.float64(time.time() - t)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **d)
    return d


# ---------------------------------------------------------------- 데이터
def load_cifar():
    tr = torchvision.datasets.CIFAR10(DATA, train=True, download=True)
    te = torchvision.datasets.CIFAR10(DATA, train=False, download=True)
    xtr, ytr = tr.data, np.array(tr.targets)  # uint8 (N, 32, 32, 3)
    xte, yte = te.data, np.array(te.targets)
    if QUICK:
        xtr, ytr, xte, yte = xtr[:5000], ytr[:5000], xte[:1000], yte[:1000]
    return xtr, ytr, xte, yte, tr.classes


def load_mnist():
    root = HERE.parent / "ep01-ai-ml-dl" / "data"  # EP.01에서 받은 걸 재사용 (없으면 여기 data/에 받음)
    root = root if (root / "MNIST").exists() else DATA
    tr = torchvision.datasets.MNIST(root, train=True, download=True)
    te = torchvision.datasets.MNIST(root, train=False, download=True)
    xtr, ytr, xte, yte = tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()
    if QUICK:
        xtr, ytr, xte, yte = xtr[:5000], ytr[:5000], xte[:1000], yte[:1000]
    return xtr, ytr, xte, yte


def darken(x_u8):
    """밝기 ×0.6 (사람 눈엔 같은 사진, 숫자는 전부 바뀜)."""
    return np.round(x_u8.astype(np.float32) * DARK).astype(np.uint8)


# ---------------------------------------------------------------- 1-최근접 이웃
def nearest(q, g, k=5, bs=500):
    """q (n,d) 각각에 대해 g (m,d)에서 유클리드 거리가 가장 가까운 k개 (번호, 거리)."""
    q = torch.as_tensor(q, dtype=torch.float32)
    g = torch.as_tensor(g, dtype=torch.float32)
    g2 = (g * g).sum(1)
    idx, dist = [], []
    for i in range(0, len(q), bs):
        a = q[i:i + bs]
        d2 = (a * a).sum(1, keepdim=True) + g2[None] - 2 * a @ g.T
        v, j = torch.topk(d2, k, dim=1, largest=False)
        idx.append(j)
        dist.append(v.clamp_min(0).sqrt())
    return torch.cat(idx).numpy(), torch.cat(dist).numpy()


def knn_eval(name, ftr, ytr, fte, yte, extra=None):
    """1-NN 정확도 (+ 참고로 5-NN 다수결). extra: {이름: 다른 시험 특징} — 예: 어두운 사진."""
    t = time.time()
    idx, dist = nearest(fte, ftr)
    pred1 = ytr[idx[:, 0]]
    votes = np.zeros((len(fte), 10))
    for r in range(5):  # 다수결, 동점이면 더 가까운 쪽 (가중치를 아주 살짝 줌)
        votes[np.arange(len(fte)), ytr[idx[:, r]]] += 1 + 1e-3 * (5 - r)
    res = {"acc_1nn": float((pred1 == yte).mean()), "acc_5nn": float((votes.argmax(1) == yte).mean()),
           "top5_all_wrong": float((ytr[idx] != yte[:, None]).all(1).mean()),
           "dims": int(ftr.shape[1]), "knn_s": time.time() - t,
           "confusion": np.bincount(yte * 10 + pred1, minlength=100).reshape(10, 10).tolist()}  # [정답][판정]
    for k, fx in (extra or {}).items():
        j, _ = nearest(fx, ftr, k=1)
        res[f"acc_1nn_{k}"] = float((ytr[j[:, 0]] == yte).mean())
    log(f"  {name}: {res}")
    return res, idx, dist


# ---------------------------------------------------------------- 사람이 설계한 특징
def color_hist(x_u8, bins=8):
    """RGB 각 채널을 8칸으로 나눈 3차원 히스토그램 (8×8×8 = 512칸), 합 1로 정규화. 위치 정보는 버림."""
    q = (x_u8 // (256 // bins)).astype(np.int64)
    code = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]
    h = np.zeros((len(x_u8), bins ** 3), np.float32)
    for i, c in enumerate(code.reshape(len(x_u8), -1)):
        h[i] = np.bincount(c, minlength=bins ** 3)
    return h / h.sum(1, keepdims=True)


def hog_feats(x_u8):
    """흑백으로 바꾼 뒤 HOG (8픽셀 칸, 방향 9개, 2×2칸 블록 정규화) → 324개. EP.01과 같은 설정."""
    g = skimage.color.rgb2gray(x_u8)
    return np.stack([hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for im in g]).astype(np.float32)


# ---------------------------------------------------------------- 작은 CNN
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def blk(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class SmallCNN(nn.Module):
    """합성곱 6층(32→64→128 채널) + 완전연결 2층. 입력은 0~1 픽셀 그대로 (정규화는 모델 안에서)."""

    def __init__(self):
        super().__init__()
        self.b1 = nn.Sequential(*blk(3, 32), *blk(32, 32), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(*blk(32, 64), *blk(64, 64), nn.MaxPool2d(2))
        self.b3 = nn.Sequential(*blk(64, 128), *blk(128, 128), nn.MaxPool2d(2))
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x, feats=False, maps=False):
        x = (x - MEAN) / STD
        m1 = self.b1(x)
        m2 = self.b2(m1)
        m3 = self.b3(m2)
        f = F.relu(self.fc1(m3.flatten(1)))  # 이 256개가 'CNN이 배운 눈'으로 본 사진
        if maps:
            return m1, m2, m3
        if feats:
            return f
        return self.fc2(self.drop(f))


def to_t(x_u8):
    return torch.from_numpy(x_u8).permute(0, 3, 1, 2).float() / 255


def augment(xb, g):
    """무작위 자르기(사방 4픽셀 여백) + 좌우 뒤집기. 학습할 때만."""
    n = len(xb)
    xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), generator=g)
    j = torch.randint(0, 9, (n,), generator=g)
    out = torch.stack([xp[k, :, i[k]:i[k] + 32, j[k]:j[k] + 32] for k in range(n)])
    flip = torch.rand(n, generator=g) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


@torch.inference_mode()
def predict(net, x, bs=1000, feats=False):
    net.eval()
    outs = [net(x[i:i + bs], feats=feats) for i in range(0, len(x), bs)]
    return torch.cat(outs)


def train_cnn(xtr_u8, ytr, xte_u8, yte, seed, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = SmallCNN()
    xtr, xte = to_t(xtr_u8), to_t(xte_u8)
    ytr_t = torch.from_numpy(ytr)
    steps = EPOCHS * ((len(xtr) + bs - 1) // bs)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.25)
    hist, t0 = [], time.time()
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xtr), generator=g)
        tot, n = 0.0, 0
        for b in range(0, len(xtr), bs):
            ix = perm[b:b + bs]
            loss = F.cross_entropy(net(augment(xtr[ix], g)), ytr_t[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(ix)
            n += len(ix)
        acc = float((predict(net, xte).argmax(1).numpy() == yte).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "test_acc": acc, "sec": time.time() - t0})
        log(f"  CNN seed{seed} epoch{ep + 1} loss={tot / n:.4f} acc={acc:.4f} ({time.time() - t0:.0f}s)")
    return net, hist, time.time() - t0


def fgsm(net, x, y, eps):
    """x' = clip(x + ε·sign(∇ₓ 손실)) — 손실이 가장 빨리 커지는 방향으로 모든 픽셀을 ε씩 민다."""
    net.eval()
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(net(x), y)
    (gx,) = torch.autograd.grad(loss, x)
    return (x + eps * gx.sign()).clamp(0, 1).detach()


def attack_eval(net, xte_u8, yte, seed=0, bs=500):
    net.eval()
    x, y = to_t(xte_u8), torch.from_numpy(yte)
    g = torch.Generator().manual_seed(seed)
    res = {}
    with torch.no_grad():
        p0 = torch.cat([F.softmax(net(x[i:i + bs]), 1) for i in range(0, len(x), bs)])
    for e in EPS:
        eps = e / 255
        adv = torch.cat([fgsm(net, x[i:i + bs], y[i:i + bs], eps) for i in range(0, len(x), bs)])
        noise = (x + eps * (torch.randint(0, 2, x.shape, generator=g).float() * 2 - 1)).clamp(0, 1)
        pa, pn = predict(net, adv).argmax(1), predict(net, noise).argmax(1)
        res[f"{e}/255"] = {"acc_fgsm": float((pa == y).float().mean()), "acc_random": float((pn == y).float().mean())}
        log(f"  eps {e}/255: {res[f'{e}/255']}")
    # 화면용 예시: 원래 90% 이상 확신하며 맞혔는데 ε=2/255에 틀리는 사진 — 종류마다 첫 번째 것
    eps = 2 / 255
    adv = torch.cat([fgsm(net, x[i:i + bs], y[i:i + bs], eps) for i in range(0, len(x), bs)])
    with torch.no_grad():
        pa = torch.cat([F.softmax(net(adv[i:i + bs]), 1) for i in range(0, len(x), bs)])
    ok = (p0.argmax(1) == y) & (p0.max(1).values >= 0.9) & (pa.argmax(1) != y)
    res["flip_at_2_of_confident"] = float(ok.sum() / ((p0.argmax(1) == y) & (p0.max(1).values >= 0.9)).sum())
    ex = []
    for c in range(10):
        hit = torch.nonzero(ok & (y == c)).flatten()
        if len(hit):
            i = int(hit[0])
            ex.append({"test_index": i, "label": c, "p_orig": float(p0[i, c]), "pred_adv": int(pa[i].argmax()),
                       "p_adv": float(pa[i].max()), "p_adv_true": float(pa[i, c])})
    res["examples_eps2"] = ex
    arrays = {"adv_eps2_examples": (adv[[e["test_index"] for e in ex]].numpy() * 255).round().astype(np.uint8)}
    return res, arrays


# ---------------------------------------------------------------- ResNet-18 (ImageNet 사전학습)
@torch.inference_mode()
def resnet_feats(x_u8, bs=64):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    m.fc = nn.Identity()  # 마지막 분류층 떼고, 바로 앞 512개 특징만
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out, t = [], time.time()
    for i in range(0, len(x_u8), bs):
        xb = F.interpolate(to_t(x_u8[i:i + bs]), size=224, mode="bilinear", align_corners=False)
        out.append(m((xb - mean) / std))
        if (i // bs) % 100 == 0:
            log(f"    resnet {i}/{len(x_u8)} ({time.time() - t:.0f}s)")
    return torch.cat(out).numpy()


def l2n(f):
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- 실행
def main():
    t_all = time.time()
    OUT.mkdir(exist_ok=True)
    A = {}  # 화면용 배열
    R["env"] = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                "sklearn": sklearn.__version__, "skimage": skimage.__version__, "numpy": np.__version__,
                "machine": platform.machine(), "threads": torch.get_num_threads(), "date": time.strftime("%Y-%m-%d")}

    log("P0. MNIST pixels, 1-NN")
    mx, my, mxt, myt = load_mnist()
    R["P0_mnist_pixels"], _, _ = knn_eval("mnist", mx.reshape(len(mx), -1) / 255, my, mxt.reshape(len(mxt), -1) / 255, myt)

    xtr, ytr, xte, yte, classes = load_cifar()
    R["data"] = {"train": len(xtr), "test": len(xte), "classes": classes, "classes_ko": CLASSES_KO,
                 "numbers_per_image": int(np.prod(xtr.shape[1:]))}
    xdk = darken(xte)
    A["test_labels"] = yte
    first = [int(np.nonzero(yte == c)[0][0]) for c in range(10)]  # 종류마다 첫 번째 시험 사진 (예시 고르는 규칙)
    A["query_index"] = np.array(first)

    log("P. CIFAR pixels, 1-NN")
    ptr, pte = xtr.reshape(len(xtr), -1) / 255, xte.reshape(len(xte), -1) / 255
    R["P_pixels"], idx, dist = knn_eval("pixels", ptr, ytr, pte, yte, {"dark": xdk.reshape(len(xdk), -1) / 255})
    A["nn_pixels"], A["nn_pixels_dist"] = idx, dist
    # L1 거리도 참고로 (CS231n 강의 노트에 L1 1-NN 38.6%로 나와서 비교용)
    l1 = []
    gtr = torch.as_tensor(ptr, dtype=torch.float32)
    for i in range(0, len(pte), 250):
        l1.append(torch.cdist(torch.as_tensor(pte[i:i + 250], dtype=torch.float32), gtr, p=1).argmin(1))
    R["P_pixels"]["acc_1nn_L1"] = float((ytr[torch.cat(l1).numpy()] == yte).mean())
    log(f"  L1: {R['P_pixels']['acc_1nn_L1']}")
    # 같은 사진을 어둡게 한 것까지의 거리 vs 픽셀로 제일 가까운 학습 사진까지의 거리
    d_dark = np.linalg.norm(pte - xdk.reshape(len(xdk), -1) / 255, axis=1)
    # 픽셀로 제일 닮은 사진은 '평균 색'이 얼마나 비슷한가 (아무 학습 사진과 비교, 0~255 척도, RGB 채널별 평균 절대 차이)
    mq = xte.reshape(len(xte), -1, 3).mean(1)
    rnd = np.random.default_rng(0).integers(0, len(xtr), len(xte))
    R["P_pixels"]["mean_color_diff_nn"] = float(np.abs(mq - xtr[idx[:, 0]].reshape(len(xte), -1, 3).mean(1)).mean())
    R["P_pixels"]["mean_color_diff_random"] = float(np.abs(mq - xtr[rnd].reshape(len(xte), -1, 3).mean(1)).mean())
    R["P_pixels"]["dark_farther_than_nn"] = float((d_dark > dist[:, 0]).mean())
    R["P_pixels"]["query_examples"] = [{"test_index": i, "d_dark": float(d_dark[i]), "d_nn": float(dist[i, 0]),
                                        "nn_label": int(ytr[idx[i, 0]])} for i in first]

    log("H1. color histogram, 1-NN")
    c = cached("colorhist", lambda: {"tr": color_hist(xtr), "te": color_hist(xte), "dk": color_hist(xdk)})
    R["H1_colorhist"], A["nn_colorhist"], _ = knn_eval("colorhist", c["tr"], ytr, c["te"], yte, {"dark": c["dk"]})
    R["H1_colorhist"]["feature_s"] = float(c["_sec"])

    log("H2. HOG, 1-NN")
    h = cached("hog", lambda: {"tr": hog_feats(xtr), "te": hog_feats(xte), "dk": hog_feats(xdk)})
    R["H2_hog"], A["nn_hog"], _ = knn_eval("hog", h["tr"], ytr, h["te"], yte, {"dark": h["dk"]})
    R["H2_hog"]["feature_s"] = float(h["_sec"])

    log("L1. small CNN (CIFAR-10 train only)")
    runs = []
    for s in SEEDS:
        p = CACHE / f"cnn_seed{s}.pt"
        if p.exists():
            ck = torch.load(p)
            net = SmallCNN()
            net.load_state_dict(ck["state"])
            hist, sec = ck["hist"], ck["sec"]
        else:
            net, hist, sec = train_cnn(xtr, ytr, xte, yte, s)
            CACHE.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "hist": hist, "sec": sec}, p)
        logits = predict(net, to_t(xte))
        run = {"seed": s, "test_acc": float((logits.argmax(1).numpy() == yte).mean()),
               "test_acc_dark": float((predict(net, to_t(xdk)).argmax(1).numpy() == yte).mean()),
               "train_s": sec, "hist": hist}
        ftr, fte = l2n(predict(net, to_t(xtr), feats=True).numpy()), l2n(predict(net, to_t(xte), feats=True).numpy())
        fdk = l2n(predict(net, to_t(xdk), feats=True).numpy())
        kn, idx, _ = knn_eval(f"cnn feats seed{s}", ftr, ytr, fte, yte, {"dark": fdk})
        run["knn"] = kn
        runs.append(run)
        if s == SEEDS[0]:
            net0, A["nn_cnn"], cnn_te = net, idx, fte
    acc = np.array([r["test_acc"] for r in runs])
    R["L1_cnn"] = {"runs": runs, "params": sum(p.numel() for p in net0.parameters()), "epochs": EPOCHS,
                   "test_acc_mean": float(acc.mean()), "test_acc_std": float(acc.std(ddof=0)),
                   "test_acc_dark_mean": float(np.mean([r["test_acc_dark"] for r in runs])),
                   "knn_acc_1nn_mean": float(np.mean([r["knn"]["acc_1nn"] for r in runs])),
                   "knn_acc_1nn_dark_mean": float(np.mean([r["knn"]["acc_1nn_dark"] for r in runs])),
                   "train_s_mean": float(np.mean([r["train_s"] for r in runs]))}
    log(f"  CNN mean acc {acc.mean():.4f} ± {acc.std():.4f}")
    # 화면용: 첫 층 필터, 특징 맵(종류별 첫 사진)
    A["cnn_conv1"] = net0.b1[0].weight.detach().numpy()
    with torch.inference_mode():
        net0.eval()
        m1, m2, m3 = net0(to_t(xte[first]), maps=True)
    A["cnn_map1"], A["cnn_map2"], A["cnn_map3"] = m1.numpy(), m2.numpy(), m3.numpy()

    log("덤2. FGSM vs random noise (seed 0 CNN)")
    R["fgsm"], arr = attack_eval(net0, xte, yte)
    A.update(arr)

    log("L2. ResNet-18 ImageNet features")
    rz = cached("resnet18", lambda: {"tr": resnet_feats(xtr), "te": resnet_feats(xte), "dk": resnet_feats(xdk)})
    R["L2_resnet18"], A["nn_resnet"], _ = knn_eval("resnet18", l2n(rz["tr"]), ytr, l2n(rz["te"]), yte, {"dark": l2n(rz["dk"])})
    R["L2_resnet18"]["feature_s"] = float(rz["_sec"])
    R["L2_resnet18"]["weights"] = "torchvision ResNet18_Weights.IMAGENET1K_V1"
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    A["resnet_conv1"] = m.conv1.weight.detach().numpy()

    log("덤3. t-SNE (first test images)")
    n = TSNE_N
    for name, f in [("pixels", PCA(50, random_state=0).fit_transform(pte[:n])), ("cnn", cnn_te[:n]), ("resnet", l2n(rz["te"][:n]))]:
        t = time.time()
        A[f"tsne_{name}"] = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(f).astype(np.float32)
        log(f"  tsne {name} {time.time() - t:.0f}s")

    R["total_s"] = time.time() - t_all
    name = "results_quick" if QUICK else "results"
    (OUT / f"{name}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    np.savez_compressed(OUT / f"{name}_arrays.npz", **A)
    log("saved", OUT / f"{name}.json")


if __name__ == "__main__":
    main()
