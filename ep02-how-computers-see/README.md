# EP.02 컴퓨터는 이미지를 어떻게 이해할까?

판정 방식은 하나로 고정합니다 — **제일 닮은 사진 한 장을 찾아서 그 이름표를 따라 하기** (1-최근접 이웃, 유클리드 거리).
바꾸는 건 사진을 무슨 숫자로 바꿔서 비교하느냐(= 컴퓨터의 '눈')뿐이에요. 데이터는 CIFAR-10 (32×32 컬러 사진, 10종, 학습용 5만 · 시험용 1만).

## 결과 (실측 · 시험 사진 10,000장)

| 눈 (사진을 바꾼 숫자) | 숫자 개수 | 1-NN 정확도 | 5-NN 다수결 | 사진을 어둡게(×0.6) 1-NN |
|---|---|---|---|---|
| P0. MNIST 픽셀 (비교용) | 784 | 96.9% | 97.0% | — |
| P. 픽셀 그대로 | 3072 | 35.4% | 35.1% | 19.0% |
| H1. 색 히스토그램 (8×8×8) | 512 | 31.8% | 34.2% | 19.7% |
| H2. HOG (8px 칸, 방향 9, 2×2 블록) | 324 | 46.4% | 48.0% | 46.0% |
| L1. 작은 CNN 특징 (CIFAR-10 학습용만, 시드 3개 평균) | 256 | 86.8% | 88.0% | 83.9% |
| L2. ResNet-18 특징 (ImageNet 사전학습) | 512 | 82.1% | 84.7% | 78.8% |

- 찍기 = 10%. 픽셀 1-NN은 L1 거리로 재면 38.6% (CS231n 강의 노트의 38.6% / 35.4%와 같은 실험).
- 픽셀 1-NN이 틀리는 방향: 자동차 1,000장 중 '자동차' 218장 · '배' 204장, 트럭 1,000장 중 '트럭' 199장 · '배' 207장.
- 픽셀로 제일 닮은 사진은 평균 색이 질문 사진과 거의 같음: 칸 평균 색 차이 8.2 (아무 학습 사진은 38.8, 0~255 척도).
- 시험 사진의 78%는 '어둡게 한 자기 자신'까지 거리보다 '픽셀로 제일 가까운 학습 사진'까지 거리가 더 짧음.
- 작은 CNN이 직접 맞히기: 88.07% ± 0.19%p (시드별 88.20% / 87.81% / 88.21%), 어둡게 85.7%. 합성곱 6층 + 완전연결 2층, 학습할 숫자 814,570개, 10에폭, 무작위 자르기·좌우 뒤집기만 (밝기 바꾸기는 안 함), 학습 한 번 33분.

## CNN 속이기: FGSM vs 같은 세기 무작위 노이즈 (시드 0 CNN, 원래 88.20%)

$x' = \mathrm{clip}(x + \varepsilon \cdot \mathrm{sign}(\nabla_x L))$ — 모든 픽셀을 손실이 커지는 방향으로 ε씩 밉니다 (Goodfellow et al., 2015).

| ε (0~255 척도) | FGSM | 무작위 ±ε |
|---|---|---|
| ε = 1/255 | 55.5% | 88.1% |
| ε = 2/255 | 30.9% | 88.0% |
| ε = 4/255 | 10.8% | 87.2% |
| ε = 8/255 | 4.2% | 81.8% |

원래 90% 이상 확신하며 맞히던 사진 중 ε = 2/255에 답이 바뀐 비율: 55.7%

## 영상에 나온 사진 (시험 사진 번호)

- 콜드 오픈의 트럭 = #6542: 픽셀로 제일 닮은 학습 사진 5장은 전부 '개', CNN 특징으로는 5장 전부 '트럭' (`results_arrays.npz`의 `nn_pixels` · `nn_cnn` = 가까운 학습 사진 번호 5개).
- 노이즈로 속인 트럭 = #14: 트럭 99.8% → ε = 2/255 FGSM 뒤 '배' 94.2% (`results.json`의 `fgsm.examples_eps2`).

## 실행

```bash
pip install -r ../requirements.txt
python3 see.py           # 처음엔 2시간 넘게 걸림 (4코어 CPU: CNN 학습 33분 × 시드 3개 + ResNet-18 특징 뽑기 약 32분). CIFAR-10(170MB)과 ResNet-18 가중치는 처음 실행 때 data/에 내려받음
python3 see.py --quick   # 동작 확인용 (데이터 일부, 몇 분)
```

중간 결과(특징·CNN 가중치)는 `data/cache/`에 저장돼서, 끊겨도 다시 돌리면 이어서 합니다. 결과는 `out/results.json`, 화면용 배열은 `out/results_arrays.npz`.
실행 환경: ARM Neoverse-N1 ×4 (Oracle Cloud), GPU 없음, Python 3.12.3, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, scikit-learn 1.8.0, scikit-image 0.26.0, NumPy 2.4.3 (2026-12-16).
하드웨어와 라이브러리 버전에 따라 소수점 아래 숫자는 조금 다를 수 있어요.

## 참고 자료

- Krizhevsky (2009). Learning Multiple Layers of Features from Tiny Images. Tech. report, Univ. of Toronto. (CIFAR-10)
- Cover & Hart (1967). Nearest neighbor pattern classification. *IEEE Trans. Information Theory* 13(1).
- Stanford CS231n 강의 노트, [Image Classification](https://cs231n.github.io/classification/)
- Dalal & Triggs (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
- Hubel & Wiesel (1959). Receptive fields of single neurones in the cat's striate cortex. *J. Physiol.* 148(3). · Hubel (1981) Nobel lecture.
- Fukushima (1980). Neocognitron. *Biological Cybernetics* 36.
- He, Zhang, Ren & Sun (2016). Deep Residual Learning for Image Recognition. *CVPR*. · torchvision [`ResNet18_Weights.IMAGENET1K_V1`](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- Zeiler & Fergus (2014). Visualizing and Understanding Convolutional Networks. *ECCV*.
- van der Maaten & Hinton (2008). Visualizing Data using t-SNE. *JMLR* 9.
- Goodfellow, Shlens & Szegedy (2015). Explaining and Harnessing Adversarial Examples. *ICLR*.
- Potter, Wyble, Hagmann & McCourt (2014). Detecting meaning in RSVP at 13 ms per picture. *Atten. Percept. Psychophys.* 76(2).
