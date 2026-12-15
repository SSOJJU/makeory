# EP.01 AI, 머신러닝, 딥러닝은 무엇이 다를까?

같은 문제(MNIST 손글씨 숫자 10종, 시험용 1만 장)를 세 가지 방법으로 풀고 실제로 잽니다.

- **A. 규칙 기반**: 사람이 정한 규칙(구멍 수, 구멍 위치, 가로세로 비율, 획 위치). 정답 라벨로 학습하지 않음.
- **B. 머신러닝**: B1 픽셀 그대로 + 로지스틱 회귀, B2 사람이 설계한 특징(HOG) + 선형 SVM. 규제 세기 C는 학습용 6만 장에서 떼어 낸 검증용 1만 장으로 고름.
- **C. 딥러닝**: 픽셀 그대로 + 작은 CNN(PyTorch). 시드 3개로 반복.
- **덤**: 시험 그림을 오른쪽으로 2픽셀 밀고 같은 모델로 다시 잼.

## 결과 (실측)

| 방법 | 입력 | 시험 정확도 | 2픽셀 이동 후 | 학습 시간 |
|---|---|---|---|---|
| A. 규칙 v1 (구멍 개수) | 모양 특징 | 25.2% | — | — |
| A. 규칙 v4 (if 분기 10개) | 모양 특징 | 57.2% | 57.1% | — |
| B1. 로지스틱 회귀 (C=0.1) | 픽셀 784개 | 92.6% | 66.9% | 16초 |
| B2. HOG + 선형 SVM (C=1) | HOG 324개 | 97.3% | 94.6% | 32초 (특징 포함) |
| C. 작은 CNN (3에폭, 시드 3개 평균) | 픽셀 784개 | 98.76% ± 0.20%p | 97.0% | 82초 / 시드 |

실행 환경: ARM Neoverse-N1 x4 (Oracle Cloud), GPU 없음, Python 3.12.3, PyTorch 2.11.0+cu130, scikit-learn 1.8.0, scikit-image 0.26.0 (2026-12-15).
시드별 CNN 정확도: 98.83% / 98.53% / 98.92%.

## 로지스틱 회귀 수식 확인 (`logreg_math.py`)

숫자 k의 점수 $z_k = w_k \cdot x + b_k$, 확률 $p_k = e^{z_k} / \sum_j e^{z_j}$ (소프트맥스), 손실 $L = -\log p_y$ (교차 엔트로피).
손실의 기울기는 $\partial L / \partial w_k = (p_k - [y=k])\,x$ 입니다.

- 기울기 검사: 해석적 기울기와 수치 미분의 최대 상대 오차 2.3e-08 (11개 원소)
- NumPy 직접 구현(미니배치 경사하강법, 학습률 0.5, 배치 128, 5에폭, 규제 없음): 시험 정확도 92.2%, 학습 1.8초. 시작 손실 2.3026 (= -log 0.1)
- scikit-learn 모델에 시험용 첫 장('7')을 넣으면: 점수 $z_7$ = 11.43, 확률 99.6%, 손실 0.0038

## 규칙의 기준값을 손으로 바꾸면 (`threshold_sweep.py`)

규칙 v4에서 '구멍이 위쪽 몇 % 안에 있으면 9' 기준만 바꿔 가며 학습용 6만 장 정확도를 쟀어요 (시험용은 보지 않음).
0.30: 56.0% / 0.34: 56.8% / 0.38: 57.1% / 0.42: 57.0% / 0.46: 56.5% / 0.50: 53.6% / 0.54: 50.1%

## 실행

```bash
pip install -r ../requirements.txt
python3 three_ways.py      # 약 10분 (4코어 CPU). MNIST는 처음 실행 때 data/에 내려받음
python3 logreg_math.py     # 약 1분
python3 threshold_sweep.py # 약 1분
python3 make_figures.py    # out/fig_*.png
```

결과는 `out/`에 저장됩니다. 하드웨어와 라이브러리 버전에 따라 소수점 아래 숫자는 조금 다를 수 있어요.
scikit-learn 1.10부터는 `LogisticRegression`의 `C` 대신 `alpha`(= 1/C)를 쓰는 쪽으로 바뀌는 중이라, 여기서는 1.8.0으로 고정했습니다.

## 참고 자료

- LeCun, Bottou, Bengio, Haffner (1998). Gradient-based learning applied to document recognition. *Proc. IEEE* 86(11). (MNIST)
- Dalal & Triggs (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
- LeCun, Bengio, Hinton (2015). Deep learning. *Nature* 521, 436–444.
- scikit-learn: [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) · scikit-image: [hog](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog) · PyTorch: [Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
