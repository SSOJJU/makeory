# Makeory (메이커리)

유튜브 채널 **Makeory(메이커리)**의 실습 코드 저장소예요. 딥러닝을 사용법보다 **왜 그렇게 작동하는지**부터, 개념 · 수식 · 코드 · 실제 실험을 이어서 파헤칩니다.

- 영상에 나오는 실험 수치는 전부 이 저장소의 코드를 실제로 돌린 결과예요. 결과 파일(`out/`)도 함께 올려 둡니다.
- 회차마다 폴더 하나: 코드, 결과, 참고 자료가 들어 있어요.

| 회차 | 주제 | 폴더 |
|---|---|---|
| EP.01 | AI, 머신러닝, 딥러닝은 무엇이 다를까? | [`ep01-ai-ml-dl`](ep01-ai-ml-dl) |
| EP.02 | 컴퓨터는 이미지를 어떻게 이해할까? | [`ep02-how-computers-see`](ep02-how-computers-see) |
| EP.03 | 텐서와 행렬 연산 | [`ep03-tensors-matmul`](ep03-tensors-matmul) |
| EP.04 | 미분과 경사 하강법 | [`ep04-gradient-descent`](ep04-gradient-descent) |
| EP.05 | 역전파 해부 | [`ep05-backprop`](ep05-backprop) |
| EP.06 | 초기화와 활성 함수 | [`ep06-init-activation`](ep06-init-activation) |
| EP.07 | 옵티마이저 해부 | [`ep07-optimizers`](ep07-optimizers) |
| EP.08 | 과적합과 정규화 (번외: 혈액 세포로) | [`ep08-overfitting`](ep08-overfitting) |
| EP.09 | 배치 정규화 (앙코르: 혈액 세포로) | [`ep09-batchnorm`](ep09-batchnorm) |

## 시작하기

```bash
git clone https://github.com/SSOJJU/makeory.git
cd makeory
pip install -r requirements.txt
cd ep01-ai-ml-dl && python3 three_ways.py
```

GPU 없이 CPU만으로 돌아가게 만들었어요. EP.02 전체 실험은 4코어 CPU로 2시간 넘게 걸려요 (`--quick`은 몇 분).

---

**English** — Companion code for the Korean YouTube channel *Makeory*. Each episode folder contains runnable experiments and the exact results shown in the video. EP.01 compares hand-written rules, classic machine learning (logistic regression, HOG + linear SVM) and a small CNN on MNIST. EP.02 keeps one classifier fixed (1-nearest neighbor on CIFAR-10) and swaps only the features: raw pixels, color histograms, HOG, learned CNN features and ImageNet ResNet-18 features, plus FGSM adversarial noise vs. random noise. EP.03 measures tensors and matrix multiplication: one network layer as for loops vs. a single matmul, memory layout (view/stride), broadcasting pitfalls, and convolution as unfold + matmul. EP.04 retrains that network from scratch with gradient descent and measures derivatives (finite differences vs. floating-point rounding), learning rates, batch sizes, and numerical gradients vs. backpropagation for all 101,770 parameters. EP.05 writes backpropagation by hand in NumPy (six backward lines), checks all 101,770 gradients against PyTorch autograd (max difference 2.1e-17), trains the same network with it (identical 93.91% and identical predictions), times forward vs. backward passes, and shows vanishing gradients in a 20-layer network (sigmoid vs. ReLU vs. ReLU + He initialization). EP.06 dissects weight initialization and activation functions: identical starting weights keep all 128 hidden neurons exactly identical (difference 0.0), signal size across 20 layers for std 0.01 / Xavier / 1, why 128 random ±1 coins sum to √128, why ReLU needs He (2/n) instead of Xavier, PyTorch's nn.Linear default (variance 1/(3n)), a six-way activation showdown over three seeds, and the dying-ReLU neurons behind EP.04's learning-rate-2 crash (5 of 128 survive). EP.07 dissects optimizers with step functions written in NumPy: on the valley x² + k·y² (k = 10 / 100 / 1000) plain SGD needs 35 / 388 / 3,641 steps while momentum needs 75 / 88 / 115, RMSprop takes 17 steps on every axis-aligned valley but 983 once the valley is rotated 45°, and Adam lands at 72–149; on MNIST (1 epoch, 3 seeds) momentum reaches 95.7%, Adam 93.3% and SGD 91.1%, Adam stays above 85% over a 300x learning-rate range vs. about 33x for SGD, bias correction keeps Adam's first step at exactly the learning rate (0.00316 without it), and switching EP.06's failed 20-layer seed from SGD to Adam lifts it from 29.5% to 94.3%. EP.08 dissects overfitting and regularization on only 1,000 MNIST digits (784 → 128 → 10, Adam, 200 epochs, 3 seeds): training accuracy reaches 100% at epoch 34 while test accuracy stalls at 89.0%; test loss bottoms out at epoch 21 (0.372) and grows 1.5x by epoch 200 as wrong answers given with over 99% confidence rise from 7 to 220 with the error count almost unchanged; the same network memorizes 1,000 randomly relabeled digits to 100% in 139 epochs on average (4.2x slower than true labels, 11.9% on the test set); on the same 1,000 images L2 adds 0.5 points, dropout 0.5 adds 0.9, early stopping keeps the score while stopping at about one sixth of the epochs, random ±2-pixel shifts add 5.1 (94.1%), all combined reach 94.3%, and simply training on all 60,000 images gives 96.6% with a train-test gap of 0.4 points; L2 shrinks first-layer weights 4x and wipes out the weights on the blank 4-pixel border (0.0457 → 0.0037), and forgetting model.eval() on the dropout model costs about 2 points (90.0% → 88.1%) with 16.2% of test answers changing across five passes. EP.09 dissects batch normalization on EP.06's 20-layer network (784 → 128×19 → 10, SGD 0.1, 1 epoch, 3 seeds): with PyTorch's default initialization the plain network stays at 11.3% for the whole epoch, while one nn.BatchNorm1d per layer, from identical starting weights, reaches 95.1% (94.8 / 95.0 / 95.5) vs. 86.9 / 86.9 / 29.5 for He initialization; batch norm reaches 90% test accuracy in 120–140 steps (He: once, at step 460) at a cost of 8.4 → 12.3 ms per step and 4,864 extra parameters; four hand-written lines match nn.BatchNorm1d within 2e-6; before training, activation size shrinks from 0.18 at layer 1 to 0.05 at layer 19 but stays at exactly 1 with batch norm; across learning rates 0.01–3, He-only collapses from 0.3 while batch norm keeps 94.7% at 0.3 and 71.6% at 3; the layer-19 mean drifts 0.23 per 10 steps with He vs. almost 0 with batch norm, yet injecting Santurkar et al.'s (2018) noise makes it drift 1.4x more than He and it still reaches 89.2% (the same noise without batch norm diverges); forgetting model.eval() is harmless with 10,000-image batches (94.7%) but drops to 71.0% with batches of 10 and 20.9% with batches of 2, and a single image raises an error; batch norm also rescues tiny initial weights (std 0.01: 11.3% → 70.0%). Encore: the same 20-layer net on BloodMNIST blood-cell images scores 19.5% without batch norm (every image labeled as a neutrophil, the most common type), diverges with He initialization, and reaches 74.8% with one batch-norm line per layer.

License: MIT (code). MNIST, CIFAR-10 and the ResNet-18 weights are downloaded at runtime via torchvision and are not redistributed here.
