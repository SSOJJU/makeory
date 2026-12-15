# Makeory (메이커리)

유튜브 채널 **Makeory(메이커리)**의 실습 코드 저장소예요. 딥러닝을 사용법보다 **왜 그렇게 작동하는지**부터, 개념 · 수식 · 코드 · 실제 실험을 이어서 파헤칩니다.

- 영상에 나오는 실험 수치는 전부 이 저장소의 코드를 실제로 돌린 결과예요. 결과 파일(`out/`)도 함께 올려 둡니다.
- 회차마다 폴더 하나: 코드, 결과, 참고 자료가 들어 있어요.

| 회차 | 주제 | 폴더 |
|---|---|---|
| EP.01 | AI, 머신러닝, 딥러닝은 무엇이 다를까? | [`ep01-ai-ml-dl`](ep01-ai-ml-dl) |

## 시작하기

```bash
git clone https://github.com/SSOJJU/makeory.git
cd makeory
pip install -r requirements.txt
cd ep01-ai-ml-dl && python3 three_ways.py
```

GPU 없이 CPU만으로 돌아가게 만들었어요(EP.01 기준).

---

**English** — Companion code for the Korean YouTube channel *Makeory*. Each episode folder contains runnable experiments and the exact results shown in the video. EP.01 compares hand-written rules, classic machine learning (logistic regression, HOG + linear SVM) and a small CNN on MNIST.

License: MIT (code). MNIST is downloaded at runtime via torchvision and is not redistributed here.
