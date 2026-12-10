# Edge tracking of far, small pedestrians (한국어 요약)

[English](README.md) | **한국어**

## v0.3.0에서 바뀐 것

- **S3x-v2**(`yolov8n_s3x_v2`): 기존 S3x의 학습 방법에 두 가지 방법을 추가했다. P3 gradient damping은 가장 촘촘한 격자에서 예측하는 P3 head가 backbone과 neck으로 보내는 gradient를 줄인다. 근거리 distillation은 기본 YOLOv8n을 teacher로 두고, 가까운 보행자에 대해서만 큰 물체를 맡는 P4·P5 head의 class 출력이 teacher의 출력을 따라가도록 학습시킨다. 네트워크 구조와 크기, 속도는 S3x와 같다.
  - KITTI에서는 S3x가 놓치던 가까운 보행자를 평균적으로 기본 YOLOv8n 수준까지 회복하고, 멀리 있는 보행자는 기본 모델보다 더 많이 추적한다. ByteTrack 기준 보행자 coverage(추적에 성공한 보행자의 비율)는 0\~10 m에서 S3x 62.1 %, 기본 YOLOv8n 65.8 %, S3x-v2 68.9 %이고, 20\~30 m에서는 기본 YOLOv8n 10.5 %, S3x-v2 15.4 %다. OC-SORT에서도 S3x-v2가 기본 모델보다 0\~10 m에서 3.4 %p, 20\~30 m에서 5.9 %p 높다. 이 KITTI 수치는 모두 세 모델을 같은 seed(난수 시작값) 4개로 학습해 평균한 값이다.
  - DSEC 보행자 HOTA(다중 객체 추적의 표준 지표, 0\~100)는 S3x-v2 33.39, S3x 33.80, 기본 YOLOv8n 27.92다. S3x-v2와 S3x의 차이는 통계적으로 유의하지 않다.
- KITTI에서 추적한 보행자의 거리, 상대 속도, 1초 뒤 위치를 재는 평가를 추가했다([`results/KITTI.md`](results/KITTI.md)).

자세한 내용은 [`results/V2.md`](results/V2.md)에, 전체 변경 내역은 [`CHANGELOG.md`](CHANGELOG.md)에 있다.

![설명 애니메이션: edge device의 카메라, P3 격자의 점 사이에 들어가 검출되지 않는 폭 4 px 보행자, 그 보행자를 잡아내는 S3x 격자](demo/explainer.gif)

*원리를 설명하려고 만든 애니메이션으로, 실제 데이터가 아니다. edge device(Jetson 같은 소형 임베디드 기기)용 416 x 256 저해상도 입력에서는 멀리 있는 보행자의 폭이 4 px 정도밖에 되지 않아, 8 px 간격으로 놓인 P3 격자의 점과 점 사이에 들어가 버릴 수 있다. S3x는 이 가로 간격을 절반으로 줄인다. 실제 영상과 측정 결과는 아래에 있다.*

이 저장소는 멀리 있는 작은 보행자를 edge device에서 추적하는 다중 객체 추적(MOT) 프로젝트다. edge device의 적은 연산량에 맞추기 위해, 영상을 416 x 320(DSEC, 원본 640 x 480)이나 416 x 256(BDD100K 같은 16:9 영상, 원본 1280 x 720)으로 줄여서 검출기에 넣는다. 아래에서 말하는 입력 크기는 이렇게 줄인 크기를 뜻한다.

YOLOv8n과 YOLO11n은 가장 촘촘한 P3 level에서도 8 px 간격의 격자 점에서만 예측을 낸다. 멀리 있는 보행자는 폭이 4\~5 px밖에 되지 않는 경우가 많아서, 두 점 사이에 놓이면 검출되지 않을 수 있다. 즉 검출 여부를 가르는 것은 **보행자의 짧은 변인 폭**이다. **S3x**는 새 연산자 없이 검출기 안 layer 네 개의 stride(convolution이 한 번에 건너뛰는 픽셀 수)만 바꿔서, 이 점들을 가로로는 4 px마다, 세로로는 기존처럼 8 px마다 둔다. 그 대가로 FLOPs(연산량)가 약 11 % 늘어난다.

이 저장소의 주력 모델은 YOLOv8n에 S3x를 적용한 YOLOv8n + S3x다. 파라미터가 2.9M으로 YOLOv8n 크기 그대로인데도, DSEC 보행자 HOTA는 더 큰 YOLOv8s와 0.4점 이내로 차이 나며 이 차이는 통계적으로 유의하지 않다. YOLOv8s는 파라미터가 3.8배 많고, Jetson Orin Nano에서 프레임 하나를 처리하는 시간도 46 % 더 길다(4.79 ms 대 3.27 ms). v0.3.0에서는 S3x-v2를 추가했다. 네트워크는 S3x와 같지만, 학습할 때 P3 gradient damping과 근거리 distillation을 더해 S3x가 KITTI에서 놓치던 가까운 보행자를 평균적으로 기본 YOLOv8n 수준까지 회복했다.

평가에는 데이터셋 네 개를 썼다. 주행 영상인 DSEC·BDD100K, 드론 영상인 VisDrone, 거리 영상인 MOT17이다. 추적기는 ByteTrack과 OC-SORT를 수정하지 않고 그대로 썼다. 추적기 threshold(추적에 넘길 검출을 고르는 score 기준값)는 평가하는 sequence가 아닌 다른 sequence에서 골랐다(cross-fitting). 모델 간 차이는 같은 sequence의 결과끼리 짝지어 비교하는 paired test로 판단했다. 지연 시간은 Jetson Orin Nano에서 직접 측정했다. 응용 예로, 야간 열화상 드론 영상에서 사람을 찾아 추적하고 새로운 사람이 확인될 때마다 경보를 띄우는 [Thermal Watch](apps/thermal_watch/README.md)도 만들었다([데모 영상](https://youtu.be/e3jIqR9ppsA)).

이 문서는 한국어 요약본이다. 수치와 자세한 절차는 영문 [`README.md`](README.md)와 [`results/RESULTS.md`](results/RESULTS.md)를 기준으로 한다.

![DSEC thun_01_b: 멀리 있는 보행자 두 명, 기본 YOLOv8n과 YOLOv8n + S3x 비교](demo/dsec_clear_1.gif)

*효과가 잘 드러나는 구간을 정해 둔 규칙에 따라 고른 장면이다(선정 규칙: [`demo/README.md`](demo/README.md)). DSEC sequence thun_01_b에서 두 모델에 같은 ByteTrack threshold를 썼을 때, 기본 YOLOv8n은 멀리 있는 보행자 두 명(416 x 320 입력에서 약 8 x 20 px)을 이들이 나오는 프레임의 14 %에서만 추적했고, YOLOv8n + S3x는 100 %에서 추적했다. 전체 sequence의 평균은 아래 결과 표에 있다.*
*영상: DSEC (https://dsec.ifi.uzh.ch), CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). 원본 프레임을 잘라 확대하고 모델의 추적 결과를 그려 넣었으며, 원본 라이선스에 따라 이 GIF도 CC BY-SA 4.0으로 공개한다.*

## 핵심 발견: 검출 여부는 짧은 변이 결정한다

edge device용 검출기는 입력 해상도가 낮아서, 멀리 있는 보행자는 입력 영상에서 폭이 몇 픽셀밖에 되지 않는다. 측정해 보니 검출 여부를 가르는 것은 물체를 감싸는 box의 면적이 아니라 짧은 변의 길이였고, 짧은 변이 P3 격자 간격(8 px)보다 짧아지면 검출률이 크게 떨어졌다. 보행자는 폭이, 자동차는 높이가 짧은 변이다.

YOLOv8은 학습할 때 task-aligned assigner(TAL)로 각 물체를 어느 예측 위치가 맡을지 정한다. 이때 물체의 GT box(사람이 표시한 정답 box) 안에 중심이 들어오는 예측 위치, 즉 anchor만 그 물체를 학습한다. P3에서는 anchor가 8 px 간격으로 놓여 있어서, 폭이 이보다 좁은 보행자는 두 anchor 열 사이에 들어갈 수 있다. 그러면 이 보행자를 맡을 anchor가 하나도 없고, 보행자는 오히려 배경으로 학습될 수 있다.

![폭 4.3 px 보행자와 P3 anchor 중심](demo/grid_explainer.png)

*MOT17-02의 361번 프레임. 416 x 256 입력에서 4.3 x 12.6 px인 보행자의 box 안에 기본 모델의 P3 anchor 중심은 하나도 없고, S3x에서는 두 개가 들어간다. 영상과 라벨: MOT17 (https://motchallenge.net), CC BY-NC-SA 3.0 (https://creativecommons.org/licenses/by-nc-sa/3.0/). 비상업적 이용만 허용된다.*

GT box의 크기 분포를 보면(`python -B scripts/short_side_stats.py`), 영상의 긴 변을 416 px로 줄였을 때 VisDrone 보행자의 76 %, MOT17 보행자의 18 %가 짧은 변이 8 px 미만이다.

## 방법: S3x (가로로 촘촘한 P3 격자)

YOLOv8n의 P3 level에서 가로 방향 격자만 두 배로 촘촘하게 바꿨다(세로 stride 8, 가로 stride 4). 기존 그래프에서 stride 네 곳만 바꾸므로 새 연산자가 없고, P4와 P5 level은 그대로이며, FLOPs는 11 % 늘어난다. 가로와 세로의 격자 간격이 달라지므로 anchor 위치, box 좌표 복원(decoding), loss는 축마다 따로 계산한다. YOLO11n에도 같은 방식으로 적용했고, 세로 방향을 촘촘하게 바꾼 S3y를 대조군으로 두었다. 자세한 설계는 [`docs/METHOD.md`](docs/METHOD.md)에 있다.

![YOLOv8n + S3x 구조도: S3x는 P3로 들어가거나 P3에서 나가는 layer 네 개의 stride를 바꾸고, P3 Detect branch를 32 ch로 줄인다](docs/figures/s3x_architecture.png)

## 결과

표의 각 칸은 보행자 HOTA의 차이(S3x − 기본 모델)이고, 앞이 ByteTrack, 뒤가 OC-SORT의 값이다. 추적기 threshold는 cross-fitting으로 정했고, 모델마다 seed 2\~3개로 학습한 결과를 모두 썼다. n.s.는 통계적으로 유의하지 않다는 뜻이다(randomization test에 다중 비교용 Holm 보정을 적용해 p >= 0.05). 표시가 없는 차이는 모두 S3x가 유의하게 높다.

| 데이터셋 (test set) | 검출기, 입력 크기 | 같은 입력 크기의 기본 모델과 비교 | 입력을 키워 FLOPs를 맞춘 기본 모델과 비교 |
|---|---|---|---|
| DSEC-Det test (주행 8개에서 나온 sequence 13개) | YOLOv8n, 416 x 320 | +5.88 / +5.49 | +2.24 / +2.81 (448 x 352) |
| BDD100K MOT val (영상 200개) | YOLOv8n, 416 x 256 | +2.52 / +2.56 | +1.54 / +1.37 (480 x 256) |
| VisDrone2019-MOT test-dev (클립 17개) | YOLOv8n, 640 x 384 | +2.58 / +3.05 | +0.07 / +0.22, n.s. (704 x 384) |
| MOT17 train sequence 7개의 후반부 (전반부로 학습) | YOLOv8n, 416 x 256 | +2.70, n.s. (p 0.125) / +2.12 | -0.51 / +0.77, n.s. (480 x 256) |

S3x는 네 데이터셋 모두에서 같은 입력 크기의 기본 모델보다 보행자 HOTA가 높고, MOT17의 ByteTrack 결과를 빼면 모두 유의하다. 입력을 키워 FLOPs를 맞춘 기본 모델과 비교해도 DSEC·BDD100K에서는 S3x가 유의하게 높지만, VisDrone과 MOT17에서는 유의한 차이가 없다.

다만 **연산량을 두 배 가까이 쓸 수 있다면 입력을 키우는 편이 낫다.** 가로 640 px 입력의 기본 YOLOv8n은 FLOPs가 S3x의 약 2.1배이고, 보행자 HOTA가 S3x보다 DSEC에서 5.25 / 5.10, BDD100K에서 3.06 / 3.38 높다. 이 차이는 BDD100K에서는 유의하고, DSEC에서는 Holm 보정 후 유의하지 않다. 대신 Jetson Orin Nano에서 더 느리다(4.72 ms 대 3.26 ms, 212 FPS 대 307 FPS). 즉 S3x는 edge device의 작은 연산량 안에서 정확도를 높이는 방법이지, 연산량에 여유가 있을 때 입력을 키우는 것을 대신하는 방법은 아니다.

VisDrone과 MOT17에서는 학습을 시작하기 전에 예측을 문서로 먼저 정해 두고 검증했다(pre-registration, [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)). 예측은 두 추적기에서 모두 유의할 때만 맞은 것으로 판정했다. VisDrone에서는 S3x가 기본 모델과 S3y보다 높다는 예측이 둘 다 맞았다. MOT17에서는 S3y보다 높다는 예측만 맞았고, 기본 모델보다 높다는 예측은 ByteTrack에서 유의하지 않아(p 0.062) 확인하지 못했다. 입력을 키워 FLOPs를 맞춘 기본 모델보다 높다는 예측은 두 데이터셋 모두 결론이 나지 않았다.

데모 영상은 효과가 잘 드러나는 구간을 고른 것이다. 전체 평균과 모든 비교 결과는 [`results/RESULTS.md`](results/RESULTS.md)에 있다.

### 다른 경량 검출기와의 비교 (DSEC)

DSEC-Det test에서 추적기별 보행자 HOTA를 비교했다. 입력 크기는 모두 416 x 320이고, 학습 데이터와 학습 반복 횟수, 평가 절차는 위와 같다. 'S3x − 검출기' 열은 같은 추적기에서 S3x의 HOTA에서 그 행 검출기의 HOTA를 뺀 값이므로, 양수면 S3x가 더 높다. n.s.는 이 표의 비교 11개에 Holm 보정을 적용한 뒤 유의하지 않은 차이이고, 나머지는 모두 유의하다. 동등성 검정(TOST, 허용 폭 1.2 HOTA)으로 S3x와 동등하다고 입증된 검출기는 없다.

| 검출기 | 파라미터 [M] | GFLOPs | Jetson FP16 [ms] | FPS | HOTA (ByteTrack) | HOTA (OC-SORT) | S3x − 검출기 (ByteTrack) | S3x − 검출기 (OC-SORT) |
|---|---|---|---|---|---|---|---|---|
| YOLOX-Nano | 0.90 | 0.83 | 3.12 | 321 | 24.47 | 24.22 | +9.34 | +10.20 |
| NanoDet-Plus-m | 1.17 | 1.20 | 4.69 | 213 | 23.89 | 21.47 | +9.91 n.s. | +12.94 |
| YOLO26n | 2.38 | 1.74 | 3.64 | 275 | 28.82 | 30.16 | +4.99 | +4.25 |
| YOLO11n | 2.59 | 2.10 | 3.49 | 287 | 28.29 | 28.84 | +5.52 | +5.58 |
| YOLOv8n | 3.01 | 2.66 | 2.94 | 340 | 27.92 | 28.93 | +5.88 | +5.49 |
| **YOLOv8n + S3x** | 2.92 | 2.95 | 3.27 | 306 | **33.80** | **34.42** | | |
| YOLOX-Tiny | 5.06 | 4.96 | 3.90 | 256 | 33.61 | 33.58 | +0.19 n.s. | +0.84 n.s. |
| YOLOv8s | 11.14 | 9.31 | 4.79 | 209 | 34.15 | 34.03 | -0.35 n.s. | +0.39 n.s. |
| RT-DETR-L | 32.82 | 39.03 | 26.70 | 37 | 39.98 | 40.27 | -6.17 | -5.86 |

- 비교한 검출기 가운데 Jetson에서 S3x보다 빠르면서 더 정확한 것은 없다. RT-DETR-L은 더 정확하지만 8배 느리다.
- 이 표의 지연 시간은 따로 진행한 두 번째 Jetson 측정에서 얻었다. 그 측정에서 S3x는 3.27 ms였고, 아래 지연 시간 표에서는 3.26 ms다.
- YOLOX, NanoDet-Plus, YOLO26n, YOLOv8s, RT-DETR-L은 모델 코드가 이 저장소에 없어서 여기서 다시 학습할 수는 없다. 표의 수치는 `results/stats`에 저장한 통계로 다시 계산할 수 있다. 신뢰구간, 자동차 결과, 그리고 448 x 352 입력 모델, P2 level을 더한 모델, 640 입력 모델과의 비교는 [`results/DETECTORS.md`](results/DETECTORS.md)에 있다.

## Jetson Orin Nano 지연 시간

TensorRT 10.3, FP16, batch 1, 15 W 전력 모드에서 검출기 엔진만 실행해 잰 GPU 연산 시간의 중앙값이다. 전처리, NMS(겹친 검출을 하나로 줄이는 후처리), 추적에 걸리는 시간은 들어 있지 않다. FPS는 1000을 ms 값으로 나눈 것이라 검출기 엔진만으로 낼 수 있는 상한이며, 전체 파이프라인의 프레임률과는 다르다.

| 모델 | 입력 (W x H) | ms | FPS |
|---|---|---|---|
| YOLOv8n | 416 x 320 | 2.94 | 340 |
| YOLOv8n + S3x | 416 x 320 | 3.26 | 307 |
| YOLOv8n, 더 큰 입력 (FLOPs ≈ S3x) | 448 x 352 | 3.13 | 319 |
| YOLOv8n | 640 x 480 | 4.72 | 212 |

FLOPs가 같은 448 x 352 엔진이 S3x보다 조금 빠르다(3.13 ms 대 3.26 ms, 319 FPS 대 307 FPS). FLOPs가 같아도 지연 시간은 다를 수 있다.

## S3x-v2: 근거리 보행자 손실 회복 (v0.3.0)

KITTI는 3D 라벨이 있어서 보행자마다 카메라로부터의 거리를 알 수 있다. 이 거리를 기준으로 결과를 나눠 보니, S3x는 기본 YOLOv8n보다 가까운 보행자를 덜 추적했다. KITTI의 sequence는 두 fold(A, B)로 나누고, 각 fold는 다른 fold로 학습한 모델로 평가했다. S3x가 놓친 가까운 보행자는 대부분 fold A의 한 sequence에 나오는 보행자 무리였고, fold A를 평가한 모델은 학습 때 이런 장면을 본 적이 없었다. S3x는 이 보행자들의 box 위치는 제대로 찾았지만, P4·P5 level에서 매긴 score가 기본 모델보다 낮았다. S3x-v2(`yolov8n_s3x_v2`, [`efpmot/models/v2.py`](efpmot/models/v2.py))는 기존 S3x의 학습 방법에 다음 두 가지 방법을 추가하고, 네트워크는 S3x 그대로 둔다.

- P3 gradient damping은 P3 head가 backbone과 neck으로 보내는 gradient를 0.25배로 줄인다. P3 head 자체의 파라미터는 gradient를 그대로 받아 학습된다. 이 방법은 S3x 격자가 주는 원거리 성능 향상을 유지하는 역할을 한다.
- 근거리 distillation은 같은 데이터로 학습한 기본 YOLOv8n을 teacher로 고정해 두고, 학습 batch마다 student(학습 중인 S3x-v2)와 함께 돌린다. 입력 영상에서 높이가 64 px 이상인 GT box 안의 P4·P5 anchor에서만, student의 class 출력이 teacher가 낸 확률을 따라가도록 binary cross-entropy loss를 더한다. KITTI에서 높이 64 px 이상이면 대략 10 m보다 가까운 보행자다. P3 level과 배경, 작은 물체에는 이 loss를 적용하지 않는다. teacher는 학습할 때 `scripts/train.py --teacher`로 지정한다.

![S3x-v2: 학습할 때는 P3 gradient damping과 근거리 distillation을 쓰고, inference에는 S3x 네트워크만 쓴다](docs/figures/s3x_v2_framework.png)

| | YOLOv8n | YOLOv8n + S3x | S3x-v2 |
|---|---|---|---|
| KITTI 보행자 coverage, 0\~10 m (%), ByteTrack / OC-SORT | 65.8 / 69.2 | 62.1 / 65.8 | **68.9** / **72.6** |
| KITTI 보행자 coverage, 20\~30 m (%), ByteTrack / OC-SORT | 10.5 / 11.2 | 11.2 / 12.3 | **15.4** / **17.1** |
| KITTI 근거리 검출률, 0\~10 m (%), 추적기 없이 검출기만 | 71.9 | 67.0 | 72.0 |
| KITTI 보행자 HOTA, ByteTrack / OC-SORT | 32.96 / 33.68 | 32.96 / 32.57 | **35.05** / **34.98** |
| DSEC 보행자 HOTA, ByteTrack / OC-SORT | 27.92 / 28.93 | **33.80** / **34.42** | 33.39 / 33.18 |

coverage는 프레임마다 라벨이 있는 보행자 가운데, track의 box와 IoU(겹친 넓이의 비율)가 0.5 이상인 보행자의 비율이다. 근거리 검출률은 추적기 없이 검출기 출력만으로 잰 값으로, 0\~10 m 보행자 가운데 가장 많이 겹치는 검출이 IoU 0.5 이상이고 score도 0.5 이상인 보행자의 비율이다. KITTI에서는 세 모델 모두 같은 seed 2\~5로 학습했다. S3x가 원거리에서 얻는 향상은 학습 seed에 따라 크게 달라서, seed 2\~5에서는 20\~30 m에서 기본 모델보다 0.7 %p 높은 데 그친다(seed 0·1에서는 +7.4 %p, [`results/KITTI.md`](results/KITTI.md)). DSEC에서는 S3x를 seed 2개, S3x-v2와 기본 모델을 seed 3개로 학습했고, 추적기 threshold는 cross-fitting으로 정했다.

- KITTI에서 S3x-v2의 coverage는 기본 YOLOv8n보다 0\~10 m에서 ByteTrack 3.1 %p [+1.4, +4.9], OC-SORT 3.4 %p [+1.6, +5.3] 높고, 20\~30 m에서 각각 4.9 %p [+2.2, +8.1], 5.9 %p [+2.9, +9.3] 높다. 대괄호 안은 95 % 신뢰구간이다.
- 두 방법은 함께 써야 효과가 있다. damping만 쓰면 0\~10 m coverage가 여전히 기본 모델보다 1.6 %p 낮다. distillation만 쓰면 가까운 보행자는 회복되지만 원거리 성능 향상이 사라진다. 두 방법을 기본 YOLOv8n에 그대로 적용하면 원거리 성능 향상이 생기지 않으므로, 원거리 향상은 S3x 격자에서 나온다.
- seed 6·7로 학습한 모델까지 더하면, 0\~10 m에서 S3x-v2와 기본 모델의 coverage 차이는 ByteTrack +1.4 %p [−0.0, +2.8], OC-SORT +2.5 %p [+1.0, +4.0]로 줄어든다. seed별로 보면 근거리 검출률이 기본 모델보다 3.5 %p 낮은 경우부터 2.8 %p 높은 경우까지 있다. 따라서 S3x-v2의 근거리 성능은 평균적으로 기본 모델 수준이며, 학습할 때마다 항상 그렇다고 보장할 수는 없다.
- DSEC에서 S3x-v2와 S3x의 보행자 HOTA 차이(S3x-v2 − S3x)는 ByteTrack −0.41 [−2.98, +1.75], OC-SORT −1.24 [−4.44, +2.42]로 유의하지 않다. 다만 두 모델이 동등하다는 것까지 입증하지는 못했다.
- S3x의 근거리 성능 저하는 KITTI fold A에서만 나타났고, fold B와 DSEC, VisDrone에서는 나타나지 않았다. 또 S3x-v2를 학습하려면 teacher로 쓸 기본 모델이 필요하다. 학습이 끝난 뒤 inference(실제로 예측하는 단계)에는 teacher가 필요 없다.

원인을 찾은 과정, 비교한 모든 조건, 효과가 없어 버린 후보는 [`results/V2.md`](results/V2.md)에 있다. KITTI에서 잰 거리, 속도, 1초 뒤 위치의 오차는 [`results/KITTI.md`](results/KITTI.md)에 있다.

## 응용: Thermal Watch

[![Thermal Watch 데모 영상](apps/thermal_watch/media/thermal_watch_demo.jpg)](https://youtu.be/e3jIqR9ppsA)

**[YouTube에서 데모 영상 보기 (43초)](https://youtu.be/e3jIqR9ppsA)**

*HIT-UAV의 야간 비행 녹화 두 개(고도 70 m, 130 m)로 돌린 실시간 화면과 검토 화면이다. 두 녹화 모두 학습에 쓰지 않았고, 영상에 나오는 두 장면은 앱 화면을 보여 주려고 직접 골랐다. 영상: HIT-UAV (Suo et al., Scientific Data 2023), CC BY 4.0.*

[`apps/thermal_watch`](apps/thermal_watch/README.md)는 드론에서 찍은 열화상 영상(LWIR, 640 x 512)에 S3x를 돌려 사람을 찾는 앱이다. 드론 자체의 움직임을 보정한 좌표에서 사람을 추적하고, 새로운 사람이 확인되면 그 사람을 확대한 사진과 추정 거리를 붙여 경보를 띄운다. 6초 넘게 놓쳤다가 다시 잡힌 사람에게는 경보를 한 번 더 띄운다. 모든 경보는 검토 화면의 timeline에 남는다. HIT-UAV에는 추적 ID 라벨이 없어 추적 성능은 평가할 수 없으므로, 학습에 쓰지 않은 녹화로 검출 성능만 평가했다. 지표는 사람 AP50(IoU 0.5 기준의 평균 정밀도)이고 입력 크기는 416 x 320이다.

| | YOLOv8n | YOLOv8n + S3x |
|---|---|---|
| 학습에 쓰지 않은 녹화 (fold 2개 x seed 3개) | 55.8 | **62.9** |
| 학습에 없던 고도 (60\~90 m로 학습, 100\~130 m에서 평가) | 28.5 | **34.1** |

FLOPs를 맞추려고 448 x 352로 입력을 키운 기본 YOLOv8n은 각각 60.2, 28.8이다. 모든 모델과 seed의 결과는 [`results/HITUAV.md`](results/HITUAV.md)에 있다.

## 문서 안내

아래 그림은 문서를 목적에 따라 나눈 것이다. 왼쪽 열에는 결과와 방법을 읽을 때 볼 문서를, 오른쪽 열에는 공개한 모델을 실행하거나 결과를 재현할 때 볼 문서를 모았다. 각 상자에는 먼저 읽을 문서부터 차례로 적었다. 그림 아래 표에서는 같은 문서를 링크로 바로 열 수 있다. 한국어 요약본인 이 문서를 빼면 모두 영어 문서다.

![문서 지도: README_ko.md에서 출발해 읽기(결과, 방법과 평가)와 실행하기(사용, 재현)로 나뉜다](docs/figures/doc_map_ko.png)

| 찾는 내용 | 문서 |
|---|---|
| 모든 추적 성능 비교와 신뢰구간, 검정 결과 | [`results/RESULTS.md`](results/RESULTS.md) |
| 다른 경량 검출기와의 비교 (DSEC) | [`results/DETECTORS.md`](results/DETECTORS.md) |
| KITTI에서 잰 보행자의 거리, 속도, 1초 뒤 위치 오차 | [`results/KITTI.md`](results/KITTI.md) |
| HIT-UAV 열화상 드론 영상에서 사람을 검출한 결과 | [`results/HITUAV.md`](results/HITUAV.md) |
| 데모 영상을 고른 기준 | [`demo/README.md`](demo/README.md) |
| S3x의 설계 근거와 관련 선행 연구 | [`docs/METHOD.md`](docs/METHOD.md) |
| S3x-v2에서 바꾼 점과 그 이유 | [`results/V2.md`](results/V2.md) |
| 추적기 threshold를 고르고 모델 간 차이를 검정하는 방법 | [`docs/PROTOCOL.md`](docs/PROTOCOL.md) |
| VisDrone과 MOT17에서 학습 전에 정해 둔 예측과 판정 기준 | [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) |
| 시도했지만 채택하지 않은 방법과 그 이유 | [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) |
| 공개한 가중치의 사용법, 평가 결과, 이용 조건 | [`release_assets/MODEL_CARD.md`](release_assets/MODEL_CARD.md) |
| Jetson에서 TensorRT 엔진을 만들고 지연 시간을 재는 방법 | [`deploy/jetson/README.md`](deploy/jetson/README.md) |
| Thermal Watch 실행 방법 | [`apps/thermal_watch/README.md`](apps/thermal_watch/README.md) |
| 버전별 변경 내역 | [`CHANGELOG.md`](CHANGELOG.md) |
| 결과를 재현하는 방법 | [`docs/DATA.md`](docs/DATA.md)를 읽은 뒤 [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |
| 이 저장소의 코드를 원래 연구 코드의 출력과 대조한 기록 | [`docs/PORT_VERIFICATION.md`](docs/PORT_VERIFICATION.md) |

## 설치와 재현

```bash
# 먼저 https://pytorch.org 안내에 따라 CUDA용 PyTorch를 설치한다
pip install -e .
python -B -m unittest discover -s tests                        # CPU에서 실행, 데이터셋 필요 없음
python -B apps/thermal_watch/tests/test_thermal_watch.py       # 앱 테스트, CPU에서 실행
python -B scripts/compare.py --table results/contrasts.yaml    # 모든 결과 표를 CPU에서 다시 만든다
python -B scripts/compare.py --detectors results/contrasts_detectors.yaml   # 다른 검출기 비교표
python -B scripts/evaluate_hituav.py --table                   # HIT-UAV 결과 표
```

데이터셋은 저장소에 들어 있지 않다. 데이터를 내려받는 곳과 변환 방법은 [`docs/DATA.md`](docs/DATA.md)에, 전체 재현 절차는 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)에 있다. KITTI 결과(거리 평가, S3x-v2)를 재현하려면 KITTI 데이터를 받아 fold별로 모델을 학습해야 한다(`docs/REPRODUCE.md`의 KITTI 절). S3x-v2의 DSEC 비교는 저장된 통계만으로 바로 다시 계산할 수 있다(`python -B scripts/compare.py --one dsec v8n 416s3xv2 416s3x --cls pedestrian`).

## 가중치

이 저장소의 GitHub Releases에 YOLOv8n 가중치 9개(모두 seed 0)를 올려 두었다. DSEC, MOT17, HIT-UAV(녹화 단위로 나눈 fold 두 개)로 학습한 기본 모델과 S3x 가중치 8개, 그리고 v0.3.0에서 추가한 DSEC용 S3x-v2 가중치 1개(`yolov8n_s3x_v2_dsec_416x320_s0.pt`)다. S3x-v2는 DSEC 기본 모델 가중치를 teacher로 써서 학습했고, teacher는 S3x-v2를 다시 학습할 때만 필요하다. KITTI로 학습한 가중치는 배포하지 않는다.

각 가중치의 이용 조건은 학습 데이터의 조건을 따르며, 자세한 내용은 [`release_assets/MODEL_CARD.md`](release_assets/MODEL_CARD.md)에 있다. MOT17 가중치는 비상업적 용도로만 쓸 수 있고(CC BY-NC-SA 3.0), DSEC-Detection 라벨에는 명시된 라이선스가 없으며, HIT-UAV 가중치는 출처를 밝히고 써야 한다(CC BY 4.0).

## 라이선스와 데이터 조건

- 코드는 AGPL-3.0이다. 이 저장소가 쓰는 Ultralytics YOLO와 BoxMOT가 AGPL-3.0이기 때문이다.
- DSEC 데모 영상은 CC BY-SA 4.0, MOT17에서 만든 영상과 그림은 CC BY-NC-SA 3.0(비상업적 이용만 허용), HIT-UAV에서 만든 Thermal Watch 데모 그림·영상과 `sample_videos.json`은 CC BY 4.0이다.
- VisDrone(라이선스 명시 없음), BDD100K(교육·연구·비영리 목적만 허용), KITTI(CC BY-NC-SA 3.0)는 결과 수치만 싣고, 영상과 라벨, 가중치는 배포하지 않는다.

자세한 내용은 [`README.md`](README.md)의 라이선스 절과 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 있다.

## 작성자

In Ho Jeung
