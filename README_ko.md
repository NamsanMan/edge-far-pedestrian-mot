# Edge tracking of far, small pedestrians (한국어)

[English](README.md) | **한국어**

**v0.3.0:** S3x-v2를 추가했다. S3x가 KITTI에서 놓치던 가까운 보행자를 평균적으로 기본 YOLOv8n 수준까지 되찾는다. 이 문제를 고친 것이지 S3x를 대체하는 모델은 아니며, BDD100K에서는 S3x보다 낮다. [변경 내역](CHANGELOG.md)

![DSEC thun_01_b: 멀리 있는 보행자 두 명, 기본 YOLOv8n과 YOLOv8n + S3x 비교](demo/dsec_clear_1.gif)

*평균적인 장면이 아니라 효과가 잘 드러나는 구간을 고른 것이다. 멀리 있는 보행자 두 명은 416 x 320 입력에서 약 8 x 20 px이다. 추적기와 그 설정을 똑같이 두었을 때 기본 YOLOv8n은 이들이 나오는 프레임의 14 %에서만 추적했고, YOLOv8n + S3x는 100 %에서 추적했다. 영상: DSEC (https://dsec.ifi.uzh.ch), CC BY-SA 4.0. 원본 프레임을 잘라 확대하고 추적 결과를 그려 넣었으며, 이 GIF도 CC BY-SA 4.0으로 공개한다.*

다른 영상: [같은 장면의 7초 구간, 전체 화면](demo/dsec_compare_2.gif), [카메라가 움직이는 MOT17-10](demo/mot17_clear_1.gif). MOT17 영상은 CC BY-NC-SA 3.0이며 비상업적 용도로만 쓸 수 있다.

edge device(Jetson 같은 소형 임베디드 기기)에서는 연산량 때문에 검출기 입력을 작게 줄여야 하고, 그러면 멀리 있는 보행자는 폭이 4\~5 px밖에 되지 않는다. YOLOv8n은 가장 촘촘한 P3 level에서도 8 px 간격의 점에서만 예측하므로, 이런 보행자는 두 점 사이에 들어가 검출되지 않을 수 있다. 검출 여부를 가르는 것은 물체의 **짧은 변**이고, 보행자에게는 폭이 짧은 변이다. **S3x**는 YOLOv8n 안의 stride(convolution이 한 번에 건너뛰는 픽셀 수) 네 곳을 바꿔서 이 점들을 가로로 4 px마다 둔다. 새 연산자가 없고, FLOPs(연산량)는 11 % 늘어나며, ONNX와 TensorRT로 그대로 변환된다.

아래에서 "기본 YOLOv8n"은 수정하지 않은 YOLOv8n을 뜻한다.

## 결과

학습에 쓰지 않은 데이터에서 잰 보행자 추적 정확도다. 값은 HOTA(다중 객체 추적의 표준 지표, 0\~100)이고, 앞이 ByteTrack, 뒤가 OC-SORT의 결과다. 굵은 글씨는 각 행에서 추적기별로 가장 높은 값이다.

| 평가 데이터, 입력 크기 | YOLOv8n | YOLOv8n + S3x | S3x-v2 |
|---|---|---|---|
| DSEC-Det test, 416 x 320 | 27.92 / 28.93 | **33.80 / 34.42** | 33.39 / 33.18 |
| BDD100K MOT val, 416 x 256 | 13.45 / 16.34 | **15.98 / 18.90** | 14.66 / 17.56 |
| VisDrone2019-MOT test-dev, 640 x 384 | 19.41 / 19.91 | 22.00 / 22.96 | **22.18 / 22.99** |
| MOT17 train sequence의 후반부, 416 x 256 | 40.74 / 42.08 | 43.44 / **44.20** | **44.28** / 43.74 |
| KITTI tracking, 640 x 192 | 32.96 / 33.68 | 32.96 / 32.57 | **35.05 / 34.98** |

그 밖의 지표다. coverage는 정답 보행자 가운데 추적 결과가 잡아낸 비율이고, AP50은 IoU 0.5를 기준으로 잰 검출 정확도(average precision)다.

| | YOLOv8n | YOLOv8n + S3x | S3x-v2 |
|---|---|---|---|
| KITTI 0\~10 m 보행자 coverage (%), ByteTrack / OC-SORT | 65.8 / 69.2 | 62.1 / 65.8 | **68.9 / 72.6** |
| KITTI 20\~30 m 보행자 coverage (%), ByteTrack / OC-SORT | 10.5 / 11.2 | 11.2 / 12.3 | **15.4 / 17.1** |
| HIT-UAV 열화상 드론 영상, 학습에 없던 녹화에서 잰 person AP50 | 55.8 | **62.9** | 학습 안 함 |

비용과 Jetson Orin Nano 지연 시간이다(TensorRT 10.3, FP16, batch 1, 15 W mode). 시간은 검출기 engine만 잰 것이고, 전처리와 NMS, 추적은 들어 있지 않다.

| 모델 | 입력 | parameter | GFLOPs | 지연 시간 | FPS |
|---|---|---|---|---|---|
| YOLOv8n | 416 x 320 | 3.01 M | 2.665 | 2.94 ms | 340 |
| YOLOv8n + S3x, S3x-v2 (같은 network) | 416 x 320 | 2.92 M | 2.955 | 3.26 ms | 307 |
| YOLOv8n, 입력을 키워 FLOPs를 S3x와 비슷하게 맞춤 | 448 x 352 | 3.01 M | 3.157 | 3.13 ms | 319 |
| YOLOv8n + P2 level (stride 4 head 추가) | 416 x 320 | 3.18 M | 4.93 | 4.51 ms | 222 |
| YOLOv8n | 640 x 480 | 3.01 M | 6.149 | 4.72 ms | 212 |

- **S3x.** 기본 YOLOv8n 대비 이득은 DSEC, BDD100K, VisDrone, MOT17에서 통계적으로 유의하다. MOT17의 ByteTrack 결과만 예외다. KITTI에서는 HOTA가 기본 모델보다 높지 않고, 가까운 보행자를 더 놓친다.
- **S3x-v2**는 S3x와 같은 network를 다른 방법으로 학습한 것이며([아래](#s3x-v2-v030)), KITTI에서 드러난 근거리 손실을 고치려고 만들었다. DSEC, MOT17, VisDrone에서는 S3x와 유의한 차이가 없다. BDD100K에서는 S3x보다 유의하게 낮고(−1.32 / −1.34), 기본 모델 대비 이득이 절반 정도만 남는다. KITTI 값은 seed(난수 시작값) 4개로 학습한 결과의 평균이다.
- **같은 연산량.** 입력을 키워 FLOPs를 S3x와 맞춘 기본 YOLOv8n과 비교해도, DSEC와 BDD100K에서는 S3x가 유의하게 높다. VisDrone과 MOT17에서는 유의한 차이가 없다.
- **더 큰 모델과 비교.** DSEC에서 S3x의 HOTA는 YOLOv8s와 0.4점 이내로 차이 나고, 이 차이는 유의하지 않다. YOLOv8s는 parameter가 3.8배 많고 Jetson에서 46 % 느리다.
- **한계.** 연산량을 약 두 배 쓸 수 있다면, 기본 모델에 폭 640 px 입력을 넣는 쪽이 더 정확하다. S3x는 적은 연산량 안에서의 개선이다.
- **평가 방법.** 추적기 threshold(추적에 넘길 검출을 고르는 score 기준값)는 평가하는 sequence가 아닌 다른 sequence에서 골랐다. 모델은 같은 sequence끼리 짝지어 비교했고(paired test), 비교가 여러 개이므로 p값을 Holm 방법으로 보정했다. VisDrone과 MOT17의 예측은 학습하기 전에 적어 두었다.

## 동작 원리

![설명 애니메이션: P3 격자의 점 사이에 들어가 검출되지 않는 폭 4 px 보행자와, 그 보행자를 잡아내는 S3x 격자](demo/explainer.gif)

*원리를 설명하려고 합성 장면으로 만든 애니메이션이며, 실제 데이터가 아니다.*

![YOLOv8n + S3x 구조도: S3x는 P3로 들어가거나 P3에서 나가는 layer 네 개의 stride를 바꾸고, P3 Detect branch를 32 ch로 줄인다](docs/figures/s3x_architecture.png)

P3 level로 들어가거나 P3에서 나가는 layer 네 개의 stride를 바꿔서, P3가 세로로는 stride 8, 가로로는 stride 4로 동작한다. P3 head는 64 ch에서 32 ch로 줄였고, 그래서 연산량 증가가 11 %에 그친다. P4, P5와 나머지 network는 YOLOv8n 그대로이며, backbone과 neck은 COCO checkpoint에서 불러온다. 같은 수정을 YOLO11n에도 적용할 수 있다.

## S3x-v2 (v0.3.0)

KITTI는 라벨에 보행자까지의 거리가 들어 있어서 결과를 거리별로 나눠 볼 수 있다. 여기서 S3x는 10 m보다 가까운 보행자를 기본 YOLOv8n보다 적게 추적했다. S3x-v2는 network를 S3x 그대로 두고 학습 방법만 바꾼다. P3 head가 공유 layer로 보내는 gradient를 줄이고, 가까운 보행자에 대해서는 P4·P5의 class 출력이 기본 YOLOv8n teacher의 출력을 따라가게 한다. 그래서 학습에는 이 teacher가 필요하다.

KITTI에서는 평균적으로 가까운 거리와 먼 거리 모두에서 기본 모델보다 많은 보행자를 추적한다(위 표). 다만 seed마다 보면 근거리 결과는 기본 모델 수준을 중심으로 오르내린다. 다른 데이터셋에서는 S3x보다 낫지 않다. DSEC, MOT17, VisDrone에서는 유의한 차이가 없고, BDD100K에서는 S3x-v2가 유의하게 낮다. 주력 모델은 여전히 S3x다.

## 응용: Thermal Watch

[![Thermal Watch 데모 영상](apps/thermal_watch/media/thermal_watch_demo.jpg)](https://youtu.be/e3jIqR9ppsA)

[Thermal Watch](apps/thermal_watch/README.md)는 야간 열화상 드론 영상에서 S3x로 사람을 찾는 앱이다. 드론 자체의 움직임을 보정한 뒤 사람을 추적하고, 새로운 사람이 확인되면 경보를 띄우며, 모든 경보를 검토용 타임라인에 남긴다([데모 영상, 43초](https://youtu.be/e3jIqR9ppsA)). *영상: HIT-UAV (Suo et al., Scientific Data 2023), CC BY 4.0.*

## 문서

아래 문서는 모두 영문이다. 수치는 영문 문서와 `results/`의 표를 기준으로 한다.

| 문서 | 내용 |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | 프로젝트 전체를 담은 보고서 한 편: 발견, 방법, 평가 방법, 결과, S3x-v2, 시도했지만 채택하지 않은 방법, 한계 |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | 데이터셋 준비와 실행 명령 |
| [`results/`](results) | 모든 비교를 담은 자동 생성 표 |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | VisDrone과 MOT17에서 학습하기 전에 적어 둔 예측 |
| [`deploy/jetson`](deploy/jetson/README.md) | ONNX 변환, TensorRT engine, 지연 시간 측정 |
| [`release_assets/MODEL_CARD.md`](release_assets/MODEL_CARD.md) | 공개한 weight와 이용 조건 |

## 빠른 시작

```bash
# 먼저 https://pytorch.org 에서 CUDA용 PyTorch를 설치한 뒤 이 패키지를 설치한다 (Python 3.10-3.13)
pip install -e .
python -B -m unittest discover -s tests                       # CPU에서 실행, 데이터셋 불필요
python -B scripts/compare.py --table results/contrasts.yaml   # 저장소에 들어 있는 통계로 결과 표를 다시 생성
```

YOLOv8n checkpoint 9개가 [Releases 페이지](https://github.com/NamsanMan/edge-far-pedestrian-mot/releases)에 있다. `release_assets/`에 넣고 다음과 같이 불러온다.

```python
from efpmot.models import build
model = build("yolov8n_s3x", 8, "release_assets/yolov8n_s3x_dsec_416x320_s0.pt")
```

데이터셋은 저장소에 들어 있지 않다. 데이터 준비와 학습, 평가 방법은 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)에 있다.

## 라이선스

코드는 AGPL-3.0이다([`LICENSE`](LICENSE)). Ultralytics YOLO와 BoxMOT가 AGPL-3.0이기 때문이다. 데모 영상과 공개한 weight는 원본 데이터셋의 조건을 따르며, MOT17에서 나온 파일은 비상업적 용도로만 쓸 수 있다. 자세한 내용은 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)와 model card에 있다.

## 인용

[`CITATION.cff`](CITATION.cff)를 쓰거나 아래를 쓴다.

```bibtex
@software{jeung2026efpmot,
  author  = {Jeung, In Ho},
  title   = {edge-far-pedestrian-mot: anisotropic P3 grids for tracking far, small pedestrians on edge devices},
  year    = {2026},
  version = {0.3.0}
}
```

## 작성자

In Ho Jeung
