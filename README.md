# Edge tracking of far, small pedestrians

**English** | [한국어](README_ko.md)

**v0.3.0:** S3x-v2 brings the near pedestrians that S3x lost on KITTI back to the plain level on average. It is a fix
for that case, not a replacement for S3x: on BDD100K it is lower than S3x. [Changelog](CHANGELOG.md)

![DSEC thun_01_b: two far pedestrians, plain YOLOv8n vs YOLOv8n + S3x](demo/dsec_clear_1.gif)

*A selected best case, not an average. Two far pedestrians, about 8 x 20 px on the 416 x 320 input: plain YOLOv8n
tracks them in 14 % of their frames and YOLOv8n + S3x in 100 %, with the same tracker and threshold. Frames: DSEC
(https://dsec.ifi.uzh.ch), CC BY-SA 4.0; cropped, enlarged and annotated; shared under CC BY-SA 4.0.*

More clips: [the same scene over 7 s, full frame](demo/dsec_compare_2.gif) and
[MOT17-10 with a moving camera](demo/mot17_clear_1.gif) (MOT17 frames, CC BY-NC-SA 3.0, non-commercial use only).

An edge device forces a small detector input, and a far pedestrian is then only 4-5 px wide. YOLOv8n makes its finest
predictions on points 8 px apart, so such a pedestrian can fall between two points and be missed. What decides
detection is the object's **short side**, which is the width for a pedestrian. **S3x** changes four strides inside
YOLOv8n so that these points sit every 4 px horizontally. It adds no operator, costs 11 % more FLOPs and exports to
ONNX and TensorRT as is.

## Results

Pedestrian tracking accuracy on held-out data: HOTA with ByteTrack / OC-SORT. Bold marks the highest value of each
tracker in a row.

| test data, input size | YOLOv8n | YOLOv8n + S3x | S3x-v2 |
|---|---|---|---|
| DSEC-Det test, 416 x 320 | 27.92 / 28.93 | **33.80 / 34.42** | 33.39 / 33.18 |
| BDD100K MOT val, 416 x 256 | 13.45 / 16.34 | **15.98 / 18.90** | 14.66 / 17.56 |
| VisDrone2019-MOT test-dev, 640 x 384 | 19.41 / 19.91 | 22.00 / 22.96 | **22.18 / 22.99** |
| MOT17 train, second halves, 416 x 256 | 40.74 / 42.08 | 43.44 / **44.20** | **44.28** / 43.74 |
| KITTI tracking, 640 x 192 | 32.96 / 33.68 | 32.96 / 32.57 | **35.05 / 34.98** |

Other measures:

| | YOLOv8n | YOLOv8n + S3x | S3x-v2 |
|---|---|---|---|
| KITTI, pedestrians at 0–10 m covered by a track (%), ByteTrack / OC-SORT | 65.8 / 69.2 | 62.1 / 65.8 | **68.9 / 72.6** |
| KITTI, pedestrians at 20–30 m covered by a track (%), ByteTrack / OC-SORT | 10.5 / 11.2 | 11.2 / 12.3 | **15.4 / 17.1** |
| HIT-UAV thermal drone images, person AP50 on unseen recordings | 55.8 | **62.9** | not trained |

Cost, and latency on a Jetson Orin Nano (TensorRT 10.3, FP16, batch 1, 15 W mode). The time is the detector engine
alone, without pre-processing, NMS or tracking.

| model | input | parameters | GFLOPs | latency | FPS |
|---|---|---|---|---|---|
| YOLOv8n | 416 x 320 | 3.01 M | 2.665 | 2.94 ms | 340 |
| YOLOv8n + S3x, and S3x-v2 (the same network) | 416 x 320 | 2.92 M | 2.955 | 3.26 ms | 307 |
| YOLOv8n on a larger input of about the same FLOPs | 448 x 352 | 3.01 M | 3.157 | 3.13 ms | 319 |
| YOLOv8n + P2 level (a stride-4 head) | 416 x 320 | 3.18 M | 4.93 | 4.51 ms | 222 |
| YOLOv8n | 640 x 480 | 3.01 M | 6.149 | 4.72 ms | 212 |

- **S3x.** Its gain over plain YOLOv8n is significant on DSEC, BDD100K, VisDrone and MOT17, except on MOT17 with
  ByteTrack. On KITTI its HOTA is no higher than that of plain, and it loses near pedestrians.
- **S3x-v2** is the S3x network with a different training ([below](#s3x-v2-v030)), made for the near-range loss on
  KITTI. On DSEC, MOT17 and VisDrone it does not differ significantly from S3x. On BDD100K it is significantly lower
  than S3x (−1.32 / −1.34) and keeps about half of the gain over plain. The KITTI numbers average 4 training seeds.
- **Same compute.** S3x also beats plain YOLOv8n on a larger input of the same FLOPs on DSEC and BDD100K. On VisDrone
  and MOT17 that difference is not significant.
- **Against a larger model.** On DSEC, S3x is within 0.4 HOTA of YOLOv8s, which has 3.8 times the parameters and is
  46 % slower on the Jetson. The difference is not significant.
- **Limit.** With about twice the compute, a plain model on a 640-wide input is better. S3x is an improvement within a
  small budget.
- **How it was tested.** Tracker thresholds are never chosen on the sequence they score. Models are compared with
  paired tests and Holm correction. The VisDrone and MOT17 predictions were written down before training.

## How it works

![Schematic explainer: a 4 px pedestrian slipping between the P3 grid points, and the S3x grid catching it](demo/explainer.gif)

*A schematic rendered from a synthetic scene, not real data.*

![YOLOv8n + S3x block diagram: S3x changes the stride of the four layers that enter or leave P3 and thins the P3 Detect branch to 32 channels](docs/figures/s3x_architecture.png)

Four layers that enter or leave the P3 level change their stride, so P3 runs at stride 8 vertically and 4
horizontally. The P3 head is thinned from 64 to 32 channels, which keeps the cost at +11 %. P4, P5 and the rest of
the network are plain YOLOv8n, and the backbone and neck load from the COCO checkpoint. The same edit works on
YOLO11n.

## S3x-v2 (v0.3.0)

On KITTI, where the labels give each pedestrian's distance, S3x tracked fewer pedestrians closer than 10 m than plain
YOLOv8n. S3x-v2 keeps the S3x network and changes its training: the P3 head sends a smaller gradient into the shared
layers, and the P4 / P5 class outputs follow a plain YOLOv8n teacher on near pedestrians. Its training needs that
teacher.

On KITTI it tracks, on average, more pedestrians than plain both near and far (table above). Seed by seed, the near
range varies around the plain level. On the other datasets it does not beat S3x: the difference is not significant on
DSEC, MOT17 and VisDrone, and on BDD100K S3x-v2 is significantly lower. S3x stays the main model.

## Application: Thermal Watch

[![Thermal Watch demo video](apps/thermal_watch/media/thermal_watch_demo.jpg)](https://youtu.be/e3jIqR9ppsA)

[Thermal Watch](apps/thermal_watch/README.md) searches night thermal drone video for people with S3x. It tracks them
after subtracting the drone's own motion, raises an alert when it confirms a new person and keeps every alert on a
review timeline ([demo video, 43 s](https://youtu.be/e3jIqR9ppsA)). *Footage: HIT-UAV (Suo et al., Scientific Data
2023), CC BY 4.0.*

## Documentation

| document | what it holds |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | the whole project in one report: finding, method, protocol, results, S3x-v2, what else was tried, limits |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | datasets and commands |
| [`results/`](results) | generated tables of every comparison |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | the predictions written before training on VisDrone and MOT17 |
| [`deploy/jetson`](deploy/jetson/README.md) | ONNX export, TensorRT engines and latency |
| [`release_assets/MODEL_CARD.md`](release_assets/MODEL_CARD.md) | the released weights and their terms |

## Quick start

```bash
# PyTorch with CUDA from https://pytorch.org first, then this package (Python 3.10-3.13)
pip install -e .
python -B -m unittest discover -s tests                       # CPU, no dataset needed
python -B scripts/compare.py --table results/contrasts.yaml   # regenerate the result tables from the shipped statistics
```

Nine YOLOv8n checkpoints are on the [Releases page](https://github.com/NamsanMan/edge-far-pedestrian-mot/releases).
Put them in `release_assets/` and load one:

```python
from efpmot.models import build
model = build("yolov8n_s3x", 8, "release_assets/yolov8n_s3x_dsec_416x320_s0.pt")
```

No dataset is included. Getting the data, training and evaluation are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Licence

The code is AGPL-3.0 ([`LICENSE`](LICENSE)), because Ultralytics YOLO and BoxMOT are AGPL-3.0. The demo media and the
released weights carry the terms of their source datasets; the files derived from MOT17 are for non-commercial use
only. Details: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the model card.

## Citation

See [`CITATION.cff`](CITATION.cff), or:

```bibtex
@software{jeung2026efpmot,
  author  = {Jeung, In Ho},
  title   = {edge-far-pedestrian-mot: anisotropic P3 grids for tracking far, small pedestrians on edge devices},
  year    = {2026},
  version = {0.3.0}
}
```

## Author

In Ho Jeung
