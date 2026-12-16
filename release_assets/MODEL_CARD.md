# Model card: edge-far-pedestrian-mot detectors (efpmot 0.3.0)

Nine YOLOv8n detectors trained to find far, small people at the low input resolutions used on edge devices.

- Eight come in pairs of one unmodified ("plain") YOLOv8n and one **YOLOv8n + S3x**, the main model of this project:
  one pair for DSEC (driving), one for MOT17 (street scenes) and one for each of the two HIT-UAV folds (thermal drone
  images, used by the Thermal Watch app).
- S3x changes four strides inside YOLOv8n and adds no new operator. Its finest prediction grid (P3) keeps stride 8
  vertically but uses stride 4 horizontally, at about +11 % FLOPs.
- The ninth file is **S3x-v2** for DSEC: the S3x network trained with P3 gradient damping and near-range distillation
  from the plain DSEC file.

Author: In Ho Jeung. Repository: https://github.com/NamsanMan/edge-far-pedestrian-mot (method and full results:
`docs/REPORT.md`).

## Files

| File | Run tag (results/) | Family | Trained on | Canvas H x W | Epochs | Params | GFLOPs |
|---|---|---|---|---|---|---|---|
| `yolov8n_plain_dsec_416x320_s0.pt` | `dsec_v8n_416_s0` | `yolov8n` | DSEC-Det train | 320 x 416 | 6 | 3.01 M | 2.67 |
| `yolov8n_s3x_dsec_416x320_s0.pt` | `dsec_v8n_416s3x_s0` | `yolov8n_s3x` | DSEC-Det train | 320 x 416 | 6 | 2.92 M | 2.96 |
| `yolov8n_s3x_v2_dsec_416x320_s0.pt` | `dsec_v8n_416s3xv2_s0` | `yolov8n_s3x_v2` | DSEC-Det train | 320 x 416 | 6 | 2.92 M | 2.96 |
| `yolov8n_plain_mot17_416x256_s0.pt` | `mot_v8n_416_s0` | `yolov8n` | MOT17 train, first halves | 256 x 416 | 55 | 3.01 M | 2.13 |
| `yolov8n_s3x_mot17_416x256_s0.pt` | `mot_v8n_416s3x_s0` | `yolov8n_s3x` | MOT17 train, first halves | 256 x 416 | 55 | 2.92 M | 2.36 |
| `yolov8n_plain_hituav-recA_416x320_s0.pt` | `hit_v8n_416recA_s0` | `yolov8n` | HIT-UAV fold recA, train part | 320 x 416 | 116 | 3.01 M | 2.67 |
| `yolov8n_s3x_hituav-recA_416x320_s0.pt` | `hit_v8n_416s3xrecA_s0` | `yolov8n_s3x` | HIT-UAV fold recA, train part | 320 x 416 | 116 | 2.92 M | 2.96 |
| `yolov8n_plain_hituav-recB_416x320_s0.pt` | `hit_v8n_416recB_s0` | `yolov8n` | HIT-UAV fold recB, train part | 320 x 416 | 118 | 3.01 M | 2.67 |
| `yolov8n_s3x_hituav-recB_416x320_s0.pt` | `hit_v8n_416s3xrecB_s0` | `yolov8n_s3x` | HIT-UAV fold recB, train part | 320 x 416 | 118 | 2.92 M | 2.96 |

- Each file is a bare fp32 PyTorch state dict of about 12 MB. It loads with `torch.load(..., weights_only=True)`.
  Checksums: `sha256sum -c SHA256SUMS.txt`.
- The canvas is the detector input size. The table gives it as H x W, the order of the input tensor; the file names
  give W x H.
- Each file is the seed-0 run of its model, bit-identical to the trained checkpoint behind the numbers in `results/`.
  The published comparisons average 2 or 3 seeds of each model.
- The HIT-UAV folds are recording-disjoint: no recording appears in both the training and the test part of a fold.

## Use

```python
from efpmot.models import build
ad = build("yolov8n_s3x", 8, "release_assets/yolov8n_s3x_dsec_416x320_s0.pt")   # family, number of classes, weights
boxes, scores = ad.infer(x)   # x: float [B, 3, 320, 416], BGR 0..255, letterboxed -> xyxy canvas px, [B, A, 8] sigmoid
```

- **Input.** The frame is resized with its aspect ratio kept, placed at the top-left of the canvas and padded with
  grey (114) at the bottom and right (`efpmot.data.letterbox`).
- **Output.** For each anchor, a box as x1, y1, x2, y2 in canvas pixels and 8 sigmoid class scores. Divide the box by
  the letterbox scale to get pixels of the original frame. The classes follow the BDD100K order: pedestrian, rider,
  car, bus, truck, train, motorcycle, bicycle.
- **Post-processing used for every number below.** Each anchor keeps only its highest class score. Boxes with a score
  of at least 0.01 go through class-wise NMS at IoU 0.65, and at most 300 boxes are kept. Inference runs in FP16
  (`scripts/export_dets.py`). Tracking uses ByteTrack or OC-SORT from BoxMOT 25.0.
- **MOT17 files.** Only pedestrian is trained; the other seven class outputs must be ignored.
- **HIT-UAV files.** Four outputs are trained: pedestrian (HIT-UAV's Person), car, bicycle and truck (OtherVehicle).
  Their evaluation uses a score of at least 0.001. The Thermal Watch app uses the person threshold of the table
  below as the ByteTrack threshold.
- **S3x-v2 file.** It has the S3x graph and state-dict keys, so it also loads as `yolov8n_s3x`. Damping and
  distillation act only in training. Its teacher, `yolov8n_plain_dsec_416x320_s0.pt`, is needed only to retrain it.
- **ONNX / TensorRT.** `deploy/jetson/export_onnx.py` exports the raw head output before NMS (opset 17).

## Evaluation

Tracking HOTA (0-100) of each file on held-out data. "Cross-fitted" means that each held-out sequence is scored at the
tracker threshold chosen on the other sequences. "thr 0.5" is a fixed threshold of 0.5.

| File | Test data | Class | ByteTrack cross-fitted | ByteTrack thr 0.5 | OC-SORT cross-fitted | OC-SORT thr 0.5 |
|---|---|---|---|---|---|---|
| `yolov8n_plain_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | pedestrian | 27.69 | 26.67 | 28.63 | 28.63 |
| `yolov8n_s3x_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | pedestrian | 33.43 | 33.16 | 33.59 | 33.59 |
| `yolov8n_s3x_v2_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | pedestrian | 33.07 | 32.53 | 33.07 | 33.07 |
| `yolov8n_plain_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | car | 52.43 | 52.79 | 56.14 | 55.90 |
| `yolov8n_s3x_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | car | 54.96 | 54.21 | 57.98 | 55.54 |
| `yolov8n_s3x_v2_dsec_416x320_s0.pt` | DSEC-Det test (13 seq.) | car | 56.44 | 55.91 | 56.67 | 56.32 |
| `yolov8n_plain_mot17_416x256_s0.pt` | MOT17 train, second halves (7 seq.) | pedestrian | 41.02 | 40.84 | 41.31 | 40.86 |
| `yolov8n_s3x_mot17_416x256_s0.pt` | MOT17 train, second halves (7 seq.) | pedestrian | 43.58 | 42.51 | 44.55 | 41.08 |

Over all seeds, S3x − plain in pedestrian HOTA (ByteTrack / OC-SORT, with 95 % intervals):

- DSEC: +5.88 [+4.95, +9.91] / +5.49 [+4.37, +11.43].
- MOT17: +2.70 [+0.43, +4.01] / +2.12 [−0.34, +3.73]. With ByteTrack the randomisation test gives p 0.0625, so the
  prediction written down before training (S3x beats plain with both trackers) is not shown.
- S3x-v2 − S3x on DSEC: −0.41 [−2.98, +1.75] / −1.24 [−4.44, +2.42], not significant.
- S3x-v2 was also trained on MOT17, VisDrone and BDD100K; no files are released. It does not differ significantly
  from S3x on MOT17 and VisDrone, and on BDD100K it is significantly lower (−1.32 / −1.34). S3x-v2 is a fix for the
  near pedestrians that S3x loses on KITTI, not a replacement for S3x.

The thresholds that cross-fitting selects most often: on DSEC, 0.4 (ByteTrack) and 0.5 (OC-SORT) for pedestrians; on
MOT17, 0.8 (ByteTrack) and 0.9 (OC-SORT).

**HIT-UAV files** are scored on person detection, on the test part of their own fold. AP50 is the average precision
at IoU 0.5. F1, precision (P) and recall (R) are measured at the person threshold, the score threshold with the best
person F1 on the fold's validation part.

| File | Person AP50 (test) | Person F1 / P / R at the threshold | Person threshold |
|---|---|---|---|
| `yolov8n_plain_hituav-recA_416x320_s0.pt` | 52.9 | 60.3 / 77.6 / 49.3 | 0.430 |
| `yolov8n_s3x_hituav-recA_416x320_s0.pt` | 59.3 | 67.2 / 73.4 / 62.0 | 0.154 |
| `yolov8n_plain_hituav-recB_416x320_s0.pt` | 57.5 | 63.8 / 61.4 / 66.3 | 0.057 |
| `yolov8n_s3x_hituav-recB_416x320_s0.pt` | 65.7 | 70.0 / 72.4 / 67.7 | 0.306 |

Over 3 seeds and both folds, person AP50 is 55.8 for plain and 62.9 for S3x. The thresholds spread widely because the
validation parts are small, so compare models by AP, not by F1, P or R.

**Latency** on a Jetson Orin Nano (TensorRT FP16, detector engine only, 416 x 320): 2.94 ms for plain and 3.26 ms for
S3x and S3x-v2. Latency depends on the graph, not on the weights.

## Intended use

- **Intended:** research and education on small-object detection and tracking, reproduction of the results in the
  repository, a starting point for fine-tuning on your own data, and latency studies on embedded GPUs.
- **Out of scope:** safety-critical decisions (driving, collision avoidance), identification or profiling of
  individuals, and any deployment without validation on the target camera and scene.
- **Training domains are small.** DSEC is driving in and around Zurich and Interlaken with one camera rig. MOT17 is 7
  pedestrian scenes. HIT-UAV is one thermal camera on a drone at 60-130 m, mostly at night. Performance outside these
  domains is unknown.
- **Scores are not calibrated probabilities.** Choose the tracker threshold on validation data of your own.

## Training

- Every run starts from the Ultralytics COCO checkpoint `yolov8n.pt`. The P3 box branch of S3x takes the leading 32
  channels of the COCO weights, and every class branch is newly initialised.
- Batch 16, AdamW with learning rate 0.000833 and weight decay 5e-4, a linear warm-up and cosine decay, FP16 autocast.
  Augmentation: horizontal flip, scale 0.8-1.2, brightness 0.7-1.3, then letterbox.
- DSEC: every second labelled frame of the official train split, 6 epochs. MOT17: the first half of each of the 7
  train sequences, 55 epochs; the second halves were never seen. HIT-UAV: the train part of one fold, 116 or 118
  epochs; the test recordings were never seen.
- S3x-v2: the DSEC recipe plus P3 gradient damping (factor 0.25) and near-range distillation, a binary cross-entropy
  with weight 1 on the P4 / P5 class outputs at the anchors inside ground-truth boxes at least 64 px tall.
- Full recipe: `efpmot/train/__init__.py`. Command: `scripts/train.py`.

## Licence and data terms

- **Code:** AGPL-3.0.
- **Weights:** every model starts from the Ultralytics COCO weights (AGPL-3.0) and is trained on the data below. The
  files carry the terms of both. This card adds no terms of its own.
- **DSEC files:** trained on DSEC frames (CC BY-SA 4.0, https://dsec.ifi.uzh.ch) with the DSEC-Detection labels
  (https://github.com/uzh-rpg/dsec-det). **The DSEC-Detection labels state no licence.** Training on them and
  publishing the resulting weights is not explicitly covered by any licence; check the current terms of DSEC-Detection
  (or ask its authors) before you redistribute or build on these files. Attribute DSEC (Gehrig et al., RA-L 2021) and
  DSEC-Detection (Gehrig and Scaramuzza, Nature 2024).
- **MOT17 files:** trained on MOT17 (CC BY-NC-SA 3.0, https://motchallenge.net). **For non-commercial use only.**
  Share derived models under the same terms, with attribution to MOT17 (Milan et al., arXiv:1603.00831).
- **HIT-UAV files:** trained on HIT-UAV (Suo et al., Scientific Data 2023,
  https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset), CC BY 4.0 on GitHub (the LICENSE file of the v1.2.1
  release archive states CC0 1.0). Attribute HIT-UAV. Detecting people from the air is regulated in many places: check
  the privacy and surveillance law that applies before any real use.
- No dataset images or labels are included. No weights trained on VisDrone, BDD100K or KITTI are released.

## Citation

```bibtex
@software{jeung2026efpmot,
  author = {Jeung, In Ho},
  title  = {edge-far-pedestrian-mot: anisotropic P3 grids for tracking far, small pedestrians on edge devices},
  year   = {2026},
  version = {0.3.0}
}
```
