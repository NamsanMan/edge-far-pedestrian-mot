# KITTI range study: distance, speed and 1-s-ahead position of tracked pedestrians (v0.3.0)

A tracker on one forward-facing camera can also tell where each pedestrian stands on the road, how fast it moves
relative to the camera and where it will be one second later. This page measures how well it does so, by distance
band, for plain YOLOv8n and YOLOv8n + S3x. S3x-v2, which brings back the near pedestrians that S3x loses here, is on
[`V2.md`](V2.md). Code: [`efpmot/range`](../efpmot/range) and [`scripts/range_kitti.py`](../scripts/range_kitti.py).

## Setup

- **Data.** KITTI tracking, the 21 training sequences, whose labels give the 3D position of every object; left colour
  camera. Two folds that balance the pedestrians ([`efpmot/data/kitti.py`](../efpmot/data/kitti.py), decision 3), so
  every sequence is tested once by the model that did not train on it. Canvas 192 x 640.
- **Models.** Plain YOLOv8n and YOLOv8n + S3x, training seeds 2–5 (two fold models per seed), the same seeds as every
  model of [`V2.md`](V2.md). ByteTrack, with the threshold cross-fitted per sequence.
- **Position** ([`efpmot/range/geometry.py`](../efpmot/range/geometry.py)). Monocular, with no learned depth. Two cues
  come from the 2D box: its height, with a pedestrian height prior of about 1.7 m, and its bottom edge on a flat road
  seen from the camera height. They are fused by inverse variance. The cue and the noise settings are chosen per fold
  on the ground-truth boxes of the training sequences. The camera intrinsics are fitted from the labels and agree with
  the official calibration to within 0.2 % in focal length.
- **Speed and 1-s-ahead position** ([`efpmot/range/kalman.py`](../efpmot/range/kalman.py)). A causal constant-velocity
  Kalman filter runs on each track's positions; the forecast is the position plus one second of velocity.
- **Metrics,** per forward-distance band and ground-truth pedestrian instance (one person in one frame):
  - coverage: matched by a track with IoU ≥ 0.5;
  - forward error (% of the distance), lateral error (m), relative-velocity error (m/s) and 1-s-ahead position error
    (m), as medians over the instances that both models matched, averaged over seeds.
- **Statistics.** Paired bootstrap over ground-truth tracks, B 10000. The intervals do not include seed-to-seed
  variation.

## Pedestrians

Coverage (%):

| distance | GT instances (tracks) | YOLOv8n | YOLOv8n + S3x | S3x − plain [95 % CI] |
|---|---|---|---|---|
| 0–10 m | 3,581 (125) | 65.8 | 62.1 | −3.7 [−5.4, −2.0] |
| 10–20 m | 5,125 (148) | 43.2 | 42.7 | −0.6 [−2.5, +1.1] |
| 20–30 m | 1,874 (92) | 10.5 | 11.2 | +0.7 [−1.4, +3.2] |
| 30 m+ | 529 (27) | 1.2 | 1.6 | +0.4 [−0.5, +1.7] |

Errors of the tracked pedestrians. The last column uses the ground-truth boxes and identities instead of a detector
and tracker, which gives the error of the geometry and the filter alone. It is computed on all instances, the model
columns on the instances both models matched, so the two are not directly comparable.

| distance | metric | YOLOv8n | YOLOv8n + S3x | S3x − plain [95 % CI] | ground-truth boxes |
|---|---|---|---|---|---|
| 0–10 m | forward error (% of distance) | 10.0 | 10.4 | +0.4 [+0.1, +0.7] | 11.9 |
| 0–10 m | lateral error (m) | 0.21 | 0.22 | +0.00 [−0.00, +0.01] | 0.26 |
| 0–10 m | relative-velocity error (m/s) | 0.55 | 0.56 | +0.01 [−0.03, +0.04] | 0.36 |
| 0–10 m | 1-s-ahead position error (m) | 0.98 | 1.01 | +0.03 [+0.00, +0.06] | 1.11 |
| 10–20 m | forward error (% of distance) | 6.7 | 6.9 | +0.2 [−0.3, +0.5] | 6.5 |
| 10–20 m | lateral error (m) | 0.16 | 0.16 | −0.00 [−0.01, +0.01] | 0.21 |
| 10–20 m | relative-velocity error (m/s) | 0.61 | 0.58 | −0.03 [−0.06, +0.01] | 0.40 |
| 10–20 m | 1-s-ahead position error (m) | 1.21 | 1.21 | +0.00 [−0.05, +0.06] | 1.21 |
| 20–30 m | forward error (% of distance) | 9.3 | 8.2 | −1.1 [−1.6, +0.8] | 3.7 |
| 20–30 m | lateral error (m) | 0.22 | 0.21 | −0.01 [−0.04, +0.06] | 0.18 |
| 20–30 m | relative-velocity error (m/s) | 1.74 | 1.77 | +0.03 [−0.67, +0.34] | 0.73 |
| 20–30 m | 1-s-ahead position error (m) | 2.39 | 2.50 | +0.11 [−0.37, +0.63] | 1.70 |

Beyond 30 m too few pedestrians are matched by both models to give errors.

- **S3x changes which pedestrians are tracked more than how well a tracked one is placed.** The only significant error
  difference is small: at 0–10 m the forward error of S3x is 0.4 points of the distance larger. The main effect is in
  coverage, a loss at 0–10 m.
- **The far-range gain of S3x on KITTI depends on the training seeds.** At 20–30 m it is +0.7 [−1.4, +3.2] with seeds
  2–5, but it was +7.4 [+3.4, +12.3] with seeds 0 and 1, the seeds of the first version of this study. S3x-v2 gains
  +4.9 [+2.2, +8.1] there with seeds 2–5 ([`V2.md`](V2.md)).
- **OC-SORT gives the same coverage picture** (same seeds; [`V2.md`](V2.md), section 4): S3x − plain is −3.3 [−4.9, −1.8]
  at 0–10 m and +1.1 [−1.0, +3.4] at 20–30 m. The position and speed errors on this page use ByteTrack.
- **Far pedestrians are placed less accurately, by any detector.** At 20–30 m the 1-s-ahead error is 2.4–2.5 m, and
  even the ground-truth boxes give 1.7 m. Much of the far-range error comes from the monocular geometry and the
  constant-velocity assumption, not from the detector.
- **Tracking HOTA** (pedestrian, cross-fitted, seed mean): 32.96 for both plain YOLOv8n and S3x.

## Cars

Coverage differs by less than two points in every band (0–10 m −0.1, 10–20 m −0.8 [−1.4, −0.3], 20–30 m +0.4,
30 m+ +1.5 [0.0, +3.3]), and the 1-s-ahead error by at most 0.22 m (not significant). Car HOTA: 56.78 for plain YOLOv8n
and 57.87 for S3x.

## Reproduce

KITTI tracking (labels and left colour images; [`docs/DATA.md`](../docs/DATA.md)) and the fold models of each arm and
seed are needed:

```bash
python -B scripts/train.py --family yolov8n_s3x --data kitti --split A --name kitti_v8n_640s3xfoldA_s2 --seed 2
python -B scripts/train.py --family yolov8n_s3x --data kitti --split B --name kitti_v8n_640s3xfoldB_s2 --seed 2
#   (likewise seeds 3-5, and yolov8n -> kitti_v8n_640fold<F>_s<seed>)
python -B scripts/range_kitti.py select      # per fold: the position cue and filter settings, from training-sequence GT
python -B scripts/range_kitti.py floor       # ground-truth boxes and identities on the test sequences
python -B scripts/range_kitti.py pool --seeds 2 3 4 5
python -B scripts/range_kitti.py track --seeds 2 3 4 5
python -B scripts/range_kitti.py hota --seeds 2 3 4 5
python -B scripts/range_kitti.py range --seeds 2 3 4 5
python -B scripts/range_kitti.py stats --seeds 2 3 4 5   # -> outputs/range/RESULTS.md
```

The per-seed instance tables are the same as the r = 1 tables behind [`V2.md`](V2.md).
