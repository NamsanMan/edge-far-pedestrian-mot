# Changelog

Each version is a tag of this repository. Its weights are attached to the GitHub Release of the same name.

## Unreleased

### Added

- **S3x-v2 on MOT17, VisDrone and BDD100K** (seeds 0 and 1, the released recipe unchanged; statistics in
  `results/stats`). Its pedestrian HOTA does not differ significantly from S3x on MOT17 and VisDrone. On BDD100K it
  is significantly lower than S3x (−1.32 / −1.34 with ByteTrack / OC-SORT). Table:
  [`docs/REPORT.md`](docs/REPORT.md), section 5.
- **INT8 accuracy and whole-pipeline latency on a Jetson Orin Nano** (DSEC): [`docs/REPORT.md`](docs/REPORT.md),
  section 4.4.

### Changed

- **Documentation.** The documents on the method, the protocol, the experiment log, the port verification, the
  datasets, the KITTI range study and S3x-v2 are merged into two: [`docs/REPORT.md`](docs/REPORT.md) and
  [`docs/REPRODUCE.md`](docs/REPRODUCE.md). The READMEs, the model card and the READMEs of Thermal Watch and the
  Jetson benchmark are shortened. No earlier number changed. The earlier documents are in the
  [v0.3.0 tag](https://github.com/NamsanMan/edge-far-pedestrian-mot/tree/v0.3.0).

## v0.3.0 (2026-12-09): S3x-v2

### Added

- **S3x-v2** (family `yolov8n_s3x_v2`, [`efpmot/models/v2.py`](efpmot/models/v2.py)). It adds two methods to the
  training of S3x. P3 gradient damping multiplies the gradient from its P3 head into the backbone and neck by 0.25.
  Near-range distillation makes its P4 / P5 class outputs follow a frozen plain YOLOv8n teacher at the anchors inside
  ground-truth boxes at least 64 px tall. The network, its parameters, FLOPs and speed are those of S3x.
  - On KITTI it brings near pedestrians back to the plain level on average and covers more far pedestrians.
    Pedestrian coverage at 0–10 m is 65.8 % for plain YOLOv8n, 62.1 % for S3x and 68.9 % for S3x-v2; at 20–30 m it
    is 10.5 %, 11.2 % and 15.4 % (ByteTrack, training seeds 2–5). OC-SORT gives the same picture (+3.4 and +5.9
    points against plain). Seed by seed, the near range varies around the plain level (`docs/REPORT.md`, section 5).
  - On DSEC its pedestrian HOTA is 33.39 against 33.80 for S3x with ByteTrack, a difference that is not significant.
  - `scripts/train.py --teacher` (`efpmot.train.train(teacher=...)`) gives the plain teacher, a checkpoint trained on
    the same data; on KITTI, the same fold and seed.
  - Ablation and control families: `yolov8n_s3x_p3damp` and `yolov8n_s3x_nearkd` (each part alone),
    `yolov8n_p3damp` and `yolov8n_p3damp_nearkd` (plain YOLOv8n with damping, and with both parts).
  - Details and limits: [`docs/REPORT.md`](docs/REPORT.md), section 5.
- **Per-level threshold** ([`efpmot/track/levels.py`](efpmot/track/levels.py)). After NMS it divides the scores of
  P4 / P5 detections by a per-model factor r, chosen with the tracker threshold on held-out sequences. For the tracker
  this is close to a threshold r times lower for P4 / P5 detections.
  - The default r = 1 changes nothing: one threshold for every level. S3x-v2 does not need the per-level threshold
    and is used with r = 1.
  - Detection caches can carry the head level of each detection (`export_dets(with_level=True)`,
    `scripts/export_dets.py --with_level`), and `scripts/track.py --level_r` applies the per-level threshold.
  - `scripts/level_threshold.py` chooses r and tabulates the KITTI results, for ByteTrack or OC-SORT (`--tracker`).
- **KITTI tracking** ([`efpmot/data/kitti.py`](efpmot/data/kitti.py)): a 2-fold split that balances the pedestrians,
  a 192 x 640 canvas, training, detection export, tracking and the official KITTI evaluator.
- **Range study on KITTI** ([`efpmot/range`](efpmot/range), [`scripts/range_kitti.py`](scripts/range_kitti.py)). It
  measures the forward and lateral distance, relative speed and 1-s-ahead position of tracked pedestrians from one
  camera, by distance band. Results: [`docs/REPORT.md`](docs/REPORT.md), section 5.
- Release weight `yolov8n_s3x_v2_dsec_416x320_s0.pt` (teacher: `yolov8n_plain_dsec_416x320_s0.pt`), plus DSEC
  statistics of S3x-v2 and its ablations in `results/stats/dsec`.
- Framework figure of S3x-v2: [`docs/figures/s3x_v2_framework.png`](docs/figures/s3x_v2_framework.png).
- This changelog, and a short "What's new" section at the top of the READMEs.

### Notes

- No KITTI-trained weights are released.
- S3x-v2 was trained on KITTI and DSEC only. The MOT17 and HIT-UAV weights, and the Thermal Watch app, still use S3x.

## v0.2.0 (2026-11-18)

### Added

- **Thermal Watch** ([`apps/thermal_watch`](apps/thermal_watch/README.md)): person search in night thermal drone video.
  A live screen tracks people and raises an alert with a snapshot and an estimated distance. A review screen lists
  every alert on a timeline.
- **HIT-UAV evaluation** with recording-disjoint folds ([`results/HITUAV.md`](results/HITUAV.md)). The official split
  puts images of the same recordings in training and test, which inflates AP50 by about 20 points. On recordings unseen
  in training, person AP50 is 55.8 for YOLOv8n and 62.9 for YOLOv8n + S3x.
- **Comparison with other lightweight detectors on DSEC** ([`results/DETECTORS.md`](results/DETECTORS.md)). The
  pedestrian HOTA of YOLOv8n + S3x is within 0.4 points of YOLOv8s (not significant).
- FPS next to every Jetson latency, and documentation revised throughout.
- Release: eight weights. The DSEC and MOT17 files are those of v0.1.0; the four HIT-UAV files are new.

## v0.1.0 (2026-11-03)

First public version.

- S3x and S3y, anisotropic P3 grids for YOLOv8n and YOLO11n, with per-axis anchors, box decoding and loss.
- Data readers for DSEC-Detection, MOT17, VisDrone2019-MOT and BDD100K. Training, detection export, ByteTrack and
  OC-SORT tracking, and the cross-fitted paired evaluation protocol.
- Results on the four datasets ([`results/RESULTS.md`](results/RESULTS.md)) and the Jetson Orin Nano latency
  ([`deploy/jetson`](deploy/jetson/README.md)).
- Release: four weights, plain YOLOv8n and YOLOv8n + S3x for DSEC and MOT17.
