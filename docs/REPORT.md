# Technical report: S3x, a finer P3 grid for far, small pedestrians on edge devices

This report explains the whole project in one place: the finding, the module, how it was evaluated, the results,
S3x-v2, what else was tried and the limits. The [README](../README.md) is its summary. The complete tables are generated
into [`results/`](../results), and the commands are in [`REPRODUCE.md`](REPRODUCE.md).

Sizes are written W x H. "Plain" is the unmodified detector. Results are given as "ByteTrack / OC-SORT" unless marked.

## 1. Finding: the short side decides

An edge device forces a small detector input. Frames are downscaled to a canvas of 416 x 320 (DSEC, from 640 x 480) or
416 x 256 (16:9 video), and a far pedestrian is then only 4-5 px wide. YOLOv8n makes its finest predictions on the P3
level, at anchor points 8 px apart in both directions.

Whether such an object is detected depends on its shorter side, not on its area: the width for a pedestrian, the
height for a car.

- **Regression.** On the DSEC validation set (plain YOLOv8n, 3 seeds pooled), "detected" means covered by a box of the
  same class with IoU ≥ 0.5 and score ≥ 0.5. A logistic regression of it on the log width and log height of clearly
  visible objects gives the coefficients below. For pedestrians the height adds nothing once the width is known; for
  cars it is the reverse. The analysis code is not in the repository.

  | class | objects x seeds | log width (SE) | log height (SE) |
  |---|---|---|---|
  | pedestrian | 11,661 | +2.57 (0.48) | +0.15 (0.54) |
  | car | 37,626 | +0.03 (0.29) | +2.87 (0.33) |

- **Geometry.** With frames scaled to 416 px on the long side, 76 % of VisDrone pedestrians, 37 % of VisDrone cars and
  18 % of MOT17 pedestrians have a shorter side under 8 px. At the 640 px used for VisDrone it is still 40 % of its
  pedestrians. The shorter side is the width for 98 % of the VisDrone and 100 % of the MOT17 pedestrians
  (`python -B scripts/short_side_stats.py`, ground truth only).
- **Mechanism.** YOLOv8's task-aligned assigner lets only the anchors whose centre lies inside a ground-truth box
  learn that object. A box narrower than the anchor spacing can fall between two columns of anchors. It then has no
  positive anchor on any level and is trained as background.

![P3 anchor centres on a 4.3 px wide pedestrian](../demo/grid_explainer.png)

*MOT17-02, frame 361: a pedestrian of 4.3 x 12.6 px on the 416 x 256 canvas has no plain P3 anchor centre inside its
box, and two with S3x. Frame and annotation: MOT17 (https://motchallenge.net), CC BY-NC-SA 3.0; non-commercial use.*

## 2. S3x

S3x makes the P3 grid twice as fine along the pedestrian's short axis: stride 8 vertically, 4 horizontally. It only
re-arranges strides inside the YOLOv8n graph. It adds no operator, and P4 and P5 stay as they are.

| layer (Ultralytics 8.3.170 `yolov8n.yaml`, strides as (y, x)) | plain | S3x | S3y (control) |
|---|---|---|---|
| 3: Conv P2 → P3 | (2, 2) | **(2, 1)** | (1, 2) |
| 5: Conv P3 → P4 | (2, 2) | **(2, 4)** | (4, 2) |
| 13: Upsample P4 → P3 | 2 | **(2, 4)** | (4, 2) |
| 16: Conv P3 → P4, bottom-up | (2, 2) | **(2, 4)** | (4, 2) |
| P3 head, box and class branches | 64 ch | **32 ch** | 32 ch |
| P3 grid at 416 x 320 (rows x columns) | 40 x 52 | 40 x 104 | 80 x 52 |

![YOLOv8n + S3x block diagram: S3x changes the stride of the four layers that enter or leave P3 and thins the P3 Detect branch to 32 channels](figures/s3x_architecture.png)

- **Cost.** P3 has twice the anchors, so its head is thinned from 64 to 32 channels. At 416 x 320 the model costs
  2.955 GFLOPs instead of 2.665 (+10.9 %) and has 2.92 M parameters instead of 3.01 M.
- **Weights.** The strided convolutions keep their 3 x 3 kernels, so every backbone and neck tensor loads from the COCO
  checkpoint.
- **Per-axis anchors and loss.** `AnisoDetect` keeps a stride pair per level, places the anchors per axis and decodes
  the box distances per axis. `AnisoV8Loss` is the Ultralytics loss with per-axis strides: the assigner and CIoU work
  on pixel boxes, and the DFL targets are divided by the per-axis stride. The loss weights are unchanged.
- **Export.** The upsample becomes an ONNX `Resize` with scales (2, 4). The model exports to ONNX and TensorRT as is.
- **S3y** swaps the axes at the same cost. It is the control: if the short-side rule is right, S3y should not help
  pedestrians.
- **YOLO11n.** The same four edits sit at layers 3, 5, 14 and 17, with a 24-channel P3 head (+11.0 % FLOPs). The width
  was fixed by a rule declared before measuring: the one whose overhead is closest to that of YOLOv8n.
- **Prior work.** Non-square strides exist in text recognisers, LaserNet and MatrixNets. S3x is not a new operator.
  What this project adds is the measured rule that says which axis to refine for which class, with S3y as its test,
  and the comparison at a fixed budget against larger inputs, a P2 level and other designs (section 6).

Code: [`efpmot/models/aniso.py`](../efpmot/models/aniso.py), [`aniso_y11.py`](../efpmot/models/aniso_y11.py).

## 3. Evaluation protocol

Every comparison asks one question: does detector A track better than detector B under the same tracker?

- **Training.** Every model starts from the COCO checkpoint and uses the same settings: batch 16, AdamW, lr 0.000833,
  cosine decay, FP16, about 9,000 iterations (6 epochs on DSEC, VisDrone and BDD100K, 55 on MOT17). Each model is
  trained with 2 or 3 seeds (4 or more on KITTI, section 5), and all of them are used.
- **Trackers.** ByteTrack and OC-SORT from BoxMOT 25.0, unmodified, with fixed settings. Only the detection threshold
  varies, over a grid (ByteTrack 0.2 to 0.9, OC-SORT 0.5 to 0.9).
- **The threshold is never chosen on the sequence it scores.** For each held-out sequence, the threshold is the one
  with the best pooled HOTA on the other sequences (leave-one-sequence-out; 10 folds for the 200 BDD100K videos). A
  threshold tuned on the test sequences would inflate every model by a different amount.
- **HOTA** is recombined exactly from TrackEval's per-sequence statistics, so each sequence can use its own threshold.
- **Tests.** The difference d = HOTA(A) − HOTA(B) comes with a paired hierarchical bootstrap (sequences, then seeds;
  10,000 resamples) for the 95 % interval and a paired randomisation test for the p-value. Equivalence is tested by
  TOST against a margin frozen before the comparisons were read (1.2 HOTA on DSEC, twice the seed-to-seed SD).
- **Multiple comparisons.** p-values are Holm-adjusted within each family of planned comparisons (one dataset, class
  and tracker). A result is a win or loss only if the adjusted p is below 0.05.
- **Pre-registration.** For VisDrone and MOT17 the predictions were written down before any training on them
  ([`PREREGISTRATION.md`](PREREGISTRATION.md)). A prediction holds only if it is significant with both trackers,
  by the unadjusted p-value, as registered.
- **Recordings.** The 13 DSEC test sequences come from 8 drives. Repeating the test with whole drives as the unit
  keeps the sign and size of the pedestrian result (+5.88, unadjusted p 0.016). With 8 drives no difference can pass
  the Holm correction, so this check is reported but does not decide.

Implementation: [`efpmot/eval/protocol.py`](../efpmot/eval/protocol.py). Every setting is listed in the Protocol
section of [`results/RESULTS.md`](../results/RESULTS.md).

## 4. Results

### 4.1 S3x against the plain model

Pedestrian HOTA of plain YOLOv8n and of S3x on the same canvas, and their difference with its 95 % interval.
n.s. = not significant; every other difference is a significant win for S3x.

| test data | canvas | plain | S3x | S3x − plain |
|---|---|---|---|---|
| DSEC-Det test, 13 sequences | 416 x 320 | 27.92 / 28.93 | 33.80 / 34.42 | +5.88 [+4.95, +9.91] / +5.49 [+4.37, +11.43] |
| BDD100K MOT val, 200 videos | 416 x 256 | 13.45 / 16.34 | 15.98 / 18.90 | +2.52 [+1.83, +3.33] / +2.56 [+1.90, +3.40] |
| VisDrone2019-MOT test-dev, 17 clips | 640 x 384 | 19.41 / 19.91 | 22.00 / 22.96 | +2.58 [+0.24, +5.38] / +3.05 [+0.48, +5.86] |
| MOT17 train, second halves of 7 sequences | 416 x 256 | 40.74 / 42.08 | 43.44 / 44.20 | +2.70 [+0.43, +4.01] n.s. / +2.12 [−0.34, +3.73] |

Significance follows the Holm-adjusted randomisation test, not the bootstrap interval. The two disagree on MOT17,
which has only 7 test sequences: with ByteTrack the interval is above zero and p is 0.125, and with OC-SORT the
interval crosses zero and p is 0.047.

S3x against plain YOLOv8n on a larger canvas of the same FLOPs:

| test data | larger plain canvas | S3x − plain |
|---|---|---|
| DSEC-Det test | 448 x 352 | +2.24 / +2.81 |
| BDD100K MOT val | 480 x 256 | +1.54 / +1.37 |
| VisDrone2019-MOT test-dev | 704 x 384 | +0.07 n.s. / +0.22 n.s. |
| MOT17 train, second halves | 480 x 256 | −0.51 n.s. / +0.77 n.s. |

- **Same FLOPs.** The larger plain canvas costs 4 to 7 % more FLOPs than S3x (0.8 % less on VisDrone). S3x beats it on
  DSEC and BDD100K; on VisDrone and MOT17 the difference is not significant.
- **Control.** S3x beats S3y on pedestrians on every dataset where both were trained: DSEC +4.90 / +5.08, VisDrone
  +2.70 / +2.40, MOT17 +2.38 / +2.11. Refining the other axis does not help pedestrians.
- **YOLO11n** + S3x against plain YOLO11n: DSEC +6.24 / +4.84, BDD100K +1.65 / +1.89.
- **Cars** gain on DSEC (+2.84 / +2.18) and BDD100K (+1.03 / +0.98) and not on VisDrone. Against the same-FLOPs canvas
  no car difference is significant.
- **With about twice the compute, a larger input is better.** Plain YOLOv8n on a 640-wide canvas has 2.1 times the
  FLOPs of S3x and is ahead on pedestrians: +5.25 / +5.10 on DSEC (not significant after Holm) and +3.06 / +3.38 on
  BDD100K. S3x is an improvement within a small budget, not a replacement for a larger input.

### 4.2 Pre-registered predictions

The p-values in this table are unadjusted, as registered, so they differ from the Holm-adjusted ones of section 4.1.

| prediction | VisDrone | MOT17 |
|---|---|---|
| P1 pedestrians: S3x > plain | holds (+2.58, p 0.004 / +3.05, p 0.005) | not shown (+2.70, p 0.062 / +2.12, p 0.016) |
| P2 pedestrians: S3x > S3y | holds (+2.70, p 0.011 / +2.40, p 0.014) | holds (+2.38, p 0.016 / +2.11, p 0.031) |
| P3 cars: S3y not worse than S3x | holds (+0.85 / +0.49) | no car class |
| P4 pedestrians: S3x not worse than the same-FLOPs canvas | inconclusive (+0.07 / +0.22) | inconclusive (−0.51 / +0.77) |

The short-side rule transfers from driving cameras to drone views. On MOT17 only 18 % of the pedestrians are narrower
than 8 px, and the test has 7 sequences; P1 misses the both-trackers rule there (6 of 7 sequences favour S3x).

### 4.3 Other lightweight detectors (DSEC)

Same data, iterations and protocol; 416 x 320 canvas; pedestrian HOTA. The last column is positive when S3x is better.

| detector | params [M] | Jetson FP16 [ms] | HOTA | S3x − detector |
|---|---|---|---|---|
| YOLOX-Nano | 0.90 | 3.12 | 24.47 / 24.22 | +9.34 / +10.20 |
| NanoDet-Plus-m | 1.17 | 4.69 | 23.89 / 21.47 | +9.91 n.s. / +12.94 |
| YOLO26n | 2.38 | 3.64 | 28.82 / 30.16 | +4.99 / +4.25 |
| YOLO11n | 2.59 | 3.49 | 28.29 / 28.84 | +5.52 / +5.58 |
| YOLOv8n | 3.01 | 2.94 | 27.92 / 28.93 | +5.88 / +5.49 |
| **YOLOv8n + S3x** | 2.92 | 3.27 | **33.80 / 34.42** | |
| YOLOX-Tiny | 5.06 | 3.90 | 33.61 / 33.58 | +0.19 n.s. / +0.84 n.s. |
| YOLOv8s | 11.14 | 4.79 | 34.15 / 34.03 | −0.35 n.s. / +0.39 n.s. |
| RT-DETR-L | 32.82 | 26.70 | 39.98 / 40.27 | −6.17 / −5.86 |

S3x is within 0.4 points of YOLOv8s, which has 3.8 times the parameters and is 46 % slower. The difference is not
significant, but equivalence is not shown either (TOST, margin 1.2). No compared detector is both faster on the Jetson
and more accurate. Only RT-DETR-L is significantly ahead, at 8 times the latency. The latencies of this table were
timed in a second Jetson session, which is why S3x reads 3.27 ms here and 3.26 ms in section 4.4.

### 4.4 Latency and INT8 on a Jetson Orin Nano

TensorRT 10.3, FP16, batch 1, 15 W mode. The time is the detector engine alone (median of trtexec), without
pre-processing, NMS or tracking.

| model | canvas | ms | FPS |
|---|---|---|---|
| YOLOv8n | 416 x 320 | 2.94 | 340 |
| YOLOv8n + S3x | 416 x 320 | 3.26 | 307 |
| YOLOv8n, same FLOPs as S3x | 448 x 352 | 3.13 | 319 |
| YOLOv8n + P2 level | 416 x 320 | 4.51 | 222 |
| YOLOv8n | 640 x 480 | 4.72 | 212 |

FLOPs are not latency: the same-FLOPs canvas is slightly faster than S3x. Scripts and all engines:
[`deploy/jetson`](../deploy/jetson/README.md).

**INT8.** Plain YOLOv8n and S3x were quantized after training, with activation ranges from 512 DSEC training frames.
The table gives pedestrian HOTA on DSEC (ByteTrack, the protocol of section 3) and the difference from FP32 with its
95 % interval. The detectors run from exported ONNX graphs and both use seeds 0 and 1, so the FP32 row differs
slightly from section 4.1. The PC rows ran in onnxruntime. The last column is the engine alone on the Jetson, plain /
S3x. It was timed in a later session with TensorRT 10.4, so FP16 reads 2.89 and 3.21 ms here and 2.94 and 3.26 ms
above.

| engine | runs on | plain | vs FP32 | S3x | vs FP32 | ms |
|---|---|---|---|---|---|---|
| FP32 | PC | 27.84 | | 34.04 | | |
| FP16 | Jetson | 27.92 | +0.07 [−0.09, +0.98] | 33.89 | −0.15 [−0.48, +0.14] | 2.89 / 3.21 |
| INT8, default Q/DQ, entropy | PC | 25.35 | −2.50 [−5.96, −1.52] | 30.21 | −3.83 [−11.44, −1.71] |  |
| INT8, Conv-input Q/DQ, entropy | PC | 27.10 | −0.74 [−3.50, −0.00] | 30.14 | −3.90 [−11.69, −2.06] |  |
| INT8, Conv-input Q/DQ, min-max | PC | 27.66 | −0.18 [−2.29, +0.27] | 33.04 | −0.99 [−5.05, −0.29] |  |
| INT8, Conv-input Q/DQ, min-max | Jetson | 27.72 | −0.12 [−2.84, +0.60] | 32.98 | −1.06 [−4.11, −0.04] | 2.89 / 3.31 |
| INT8, TensorRT calibration | Jetson | 27.38 | −0.46 [−3.20, −0.13] | 33.56 | −0.48 [−3.86, +0.99] | 2.51 / 2.76 |

- **Why the first conversion lost 2.5 and 3.8 points.** By default, onnxruntime also quantizes every Conv output and
  the DFL convolution that decodes the boxes, and entropy calibration clips the largest activations. Quantizing only
  the Conv inputs recovered most of the loss of the plain model but none of the loss of S3x. Min-max calibration,
  which clips nothing, brought S3x to −0.99. It was chosen on 256 other training frames: with it the scores of
  confident pedestrians dropped by 0.03 to 0.04 on average, with entropy calibration by 0.11 to 0.13.
- **The corrected Q/DQ graph is no faster than FP16 on the Jetson.** Its scales are fixed at the Conv inputs only, so
  TensorRT adds 9 or 10 requantize layers. Reformat and requantize layers take 22 to 24 % of the summed layer times,
  against 7 % in FP16.
- **Calibration by TensorRT gives the faster engine.** With the same 512 frames and min-max ranges, it needs no
  requantize layers and takes 13 to 14 % less time than FP16. The output layers of the head and the box decoding stay
  in FP16. S3x keeps its gain over the plain model: +6.18 [+4.38, +10.37] in INT8 and +6.19 [+4.24, +9.19] in FP32.
  Cars change by −0.02 and +0.39, n.s.
- **Limits of this comparison.** The pedestrian loss of that engine is small but significant (unadjusted p 0.020 and
  0.002). With two seeds it is not shown to stay within the 1.2 margin (TOST p 0.22 and 0.20). TensorRT marks this way
  of calibrating as deprecated in favour of Q/DQ graphs.

**Whole pipeline.** Time from a 640 x 480 frame in memory to the updated tracks: letterbox, engine, box decoding, NMS
and one ByteTrack per class (8). The table gives the median and the 99th percentile over 500 consecutive frames of one
DSEC sequence (seed 0, mean of two passes); FPS is from the median. Letterbox, decoding and NMS run on the CPU or on
the GPU; the tracker always runs on the CPU. The stage times below the table come from separate runs that wait for the
GPU after every stage.

| engine | pre- and post-processing | plain [ms] | p99 | FPS | S3x [ms] | p99 | FPS |
|---|---|---|---|---|---|---|---|
| FP16 | CPU | 23.7 | 29.4 | 42 | 24.8 | 32.2 | 40 |
| FP16 | GPU | 22.3 | 27.9 | 45 | 23.4 | 30.4 | 43 |
| INT8, Conv-input Q/DQ, min-max | CPU | 23.5 | 29.6 | 43 | 25.1 | 32.4 | 40 |
| INT8, Conv-input Q/DQ, min-max | GPU | 22.2 | 28.6 | 45 | 23.5 | 30.6 | 43 |
| INT8, TensorRT calibration | CPU | 22.5 | 29.1 | 44 | 23.8 | 31.5 | 42 |
| INT8, TensorRT calibration | GPU | 21.4 | 27.7 | 47 | 23.0 | 29.9 | 43 |

- **Tracking is the largest part**: 12 to 13 ms on the CPU, half of the frame or more. Its assignment step ran on
  SciPy because the device had no `lap` package.
- **The engine takes 5 to 7 ms here, about twice its time alone.** While the tracker uses the CPU, the GPU idles and
  its clock falls from 612 to 306 MHz. The clocks were not locked.
- **INT8 with TensorRT calibration saves about 1 ms**: 0.9 to 1.0 ms in the engine stage and 0.4 to 1.2 ms over the
  whole frame. The Q/DQ graph saves less than 0.3 ms for the plain model and nothing for S3x.
- **Not included**: camera capture and image decoding.

The quantization scripts and the device logs are not in the repository.

### 4.5 Thermal drone images (HIT-UAV)

HIT-UAV has no track IDs, so the detector is scored alone (person AP50, 416 x 320).

| test | plain | S3x | plain 448 x 352, same FLOPs |
|---|---|---|---|
| recordings unseen in training (2 folds x 3 seeds) | 55.8 | **62.9** | 60.2 |
| unseen altitude (trained at 60-90 m, tested at 100-130 m) | 28.5 | **34.1** | 28.8 |

The official HIT-UAV split interleaves frames of the same recordings and gives numbers about 20 points higher, so it
is not used as a generalisation estimate. The [Thermal Watch app](../apps/thermal_watch/README.md) is built on these
models.

## 5. S3x-v2: the near range on KITTI

**Range study.** KITTI tracking labels give each object's 3D position, so a result can be split by distance. The 21
training sequences form two folds that balance the pedestrians, and every sequence is tested by the model that did not
train on it (canvas 640 x 192, seeds 2–5 for every model, cross-fitted thresholds). Coverage is the share of
ground-truth pedestrians, frame by frame, that a track covers with IoU ≥ 0.5. Intervals come from a paired bootstrap
over ground-truth tracks and do not include seed-to-seed variation.

**Problem.** S3x covers fewer pedestrians closer than 10 m than plain YOLOv8n: −3.7 [−5.4, −2.0] / −3.3 [−4.9, −1.8]
points. Its far-range gain on KITTI depends on the seeds: +7.4 at 20–30 m with seeds 0 and 1, +0.7 with seeds 2–5.

**Diagnosis.**

- Most of the loss sits in one kind of scene: a near crowd in a sequence that the fold-A model never saw in training.
- The boxes are right and the scores are low. The best P4 score per near pedestrian is 0.55 for S3x and 0.69 for
  plain, at the same box IoU. The ranking is worse too: the AP50 of the P4 / P5 detections on tall pedestrians is 51.8
  against 55.8.
- NMS, the number of P4 positives, the (2, 4) stride and the image borders were ruled out.
- The P3 level of S3x has twice the anchors, so its head sends a larger gradient into the backbone and neck, which P4
  and P5 share. Scaling that gradient down raises KITTI accuracy; below 0.25 it lowers DSEC accuracy.

**Fix.** S3x-v2 changes the training only ([`efpmot/models/v2.py`](../efpmot/models/v2.py)). The network, its size and
its speed are those of S3x.

![S3x-v2: training with P3 gradient damping and near-range distillation; inference with the S3x network alone](figures/s3x_v2_framework.png)

- **P3 gradient damping.** The gradient that the P3 head sends into the backbone and neck is multiplied by 0.25. The
  P3 head's own weights get the full gradient.
- **Near-range distillation.** A frozen plain YOLOv8n trained on the same data is the teacher. On the P4 / P5 anchors
  inside ground-truth boxes at least 64 px tall, the student's class outputs follow the teacher's probabilities. P4
  and P5 have the same grid in both models, so the anchors match one to one. The loss below is added to the class loss
  with weight 1; A is that set of anchors, s and t are the student's and teacher's class logits, and N is the class
  loss's normaliser.

$\displaystyle L_{\mathrm{KD}} = \frac{1}{N} \sum_{a \in A} \sum_{c} \mathrm{BCE}\big(\sigma(s_{a,c}),\ \sigma(t_{a,c})\big)$

**Results on KITTI** (pedestrians, seeds 2–5). The detection rate uses the detector alone: the share of pedestrians at
0–10 m whose best detection has IoU ≥ 0.5 and score ≥ 0.5.

| model | coverage 0–10 m (%) | coverage 20–30 m (%) | detection rate 0–10 m (%) | HOTA |
|---|---|---|---|---|
| plain YOLOv8n | 65.8 / 69.2 | 10.5 / 11.2 | 71.9 | 32.96 / 33.68 |
| S3x | 62.1 / 65.8 | 11.2 / 12.3 | 67.0 | 32.96 / 32.57 |
| S3x, damping only | 64.2 / 68.0 | 15.5 / 17.2 | 68.9 | 33.93 / 33.95 |
| S3x, distillation only | 65.3 / 69.0 | 10.1 / 10.8 | 70.5 | 32.51 / 32.69 |
| **S3x-v2** | **68.9 / 72.6** | 15.4 / 17.1 | 72.0 | **35.05 / 34.98** |
| plain with the same recipe (control) | 66.3 / 71.3 | 10.4 / 10.9 | 70.5 | 33.39 / 33.90 |

- **Against plain.** S3x-v2 − plain is +3.1 [+1.4, +4.9] / +3.4 [+1.6, +5.3] at 0–10 m and +4.9 [+2.2, +8.1] /
  +5.9 [+2.9, +9.3] at 20–30 m.
- **Both parts are needed.** Damping alone keeps the far-range gain and leaves the near-range loss. Distillation alone
  brings the near range back and loses the far-range gain.
- **The far gain belongs to the S3x grid.** The same recipe on plain YOLOv8n gives no gain at 20–30 m.
- **Seeds.** With seeds 6 and 7 added, S3x-v2 − plain at 0–10 m is +1.4 [−0.0, +2.8] / +2.5 [+1.0, +4.0]. Seed by seed,
  the near-range detection rate ranges from 3.5 points below plain to 2.8 above. S3x-v2 brings the near range to the
  plain level on average, not in every training run. At 20–30 m the gain stays positive with the seed variation
  included.
- **Position and speed.** The range study also estimates each tracked pedestrian's distance, speed and position one
  second ahead from the single camera ([`efpmot/range`](../efpmot/range)). The position comes from the box height,
  with a height prior of 1.7 m, and from the bottom edge of the box on a flat road. The speed and the 1-s-ahead
  position come from a constant-velocity Kalman filter on each track. S3x changes which pedestrians are tracked more
  than how well a tracked one is placed: the only significant difference is 0.4 points of forward error at 0–10 m.
  The 1-s-ahead error is about 1.0 m at 0–10 m and 2.4-2.5 m at 20–30 m, where even the ground-truth boxes give
  1.7 m.

**The other datasets.** The same recipe was trained on DSEC (seeds 0–2) and on MOT17, VisDrone and BDD100K (seeds 0
and 1). The teacher is the plain run of the same data and seed. The table gives pedestrian HOTA and the differences
with their 95 % intervals and randomisation p-values. These are single tests: the p-values are not Holm-adjusted.

| test data | S3x-v2 | S3x-v2 − S3x | S3x-v2 − plain |
|---|---|---|---|
| DSEC | 33.39 / 33.18 | −0.41 [−2.98, +1.75], p 0.35 / −1.24 [−4.44, +2.42], p 0.31 | +5.47 [+4.84, +8.48], p 0.007 / +4.25 [+3.60, +8.62], p 0.004 |
| MOT17 | 44.28 / 43.74 | +0.84 [−0.49, +1.89], p 0.23 / −0.46 [−2.65, +0.32], p 0.45 | +3.55 [+0.52, +5.35], p 0.047 / +1.66 [−1.68, +2.69], p 0.16 |
| VisDrone | 22.18 / 22.99 | +0.19 [−1.99, +2.45], p 0.75 / +0.03 [−1.94, +2.60], p 0.95 | +2.77 [−0.09, +5.36], p 0.051 / +3.08 [−0.12, +6.09], p 0.060 |
| BDD100K | 14.66 / 17.56 | −1.32 [−2.10, −0.58], p < 0.001 / −1.34 [−2.18, −0.65], p < 0.001 | +1.21 [+0.42, +2.06], p < 0.001 / +1.22 [+0.43, +2.06], p < 0.001 |

- **No gain over S3x outside KITTI.** On DSEC, MOT17 and VisDrone the difference from S3x is not significant, and
  equivalence is not shown.
- **Lower than S3x on BDD100K.** The difference is significant with both trackers, and about half of the S3x gain over
  plain remains. Cars are lower too (−0.90 / −1.02). Which of the two parts causes this was not tested.
- **Against plain.** S3x-v2 is ahead on DSEC and BDD100K. On MOT17 and VisDrone the differences are about as large as
  those of S3x, but with 2 seeds and unadjusted p-values from 0.047 to 0.16 they are not established.
- **VisDrone.** Only 0.9 % of its training boxes are at least 64 px tall on the canvas, against 12 % on MOT17, so the
  distillation hardly acts: its loss ends at 0.012, against 0.05 to 0.14 on the other three datasets. S3x-v2 is close
  to damping alone there.

## 6. What else was tried

None of this code is in the repository, except the S3x-v2 ablations.

**Other ways to refine P3** (DSEC, pedestrian HOTA of S3x minus the alternative).

| alternative | cost | S3x − alternative | why it was dropped |
|---|---|---|---|
| P2 level, stride 4 in both axes | 4.9 GFLOPs, 4.51 ms | +1.63 / +3.03, n.s. | no better at 1.7 times the FLOPs of S3x |
| two half-width P3 branches, one finer per axis | 2.75 GFLOPs, 4.14 ms | +1.35 / +1.55, n.s. | no car gain; 41 % slower than plain in TensorRT at +3 % FLOPs |
| shallow x-fine branch after P3 (MatrixNets style) | FLOPs of S3x, 3.55 ms | +4.10 / +4.14 | the finer stride has to run through the whole P3 stage |
| assigner fix: the nearest anchor for boxes with no anchor centre | none | no consistent effect against plain | an anchor centred off the object does not learn it |

**Other detectors.** The same edit raises pedestrian HOTA over the plain model for YOLOX-Nano (+4.64 / +3.99),
NanoDet-Plus (+4.04 / +1.74 n.s.) and YOLO26n (+3.48 / +3.51) on DSEC. It costs more there (+10.5 %, +29.9 % and
+24.9 % FLOPs). At that cost S3x did not beat plain YOLO26n on a same-FLOPs larger canvas, and lost to it on BDD100K
cars (−0.53 [−0.83, −0.22]).

**Training-side and tracker-side changes** (distillation, assignment-target variants, score filters, track-start
rules) gave no consistent gain on DSEC before the grid was changed.

**Candidates for S3x-v2.** Pilot on KITTI, 4 runs per candidate (two folds, seeds 0 and 1): the near-range detection
rate at score 0.4 in each fold, and the same rate at 20–30 m. With 4 runs the pilot only chose what to test; the main
tests of section 5 used new seeds. Differences of 1-2 points are within seed noise.

| candidate | near, fold A / B | 20–30 m | outcome |
|---|---|---|---|
| plain YOLOv8n | 73.74 / 84.35 | 11.10 | reference |
| S3x | 65.99 / 83.91 | 16.05 | reference |
| P3 gradient x 0.25 (damping) | 70.14 / 82.51 | 20.17 | far gain, near loss remains |
| class loss x 2 on the positives of near boxes | 65.84 / 80.79 | 16.76 | near range not restored |
| extra P4 / P5 positives for boxes of 32 px or more | 71.10 / 84.07 | 14.05 | below the marks |
| near-range distillation | 73.68 / 84.46 | 13.02 | near restored, far lost |
| the same, gradient into the P4 / P5 heads only | 69.09 / 83.75 | 12.23 | scores rise, ranking does not (precision 78.5 %) |
| distillation on every P4 / P5 anchor | 71.96 / 87.98 | 12.48 | main test failed: far range, near cars −1.2 |
| **near-range distillation + damping** | 72.05 / 86.38 | 20.44 | main test passed: S3x-v2 |
| the same with distillation weight 2 | 72.58 / 88.22 | 22.76 | main test failed: 3 points lower at 20–30 m |

Before these, architecture changes that separate the P3 path from P4 / P5, a floor on P4 positives and pooling before
the (2, 4) stride did not restore the near range. A gradient factor of 0.1 helped KITTI most but cost 2.09 HOTA on
DSEC (p 0.018), and plain YOLOv8n gained as much from it, so it was not a fix for S3x.

## 7. Limits

- **Budget.** With about twice the compute, a larger input beats S3x (section 4.1).
- **Open results.** MOT17 P1 is not shown. Whether S3x beats the same-FLOPs canvas is open on VisDrone and MOT17.
  Equivalence with YOLOv8s and YOLOX-Tiny is not shown.
- **Seeds and schedules.** Most models have 2 or 3 seeds and short schedules on one GPU. The letterbox removes most
  of the scale augmentation.
- **S3x-v2.** The near-range result holds on average, not in every run. Training needs the plain teacher. It is a
  fix for the near-range loss of S3x, which was found on KITTI and not on DSEC or VisDrone. It is not a replacement
  for S3x: on BDD100K it is significantly below S3x, and on DSEC, MOT17 and VisDrone it shows no gain (section 5).
  It was not trained on HIT-UAV. On DSEC its smallest pedestrians, below 25 px, are detected slightly less often
  than with S3x.
- **Deployment.** The INT8 accuracy and the latency of the whole pipeline (section 4.4) were measured on DSEC only:
  two seeds for the accuracy, one sequence and no camera for the latency. S3x-v2 was not quantized. The INT8 rows of
  [`results/RESULTS.md`](../results/RESULTS.md) are earlier engines built without calibration data and are latency
  only.
- **Demo clips** are selected best cases, not averages.

## 8. Checks and records

- **Tables from shipped statistics.** Every table in `results/` is regenerated on CPU in about a minute from the
  per-run statistics in `results/stats`, without any dataset. The CI run regenerates them and fails on any difference.
- **Port check.** This code is a port of the original research code. On the original detection caches it reproduces
  the tracker outputs byte for byte (78 of 78 files), the TrackEval rows and the comparison results; the model code
  and the release weights are bit-identical to the originals.
- **Full records.** The longer documents that this report replaces are kept in the
  [v0.3.0 tag](https://github.com/NamsanMan/edge-far-pedestrian-mot/tree/v0.3.0): the protocol in detail, the complete
  experiment log, the port verification, and every arm of the KITTI and S3x-v2 studies.
