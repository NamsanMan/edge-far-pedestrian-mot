# Experiments log: what else was tried

S3x changes four strides inside YOLOv8n so that its P3 grid, the finest grid on which it predicts objects, is twice as
fine horizontally (4 px instead of 8 px apart). It is what remained after a longer search. This page records the
alternatives, the numbers they reached and why they were dropped, so that nobody has to repeat them blindly. None of
this code is in the repository, except the two parts of S3x-v2 and their ablation families (`efpmot/models/v2.py`);
the numbers are given as text. Section 4 covers the search behind S3x-v2 (v0.3.0), which uses KITTI and a different
pilot measure.

**How to read the numbers.**
- Unless stated otherwise, results are on the DSEC test set (13 sequences), in HOTA points (HOTA is the standard
  multi-object tracking score, 0-100), with tracker thresholds cross-fitted, that is, chosen on sequences other than
  the one being scored.
- Each entry gives a difference d = A - B (positive: A tracks better), first with ByteTrack, then with OC-SORT
  ("ByteTrack / OC-SORT"). Where it matters, the 95 % bootstrap interval and the **unadjusted** randomisation p are
  added; unadjusted means without the Holm correction for multiple comparisons ([`PROTOCOL.md`](PROTOCOL.md) explains
  both tests). n.s. = not significant.
- "1 seed" marks pilots with a single training seed. Seed noise alone can move such a result by about +-1 point. The
  plain 416 x 320 baseline has 3 seeds.
- These are exploratory results. Only the comparisons in [`results/RESULTS.md`](../results/RESULTS.md) were planned and
  Holm-adjusted. The comparison with other detectors in [`results/DETECTORS.md`](../results/DETECTORS.md) was added
  afterwards and is Holm-adjusted within its own families (groups of comparisons that are corrected together).

## Reference points

| model (YOLOv8n, DSEC) | car HOTA (ByteTrack / OC-SORT) | pedestrian HOTA (ByteTrack / OC-SORT) | GFLOPs | Jetson Orin Nano FP16 latency |
|---|---|---|---|---|
| plain 416 x 320 | 52.97 / 55.91 | 27.92 / 28.93 | 2.665 | 2.94 ms |
| + S3x 416 x 320 | 55.81 / 58.09 | 33.80 / 34.42 | 2.955 | 3.26 ms |
| plain 640 x 480 | 59.82 / 62.47 | 39.05 / 39.52 | 6.15 | 4.72 ms |

S3x - plain 640 x 480 is -4.00 / -4.38 for cars and -5.25 / -5.10 for pedestrians. S3x closes part of the gap to a
canvas with 2.3x the pixels (307,200 vs 133,120), not all of it.

## 1. Other ways to refine P3

All alternatives below use the 416 x 320 canvas and 2 seeds each, unless marked "1 seed".

- **Isotropic P2 level** (an extra head at stride 4 in both axes, about 4.9 GFLOPs, 4.51 ms on the Orin Nano).
  - S3x - P2: car +1.42 / +1.56, pedestrian +1.63 / +3.03, none significant.
  - S3x is not significantly different from the stride-4 level (the point estimates favour S3x) at about 60 % of its
    FLOPs and 72 % of its latency.
  - A grid that is finer in both axes is not needed; refining the pedestrian's short axis (horizontal) is enough.
- **Two half-width P3 branches** (one finer in x, with stride 8 in y and 4 in x, and one finer in y, with stride 4 in y
  and 8 in x; 2.751 GFLOPs, +3.2 % over plain).
  - Against plain: pedestrian +4.54 [+3.18, +8.57] p 0.024 / +3.94 p 0.041, but cars +1.79 (p 0.14) / -0.71 (p 0.40).
  - S3x - two-branch: car +1.05 / +2.90 (p 0.011), pedestrian +1.35 / +1.55 (n.s.).
  - Dropped for two reasons. First, the criterion fixed before the runs required a car gain, and that gain was missing.
    Second, the TensorRT engine took 4.14 ms on the Orin Nano (+41 % over plain) although the FLOPs rose by only 3 %,
    because the split branches do not fuse well in TensorRT.
- **Shallow MatrixNets-style x-fine branch** (an extra branch off the plain P3: an `AUpsample` (1, 2) that doubles the
  horizontal resolution, one 3 x 3 conv and its own head; FLOPs matched to S3x; 3.55 ms on the Orin Nano).
  - S3x - shallow branch: pedestrian +4.10 [+1.46, +7.89] p 0.007 / +4.14 [+1.60, +8.88] p 0.003; car +2.24 (p 0.13) /
    +3.25 (p 0.020).
  - At equal FLOPs, S3x wins clearly. The finer stride has to run through the whole P3 stage, as in S3x, not be bolted
    on after it.
  - A variant with 6 channels, matched to the FLOPs of the two-branch design, failed to train.
- **Longer training of S3x** (9 instead of 6 epochs, 1 seed): car 56.0 / 57.9, pedestrian 34.8. These values are
  within seed noise of the 6-epoch results.
- **Assignment fix** (every ground-truth box that contains no anchor centre gets its nearest anchor as an assignment
  candidate; 1 seed). It tackles in the assigner, instead of the architecture, the grid-gap problem of
  [`METHOD.md`](METHOD.md): a box narrower than the 8 px anchor spacing can fall between two anchor columns and get no
  positive anchor.
  - Car +1.46 (p 0.021) / -1.57, pedestrian +0.06 / +0.73: no consistent effect.
  - An anchor made positive although its receptive field is centred off the object does not learn to detect it. With
    a finer grid, an anchor centre can fall inside the narrow box, and such an anchor does learn it.

## 2. Training-side and tracker-side alternatives

Training-side alternatives, which add no inference cost (knowledge distillation, variants of the assignment targets),
and tracker-side changes (score filters, rules for starting new tracks) gave no consistent gain over the same detectors
without them, so the work moved to the detector's output grid.

## 3. Other detector families

The S3 edit (S3x, and S3y where marked) was also ported to three other detectors. Results are on DSEC unless marked,
with 2 seeds (1 seed for S3y). The code of these ports is not included: the YOLOX and NanoDet ports live in separate
codebases (the YOLOX and NanoDet repositories), and the YOLO26 port needs Ultralytics 8.4, while this repository pins
Ultralytics 8.3.170. Their training scripts were not ported to or verified in this repository.

In the table, GF = GFLOPs and ch = channels. The last column compares S3x with the plain model of the
same family on a larger input (the canvas is named in each cell). That input has about the same FLOPs as S3x
(compute-matched uniform), except in the YOLOX-Nano row, where it has 1.5x the pixels.

| detector | FLOPs of the S3x edit | S3x - plain 416, pedestrian | S3x - plain 416, car | S3x - compute-matched uniform |
|---|---|---|---|---|
| YOLOX-Nano | +10.5 % (0.917 GF, P3 head 24 ch) | +4.64 [+3.50, +6.29] p 0.007 / +3.99 [+2.99, +8.38] p 0.010 | +0.92 (p 0.045) / +1.59 (p 0.11) | vs 512 (1.5x pixels): pedestrian -0.13 / -0.58, car -1.43 / -2.50 |
| NanoDet-Plus | +29.9 % (1.564 vs 1.204 GF) | +4.04 [+2.79, +9.71] p 0.033 / +1.74 (n.s.) | +1.08 / +2.41 (p 0.001) | vs 448 x 384: pedestrian +3.38 [+2.73, +7.30] p 0.009 / +1.85 (n.s.) |
| YOLO26n | +24.9 % (1.744 -> 2.178 GF) | +3.48 / +3.51 (both p <= 0.01) | +2.34 / +2.39 | vs 480 x 352: pedestrian +1.14 (p 0.057) / +0.53, car +0.92 / -1.11 |
| YOLO26n, BDD100K | +24.9 % | +1.82 [+1.15, +2.48] / +2.11 | +0.49 / +0.99 | vs 512 x 256: pedestrian +0.39 / +0.31 (n.s.), car **-0.53 [-0.83, -0.22] / -0.35** |

- The pedestrian gain over the plain model of the same canvas reappears in every family, on DSEC and on BDD100K.
- **NanoDet.** The ShuffleNet stage 2 and the GhostPAN P3 path make a finer P3 expensive. Thinning the head alone cannot
  bring the FLOPs overhead below about +26 %.
- **YOLO26n.** Its default head is already thin, and its P3 neck uses C3k2 blocks, so the +11 % FLOPs overhead of
  YOLOv8n was out of reach. Ultralytics 8.4's assigner also enlarges ground-truth boxes smaller than 16 px before
  assignment.
  - At its +25 % cost, S3x did not beat the plain YOLO26n on a larger input of the same FLOPs, and it lost to it on
    BDD100K cars.
  - Against the plain model on a larger input of the same FLOPs, S3x therefore wins or shows no significant
    difference for YOLOv8n and YOLO11n (YOLO11n was tested on BDD100K only), but loses for YOLO26n (BDD100K cars).
- **S3y on NanoDet** (1 seed): pedestrian -2.41 / -2.59, car +1.22 / +1.86. This is the same axis pattern as YOLOv8n.

## 4. S3x-v2: the near-range loss on KITTI (v0.3.0)

On KITTI, S3x tracked fewer pedestrians closer than 10 m than plain YOLOv8n ([`results/V2.md`](../results/V2.md)). These
are the candidates tried before S3x-v2, which combines P3 gradient damping (the P3 gradient x 0.25) with near-range
distillation from plain YOLOv8n. The search had two rounds.

### First round: architecture and gradient candidates

The pilot measure is the near-range detection rate on KITTI fold A (seeds 0 and 1): the share of pedestrians closer
than 10 m that get a pedestrian detection with IoU ≥ 0.5 and score ≥ 0.4. On it, plain scores 73.74 and S3x 65.99,
and the pass mark was 72.74 (plain − 1). Two guards against inflated scores came with it: KITTI AP50 (fold A, all
distances) and DSEC pedestrian AP50 (seed 0; S3x 50.7). The pilots were trained at the KITTI canvas, 192 x 640.

| candidate | what it changes | fold A near rate | KITTI AP50 | DSEC AP50 | outcome |
|---|---|---|---|---|---|
| P4 positive floor | the assigner keeps 2 P4 positives per box | 66.85 | 47.7 | – | near pedestrians not restored |
| P3 → P4 pooling | an average pool before the stride-2 convolution, so no P3 column is skipped | 65.22 | 47.9 | – | no change |
| floor + pooling | both of the above | 65.82 | 48.5 | – | no change |
| P4 target normalisation | P4 targets normalised within P4 | 71.06 | 49.3 | 49.6 | below the pass mark |
| late S3x | plain backbone, only the neck P3 at stride 8 x 4 | 62.15 | 45.8 | 43.8 | worse near, loses the DSEC gain |
| P3 gradient x 0.5 | P3 gradient into the shared features x 0.5 | 69.36 | 47.8 | 50.7 | below the pass mark |
| **P3 gradient x 0.25** | x 0.25 | 70.14 | 52.0 | 51.3 | kept; the first half of S3x-v2 |
| P3 gradient x 0.1 | x 0.1 | 72.48 | 55.0 | 48.0 | main test: DSEC −2.09 HOTA against S3x (p 0.018) |
| P3 gradient x 0 | the P3 head trains only its own weights | 70.3 | 55.0 | 32.1 | DSEC collapses |
| factor + P4 normalisation | factor 0.5 or 0.25 with the P4 targets above | 69.3, 70.3 | 50.9, 50.8 | – | no gain |
| feature KD | the P4 / P5 head inputs pulled to those of a plain teacher | 71.21 | 48.5 | – | loses far range too |
| warm-up schedule | factor 0 for the first 25 % of training, then 1 | 70.59 | 51.2 | 49.2 | below the pass mark |
| stop at FPN P4 | the P3 gradient stopped only where it enters the P4 / P5 path | 71.02 | 54.2 | 45.4 | DSEC far range −5.3 AP |
| decoupled top-down | P3 gets its own copy of the FPN P4 C2f | 63.3 | 46.2 | – | worse near |
| decoupled top-down, protected | the same, and no P3 gradient into the backbone P4 / P5 | 59.6 | 47.1 | 50.0 | worse near |
| decoupled bottom-up | P4 gets its own copy of the neck P3 C2f (+10.6 % FLOPs) | 61.6 | – | – | worse near |
| zoom-in augmentation | random crops that enlarge objects up to 1.6x, for plain and S3x | – | – | – | near AP50 +6 for both models; the gap stays −3.6 |
| P3 ignore | P3 anchors on near ground truth (≥ 64 px) leave the P3 class loss | 71.88 | – | – | the gain is mostly inflated scores (precision −5.6) |
| output KD | the P4 / P5 class outputs pulled to those of a plain teacher | 71.96 | – | – | near AP50 +3.0, but 20–30 m AP50 20.4 → 13.6 |

- Factor 0.1 is a general fine-tuning effect, not an S3x fix: plain YOLOv8n with the same factor gains as much near
  range (+3.4), so against that control S3x still loses −3.1 at 0–10 m (every arm with seeds 2 and 3).
- The per-level threshold (`efpmot.track.levels`) was the first fix tried on top of damping, since the boxes were
  right but their P4 / P5 scores low. Alone it does not fix S3x (about 3 points below plain at 0–10 m). With damping
  it passed every pre-set criterion with ByteTrack but missed the near-range criterion with OC-SORT by 0.1 point, and
  the same recipe on plain YOLOv8n stayed 1.8 points ahead at 0–10 m. That result led to the second round.
- Seed noise is large on KITTI: within one candidate, the fold-A near rate moved by up to 8 points between seeds.
  Differences of 1–2 points in the table are within that noise.

### Second round: training losses on P4 / P5

Diagnosis behind it: S3x ranks near pedestrians worse on its P4 / P5 outputs (AP50 of the P4 / P5 detections on
pedestrians at least 126 px tall: plain 55.8, S3x 51.8), and damping alone restores the ranking (63.3) but not the
scores. Non-maximum suppression is not the cause (per-level NMS changes the near rate by 0.1–0.4 points).

Pilot: KITTI folds A and B, seeds 0 and 1, so 4 runs per candidate; detection rate at score ≥ 0.4. Pre-set marks:
fold A near ≥ 72.74 and fold B near ≥ 83.35 (plain − 1), 20–30 m ≥ 15.05 (S3x − 1), KITTI AP50 ≥ 48.7 and precision
≥ 81.3 (guards against inflated scores). Since no candidate passed every mark in the first batches, the two best by a
score fixed in advance (the mean of near A − plain, near B − plain and 20–30 m − S3x, among candidates that pass the
guards) went to the main test. A later batch put near KD weight 2 + damping ahead on that score (+3.14), so it was
sent to the main test as well. "KD" below is distillation from the plain teacher of the same fold and seed; "large"
ground truth is at least 64 px tall on the canvas.

| candidate | what it changes | near A / near B | 20–30 m | AP50 / precision | score | outcome |
|---|---|---|---|---|---|---|
| plain YOLOv8n | – | 73.74 / 84.35 | 11.10 | 49.6 / 84.7 | – | reference |
| S3x | – | 65.99 / 83.91 | 16.05 | 49.7 / 84.3 | – | reference |
| S3x + damping | P3 gradient x 0.25 | 70.14 / 82.51 | 20.17 | 53.8 / 81.7 | −0.44 | the first half of S3x-v2 |
| level-range 32 / 48 | large boxes (≥ 32 / 48 px) get no P3 positives | 67.30 / 84.19, 68.27 / 81.91 | 11.58, 16.53 | 47.4, 46.7 / 82.4 | – | fails the AP50 guard |
| dual assignment | P4 / P5 get their own positives for boxes ≥ 32 px | 71.10 / 84.07 | 14.05 | 49.4 / 83.0 | −1.64 | below the marks |
| large-box weight | class loss x 2 on positives of large boxes | 65.84 / 80.79 | 16.76 | 49.8 / 84.2 | −3.58 | worse near |
| P3 background gradient | P3 negatives send x 0.25 gradient into the shared features | 69.11 / 82.03 | 11.04 | 46.7 / 83.9 | – | fails the AP50 guard |
| near KD | KD on P4 / P5 anchors inside large boxes | 73.68 / 84.46 | 13.02 | 50.5 / 84.3 | −0.99 | near restored, far lost |
| near KD, weight 2 | the same, weight 2 | 71.49 / 85.94 | 14.22 | 51.2 / 82.4 | −0.83 | far lost |
| near KD from 48 px | KD inside boxes ≥ 48 px | 70.16 / 85.70 | 15.49 | 50.4 / 83.3 | −0.93 | below the marks |
| P4 / P5 KD | KD on every P4 / P5 anchor, background included | 71.96 / 87.98 | 12.48 | 50.7 / 84.5 | −0.57 | main test: failed (below) |
| head-only near KD | near KD whose gradient reaches only the P4 / P5 class heads | 69.09 / 83.75 | 12.23 | 45.5 / 78.5 | – | fails both guards |
| near KD + P3 from S3x | near KD, plus P3 outputs distilled from an S3x teacher | 68.78 / 85.98 | 13.04 | 50.3 / 84.3 | −2.11 | far lost |
| **near KD + damping** | near KD and P3 gradient x 0.25 | 72.05 / 86.38 | 20.44 | 54.7 / 83.7 | **+1.58** | **main test: passed; S3x-v2** |
| near KD + damping 0.5 | damping factor 0.5 | 69.90 / 83.75 | 14.79 | 51.3 / 84.0 | −1.90 | weaker than 0.25 |
| near KD weight 2 + damping | | 72.58 / 88.22 | 22.76 | 55.9 / 81.9 | +3.14 | main test: failed (below) |
| P4 / P5 KD + damping | | 73.06 / 87.10 | 15.21 | 53.6 / 84.9 | +0.41 | passed every mark; lower score, not sent |

Main tests (seeds 2–5, both folds, with the same recipe on plain YOLOv8n as control; criteria fixed before the runs:
coverage at 0–10 m not more than 1 point below plain and at 20–30 m above plain with the 95 % confidence interval
above 0, for ByteTrack and OC-SORT, the near-range detection rate at score ≥ 0.5 not more than 1 point below plain,
DSEC pedestrian HOTA not significantly below S3x):

- **Near KD + damping: passed every criterion** and became S3x-v2 ([`results/V2.md`](../results/V2.md)).
- **P4 / P5 KD: failed** the 20–30 m criterion with both trackers (difference from plain [95 % CI]: +0.9 [−1.8, +4.0]
  and +0.5 [−2.5, +3.9]) and the near-range detection rate (−1.9 points); near cars lost 1.2 points.
- **Near KD weight 2 + damping: failed** the 20–30 m criterion with both trackers (+1.4 [−2.4, +5.8] and +3.3
  [−0.6, +7.7]); its far coverage was 3 points below S3x-v2. Its pilot lead at 20–30 m did not hold: 4 pilot runs are
  too few for the far range.
- With 4 runs per candidate, the pilot only chose what to test; the main tests decided.

## 5. Not covered here

- INT8 accuracy of S3x. The INT8 Jetson engines were built without calibration, so they give latency only.
- The end-to-end latency of the whole pipeline (camera, pre-processing, engine, NMS, tracker) on the Jetson.
- More than 2 seeds for S3x on the datasets other than KITTI. The baselines have 3 seeds on DSEC and BDD100K.
