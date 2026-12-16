# Reproduce

There are three levels, from the cheapest to the full pipeline. All commands run from the repository root.

1. **Tables from the shipped statistics** (section 1): minutes on a CPU, no dataset.
2. **Evaluate the release weights** (section 4): one GPU and the DSEC, MOT17 or HIT-UAV data.
3. **Full pipeline** (sections 5 to 7): train, export the detections, track, evaluate and compare. No KITTI-trained
   weights are released, so the KITTI results need this level.

The terms used here (canvas, plain, S3x, S3y, cross-fitting) are explained in [`REPORT.md`](REPORT.md).

## Install and test

1. Python 3.10-3.13.
2. Install PyTorch with CUDA from https://pytorch.org first. On Windows, `pip` from PyPI installs a CPU-only build,
   which is enough for level 1 and the tests but far too slow for training.
3. `pip install -e .` (add `.[dev]` for the FLOPs test, `.[deploy]` for the ONNX export).

Tested with Python 3.10, torch 2.8.0 + CUDA 12.9, ultralytics 8.3.170, boxmot 25.0.0, numpy 2.2.6.

```bash
python -B -m unittest discover -s tests                      # CPU, no dataset; tests that need data skip themselves
python -B apps/thermal_watch/tests/test_thermal_watch.py
```

## 1. Tables from `results/stats` (no dataset)

For every run, `results/stats/<dataset>/<tag>__<tracker>__<class>.npz` holds the HOTA statistics of each sequence at
each tracker threshold: the counts and sums from which HOTA is recomputed exactly. `<tag>` is the run tag, the name of
one trained model (section 5).

```bash
# one comparison: prints the HOTA of both arms, the difference d, its intervals and p-values
python -B scripts/compare.py --one dsec v8n 416s3x 416 --cls pedestrian --trk bytetrack
# every published comparison -> results/summary/*.json and results/RESULTS.md
python -B scripts/compare.py --table results/contrasts.yaml
# other detectors on DSEC -> results/DETECTORS.md
python -B scripts/compare.py --detectors results/contrasts_detectors.yaml
# HIT-UAV -> results/HITUAV.md
python -B scripts/evaluate_hituav.py --table
```

- `--one DATA DET A B` compares arm A with arm B for one detector on one dataset. An arm is one detector variant
  trained with several seeds: `--one dsec v8n 416s3x 416` compares the runs `dsec_v8n_416s3x_s*` (S3x) with
  `dsec_v8n_416_s*` (plain).
- The bootstrap and the randomisation test use seed 0 and 10,000 draws, so the output is deterministic. The CI run
  executes the table commands and fails if a table changes.

## 2. Setup for the other levels

- **Paths.** Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set the paths. Its comments give the folder
  layout of every dataset. To use another file, set the environment variable `EFPMOT_PATHS`. Dataset folders are only
  read; everything the code writes goes under `outputs.*`. Below, `<runs>`, `<cache>`, `<results>` and `<derived>`
  stand for `outputs.runs`, `outputs.cache`, `outputs.results` and `outputs.derived`.
- **Starting checkpoints.** Every training run starts from the Ultralytics COCO checkpoint `yolov8n.pt` or
  `yolo11n.pt` (AGPL-3.0, https://github.com/ultralytics/assets/releases). Put them in `weights/`.
- **Release weights.** Download them from the Releases page into `release_assets/` and check them with
  `sha256sum -c SHA256SUMS.txt`. The [model card](../release_assets/MODEL_CARD.md) lists the files.
- **TrackEval** (MIT) computes the metrics. Use the commit that the reported numbers were computed with. It is
  imported from this folder and does not need to be installed:

  ```bash
  git clone https://github.com/JonathonLuiten/TrackEval third_party/TrackEval
  git -C third_party/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
  ```

## 3. Datasets

No dataset, label file or detection cache is part of this repository; their licences are in
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). Convert each dataset you use once with
`python -B scripts/prepare_data.py {dsec,mot17,visdrone,bdd}`. The converted labels go to `<derived>`. HIT-UAV and
KITTI need no conversion.

| dataset (key in `paths.yaml`) | source | training | evaluation |
|---|---|---|---|
| DSEC-Detection (`data.dsec_det`) | https://dsec.ifi.uzh.ch, labels from https://github.com/uzh-rpg/dsec-det | every 2nd labelled frame of the official train sequences | the 13 official test sequences, from 8 drives |
| MOT17 (`data.mot17_train`) | https://motchallenge.net, train split, the FRCNN folders | first half of each of the 7 sequences, 2,664 frames | the second halves, 2,652 frames |
| VisDrone2019-MOT (`data.visdrone_mot`) | https://github.com/VisDrone/VisDrone-Dataset | the 56 train sequences | the 17 test-dev sequences |
| BDD100K (`data.bdd_det`, `data.bdd_mot_val_*`) | https://bdd-data.berkeley.edu | 35,000 detection images | MOT val, 200 videos |
| HIT-UAV (`data.hituav`) | `HIT-UAV.zip` v1.2.1 from https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset | the train part of a fold | the test part of that fold |
| KITTI tracking (`data.kitti_tracking`) | https://www.cvlibs.net/datasets/kitti/eval_tracking.php, labels and left colour images | the other fold | one of two folds of the 21 training sequences |

Every detector head has the 8 BDD100K classes in this order: pedestrian, rider, car, bus, truck, train, motorcycle,
bicycle. The rules below decide which boxes are trained and scored.

- **DSEC.**
  - The images are the left RGB images remapped to the 640 x 480 event-camera view, as distributed for
    DSEC-Detection. Each sequence also needs its `images/timestamps.txt` from the DSEC image archives.
  - Only labelled frames are evaluated. The unlabelled frames come in long runs, and tracker outputs on them are
    dropped.
  - The split file `efpmot/data/splits/dsec_det_split.json` is the official one.
- **MOT17.**
  - The test labels are not public, so each train sequence is split in half, as in CenterTrack: with n frames, frames
    1 to n//2 + 1 are for training and the rest for evaluation. `prepare_data.py mot17` writes the ground truth of
    the evaluation halves, with frames renumbered from 1.
  - Only class 1 (pedestrian) is trained. The distractor classes 2, 7, 8 and 12 are filled with grey in the training
    images. In evaluation the official TrackEval preprocessing removes them.
- **VisDrone.**
  - `pedestrian` is category 1 only, and `people` (2) is trained as rider. `car` is category 4 only, and van (5) is
    trained in the `train` output, which is otherwise unused. Tricycles go to motorcycle.
  - Categories 0 and 11 are ignored regions. They are filled with grey in training, and tracker outputs centred in
    one are dropped.
  - These rules were fixed before any VisDrone training ([`PREREGISTRATION.md`](PREREGISTRATION.md)).
- **BDD100K.**
  - Training needs the 100k images zip and the legacy `bdd100k_labels.zip`.
    `python -B scripts/prepare_data.py bdd --images_zip <images zip> --labels_zip <labels zip>` extracts them and
    builds the 35k subset from the file list `efpmot/data/splits/bdd_det_train_35k.txt`.
  - The MOT val ground truth in the format TrackEval reads is inside `data.zip` of the TrackEval repository, under
    `data/gt/bdd100k/bdd100k_val`.
  - The detection val split is not used: its images come from the same videos as MOT val.
- **HIT-UAV.**
  - It has 2,898 thermal images (640 x 512) with boxes and no track IDs.
  - The official split puts images of the same recording in training and test, which inflates person AP50 by about
    20 points. The splits used here are in `efpmot/data/splits/hituav_split.json`. In the folds `recA` and `recB`
    every recording is in one part only. `altLH` trains at 60-90 m altitude and tests at 100-130 m.
  - Person, Car, Bicycle and OtherVehicle map to pedestrian, car, bicycle and truck. DontCare boxes are left out of
    training and ignored in evaluation.
  - Within a recording, the file numbers follow a text sort of the frame index (0, 1, 10, ..., 19, 2, ...), not time.
    `efpmot.data.hituav.recording_time_indices` maps them back to time order.
  - The five sample videos (`data.hituav_videos`) are used only by Thermal Watch.
- **KITTI.**
  - The 21 training sequences are split into two folds that balance the pedestrians
    (`efpmot/data/splits/kitti_tracking_split.json`). A fold's model is trained on the other fold, and a run tag
    carries the fold it is tested on.
  - Car and Van go to car, Pedestrian and Person_sitting to pedestrian, Cyclist to rider. The official evaluator
    ignores Van and Person_sitting, so the merge changes no score. DontCare regions are filled with grey in training.
  - The calibration files are optional. Without them the range study fits the camera intrinsics from the 3D labels,
    within 0.2 % of the official focal length.

## 4. Evaluate the release weights

`efpmot/release.py` maps each release file to its run tag, model family and canvas.

```bash
# detections of the evaluation frames -> <cache>/dsec_v8n_416s3x_s0/dsec/*.npz
python -B scripts/export_dets.py --data dsec --name dsec_v8n_416s3x_s0 --weights release_assets/yolov8n_s3x_dsec_416x320_s0.pt
# tracker sweep (ByteTrack 8 thresholds + OC-SORT 5) -> <results>/dsec_trackers/
python -B scripts/track.py --dataset dsec --tag dsec_v8n_416s3x_s0 --tracker all
# TrackEval -> <results>/dsec_eval/test/
python -B scripts/evaluate.py --dataset dsec --tag dsec_v8n_416s3x_s0
# statistics for the protocol -> results/stats/dsec/ (overwrites the shipped file of this run with your own)
python -B scripts/extract_stats.py --eval_root <results> --dataset dsec --tags dsec_v8n_416s3x_s0
```

- For MOT17, use `--data mot17` (for `export_dets.py`) or `--dataset mot17` (for the other scripts) and the `mot_*`
  tags.
- Without `--weights`, `export_dets.py` loads your own checkpoint `<runs>/<name>/last.pth` if it exists, and otherwise
  the release file of that run tag.
- The release checkpoints are bit-identical to the trained ones. Detections exported on a different GPU can still
  differ by FP16 rounding, which can change individual tracker decisions.
- The HIT-UAV files are scored on person detection only:

  ```bash
  python -B scripts/evaluate_hituav.py hit_v8n_416s3xrecA_s0 --weights release_assets/yolov8n_s3x_hituav-recA_416x320_s0.pt --out outputs/results/hituav
  # differences to the shipped results
  python -B scripts/evaluate_hituav.py --compare results/hituav --out outputs/results/hituav
  ```

## 5. Train and evaluate an arm

Run tags have the form `<prefix>_<det>_<variant>_s<seed>`. The prefix is `dsec_`, `mot_`, `vis_` (VisDrone) or
`bdd_`, and the detector is `v8n` or `y11n`. For example, `mot_v8n_480x256_s1` is plain YOLOv8n on MOT17 at 480 x 256
with seed 1.

```bash
python -B scripts/prepare_data.py dsec                    # once per dataset
python -B scripts/train.py --family yolov8n_s3x --data dsec --name dsec_v8n_416s3x_s0 --seed 0
#   -> <runs>/dsec_v8n_416s3x_s0/{last.pth, log.txt}; exports the detection cache at the end (unless --no_export)
python -B scripts/track.py --dataset dsec --tag dsec_v8n_416s3x_s0 --tracker all
python -B scripts/evaluate.py --dataset dsec --tag dsec_v8n_416s3x_s0
python -B scripts/extract_stats.py --eval_root <results> --dataset dsec --tags dsec_v8n_416s3x_s0
python -B scripts/compare.py --one dsec v8n 416s3x 416 --cls pedestrian --trk bytetrack --source stats
```

`--hw` and `--epochs` default to the dataset's main canvas and schedule. Give `--hw H W` for the other canvases.

| dataset | arm (variant in the run tag) | `--family` | `--hw` (H W) | epochs | seeds |
|---|---|---|---|---|---|
| dsec | `416` | yolov8n | 320 416 | 6 | 0, 1, 2 |
| dsec | `416s3x` / `416s3y` | yolov8n_s3x / yolov8n_s3y | 320 416 | 6 | 0, 1 |
| dsec | `448x352` (same FLOPs as S3x) | yolov8n | 352 448 | 6 | 0, 1 |
| dsec | `640` (reference) | yolov8n | 480 640 | 6 | 0, 1, 2 |
| dsec | y11n `416` / `416s3x` | yolo11n / yolo11n_s3x | 320 416 | 6 | 0, 1 |
| mot17 | `416`, `416s3x`, `416s3y` | yolov8n, yolov8n_s3x, yolov8n_s3y | 256 416 | 55 | 0, 1 |
| mot17 | `480x256` (same FLOPs as S3x) | yolov8n | 256 480 | 55 | 0, 1 |
| visdrone | `640`, `640s3x`, `640s3y` | yolov8n, yolov8n_s3x, yolov8n_s3y | 384 640 | 6 | 0, 1 |
| visdrone | `704x384` (same FLOPs as S3x) | yolov8n | 384 704 | 6 | 0, 1 |
| bdd | v8n `416`, `416s3x` | yolov8n, yolov8n_s3x | 256 416 | 6 | 0, 1, 2 / 0, 1 |
| bdd | v8n `480x256` (same FLOPs as S3x) | yolov8n | 256 480 | 6 | 0, 1 |
| bdd | v8n `640` (reference) | yolov8n | 384 640 | 6 | 0, 1, 2 |
| bdd | y11n `416`, `416s3x`, `480x256` | yolo11n, yolo11n_s3x, yolo11n | 256 416 / 256 416 / 256 480 | 6 | 0, 1 |

- Every arm is trained with batch size 16, 4 data-loader workers, learning rate 0.000833 and weight decay 5e-4.
- To smoke-test the training loop without writing a checkpoint, run
  `python -B scripts/train.py --family yolov8n_s3x --data mot17 --name smoke --max_iters 30`.

## 6. HIT-UAV

```bash
python -B scripts/train.py --family yolov8n_s3x --data hituav --split recA --name hit_v8n_416s3xrecA_s0 --seed 0
python -B scripts/evaluate_hituav.py hit_v8n_416s3xrecA_s0 --out outputs/results/hituav
```

- Run tags are `hit_v8n_<variant><fold>_s<seed>`. The variants are `416`, `416s3x`, `416s3y`, `448x352`
  (`--hw 352 448`), `640` (`--hw 512 640`) and `640s3x` (`--hw 512 640`, official split only). The fold is `recA`,
  `recB` or `altLH`; a tag without a fold uses the official split and is trained without `--split`.
- The default epochs give every split the same budget of about 9,060 iterations.
  [`results/HITUAV.md`](../results/HITUAV.md) lists the seeds of each arm.
- `python -B scripts/prepare_data.py hituav` rebuilds the shipped split file from the dataset and checks it.
- The app that uses these models: [`apps/thermal_watch`](../apps/thermal_watch/README.md).

## 7. KITTI: range study and S3x-v2

KITTI is trained in two folds, so each arm and seed needs two runs, `--split A` and `--split B`. Run tags are
`kitti_v8n_<variant>fold<A|B>_s<seed>`. The canvas (192 x 640 as H x W) and the 36 epochs per fold are the defaults.

| variant | `--family` | model | `--teacher` |
|---|---|---|---|
| `640` | `yolov8n` | plain YOLOv8n | |
| `640s3x` | `yolov8n_s3x` | S3x | |
| `640s3xv2` | `yolov8n_s3x_v2` | S3x-v2 | needed |
| `640s3xp3damp` | `yolov8n_s3x_p3damp` | S3x with damping only | |
| `640s3xnearkd` | `yolov8n_s3x_nearkd` | S3x with distillation only | needed |
| `640p3damp` | `yolov8n_p3damp` | plain with damping | |
| `640p3dampnearkd` | `yolov8n_p3damp_nearkd` | control: plain with the S3x-v2 recipe | needed |

The teacher is the plain run (`640`) of the same fold and seed, so train that one first. The results in section 5 of
the report use seeds 2 to 5 of every arm, and seeds 6 and 7 for the seed check.

```bash
# seed 2 of S3x-v2: the plain teacher of each fold first, then S3x-v2 taught by it
python -B scripts/train.py --family yolov8n --data kitti --split A --name kitti_v8n_640foldA_s2 --seed 2
python -B scripts/train.py --family yolov8n --data kitti --split B --name kitti_v8n_640foldB_s2 --seed 2
python -B scripts/train.py --family yolov8n_s3x_v2 --data kitti --split A --name kitti_v8n_640s3xv2foldA_s2 --seed 2 \
       --teacher <runs>/kitti_v8n_640foldA_s2/last.pth
python -B scripts/train.py --family yolov8n_s3x_v2 --data kitti --split B --name kitti_v8n_640s3xv2foldB_s2 --seed 2 \
       --teacher <runs>/kitti_v8n_640foldB_s2/last.pth

# range study of plain YOLOv8n and S3x
python -B scripts/range_kitti.py select
python -B scripts/range_kitti.py floor
for step in pool track hota range stats; do python -B scripts/range_kitti.py $step --seeds 2 3 4 5; done

# S3x-v2, its ablations and controls
S=2,3,4,5
ARMS="--arm plain=640:$S --arm v1=640s3x:$S --arm damp=640s3xp3damp:$S --arm kd=640s3xnearkd:$S --arm v2=640s3xv2:$S
      --arm pdamp=640p3damp:$S --arm ctrl=640p3dampnearkd:$S"
PAIRS="--pair v2,plain --pair v2,v1 --pair v2,damp --pair v2,kd --pair v2,ctrl --pair ctrl,plain --pair v1,plain
       --pair damp,v1 --pair kd,v1 --pair v2+level,v2"
for step in export scale track eval select range; do python -B scripts/level_threshold.py $step --data kitti $ARMS; done
python -B scripts/level_threshold.py stats --data kitti $ARMS $PAIRS
# the same with OC-SORT (export and scale are shared; its files end in _ocsort)
for step in track eval select range; do python -B scripts/level_threshold.py $step --data kitti --tracker ocsort $ARMS; done
python -B scripts/level_threshold.py stats --data kitti --tracker ocsort $ARMS $PAIRS
```

- Run `range_kitti.py select` before `level_threshold.py range`. It chooses, per fold and on the training sequences,
  the position cue and the filter settings that both scripts use.
- **S3x-v2 on the other datasets.** The run tags are `dsec_v8n_416s3xv2_s<seed>`, `mot_v8n_416s3xv2_s<seed>`,
  `vis_v8n_640s3xv2_s<seed>` and `bdd_v8n_416s3xv2_s<seed>`. Train them with `--family yolov8n_s3x_v2` and the
  dataset's `--data`. The `--teacher` is the plain run of the same data and seed, for example
  `<runs>/dsec_v8n_416_s<seed>/last.pth`; for DSEC seed 0 the release file
  `release_assets/yolov8n_plain_dsec_416x320_s0.pt` works as well. Then follow section 5 and compare with
  `scripts/compare.py --one dsec v8n 416s3xv2 416s3x` (on VisDrone, `--one visdrone v8n 640s3xv2 640s3x`). The
  shipped `results/stats` already holds these statistics: seeds 0 to 2 on DSEC, seeds 0 and 1 on the others.
- **Per-level threshold.** `efpmot.track.levels` divides P4 / P5 scores by a factor r, which gives those levels a
  lower threshold. S3x-v2 does not use it (r = 1); the `v2+level` pair above only measures what it would add. It needs
  `scripts/export_dets.py --with_level` and `scripts/track.py --level_r R`.

## Jetson latency

Export the detectors to ONNX on the PC, time the TensorRT engines on the Jetson with `bench.sh`, and parse the log
on the PC: [`deploy/jetson`](../deploy/jetson/README.md).

## Determinism

- Training seeds torch, NumPy and Python's `random` with `--seed`. cuDNN and the data-loader workers are not
  deterministic, so a retrained model differs from the released one in its weights. The published numbers come from
  the runs behind the release files and `results/stats`.
- Tracking, TrackEval and the comparison protocol are deterministic given the detection caches.
