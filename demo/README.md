# Demo clips

The DSEC and MOT17 clips compare plain YOLOv8n with YOLOv8n + S3x (see the [main README](../README.md)) on far,
small pedestrians. Both models are seed-0 runs and use the same ByteTrack tracker. The clips are selected best cases,
not average ones; the averages over all sequences are in [`results/RESULTS.md`](../results/RESULTS.md).

## What the clips show

- [`dsec_clear_1`](dsec_clear_1.gif) ([MP4](dsec_clear_1.mp4)), the lead clip of the main README: DSEC thun_01_b,
  images 910-969 (3 s). With the same ByteTrack threshold (0.4), plain YOLOv8n tracks the two far pedestrians, about
  8 x 20 px at the 416 x 320 input, in 17 of their 120 frames (14 %); YOLOv8n + S3x tracks them in all 120.
- [`dsec_compare_2`](dsec_compare_2.gif) ([MP4](dsec_compare_2.mp4)): the same scene over images 840-979 (7 s), full
  frame with a 2x zoom, threshold 0.4 for both. Pedestrians under 12 px on their short side at the model input are
  tracked in 40 of their 187 frames by plain (21 %) and in 151 by S3x (81 %).
- [`mot17_clear_1`](mot17_clear_1.gif) ([MP4](mot17_clear_1.mp4)): MOT17-10, frames 404-492 (3 s), moving camera. A
  far pedestrian, about 6.7 x 15.6 px at the 416 x 256 input, is tracked in 0 of their 89 frames by plain and in 67 by
  S3x (75 %). Each model uses its own cross-fitted threshold (plain 0.9, S3x 0.8), and the gap depends on it: with
  0.8 for both it is 22 % vs 75 %, with 0.9 for both 0 % vs 0 %.
- [`grid_explainer.png`](grid_explainer.png) ([GIF](grid_explainer.gif)): P3 anchor centres on a narrow MOT17
  pedestrian, explained in the main README and [`docs/METHOD.md`](../docs/METHOD.md).
- [`explainer.gif`](explainer.gif): the schematic animation at the top of the main README, rendered from a synthetic
  scene.

## How the clips were chosen

- Each model uses the ByteTrack threshold that the cross-fitted protocol picks for the sequence from the other
  sequences. No threshold was tuned on a clip.
- Windows of 3, 4 and 5 s, sliding by 0.5 s, were searched over the 13 DSEC test sequences and the 7 MOT17
  evaluation halves.
- A target is a ground-truth pedestrian that is in at least 70 % of the window, is under 12 px on its short side at
  the model input for more than half of it, and is tracked by S3x in at least 70 % of its frames but by plain in at
  most 30 % (TrackEval CLEAR matching, IoU >= 0.5).
- Crops are scored as the number of targets in them, minus 0.25 per other pedestrian, 1 per target that only plain
  tracks and 1 per S3x false-positive track beyond the first. `dsec_clear_1` has the top DSEC score among crops in
  which no one but another target stands within one target width of a target, tied with one other window.
- Such targets are rare. On DSEC, 37 people qualify in at least one window, 8 of them with no other person within one
  target width, and nobody qualifies the other way round (tracked by plain, missed by S3x). On MOT17, where almost all
  small pedestrians stand in crowds, 4 people qualify (1 isolated) and 1 the other way round.

## Licences and attribution

- DSEC clips (`dsec_clear_1`, `dsec_compare_2`): frames from DSEC (Gehrig et al., RA-L 2021,
  https://dsec.ifi.uzh.ch), CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). The frames were cropped,
  resized and annotated with the models' tracks; the clips are shared under CC BY-SA 4.0. The counts above use the
  DSEC-Detection labels, which state no licence, so no ground-truth box is drawn and the labels are not redistributed.
- MOT17 clips and figure (`mot17_clear_1`, `grid_explainer`): frames and annotations from MOT17 (Milan et al.,
  arXiv:1603.00831, https://motchallenge.net), CC BY-NC-SA 3.0 (https://creativecommons.org/licenses/by-nc-sa/3.0/).
  The frames were cropped, resized and annotated with the models' tracks, ground-truth boxes or anchor grids; the
  results are shared under CC BY-NC-SA 3.0, for non-commercial use only. The attribution is also drawn on every
  frame.
- Thermal Watch demo (the [YouTube video](https://youtu.be/e3jIqR9ppsA) and
  [`apps/thermal_watch/media/thermal_watch_demo.jpg`](../apps/thermal_watch/media/thermal_watch_demo.jpg)): frames of
  the HIT-UAV sample videos (Suo et al., Scientific Data 2023,
  https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset), CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). The frames were resized and drawn into the app screen; shared under
  CC BY 4.0.
- `explainer.gif` is an original illustration with no dataset frames, labels or model outputs; it is covered by the
  repository licence.
