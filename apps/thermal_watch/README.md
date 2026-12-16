# Thermal Watch: person search in night thermal drone video

[![Thermal Watch demo video](media/thermal_watch_demo.jpg)](https://youtu.be/e3jIqR9ppsA)

**[Watch the demo video on YouTube (43 s)](https://youtu.be/e3jIqR9ppsA)**

*The live screen on two HIT-UAV night flights (70 m and 130 m altitude), then the review screen. Neither recording was
used for training. The two scenes were picked by hand; the 120 m sample video, where the model failed, is left out
(see [Limits](#limits)). Footage: HIT-UAV (Suo et al., Scientific Data 2023), CC BY 4.0.*

Thermal Watch runs the S3x detector of this repository ([main README](../../README.md)) on a drone's thermal video
(LWIR, 640 x 512). It tracks the people it detects, raises an alert with a snapshot and an estimated distance when it
confirms a new person, and keeps all alerts on a review timeline. It is meant for night search and perimeter watch:
the review screen lists every sighting with its time, so nobody has to scrub through the recording.

From 100 m and higher a person is often fewer than 8 pixels wide on the 416 x 320 detector input, which is where S3x
helps. On recordings unseen in training, person AP50 is 55.8 for plain YOLOv8n and 62.9 for S3x, at 2.94 ms and
3.26 ms on a Jetson Orin Nano. HIT-UAV has no track IDs, so only the detector is scored. Details: section 4.5 of the
[report](../../docs/REPORT.md) and [`results/HITUAV.md`](../../results/HITUAV.md).

## Screens

- **Live.** The video fills the screen. Confirmed persons get corner brackets and a number with their distance; a new
  alert turns red for one second. The right side shows the persons in view and the latest alerts as snapshot cards.
- **Review** (`--review`). The whole recording is analysed first with the same pipeline, so every alert is already
  marked on the playback bar and listed on the right. Click a card or a bar mark to jump to that moment.

## Run

Download the release weights into `release_assets/` ([Releases page](https://github.com/NamsanMan/edge-far-pedestrian-mot/releases)).
The five sample videos are in the `video_sample` folder of the
[HIT-UAV repository](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset).

```bash
python -B apps/thermal_watch/thermal_watch.py <video_sample>/130m-60_3.mov --show
```

```bash
python -B apps/thermal_watch/thermal_watch.py <video_sample>/70m-90_1.mov --review
```

- `--show` plays the live screen in a window (space pauses, q quits). Without it the whole video is processed into
  `<outputs.results>/thermal_watch/<video>__<weights>/`: `console.mp4`, `events.jsonl`, `event_index.png` (every alert
  as a time-stamped snapshot) and `summary.json`. `outputs.results` is set in `configs/paths.yaml`.
- `--review`: click a card or a bar mark to jump, space plays or pauses, the arrow keys step 1 s, n / p go to the next
  or previous alert.
- By default the app uses the S3x weights of the fold that did not train on the video's recording
  ([`sample_videos.json`](sample_videos.json)), so the model has never seen the sample video. `--weights` takes another
  release file; a training checkpoint also needs `--family`, `--hw` (input height and width) and `--thr` (score
  threshold).
- `python -B apps/thermal_watch/demo.py --videos <video_sample>` rebuilds the demo video (`--fps 30 --size 1920x1080`
  for the YouTube version).
- Tests (CPU, no data): `python -B apps/thermal_watch/tests/test_thermal_watch.py`.

## How it works

Each frame is processed with past frames only, so the same steps work on a live camera.

1. **Detect.** S3x runs on the frame letterboxed to 416 x 320. Person boxes with a score of at least 0.05 are kept,
   because ByteTrack also uses low-score boxes to keep tracks alive.
2. **Compensate the drone's motion.** The shift between frames (phase correlation) is accumulated, and detections are
   tracked in these ground-fixed coordinates. Without it a person 6-15 px wide moves more than its own width between
   two frames at 7.5 fps, and the tracker loses it.
3. **Track.** ByteTrack; its score threshold is the model's best-F1 threshold on its validation split.
4. **Confirm and alert.** A track becomes a person, and raises one alert, once it was seen in 3 of its last 5 frames.
5. **Re-acquire.** A new track that starts where a confirmed person was lost in the last 6 s takes over that person's
   number without a new alert. A person lost for longer, or found again farther away, gets a new number and a second
   alert.
6. **Hold.** A confirmed person the detector misses stays drawn at its last ground position for up to 3 frames
   (0.4 s).
7. **Distance.** The straight-line distance from the drone to the person, from altitude, camera angle and the box
   position, assuming flat ground.

Steps 2 and 5 cut the alerts of the 70 m sample video from 45 to 15 and of the 60 m crowd video from 221 to 83. These
numbers come from this app run twice on the same detections, once as is and once with both steps switched off
(`ThermalWatch(..., cmc=False, relink_s=0)`).

## Limits

- Tracking is not scored: HIT-UAV has no track IDs. The live and review screens on the sample videos are qualitative.
- The distance is a flat-ground estimate. The altitude and camera angle are the per-recording values of the dataset,
  not per-frame telemetry. At 130 m altitude, 2 degrees of camera angle move the distance by about 3 m at 60 degrees
  and 16 m at 30 degrees.
- The latencies are the detector engine alone, measured separately. The demo video was rendered on a PC.
- An alert needs no higher score than the tracker threshold, so a weak box on bare ground or a tree shadow can raise
  one (once in the 70 m sample video). On the 120 m sample video the S3x fold-B model missed the labelled person in
  all 7 labelled frames and alerted on a bright structure.
- Surveillance of people is regulated: check the privacy and video-surveillance law that applies before any real use.
