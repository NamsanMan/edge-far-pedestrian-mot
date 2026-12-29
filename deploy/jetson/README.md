# Jetson Orin Nano latency

Export the detectors to ONNX on the PC, build and time TensorRT engines on a Jetson, and turn the log into a table.

**Measured:** [`results/latency_orin_nano.md`](results/latency_orin_nano.md) (Jetson Orin Nano, 15 W power mode,
TensorRT 10.3). On the 416 x 320 canvas in FP16, plain YOLOv8n takes 2.94 ms and YOLOv8n + S3x 3.26 ms. The summary and
what it means are in section 4.4 of the [report](../../docs/REPORT.md).

- Each value is the GPU compute time of one detector engine, timed with `trtexec` at batch 1 up to the raw head
  output, before NMS. It is the median of a 10 s run. CPU pre-processing, NMS and tracking are not included; section
  4.4 of the report times the whole pipeline.
- The INT8 engines were built with `--int8 --fp16` and no calibration set. They give the latency of an INT8 engine
  only; calibrated INT8 engines and their accuracy are in section 4.4 of the report.

## 1. Export on the PC

This runs on the CPU and needs `onnx` and `onnxruntime` (`pip install -e .[deploy]`).

```bash
# one graph
python -B deploy/jetson/export_onnx.py --weights release_assets/yolov8n_s3x_dsec_416x320_s0.pt --family yolov8n_s3x \
    --hw 320 416 --out deploy/jetson/export/v8n_416_s3x_canvas.onnx
# add --native 480 640 to put the letterbox of a 640 x 480 frame inside the graph
# all graphs of the table (checkpoints from outputs.runs or release_assets/; missing ones are skipped)
python -B deploy/jetson/export_onnx.py --all
```

- `--family` is the model family, as in `efpmot.models.build`. `--hw` gives the canvas as height and width.
- The input `images` is a float tensor `[1, 3, H, W]`, BGR, 0..255. The output `output0` is `[1, 12, A]`: for each of
  the A anchors, the box centre x, y, width and height in canvas pixels and the 8 class scores. Opset 17, no NMS.
- The script runs each exported file once with onnxruntime on a random input and prints the largest absolute
  difference from the PyTorch output (about 2e-4 on box coordinates in pixels).
- Latency depends on the graph, not on the trained weights. The DSEC release checkpoints cover the plain and S3x rows
  at 416 x 320. The other rows need checkpoints trained with `scripts/train.py`; any checkpoint of the same family and
  canvas gives the same engine timing.

## 2. Run on the Jetson

Copy `bench.sh` and the `.onnx` files to a folder on the device, then run there:

```bash
bash bench.sh -p fp16 -r v8n_416_uniform_canvas.onnx,v8n_416_s3x_canvas.onnx *.onnx
bash bench.sh -p int8 v8n_416_uniform_canvas.onnx v8n_416_s3x_canvas.onnx
```

The first command times every graph in FP16, then times plain YOLOv8n and S3x once more as a drift check (`uniform`
in a file name marks plain YOLOv8n). The second command times the same two graphs in INT8. Copy the `*.log` files back
to `deploy/jetson/results/raw/` (git-ignored) on the PC.

- `-p fp16,int8`: the precisions to time (default both).
- `-r A,B`: models timed once more in FP16 at the end of the session, to check for run-to-run drift.
- `-w`: wait until the GPU load is below 20 % before each build.
- `-t PATH`: path of the trtexec binary (default `/usr/src/tensorrt/bin/trtexec`).

The script does not change the power mode, the clocks or any package. It writes the current power mode to
`bench.log`. Each engine is built, timed for 10 s after a warm-up (`--warmUp=500 --duration=10 --useSpinWait`) and
deleted. A build takes several minutes on an Orin Nano.

## 3. Parse on the PC

```bash
python -B deploy/jetson/parse_results.py deploy/jetson/results/raw/bench.log
```

This writes `results/latency_orin_nano.csv` and `.md`, the only source of the latency numbers in the repository.
Without an argument the script parses the two logs stored in `results/`:

- `bench_2026-10-27.log`: the session behind the main table (YOLOv8n, S3x, S3y and the canvases).
- `bench_2026-11-13.log`: the session that timed the other detectors of
  [`results/DETECTORS.md`](../../results/DETECTORS.md), parsed into `latency_orin_nano_detectors.csv`.
