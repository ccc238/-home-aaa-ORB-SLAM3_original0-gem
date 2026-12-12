# Milestone 1: YOLO11 segmentation on CPU

Dependencies: OpenCV 4 (including dnn), ONNX Runtime Linux x64 CPU 1.19.2
in `Thirdparty/onnxruntime`. Official distribution:
https://github.com/microsoft/onnxruntime/releases/tag/v1.19.2
The application does not install or enable a GPU provider.

Inspect the actual model **before** building the decoder (Python `onnx` required):

```bash
python3 scripts/check_yolo_model.py weights/yolo11s-seg.onnx
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON
cmake --build build --target test_yolo_ort ORB_SLAM3 rgbd_tum -j1
./Examples/Test/test_yolo_ort weights/yolo11s-seg.onnx \
  /home/aaa/Datasets/TUM/rgbd_dataset_freiburg3_walking_xyz/rgb/1341846313.553992.png \
  test_seg_vis.png 2 20 timing_yolo.csv
```

Arguments: `model image [output.png] [ORT threads=2] [measured iterations=20] [timing.csv]`.
There are always three warmup runs. Time includes preprocessing, inference, NMS
and mask reconstruction; image reading, validation and visualization are excluded.
The program prints mean, standard deviation, minimum, median, p95 and maximum.
RSS samples in the CSV come from Linux `/proc/self/statm` (KiB).
Red denotes prior dynamic classes (COCO 0, 14–23); green denotes other objects.
Masks are original-size binary `CV_8UC1` and clipped to each bounding box.
The test checks these invariants on every inference and fails on any violation.

`YoloSegORT` accepts float32 COCO raw segmentation exports with a single NCHW
batch-one input, rank-three detections in either `[1,116,N]` or `[1,N,116]`
layout, and NCHW prototypes. Node names/order and prototype spatial dimensions
are discovered at runtime. Other class sets, embedded-NMS exports and FP16
models are rejected rather than silently decoded as COCO. `Init()` returns false
with a diagnostic on failure; `Infer()` throws on invalid input or runtime errors.
Use one instance per inference thread. Returned masks own their storage.

No SLAM tracking code is changed in Milestone 1. Disable the new dependency with
`-DORB_SLAM3_WITH_ONNXRUNTIME=OFF`; ORT-enabled targets require C++14 due to
ORT 1.19.2 headers, while disabled targets keep the original C++11 setting.
Build RPATH lets the test run directly without setting `LD_LIBRARY_PATH`.

Generated binaries, downloaded runtime, weights and experiment outputs are
ignored by Git. The runtime's license and notices are retained in its directory.

On a memory-constrained VM, configure with
`-DORB_SLAM3_LOW_MEMORY_BUILD=ON` if compiling `Optimizer.cc` at `-O3`
causes excessive swapping. This opt-in setting only appends `-O1` for that
native source file; no optimizer algorithm is changed. Continue to use `-j1`.
