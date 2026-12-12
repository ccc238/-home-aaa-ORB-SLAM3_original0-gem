# Milestone 2: semantic worker and optical-flow propagation

Build from the repository root (CPU, one compiler process):

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
./Examples/Test/test_semantic_thread weights/yolo11s-seg.onnx \
  /home/aaa/Datasets/TUM/rgbd_dataset_freiburg3_walking_xyz/rgb/1341846313.553992.png
python3 scripts/validate_milestone2.py
```

The validation script runs the complete walking_xyz association in synchronous
and asynchronous modes, plus 100 frames with semantics disabled. It records
commands, settings, frame/source IDs, tracking states, worker accounting and
representative red/green PNGs under `results/milestone2/`. It checks real-inference
cadence, the next-frame refresh after keyframe insertion, static keyframe
annotations, source timestamps, bounded queues and clean worker shutdown.
Use `--limit 100` for a quick check or `--modes sync` for a single mode.
This stage does not remove features or claim an ATE improvement.

Semantics are opt-in in `TUM3.yaml` (`Dynamic.EnableSemantic: 0`). Enable with 1;
set `Dynamic.SyncSemantic: 1` for exact-frame offline evaluation, 0 for asynchronous
submission. Other parameters are `Dynamic.ModelPath` (relative to process working
directory), `Dynamic.NumThreads` and `Dynamic.SegInterval`. With an unsupported
build, sensor, missing model or invalid parameters, initialization fails before
launching native SLAM threads. Missing/off switches do not initialize ORT sessions
or launch a semantic worker.

`SemanticThread` owns one `YoloSegORT`. The pending input queue and completed output
queue each hold at most two entries (one additional input may be running).
`Submit()` clones its input and returns a future for that submission. Overflow
drops the oldest pending request and resolves its future with an exception;
forced-refresh requests pass their refresh requirement to a surviving input.
`Stop()` cancels pending requests, wakes the worker, completes the active call and
joins. Repeated/concurrent calls to the worker's `Stop()` are safe. With semantics
enabled, `System::Shutdown()` also waits for its native mapping/loop/viewer
threads, so a viewer cannot read snapshots from a destroyed System. A worker failure resolves
all waiting requests and is rethrown to callers. No caller waits on a dropped
request indefinitely. Tests cover these concurrency/lifecycle properties.

Inference runs on the first frame, after an inserted keyframe, at the configured
interval of processed frames, and when image dimensions, submission order or
timestamps reset (or there is a gap over 0.5 seconds). In async mode, discarded
inputs do not advance this interval: otherwise each large ID jump during a slow
inference could immediately trigger another inference and starve optical flow.
In sync mode this is exactly the ordinary input-frame interval. Other processed frames propagate each instance: sample every 12 pixels per
connected component, use pyramidal LK with error/forward-backward checks, estimate
median translation from at least four valid tracks, retain components when tracks
are insufficient, then dilate by 3x3. Both dynamic and static instance masks are
propagated; the dynamic union includes only COCO prior dynamic classes.

`SemanticResult` carries its own source ID, timestamp and BGR image. Returned
snapshots own their pixels. In synchronous mode each result is attached before
tracking; `Frame` preserves it through copying, and all keyframe constructors
clone static instances into `mvStaticObjects` before publishing the keyframe.
Asynchronous results may lag; late masks are displayed on their own source image
and are never attached to a different frame/keyframe. Thus async keyframes can
have empty annotations when their exact-frame result is not ready. Use synchronous
mode for complete per-keyframe offline annotations. This prevents storing static
objects at incorrect coordinates.

The existing viewer shows exact-frame overlays in its current-frame window and
also opens `ORB-SLAM3: Semantic`, whose label identifies the source and YOLO/flow.
The test runner defaults to headless and saves the same color overlays. To open
windows, invoke the runner with its final `viewer` argument set to 1; it requires
a display with Pangolin/OpenCV support. The runner converts input color according
to `Camera.RGB`; OpenCV image loading supplies BGR.

`mvStaticObjects` is reserved runtime metadata. It does not alter the existing
Atlas serialization format; persisting object metadata is left to the 3D-object
mapping stage. M1's 856-byte ORT/TBB exit residue is accepted by the user and is
not suppressed or investigated again in this stage.

## Validated on 2026-12-12

All configured targets built with `ORB_SLAM3_LOW_MEMORY_BUILD=ON -j1`.
The unit test passed, including IoU=1 for known mask translation and concurrent
worker shutdown. Full TUM walking_xyz runs completed with exit code 0:

| Mode | RGB-D inputs | Semantic processed / dropped | Inference / flow | Max pending |
| --- | ---: | ---: | ---: | ---: |
| Sync | 827 | 827 / 0 | 432 / 395 | 1 |
| Async | 827 | 253 / 574 | 184 / 69 | 2 |
| Disabled (missing model path) | 100 | 0 / 0 | 0 / 0 | 0 |

Sync recorded 320 keyframe events, 319 with nonempty static annotations (1476
static instance snapshots). Async annotations were empty because exact-frame
results arrived late, as described above. The async tracker reported 88 frames
in RECENTLY_LOST and one in NO_IMAGES_YET; this is not an accuracy or zero-tracking-
loss claim. Both semantic modes completed without deadlock or segmentation fault.
A further 10-frame Xvfb/software-OpenGL run exercised viewer startup, overlays and
shutdown successfully. Detailed records and source-frame PNGs are in the ignored
`results/milestone2/` directory; `acceptance.txt` is the Chinese acceptance report.
