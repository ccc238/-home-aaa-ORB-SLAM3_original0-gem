# Milestone 3 revision: reference baseline and bounded depth completion

This revision follows the authorized changes to `orb_slam3公式.md` sections
2.2--2.3 and its Test 1 extension. The original M3 snapshot is commit `dbd7f42`;
its report and artifacts remain in `results/milestone3/`.

`DynamicFilter` owns a deque of at most `Dynamic.RefFrameStride` frames (default
5). Before inserting current frame t it compares to `r=max(0,t-stride)`;
warm-up uses frame 0. The image, rectified metric depth and raw prior mask are
owned snapshots. Resets, invalid timestamp order, adjacent gaps over 0.5 seconds
and image size changes clear the history. Reference frame IDs, ages and elapsed
data time are logged, independently of inference wall time.

PnP maps reference-camera 3D to current pixels, directly estimating
`Tcr=Tcw*Trw.inverse()`. Both residuals and static recovery use that same
reference. The adjacent-frame velocity matrix is no longer supplied as an
incorrect cross-reference initializer. Physical thresholds remain 0.08m,
0.10m and 0.03m; there is no time normalization.

Unknown seed cells retain the original 16x12/3-point/>50%/8-neighbour rule.
Each seed cell gets a fixed median anomalous depth. Depth growth uses an
8-neighbour downsampled grid, valid depth, strict `abs(D-dseed)<0.15m`, and a
fixed radius from that cell's center. It cannot drift its depth/radius baseline
along the path; prior masks block traversal. Completion preserves the >30%
semantic-instance merge and final 5x5 dilation.

```yaml
Dynamic.RefFrameStride: 5
Dynamic.EnableDepthRegionGrow: 1
Dynamic.DepthGrowDownsample: 4
Dynamic.DepthGrowMaxRadius: 80
```

Radius and sampling units are original image pixels. These stages run only
when the existing geometry/recovery switches enable DynamicFilter; native
all-disabled behavior remains. Stride 1 restores original temporal behavior;
stride 1 **and growth off** restore the entire original algorithm.

Build and test sequentially:

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/check_stride1_compatibility.py
```

The independent extended Test 1 passed before Tracking/YAML integration. CTest
passes 2/2 tests, including genuine image/LK/PnP slow-motion and stationary
recovery, history/warm-up/reset, strict depth-band boundaries and bounded growth.
The compatibility script compiles the immutable old implementation from Git and
compares masks, flags, poses, inliers and recovery on 24 synthetic input frames
with recovery ON/OFF: exact agreement for stride 1/growth off.

Run full sequences with the same defaults and synchronous semantics:

```bash
python3 scripts/validate_milestone3.py --modes bonn_balloon
python3 scripts/validate_milestone3.py --modes bonn_box
python3 scripts/validate_milestone3.py --modes walking_dynamic
python3 scripts/validate_milestone3.py --modes sitting_no_recovery sitting_recovery
python3 scripts/validate_milestone3.py --evaluate-only
MPLCONFIGDIR=/tmp/orbslam-m3-mpl /home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_milestone3_revision.py
```

Use `--stride 1 --depth-grow 0 --output results/stride1_reproduction` for a
separate old-algorithm reproduction. Outputs are gitignored. Ground truth is
read only by the offline evaluator, with fixed-scale SE(3) alignment.

| Full run | ATE RMSE (m) | Required threshold |
|---|---:|---:|
| walking_xyz | 0.01591930 | <0.025 |
| sitting_static, recovery ON | 0.00787741 | <0.010 |
| Bonn moving box | 0.02368820 | <0.050 |
| Bonn balloon | 0.02973791 | <0.040 |

The matching sitting recovery-OFF run has ATE 0.00697959m; recovery increases
mean static inliers from 199.08 to 282.28 (+41.79%). It does not improve that
run's ATE. All 3403 frames assert dynamic features have no tracked MapPoint;
all reference indices and timestamp differences were checked. Every trajectory
has all input timestamps. Balloon has 1 RECENTLY_LOST frame; other runs remain
in normal tracking state throughout.

Balloon frame 200 uses frame 195, dt=0.16756s, with 273 prior-instance matches
and median e3D=0.104454m, hence recovered=0. The visible balloon body is filled
in the debug mask. In the same manual rectangular ROI as the original report,
33/36 features are now removed versus 14/36 previously, with no dynamic
MapPoints retained. This ROI is not segmentation ground truth or an IoU metric.

The requested checks pass in these individual runs. Background seeds and
occlusion ghosts remain visible: growth bounds their extent but does not
eliminate false positives. A five-frame window also cannot reject every motion
below its physical thresholds. No changed residual, threshold, FAST compensation
or Milestone 4 code is used to manufacture acceptance.

Full Chinese report, raw evidence and comparison figures:
`results/milestone3_revision/acceptance.md`. Await human approval before M4.
