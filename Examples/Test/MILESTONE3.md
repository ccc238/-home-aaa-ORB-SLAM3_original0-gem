# Milestone 3: metric RGB-D dynamic feature filtering

Historical snapshot: this document records commit `dbd7f42` and its single-frame
results. Current reference-baseline defaults and revised acceptance are in
[MILESTONE3_REVISION.md](MILESTONE3_REVISION.md).

The mathematical authority is the root `orb_slam3公式.md`, sections 2.1--2.3
and Test 1. `gem1.md` defines the integration and acceptance procedure;
`codex.md` binds both documents. This milestone does not implement Milestone 4.

`DynamicFilter` receives **metric** registered depth from Tracking's existing
`raw / DepthMapFactor` conversion. Enabled runs require a pinhole RGB-D camera
and `DepthMapFactor = 5000.0`; valid residual depths are `[0.2, 6.0]` metres.
Raw image coordinates are used for LK and segmentation. For distorted cameras,
LK coordinates are undistorted and the registered depth is rectified with
nearest-neighbour sampling before applying the specified pinhole equations.

## Equations and processing order

- `Tcw` maps world to current camera; `Tlw` maps world to last camera.
  `Tcl = Tcw * Tlw.inverse()` maps last camera to current camera.
- PnP RANSAC uses last-camera 3D points and current-camera pixel observations,
  excluding the prior dynamic masks in **both** images. Its output is directly
  `Tcl`, not its inverse. A robust inlier-only PnP refinement follows.
- `P = ((u-cx)*d/fx, (v-cy)*d/fy, d)`.
- Matched LK pairs: `e3D = norm(Pc - (Rcl*Pl + tcl))`.
- Unmatched points: `Pl_proj = Rcl.transpose() * (Pc - tcl)` and
  `edepth = abs(Pl_proj.z - Dlast(project(Pl_proj)))`, only if projected depth
  is positive, projection is in bounds, and sampled last depth is valid.
- Anomaly: `e3D > 0.08m OR edepth > 0.10m` (strict inequalities).
- A prior dynamic instance is recovered iff at least **8** valid matched points
  have `median(e3D) < 0.03m`; an even sample uses the mean of its two middle values.
- Outside all original prior dynamic masks, each of the 16x12 cells needs at
  least 3 valid samples and strictly more than 50% anomalies to become a seed.
  Seeds form 8-connected components. A component covering more than 30% of a
  non-prior semantic object's mask absorbs the entire object mask. The union
  of remaining prior masks and unknown motion regions is dilated once by 5x5.

The module tracks current probes backwards to the previous image, then checks
forward consistency (1.5 pixels). This produces the same `(p_last,p_current)`
correspondence convention used in the equations while allowing a depth residual
for each unmatched **current** point. Probes include original ORB keypoints and
uniform 12-pixel samples; probes never create descriptors or MapPoints.

If the coarse pose has fewer than 8 PnP inliers, recovery and geometric clustering
are withheld; semantic exclusion remains. First frames, time gaps over 0.5s,
non-increasing timestamps, dimension changes and explicit map resets likewise
avoid comparing incompatible frames. No ground truth enters the frontend.

## Integration and defaults

```yaml
Dynamic.EnableSemantic: 1
Dynamic.SyncSemantic: 1
Dynamic.Enable3DDepthCluster: 1
Dynamic.EnableStaticRecovery: 1
Dynamic.SceneFlowTh: 0.08
Dynamic.DepthResidualTh: 0.10
Dynamic.StaticRecoveryTh: 0.03
```

Both new enable switches default to **0**. When both are off no geometry filter
runs, flags remain empty and native feature extraction/matching/optimization
paths remain active. M2 semantic rendering alone does not remove features.

With either switch enabled, prior masks exclude dynamic features and the enabled
geometry stages refine them before tracking initialization/matching. Dynamic
features are excluded from Frame/KeyFrame area queries, BoW, motion/reference/
local-map tracking, pose optimization, initial MapPoint creation, temporary VO
point creation, close-point counts and new keyframes. BoW inputs are compacted,
then feature-node indices are remapped to the original descriptor rows.
Frame copies own their final mask and copy feature flags. KeyFrame archive
version 1 persists feature flags; legacy version 0 loads with empty flags.
`mvStaticObjects` remains M2's semantic candidate list, not a geometrically
certified object map (object mapping belongs to a later milestone).

Shutdown joins native worker threads for both baseline and dynamic runs before
trajectory export. This corrects the existing discrepancy between Shutdown's
public promise and its disabled-semantic implementation; tracking/BA equations
are unchanged. Diagnostic getters are for the TrackRGBD caller after it returns.

## Reproduction

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/associate_rgbd.py /home/aaa/Datasets/BONN/rgbd_bonn_moving_nonobstructing_box /home/aaa/Datasets/BONN/rgbd_bonn_moving_nonobstructing_box/associations.txt
python3 scripts/validate_milestone3.py
```

The independent Test 1 was compiled and passed **before** Frame/Tracking
integration (`results/milestone3/test1_before_integration.log`). CTest reruns it
with additional synthetic recovery/unknown-motion tests, and tests frontend
BoW index mapping, mask copy isolation empty pose optimization and immutable input under depth rectification.

The evaluation runner writes mode-specific YAML, run logs, frame statistics,
full trajectories and debug PNGs under `results/milestone3/`. `evo_ape tum`
uses SE(3) alignment, **no scale correction**, and a 20ms timestamp association
limit. The native baseline disables semantics and both geometry switches.
All runs request `Dynamic.SyncSemantic: 1` and use the same input color handling,
1000 ORB features and minimum 33ms input period. CPU inference can make enabled
runs slower than that period; native mapping threads remain asynchronous.
ATE is reported with tracking states and exported trajectory counts.

The final audit harness asserts every dynamic feature has no tracked MapPoint, and
saves raw feature coordinates/flags and final masks for representative frames.

PNG legend: red overlay/points = final exclusion; green points = retained
candidates; yellow outlines = unknown geometric motion. Retained candidates
include unmatched points and are not all pose-optimization inliers.

Bonn intrinsics and distortion are from the dataset publisher:
https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/
The official sequences have registered depth. `Examples/RGB-D/Bonn.yaml` uses
that calibration and the project's authoritative depth factor of 5000.0.
Associations use the TUM greedy one-to-one rule with offset 0 and strict
`abs(t_rgb - t_depth) < 0.02s`.

Actual results and pass/fail decisions are in `results/milestone3/acceptance.md`
and `validation.json`. Numeric targets are acceptance conditions, not values
guaranteed by the implementation. Report measured outcomes without changing
specified formulas/thresholds or using ground truth to tune the frontend.

## Measured acceptance status

Mathematical tests and the single-thread full build passed. walking_xyz ATE
was 0.50623552m for the native baseline and 0.01779265m with geometry/recovery
on (96.4853% reduction). Recovery off gave 0.01586045m. sitting_static mean
static inliers rose from 184.21 to 289.25; recovery-on ATE was 0.00950069m
(recovery off: 0.00717331m). Both requested TUM thresholds passed in these runs.

The full Bonn box (778 frames) and balloon (438 frames) runs finished with
normal tracking states and no dynamic tracked MapPoint assertion failures.
However, visual inspection showed only partial object detection, missed slow
motion and false positives on the background. **Bonn reliable unknown-object
removal is not sufficiently passed; Milestone 3 is not declared fully accepted.**
Bonn ATE was 0.48398521m (box) and 0.08784790m (balloon). A normal tracking
state must not be interpreted as an accurate trajectory. Milestone 4 is untouched.

See the full Chinese report and unchanged debug evidence in
`results/milestone3/acceptance.md`; these generated outputs remain gitignored.
The report records two interrupted SIGTERM attempts separately from final runs.
All measured numbers are from individual runs, not a repeated-run guarantee.
