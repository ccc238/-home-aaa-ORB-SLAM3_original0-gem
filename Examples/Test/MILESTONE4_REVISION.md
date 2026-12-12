Historical revision at commit `11662b8`. Current v3: [MILESTONE4_V3.md](MILESTONE4_V3.md). To reproduce this historical revision, check out its commit; current script defaults point to v3.

# Milestone 4 revision: controlled RGB-D compensation

Authority: `orb_slam3公式.md` §2.4, updated before implementation. Original M4
snapshot: `1eba567`. The accepted M3 `DynamicFilter.cc`, residuals, stride=5,
recovery and depth growth remain unchanged.

The revised plan is `enabled && (n_static<250 || (ratio>.35 && n_static<400))`.
Only `max(0,450-n_static)` points may be appended. The FAST decay formula and
5/3 floors remain unchanged; quadtree allocation favors high-response candidates.
Invalid/nonfinite registered metric depths outside [.2,6] are rejected before
quadtree allocation. Sampling uses the same truncated raw-image pixel as
`ComputeStereoFromRGBD`, so appended depths are valid when merged into Frame.

A static margin is applied once at original resolution (default radius 6),
then mapped to the pyramid for skipping unsafe cells. When ratio>.70 it becomes
zero; exact original-mask keypoint-center checks remain. The old 47x47 erosion
per level is removed. Ordinary ORB image borders and original-point duplicate
exclusion remain; a complete descriptor patch need not be static.

`Frame.mnOrigN` records the original total count, including dynamic candidates.
Copies retain it and `mCompInfoWeight`. `PoseOptimization` multiplies the
information of compensated observations by .5, including mono and virtual
stereo edges. Native observations retain weight 1. No BA/residual equation is
changed. Compensation stays OFF by default.

```yaml
Dynamic.EnableOcclusionComp: 0
Dynamic.MinStaticFeatures: 250
Dynamic.OcclusionRatioTh: 0.35
Dynamic.OccTriggerStaticTh: 400
Dynamic.CompTargetStatic: 450
Dynamic.CompMaskMargin: 6
Dynamic.CompInfoWeight: 0.5
```

Tests cover strict trigger boundaries, healthy frames, 450 budget, depth limits,
narrow static strips, Frame copy/index/depth/grid/BoW invariants, and an actual
pose optimization with biased observations: weight .5 must influence the
solution less than weight 1 for both mono and virtual stereo.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/validate_milestone4.py
/home/aaa/.venvs/orbslam-evo/bin/python scripts/audit_milestone4.py
MPLCONFIGDIR=/tmp/orbslam-m4-revision-mpl /home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_milestone4.py
```

Current scripts default to `results/milestone4_revision/`. Original M4 artifacts
in `results/milestone4/` are preserved. Each paired full run uses synchronous
semantics and identical YAML values except the compensation switch. Logs include
budget, effective margin, original count, actual appended RGB-D depths and pose
information weight. Audit additionally checks common trajectory timestamps to
avoid treating native repeated timestamps or map resets as complete coverage.

Full Chinese report and comparison images: `results/milestone4_revision/acceptance.md`.
Do not start Milestone 5 before human review.

## Recorded full evaluation

CTest 3/3 passes. Eight corrected-export runs process 6426 input frames.
Performance acceptance remains incomplete; static candidates and lower cost
do not guarantee accurate continuous tracking. All first-capture trajectories
are retained in results/milestone4_revision_initial_capture, including severe
negative ATE; only debug exports changed between the two captures. Core SLAM
library SHA256 stayed identical.

| Scene | Corrected-capture ATE OFF -> ON (m) |
|---|---:|
| walking_xyz | 0.01659560 -> 0.01561609 |
| bonn_balloon | 0.03085995 -> 0.02794803 |
| bonn_crowd | 0.02323114 -> 0.26172971 |
| walking_halfsphere | 0.03621770 -> 0.05045235 |

Common-time ATE also worsens on crowd (.02039 -> .04898m) and halfsphere
(.02405 -> .02554m). Halfsphere ON avoids a new submap but still resets the
active map and has one LOST frame. A fixed original crowd450 mask replay adds
163 points instead of the original 2; this is extraction evidence only.

Full evidence, costs, map resets, common-time ATE, fixed-mask replay and
acceptance checks are in results/milestone4_revision/acceptance.md. Default
compensation remains disabled. Do not proceed to M5 without human approval.
