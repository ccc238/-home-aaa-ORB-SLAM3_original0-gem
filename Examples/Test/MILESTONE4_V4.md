# Milestone 4 v4: temporary-VO exclusion and FAST 12/7

Authority: root mathematical specification §2.4, updated before code. Only two
algorithm changes from e310eba: UpdateLastFrame excludes compensated indices
from temporary-VO depth sorting/creation; compensation FAST floors are 12/7.
Permanent-point isolation, information weight .5, 14px margin, 75% ceiling,
380 target, 250/350 tiered trigger, level 0/1 and 5x5 depth continuity remain.
M3 parameters and DynamicFilter.cc remain unchanged.

V3 diagnosis exports input397-450, covering ten frames before and after the
state3 interval407-440. Input407 adds8 points and has28 inliers (input406 has93);
there is no trigger during397-406. Later triggers417-420 and425 occur after
loss began. This shows same-frame association, not causation. Temporary VO
creation cannot explain this particular v3 evaluation: Tracking starts with
mbOnlyTracking=false, test_semantic_rgbd never enables localization mode, and
UpdateLastFrame returns for !mbOnlyTracking. The added exclusion explicitly
protects localization mode too; it is not described as a proven v3 root cause. All full runs also use normal
SLAM mode, so the executable algorithm change in this evaluation is the FAST
floor; VO exclusion protects localization mode and cannot explain a measured gain here.

The shared Frame::CanCreateTemporaryMapPoint predicate is used before candidate
sorting in UpdateLastFrame and tested against every appended index, dynamic
native indices, and legacy frames without a compensation boundary. Existing
real pose/LocalBA and KeyFrame isolation tests remain. Extractor tests assert
FAST12/7 truncation while retaining the original extraction invariants.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/validate_milestone4_v4.py
```

The v4 driver executes exactly three full OFF/ON pairs per scene, sequentially,
with predeclared orders OFF/ON, ON/OFF, OFF/ON. All runs use SyncSemantic=1.
Every repeat retains separate configurations, logs, trajectories, audits and
paired metrics under results/milestone4_v4/repeat_1..3. The aggregate reports
all ATEs and their medians, state3 frames/events, map events, effective-trigger
inlier gains and amortized cost. Absolute gates are .018/.032/.030/.045m for
walking_xyz/balloon/crowd/halfsphere; ON median must also be <=1.05*OFF median.
Walking must add no state3 and no scene may add a submap; each-pair and aggregate
results are both retained. No run is selected or dropped because of its ATE.

Report: results/milestone4_v4/acceptance.md. Stop at M4 pending user review.

## Recorded full evaluation

Single-thread build succeeds; CTest 3/3 passes. All 24 runs finish normally,
processing 19278 input frames. All median ATE gates pass; overall acceptance
fails the submap condition. Compensation remains OFF; M5 is not started.

| Scene | OFF ATE trials (m) | ON ATE trials (m) | OFF median | ON median |
|---|---|---|---:|---:|
| walking_xyz | .016147 / .018313 / .016664 | .015264 / .015354 / .015509 | .016664 | .015354 |
| balloon | .029379 / .029608 / .030671 | .029891 / .026552 / .027124 | .029608 | .027124 |
| crowd | .025763 / .024008 / .026434 | .025350 / .031557 / .024689 | .025763 | .025350 |
| halfsphere | .031669 / .058305 / .053439 | .258595 / .028506 / .027184 | .053439 | .028506 |

Walking state3 counts OFF=41/28/32, ON=0/0/0. Halfsphere new submaps are
OFF=1/0/0 and ON=1/0/1: repeat3 adds a submap relative to OFF, so even the
relative interpretation of the map requirement fails. Its first ON run has
.258595m ATE (common-time .244146m); it is retained, not discarded as noise.
Balloon never triggers compensation; its differences cannot establish benefit.

Median amortized compensation cost in table order: .0636 / 0 / .6185 / .2421
ms per input frame. Runtime checks cover 44,643 added centers with one explicitly
recorded reset skip; saved frames check 1,504 depth/margin observations. All 5,655
historical evidence hashes remain unchanged. Full per-run states, effective
and all-trigger inliers, costs and trajectory-coverage audits are preserved in
results/milestone4_v4/acceptance.md and aggregate.json. Screenshot selection
uses the predeclared repeat2 and every ATE trial is visible in the main figure.
