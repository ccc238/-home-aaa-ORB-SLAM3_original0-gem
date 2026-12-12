Historical v3 at `e310eba`; current follow-up: [MILESTONE4_V4.md](MILESTONE4_V4.md). Check out the historical commit to reproduce its original script defaults.

# Milestone 4 v3: frontend escort and permanent-map isolation

Authority: root `orb_slam3公式.md` §2.4, updated before code. M3 filtering,
residual thresholds, reference stride 5 and depth-region growth are unchanged.

The default-disabled plan is `enabled && ratio<=.75 && (static<250 ||
(ratio>.35 && static<350))`. Target static count is 380; FAST floors are 10/5.
The original-resolution mask margin stays 14 at all occlusion ratios. Only
pyramid levels 0 and 1 contribute compensation descriptors. Candidate depth
must be finite in [.2,6] meters, with at least 20 valid samples in a 5x5 patch
and valid-depth range <=.15m. These tests precede quadtree allocation.

Compensated indices are `i>=mnOrigN`. They may match existing permanent points
and retain the native temporary-VO path in UpdateLastFrame. RGB-D initialization
and CreateNewKeyFrame never create permanent points at compensated indices.
KeyFrame drops inherited temporary compensated VO associations, retains existing
permanent associations, and rebuilds BoW excluding compensated descriptors while
preserving original indices. Triangulation uses this filtered KeyFrame BoW.
PoseOptimization and ordinary LocalBundleAdjustment multiply compensated edge
information by CompInfoWeight=.5, for mono, stereo and right-camera edges.
KeyFrame archives advance to version 2 to preserve the boundary and weight;
version 1 archives remain readable with the native default boundary (-1).

CTest exercises extraction boundaries, depth continuity, 75% abstention,
fixed mask margin and low levels; actual KeyFrame BoW/temporary-point isolation;
the shared permanent-creation policy; and actual mono/stereo pose optimization
and LocalBA with biased compensated observations, requiring lower pose bias at
weight .5 than at 1. Existing M3 mathematical tests remain included.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/validate_milestone4.py --output results/milestone4_v3
/home/aaa/.venvs/orbslam-evo/bin/python scripts/audit_milestone4.py --root results/milestone4_v3
MPLCONFIGDIR=/tmp/orbslam-m4-v3-mpl /home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_milestone4.py --root results/milestone4_v3
```

The four paired full sequences use SyncSemantic=1 and identical M3 settings.
All prior M4 evidence is preserved and hashed. Primary native-export ATE and
common-timestamp ATE are both reported, with map resets/new maps, state episodes,
matched trigger-frame inliers, compensation costs and mask/depth checks.

Report: `results/milestone4_v3/acceptance.md`. Performance acceptance depends on
measured results; no Milestone 5 work is authorized before user review.

## Recorded full evaluation

CTest 3/3 and all 6426 input-frame audits pass. Performance acceptance fails;
compensation stays OFF. No Milestone 5 work was started.

| Scene | ATE OFF -> ON (m) | ON ceiling | Result |
|---|---:|---:|---|
| walking_xyz | .01600473 -> .01711575 | .017 | Fail |
| bonn_balloon | .03138845 -> .02956575 | .031 | Pass |
| bonn_crowd | .03397768 -> .05845904 | .028 | Fail |
| walking_halfsphere | .08095019 -> .03279480 | .042 | Pass |

All runs have zero new submaps. Halfsphere still resets the active map once in
both modes and has one LOST frame each. Walking ON adds 34 RECENTLY_LOST frames
(input 407-440), with worse mean inliers over all triggered frames (87.4 -> 51.0).
Successful actual-addition trigger frames improve mean inliers, but this does
not justify accepting the full trajectory regression. Balloon has no triggers;
its paired ATE difference cannot establish a compensation benefit.

ON trigger counts are 11 / 0 / 133 / 51 in the table order; amortized cost is
.0688 / 0 / .6413 / .2484 ms per input frame. Saved-frame audit checks 979 added
observations, including 5x5 depth continuity; all are safe, with minimum dynamic
boundary distance >14px. Runtime checks cover 17431 added mask centers. The
4248 prior evidence files are unchanged. Frozen old crowd450 mask (89.43%)
correctly produces zero additions under the new ceiling. Normal crowd263 adds
170 features away from the person contours. Full report includes both primary
and common-timestamp ATE, all state/map events, inliers and comparison figures.
