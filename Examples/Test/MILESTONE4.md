> Historical M4 snapshot: `1eba567`. For the controlled-budget revision see
> [MILESTONE4_REVISION.md](MILESTONE4_REVISION.md). Original results are preserved.

# Milestone 4: static feature compensation under dynamic occlusion

Authority: root `orb_slam3公式.md` §2.4. M3 revision baseline: `1df9e3b`.
The dynamic mask, stride, residual thresholds and depth growth are unchanged.

The opt-in RGB-D stage runs after DynamicFilter and before tracking. It computes
`r=countNonZero(final_mask)/(W*H)` and counts retained original features. Trigger:
`enabled && (r>0.35 || n_static<250)`. FAST thresholds are exactly
`max(5,floor(ini*(1-r)))` and `max(3,floor(min*(1-r)))`.

`ORBextractor::ExtractCompensate` takes an explicit static mask and thresholds.
It skips entirely unsafe FAST cells and filters candidates before quadtree
allocation. Descriptor patches get a conservative static margin at each pyramid
level. Existing static points have a 5-pixel exclusion radius. Normal extraction
thresholds, budgets and code paths are not mutated. The requested compensation
budget is the original feature budget minus retained original static features;
per-level quadtree allocations are bounded, including tied responses.

`Frame::AppendStaticRGBDFeatures` appends descriptors and original-image keys,
then updates undistorted keys, RGB-D depth/right coordinates, MapPoint/outlier/
dynamic arrays, BoW caches and spatial grid. Old indices and descriptors remain
unchanged; added points are static. Existing M3 tracking/optimizer/KeyFrame
filters continue to apply. If the trigger is false, no extra extraction runs.

```yaml
Dynamic.EnableOcclusionComp: 0  # default in both supplied configurations
Dynamic.OcclusionRatioTh: 0.35
Dynamic.MinStaticFeatures: 250
```

Build and tests (sequential):

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
```

The lightweight extractor test covers exact ratios/strict trigger boundaries,
5/3 FAST floors, static-only candidates, budget limits, duplicate avoidance and
normal extraction before/after a compensation call. The frontend integration
test also checks appended array sizes, original descriptors, RGB-D geometry,
grid membership and static BoW indexing.

Full paired experiments, always synchronous semantics, stride 5 and M3 defaults:

```bash
python3 scripts/validate_milestone4.py
/home/aaa/.venvs/orbslam-evo/bin/python scripts/audit_milestone4.py
MPLCONFIGDIR=/tmp/orbslam-m4-mpl /home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_milestone4.py
```

All four requested scenes are locally present. The crowd RGB/depth association
is generated under the output directory using the existing one-to-one TUM
20ms rule; dataset files are not modified. CSV diagnostics include trigger,
mask ratio, pre/post static count, added features, applied thresholds and total
compensation time (extraction, append, undistortion, depth and grid rebuilding).
Figures retain the actual debug masks; cyan points are additions.

Numeric acceptance results and limitations are recorded after full runs in
`results/milestone4/acceptance.md`; raw measurements remain gitignored.
Milestone 5 requires separate human approval.

## Recorded acceptance result

Full build and CTest 3/3 pass. Eight full runs completed (6426 input frames).
**Performance acceptance fails**: more static features/inliers did not guarantee
zero tracking failures or non-degrading ATE. Default compensation remains OFF.

| Scene | ATE OFF -> ON (m) | RECENTLY_LOST frames OFF -> ON |
|---|---:|---:|
| bonn_balloon | 0.03053287 -> 0.03136076 | 0 -> 0 |
| walking_xyz | 0.01596929 -> 0.01626419 | 0 -> 0 |
| bonn_crowd | 0.02114042 -> 0.04673810 | 87 -> 91 |
| walking_halfsphere | 0.03690008 -> 0.28573496 | 256 -> 91 |

Halfsphere ON also creates a new map (frame 492); state4=0 must not be
reported as no tracking loss. Native exports contain repeated timestamps and
missing poses. Common-timestamp evaluation also degrades; see the report for
coverage, matched-trigger statistics, per-frame latency and failure images.
No M3 threshold tuning or M5 experiments were performed. Await human review.
