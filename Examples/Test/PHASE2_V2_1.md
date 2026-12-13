# Phase 2 v2.1 protocol

Read the v2 frame-396 diagnosis before implementation, then update the root
mathematical specification sections 2.2–2.3. Tcw maps world to camera. Cache
only successfully tracked RGB-D frame poses after Track returns, matched by
timestamp; invalid/RECENTLY_LOST poses are not used for preselection. Resets
clear image and pose history together.

Select the oldest cached reference using T_(t-1),k = T_(t-1)w * inverse(T_kw),
rotation <=3 degrees and translation <=0.12m; otherwise use t-1. This scans at
most the fixed history size (default five) using matrices only. Run LK/PnP for
one selected frame. Only a failed solve, inlier ratio <.65, measured rotation
>3.5 degrees or translation >.15m permits one additional t-1 attempt. No
further candidate solves. Existing signed disocclusion, residual thresholds,
depth growth and recovery confidence gates remain unchanged.

After grid/growth and both non-prior semantic instance merges (strict >.50),
check unknown area before the final union/dilation. Strictly >.35 clears unknown
and restores the entire prior dynamic union, undoing this frame's recoveries.
The initial unknown area and ratio, guard flag, preselection displacement,
initial reference age, measured displacement and fallback are logged. Existing
M4 12/7 FAST floors, .75 cap, 14px margin, 380 budget, depth continuity, low
pyramid levels, .5 information weights and map isolation are untouched. Default
compensation remains OFF; Full only turns it ON.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/run_phase2_ablation_v2_1.py
```

Stage 1: halfsphere FIRST, rpy, Bonn box and balloon, A2/A3/Full each three
full serial trials, SyncSemantic=1. Full median bounds .035/.045/.035/.032m;
halfsphere needs at least two zero-new-map trials. Before experiments, define
"clearly reduced" DynamicFilter CPU time as >=20% reduction versus the actual
v2 Full per-frame averages for halfsphere and rpy. Keep all raw outcomes.

Only a completely passing Stage 1 automatically starts Stage 2 (four remaining
TUM sequences, three geometry modes, three trials). Baseline/A1 controls are
read-only M5 outputs, with explicit provenance. On failure stop after Stage 1.
All new artifacts: results/phase2_ablation_v2_1/. Old M5 and v2 artifact hash
snapshots are retained. No Phase 3 or Phase-2 approval is implied by this run.

## Completed Stage 1 (2026-12-13)

Single-thread ONNX + low-memory build succeeded, CTest 3/3 passed. Three
12-frame integration checks passed. All 36 full Stage-1 trials and 108 evo
metrics completed, 27,927 input frames, no interruption or selective retries.

| Full sequence | Three ATE RMSE values (m) | Median | Bound | Gate |
|---|---|---:|---:|---|
| halfsphere | .0317177 / .0300880 / .0328085 | .0317177 | .035 | PASS |
| rpy | .0410278 / .0311923 / .0395572 | .0395572 | .045 | PASS |
| Bonn box | .0494520 / .0625873 / .0492621 | .0494520 | .035 | FAIL |
| Bonn balloon | .0309773 / .0279822 / .0311795 | .0309773 | .032 | PASS |

Halfsphere Full new maps 0/0/0, state3 0/0/0, complete 1021/1021 unique
exports each trial. Frame396 unknown pixels 199714 -> 0 after the guard;
static inliers 353 and state2 in Full trial1 (v2: 7, state3). Mean filter CPU
149.726 -> 96.738 ms (-35.39%). Rpy 189.571 -> 96.833 ms (-48.92%). Both
predeclared >=20% timing gates passed. Rpy Full trial2 still had 87 state3
frames, one new map and 865 exported rows/779 unique timestamps from 866
inputs; all raw metrics and coverage are retained.

Box regression: Full had ZERO area-guard events in all three trials, so the
regression cannot be blamed on that guard. Reference age1 frames rose from
0.13% to 10.97%, with 253 fallback frames across 2334 inputs. Frame350 trial1:
v2 age5, unknown52717, person median e3D .0485293 (269 matches), not recovered;
v2.1 pre-age5 -> fallback age1, unknown0, person median .0178999 (427 matches),
recovered. The original .03m physical recovery threshold becomes permissive
again on the short baseline; the box and moving person visibly retain green
features. Initial coarse-PnP metrics before fallback were not separately logged,
so the exact fallback trigger is not reconstructed from the final ratio. The
independent contribution of the .50 merge change has not been isolated.

Stage 1 FAILED due to box. Stage 2 was NOT started; no six-sequence v2.1 final
matrix is claimed. Phase 2 sealing and Phase 3 await user review. No thresholds
were retuned in response to results; M4 sources and parameters remain unchanged.
Original M5 12887 files and v2 6477 files match their SHA256 snapshots; frozen
native inputs match the experiment manifest.

Artifacts: results/phase2_ablation_v2_1/acceptance.md, stage1_report.md,
ATE/RPE/timing tables, Full RMSE/Mean/Median, trajectory_coverage.md,
temporal_baseline_audit.json, audit JSON and PNG/PDF plots. Frame396 was not
saved by the native peak logger after its mask became zero. Its comparison
explicitly uses raw RGB plus the logged all-zero mask, with no invented feature
positions; other comparisons use native same-timestamp debug images.

```bash
/home/aaa/.venvs/orbslam-evo/bin/python scripts/report_phase2_stage1_v2_1.py
/home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_phase2_v2_1_diagnosis.py
```
