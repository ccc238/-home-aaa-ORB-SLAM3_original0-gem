# Milestone 5: full Phase-2 ablation and paper artifacts

M4 v4 cc31600 is approved. Its occasional halfsphere submaps and a one-frame
crowd state3 fluctuation are explicitly waived; no further M4 tuning. Repository
YAML defaults keep semantic/geometry/recovery/compensation OFF. Generated
Full_Phase2 enables all four with the accepted v4 parameters.

All nine requested sequences are downloaded, plus TUM sitting_xyz. Inventory
validates RGB/depth/GT and image paths. Greedy smallest-time-difference one-to-one
associations strictly below 20 ms are written inside the experiment directory;
source datasets are read-only. The nine requested sequences run first and the
extra sequence last. The original scope was ten sequences x five configurations
x three trials = 150 full processes and 120795 input frames. The user subsequently
deferred all Bonn testing. The current scope is six TUM sequences x five
configurations x three trials = 90 processes and 79950 input frames; the four
downloaded Bonn sequences remain in the inventory and are explicitly deferred.
This choice is recorded in results/phase2_ablation/scheduling_policy.json.
Each process is serial, SyncSemantic=1.
Configuration order rotates by trial; all outcomes are retained. Resume only
keeps finished records with identical input hashes and YAML, including failures;
it does not select or retry unfavorable trajectories.

A1 switch coupling is fixed: when geometry/recovery are both OFF, an independent
prior-only mask path marks dynamic feature indices using the same raw-coordinate
5x5 final-mask convention. It does not run 3D matching, history, recovery or
unknown clustering. A1 unknown-mask diagnostics are explicitly all-zero.
Baseline does not mutate Frame dynamic flags. Unit tests cover prior vs nonprior
instances, mask morphology, empty-frame clearing, disabled behavior and BoW
index exclusion. Existing mathematical and compensation tests remain.

Tracking/System steady_clock observations populate per-frame timing_log.csv:
semantic submission/wait wall time; worker compute time separately; dynamic
filter (A1: mask marking); extra compensation; entire TrackRGBD wall time.
The CSV is written by the evaluation harness after tracking returns. Total
includes grayscale/depth preprocessing, native extraction, tracking/locking and
state snapshots. Disk loading, debug rendering, CSV and33ms minimum input pacing
are excluded. Timings include cold first inference; ORT session/vocabulary startup
is outside per-frame time. No GPU/TensorRT timings are claimed.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/run_phase2_ablation.py --resume --defer-dataset BONN
MPLCONFIGDIR=/tmp/phase2-paper-mpl /home/aaa/.venvs/orbslam-evo/bin/python scripts/report_phase2_ablation.py
```

The five switch tuples are Baseline0000, A1_SemOnly1000, A2_Sem3D1100,
A3_Sem3DRec1110, Full_Phase21111. Stride5, depth growth and all residual/
recovery thresholds remain accepted M3 values; FAST12/7, target380, margin14,
75% cap,250/350 trigger and .5 observation weight remain v4. Native1000-feature
extraction and ORT two CPU threads/SegInterval3 are preserved.

ATE and RPE use evo CLI, SE(3) alignment without scale correction, 20 ms matching.
RPE delta is one matched frame; translation m, rotation angle_deg. Tables report
median RMSE and cross-trial population SD, and separately retain each trajectory's
APE SD. Missing metrics are NA, never replaced with zeros. All native repeated
timestamps, losses and map events are retained and reported in coverage tables.
Plots select actual median-ATE trials for Baseline and Full independently, with
3D/XY/XZ trajectories and APE curves in240dpi PNG and vector PDF.

Deliverables: results/phase2_ablation/phase2_ablation_ate.md,
phase2_ablation_rpe.md,phase2_timing_fps.md,plots/,acceptance.md,summary.json,
audit.json,inventory.json and every run's raw YAML/logs/trajectories/metrics.
Wait for user review before Phase3; no ellipsoid backend work is included.

## Completed TUM stage

Single-thread ONNX/low-memory build passed; CTest 3/3 passed. All 90 full runs
completed, covering 79950 input frames and 270 evo metric archives. All six TUM
sequences have five configurations and three raw repetitions. Bonn was not run.
Core source/model/specification hashes and 9884 prior result artifacts are unchanged.

ATE RMSE medians (m); gains compare Full with the native Baseline.

| Sequence | Baseline | Full | Relative gain | Full state3 frames, trials 1/2/3 |
|---|---:|---:|---:|---|
| tum_walking_xyz | 0.43341 | 0.01568 | +96.38% | 0 / 0 / 0 |
| tum_walking_halfsphere | 0.23258 | 0.05367 | +76.93% | 259 / 205 / 272 |
| tum_walking_rpy | 0.76024 | 0.10153 | +86.64% | 309 / 292 / 252 |
| tum_walking_static | 0.22650 | 0.00843 | +96.28% | 0 / 0 / 0 |
| tum_sitting_static | 0.01030 | 0.00903 | +12.30% | 0 / 0 / 0 |
| tum_sitting_xyz | 0.00927 | 0.00919 | +0.87% | 0 / 0 / 0 |

Full has lower median ATE than Baseline on all six sequences; sitting_xyz is
within repeat variability and should be read as essentially unchanged. Adding
modules is not monotonically beneficial: A1 outperforms Full on several walking
sequences, and some RPE metrics regress. Halfsphere and rpy retain substantial
state3 intervals. Native export gaps and duplicated timestamps remain audited;
plots break lines at gaps over 100 ms without changing any metric samples.

VMware CPU Full frontend mean: 166.025 ms (6.02 kernel FPS); semantic wait mean
86.904 ms, geometry mean 67.639 ms, amortized compensation mean 0.107 ms.
These exclude harness I/O/rendering/pacing and do not establish TensorRT GPU FPS.

Paper artifacts: 13 figures, each PNG (240 dpi) and PDF, plus ATE/RPE/timing,
coverage and module-behavior tables. All raw results and negative outcomes remain
in results/phase2_ablation/. This completes the requested TUM-only stage;
Bonn ablations and Phase-2 sealing await user review. Phase 3 has not started.
