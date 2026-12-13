# Phase 2 v2: Scheme A and gated validation

This revision addresses M5 rotation regressions without changing approved M4
compensation parameters. Update `orb_slam3公式.md` sections 2.2–2.3 before code.
The reference-to-current direction remains T_c,k = T_cw * inverse(T_kw).

DynamicFilter runs before the native current pose is optimized. Each candidate
therefore estimates that same relative transform directly with non-prior-dynamic
PnP, from oldest to newest, reusing the first accepted candidate's matches and
pose. It does not use ground truth or substitute adjacent-frame constant velocity
for a longer-baseline transform. The maximum history remains five frames. Select
the oldest valid candidate at at most 3.5 degrees, otherwise the previous frame.
Failed fallback PnP retains semantic protection and disables geometry/recovery.
Candidate retries increase CPU cost; per-frame timings include every attempt.

Unmatched points use signed projected depth: delta_z = z_proj - D_ref.
Reference prior-mask projections and delta_z > +0.10 m do not vote as geometric
anomalies. Only delta_z < -0.10 m is depth intrusion. Matched-point e3D > 0.08 m
is unchanged. Raw-mask lookup and rectified-depth lookup retain their respective
pixel coordinates. Growth requires angle <= 4 degrees and PnP inlier ratio >= .50;
recovery requires angle <= 3 degrees and ratio >= .60. Recovery still requires
at least eight matches and median e3D < .03 m. Depth growth remains 4-pixel
sampling, 80-pixel radius and a strict .15 m fixed depth band. Every M4 parameter
and permanent-map isolation rule remains unchanged; default compensation is OFF.

Test 1 covers signed +/-2.5 m residuals, reference-mask protection, clamp,
confidence boundaries, real image/LK/PnP rotation history (five-degree accumulated
rotation and five-degree-per-frame fallback), stationary/slow motion, reset and
bounded growth. Single-thread ONNX + low-memory build and CTest 3/3 passed.
Twelve-frame integration smoke runs for A2/A3/Full and their gate CSV audits passed.

```bash
cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
python3 scripts/run_phase2_ablation_v2.py
```

All new files are under results/phase2_ablation_v2/. The original M5 directory
is protected by a pre-experiment SHA256 manifest. Stage 1 runs walking_rpy,
walking_halfsphere, Bonn moving_nonobstructing_box and Bonn balloon, A2/A3/Full,
three full trials each (36 runs). Full median ATE bounds are strictly .045/.035/
.035/.032 m respectively. All 36 runs must also finish evaluation. Any failure
stops Stage 2; unfavorable runs are kept and never retried implicitly.

Only a passing Stage 1 enables Stage 2: remaining four TUM sequences, A2/A3/Full,
three trials each (36 additional runs). Final TUM tables combine 54 new geometry
runs with 36 untouched Baseline/A1 controls from M5 commit 4cc0a79. Reuse provenance
is explicit; no Bonn Baseline/A1 values are fabricated. SE(3) fixed-scale evo,
20 ms matching, frame-delta-1 RPE, CPU timing boundaries and raw repetitions remain
unchanged. New CSV fields expose rotation, candidate count, inlier ratio, reference
trials, both confidence gates and disocclusion skips. Phase 3 awaits user review.

## Completed Stage 1 outcome (2026-12-13)

All 36 complete native trials and all 108 evo metric evaluations succeeded,
covering 27,927 input frames. Full median ATE (m):

| Sequence | Three ATE RMSE values | Median | Strict bound | Gate |
|---|---|---:|---:|---|
| walking_rpy | .0388968 / .0331762 / .0367098 | .0367098 | .045 | PASS |
| walking_halfsphere | .2918182 / .2881545 / .2700330 | .2881545 | .035 | FAIL |
| Bonn box | .0212216 / .0218677 / .0202991 | .0212216 | .035 | PASS |
| Bonn balloon | .0270793 / .0313474 / .0277106 | .0277106 | .032 | PASS |

Stage 1 failed. Stage 2 was not started; no six-sequence v2 final matrix or
Phase-2 sealing claim is made. Phase 3 remains pending user review. The old M5
Full medians were .1015343 (rpy) and .0536664 (halfsphere). Rpy improved but
remains above M5 A1 (.0304034); halfsphere regressed substantially. All bad
results are retained, including A3 halfsphere's two bad trials despite its
third trial reaching .0272927. Full halfsphere created one new map in each
trial. Bonn Full had zero state3 frames and zero new maps in all six trials.

At halfsphere input 396, coarse rotation 2.822 degrees and PnP ratio .678 pass
the new gates while static desk/chairs are still masked. Offline GT rotation
2.745 degrees agrees that this event lies below the rotation threshold; GT
was used only for diagnosis. Thus the authorized gates do not resolve all
local geometric false positives. No thresholds or M4 rules were retuned.
Bonn balloon's identical input 200 shows less disoccluded wall masking,
unknown pixels 51515 -> 12941 versus historical M3 revision, while the balloon
remains covered; residual floor false positives remain. This is a historical
same-frame comparison, not a fabricated missing M5 Bonn control.

Single-thread build and CTest 3/3 passed. All 12,887 original M5 files match
the pre-experiment SHA256 snapshot. Frozen native source/model/binaries and
M4 implementations are unchanged during testing. One session interruption
left an incomplete halfsphere Full trial 2; partial output was archived in
`interrupted_attempts/` before resuming that incomplete trial. The 13 already
completed trials were kept. A subsequent resume check kept all 36 complete
records and launched no native reruns.

Outputs under `results/phase2_ablation_v2/`: `acceptance.md`,
`stage1_report.md`, ATE/RPE/timing tables, `full_phase2_error_statistics.md`
(RMSE/Mean/Median), raw records, audit JSON and PNG/PDF plots. Reporting:

```bash
/home/aaa/.venvs/orbslam-evo/bin/python scripts/report_phase2_stage1.py
/home/aaa/.venvs/orbslam-evo/bin/python scripts/plot_phase2_v2_diagnosis.py
```

Full mean dynamic-filter CPU times are 189.57 ms (rpy) and 149.73 ms
(halfsphere), including every reference attempt. Full compensation amortizes
0.177/0.073 ms respectively and never triggers on these two Bonn sequences.
These VMware CPU figures do not establish RTX 5060 TensorRT real-time FPS.
