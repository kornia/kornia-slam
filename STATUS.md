# Status

The one page for where kornia-slam stands: goals, scores, what we have learned, what comes
next, and the decisions that are open. Everything else links here.

- Direction, lanes and how we work: [ROADMAP.md](ROADMAP.md).
- How to pick up work: [CONTRIBUTING.md](CONTRIBUTING.md).
- Per-item status: GitHub issues and labels.

A PR that changes accuracy or speed compares against the scoreboard rows below. Once merged, it
updates them.

Snapshot: 2026-12-06, main at `0d6183f`.

## Goals

| benchmark | goal | today | gap |
|---|---|---|---|
| EuRoC, VIO task | causal ATE at half of fair Basalt's on all 11 sequences, and faster than Basalt | sum 1.355 m; 2 of 11 under fair Basalt, 0 at target; 0.89x real time | target sum 0.599 (half of fair Basalt's 1.198) |
| LaMAria | top 3 with the refined on-device trajectory ([#78](https://github.com/kornia/kornia-slam/issues/78), [#253](https://github.com/kornia/kornia-slam/issues/253)) | mean CP 65.23 on 10 local sequences, not yet on-device | board top 81.1 (test set; not directly comparable) |

Causal means paced replay. Frames are fed at sensor rate on 2 cores, and each pose is written
once, when its frame is tracked. Comparisons are like for like: VIO against VIO, SLAM against
SLAM.

## Where we stand

### EuRoC

SE(3) ATE RMSE in metres, median of 3 paced runs on 2 cores, scored with `scripts/eval/score.py`.

- VIO is `configs/euroc-stereo-imu-vio.ron` (`pipeline: Vio`, no loop closing).
- SLAM is `configs/euroc-stereo-imu-loop.ron` (`pipeline: OrbSlam` with loop closing).
- Stock Basalt is its EuRoC configuration (IMU noise tuned to EuRoC), listed for reference.
- Fair Basalt is Basalt with the datasheet IMU noise we use, zero start biases and paced replay
  (median of 3). It is the goal's reference (maintainer decision, 2026-12-06): both systems get the
  same sensor model, so the comparison measures the estimator, not noise values tuned to EuRoC.
- Target is half of fair Basalt, per sequence.

| sequence | stock Basalt | fair Basalt | target | VIO | VIO / fair Basalt | SLAM |
|---|---:|---:|---:|---:|---:|---:|
| MH_01_easy | 0.067 | 0.071 | 0.035 | 0.061 | 0.86 | 0.054 |
| MH_02_easy | 0.048 | 0.067 | 0.034 | 0.077 | 1.14 | 0.035 |
| MH_03_medium | 0.062 | 0.052 | 0.026 | 0.113 | 2.16 | 0.037 |
| MH_04_difficult | 0.114 | 0.073 | 0.036 | 0.128 | 1.75 | 0.281 |
| MH_05_difficult | 0.144 | 0.170 | 0.085 | 0.222 | 1.30 | 0.076 |
| V1_01_easy | 0.043 | 0.045 | 0.022 | 0.060 | 1.35 | 0.052 |
| V1_02_medium | 0.045 | 0.072 | 0.036 | 0.084 | 1.17 | 0.043 |
| V1_03_difficult | 0.053 | 0.089 | 0.045 | 0.101 | 1.13 | 0.132 |
| V2_01_easy | 0.039 | 0.044 | 0.022 | 0.051 | 1.15 | 0.045 |
| V2_02_medium | 0.049 | 0.072 | 0.036 | 0.081 | 1.13 | 0.087 |
| V2_03_difficult | 0.230 | 0.442 | 0.221 | 0.378 | 0.86 | 0.563 |
| **sum** | **0.894** | **1.198** | **0.599** | **1.355** | **1.13** | **1.404** |

- VIO carries the goal (rule fixed in [#284](https://github.com/kornia/kornia-slam/issues/284)):
  - lower sum than SLAM;
  - 0 resets in 33 runs;
  - 0.89x real time (wall over data);
  - identical results across runs.
- SLAM runs at 2.35x real time.

Reproduce: `scripts/eval/README.md` with `PACE=app RUNS=3 CPUS=0,1`.

### LaMAria

CP score from the official evaluator, on the training and validation sequences with local
ground truth.

The trajectory comes from four steps on main:

1. `session-build` builds the session.
2. `offline-ba` runs the global VI-BA (1000 iterations, `lambda_min: 1e-16`, revisit edges from
   [#294](https://github.com/kornia/kornia-slam/pull/294)).
3. `densify` gives a pose for every frame.
4. `scripts/lamaria/check.sh` scores it.

The reference is the LaMAria baseline bundle adjustment (`ba.py`) on the same inputs.

| sequence | VI-BA (main) | reference `ba.py` |
|---|---:|---:|
| R_11_5cp | 89.0 | 88.9 |
| sequence_1_20 | 86.1 | 87.1 |
| R_13_15cp | 78.3 | 81.5 |
| R_12_10cp | 74.2 | 63.7 |
| sequence_1_19 | 83.9 | 79.5 |
| sequence_5_11 | 70.7 | 77.1 |
| sequence_3_17 | 34.2 | 52.7 |
| sequence_3_18 | 50.6 | 32.1 |
| sequence_4_10 | 44.6 | 31.5 |
| sequence_4_11 | 33.1 | 9.9 |
| **mean** | **65.23** (64.47 without revisit edges) | **60.40** |

**Not on-device yet.** The seed poses and the tracks still come from the Python reference
rebuild ([#290](https://github.com/kornia/kornia-slam/issues/290),
[#291](https://github.com/kornia/kornia-slam/issues/291)). One-command reproduction from raw data
is open ([#286](https://github.com/kornia/kornia-slam/issues/286)).

## What we have learned

Each line links the issue with the evidence. A finding stays here until it is fixed or
disproved.

### EuRoC: why Basalt still wins ([#285](https://github.com/kornia/kornia-slam/issues/285))

1. **Frontend tracks: the whole remaining gap.** We swapped tracks between the two systems
   (sum of 10 sequences without V2_03, datasheet noise on both):
   - Our backend on Basalt's tracks scores 0.714, against 0.977 on our own.
   - Basalt's backend on our tracks scores 1.031, against 0.770 on its own.
   - With equal tracks, our backend is better by about 0.055.

   Basalt's tracks differ in three ways:
   - about 2x the points per frame;
   - a median error against ground truth of 0.6–0.9 px, against our 0.85–1.4 px;
   - right-camera matches when the right image is darker.

   Our tracks are not shorter: they live about 2x longer.
2. **IMU noise values: 33–60 % of the gap to stock Basalt.**
   - Basalt's stock values are tuned for EuRoC.
   - With our datasheet values, Basalt loses 0.305 m on the sum.
   - Estimating the accelerometer noise online from vibration was tested and rejected.
3. **V2_03 divergence: no stereo at rest.**
   - The vehicle rests for 5.5 s while our tracker finds 0 right-camera matches.
   - With no stereo, velocity is unobservable and drifts.
   - Basalt's backend on our tracks diverges the same way.
   - A rest-aware start (zero velocity while IMU and images agree the rig is still) removes
     every divergence in tests. Its rest detector still ends rest too early.
4. **Not factors:**
   - start bias calibration;
   - camera calibration source;
   - pacing and core count;
   - Basalt-style visual Jacobians, which make ours worse by 0.034.

### LaMAria: the four hard sequences ([#289](https://github.com/kornia/kornia-slam/issues/289))

1. **The hard sequences sit in a wrong basin, not on a short budget.**
   - The yaw error is bowl-shaped and the tracks are short.
   - Starting from the reference poses lifts 3_17 to 68.1.
   - Track supply and early drops are not the cause.
2. **A re-seed helps; more iterations do not.**
   - A second solve, re-seeded from the first, lifts the mean to 69.48 (3_18 74.4, 4_11 57.6,
     3_17 43.7) but costs sequence_1_20 9.8 points.
   - The same budget as one solve with a tighter tolerance gives 65.62, with no gain.
3. **A flat yaw-rate mode with no loop on it costs sequence_1_20 about 6 points**
   ([#288](https://github.com/kornia/kornia-slam/issues/288)).

## Next steps

Ordered by value per cost. Each step is an issue with a theory, a numeric prediction and a pass
line. Comment on the issue before you start, so work does not overlap.

**EuRoC**

1. Port Basalt's frontend mechanisms into our tracker, one opt-in knob each
   ([#285](https://github.com/kornia/kornia-slam/issues/285)). Each knob is measured against
   "ours on Basalt's tracks" (0.714 on the 10-sequence sum) as the ceiling. In order:
   1. mean-normalised patch residual, stereo link first;
   2. forward-backward check;
   3. seeding density;
   4. patch pattern.

   Hot path budget: ≤ 20 ms on one core.
2. Rest-aware start: fix the rest detector, then the 11-sequence gate.
3. Real time without losing V1_03 ([#259](https://github.com/kornia/kornia-slam/issues/259),
   [#257](https://github.com/kornia/kornia-slam/issues/257)).
4. Open contributor items:
   - match search after a frame gap ([#251](https://github.com/kornia/kornia-slam/issues/251));
   - velocity write-back bound ([#250](https://github.com/kornia/kornia-slam/issues/250));
   - stereo depth noise ([#249](https://github.com/kornia/kornia-slam/issues/249));
   - IMU interpolation and clock offset ([#248](https://github.com/kornia/kornia-slam/issues/248));
   - PGO cost in f64 ([#166](https://github.com/kornia/kornia-slam/issues/166)).
5. Fair speed protocol against Basalt ([#254](https://github.com/kornia/kornia-slam/issues/254)).

**LaMAria**

1. Split the re-seed into its parts (re-triangulation, velocities, biases, dropped
   observations) to find which one moves the hard sequences
   ([#289](https://github.com/kornia/kornia-slam/issues/289)).
2. Then a rotation-first start.
3. A tracker that never resets on raw fisheye rigs, as the refiner's seed
   ([#290](https://github.com/kornia/kornia-slam/issues/290)).
4. The refiner as a background thread on our own tracks
   ([#291](https://github.com/kornia/kornia-slam/issues/291)).
5. Constrain the flat yaw-rate mode ([#288](https://github.com/kornia/kornia-slam/issues/288)).
6. Finalisation within 10 % of the recording on 2 cores
   ([#287](https://github.com/kornia/kornia-slam/issues/287)).
7. A first test-set submission ([#78](https://github.com/kornia/kornia-slam/issues/78)).
8. In parallel: one-command reproduction ([#286](https://github.com/kornia/kornia-slam/issues/286)),
   and the moving-platform case.

## Open decisions (maintainers)

1. **IMU noise per platform.** Calibrate noise values once per platform, or keep datasheet
   values only?
2. **CI.** Allow `pull_request_target` in Actions settings, so the issue-assignment gate can
   run.

## Measuring a change

1. State the theory and a numeric prediction on the issue (ROADMAP, "How we work").
2. Run the base and your branch with the same command and machine load; report medians.
3. Paste the rows you moved into the PR, with the commands used.
