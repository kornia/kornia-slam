# Status

The one page for where kornia-slam stands: goals, scores, what we have learned, what comes
next, and the decisions that are open. Everything else links here.

- Goal, tracks and how we work: [ROADMAP.md](ROADMAP.md).
- How the code is built: [ARCHITECTURE.md](ARCHITECTURE.md).
- How to pick up work: [CONTRIBUTING.md](CONTRIBUTING.md).
- Per-item status: GitHub issues and labels.

A PR that changes accuracy or speed compares against the scoreboard rows below. Once merged, it
updates them.

Snapshot: 2026-12-08, main at `2b54aa8`. EuRoC accuracy and speed were measured timestamp-paced on
`bcfd686` plus the timing summary ([#320](https://github.com/kornia/kornia-slam/pull/320)). That is
the code of `2b54aa8`: the later commits change docs only.

Code freeze since 2026-12-08 (ROADMAP.md). Unmerged experiment code was deleted. A result from it
is marked "measured on an experiment branch, since deleted". Its findings are in kornia-ai-docs,
`kornia-slam/findings-2026-12-08` (a private repository).

## Goals

| benchmark | goal | today | gap |
|---|---|---|---|
| EuRoC, VIO task | causal ATE at half of fair Basalt's on all 11 sequences, and faster than Basalt | sum 1.386 m timestamp-paced (1.355 with every frame fed, previous pin); 2 of 11 under fair Basalt, 0 at target. Speed on 4 sequences, timestamp-paced on 2 cores: latency p50 16–28 ms against Basalt's 37–40, half its CPU, but more late frames on MH_01 (0.8 % against 0.4 %) ([#254](https://github.com/kornia/kornia-slam/issues/254)) | target sum 0.599 (half of fair Basalt's 1.198) |
| LaMAria | #1 (board top mean 84.1 on 2026-12-25) by category mean, with the refined on-device trajectory ([#78](https://github.com/kornia/kornia-slam/issues/78), [#253](https://github.com/kornia/kornia-slam/issues/253)); milestones L1–L6 below, L5 top 3, L6 #1 | mean CP 79.62 on 10 local sequences, not yet on-device | board top mean 81.1 on 2026-12-03, 81.2 on 2026-12-08, 81.5 on 2026-12-16, 84.1 on 2026-12-25 (test set; not directly comparable) |

LaMAria is the goal. EuRoC is the regression gate and the proving ground for mechanisms LaMAria
shares; its milestone M1 is on the critical path (ROADMAP.md, Decisions).

Causal means paced replay. Frames are fed at sensor rate on 2 cores, and each pose is written
once, when its frame is tracked. Comparisons are like for like: VIO against VIO, SLAM against
SLAM.

## Where we stand

### EuRoC

SE(3) ATE RMSE in metres, median of 3 runs on 2 cores, scored with `scripts/eval/score.py`.
"VIO, paced" feeds frames at their timestamps (`PACE=timestamps`), so late frames are dropped.
"VIO, every frame" and SLAM feed every frame (`PACE=app`).

"VIO, paced" and SLAM are measured on main with the kornia-rs pin `4414701b`
([#379](https://github.com/kornia/kornia-slam/pull/379)). "VIO, every frame" is from the previous
pin `1740a108` and has not been re-measured.

- VIO is `configs/euroc-stereo-imu-vio.ron` (`pipeline: Vio`, no loop closing).
- SLAM is `configs/euroc-stereo-imu-loop.ron` (`pipeline: OrbSlam` with loop closing, asynchronous mapping
  with the PnP-inlier keyframe observations and chi-square local-BA outlier erase, and fixed-point
  rectification). The SLAM column was measured on 2026-12-05 at main `31c9e6f` with these settings.
  Until [#370](https://github.com/kornia/kornia-slam/pull/370) the shipped file lacked the `mapping`
  block and `rectification: FixedPoint`, and it diverges on the Vicon rooms (V1_02 4.6 m against
  0.043 m). SLAM numbers from before #370 are comparable with this column only if their run file
  carries both.
- Stock Basalt is its EuRoC configuration (IMU noise tuned to EuRoC), listed for reference.
- Fair Basalt is Basalt with the datasheet IMU noise we use, zero start biases and paced replay
  (median of 3). It is the goal's reference (maintainer decision, 2026-12-06): both systems get the
  same sensor model, so the comparison measures the estimator, not noise values tuned to EuRoC.
- Target is half of fair Basalt, per sequence.

| sequence | stock Basalt | fair Basalt | target | VIO, paced | VIO, paced / fair Basalt | VIO, every frame | SLAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| MH_01_easy | 0.067 | 0.071 | 0.035 | 0.055 | 0.77 | 0.061 | 0.047 |
| MH_02_easy | 0.048 | 0.067 | 0.034 | 0.091 | 1.36 | 0.077 | 0.033 |
| MH_03_medium | 0.062 | 0.052 | 0.026 | 0.118 | 2.27 | 0.113 | 0.052 |
| MH_04_difficult | 0.114 | 0.073 | 0.036 | 0.122 | 1.67 | 0.128 | 0.190 |
| MH_05_difficult | 0.144 | 0.170 | 0.085 | 0.208 | 1.22 | 0.222 | 0.116 |
| V1_01_easy | 0.043 | 0.045 | 0.022 | 0.057 | 1.27 | 0.060 | 0.043 |
| V1_02_medium | 0.045 | 0.072 | 0.036 | 0.103 | 1.43 | 0.084 | 0.055 |
| V1_03_difficult | 0.053 | 0.089 | 0.045 | 0.103 | 1.16 | 0.101 | 0.106 |
| V2_01_easy | 0.039 | 0.044 | 0.022 | 0.052 | 1.18 | 0.051 | 0.056 |
| V2_02_medium | 0.049 | 0.072 | 0.036 | 0.079 | 1.10 | 0.081 | 0.124 |
| V2_03_difficult | 0.230 | 0.442 | 0.221 | 0.398 | 0.90 | 0.378 | 0.777 |
| **sum** | **0.894** | **1.198** | **0.599** | **1.386** | **1.16** | **1.355** | **1.600** |

![main VIO, timestamp-paced and with every frame, against fair Basalt on 11 sequences](docs/img/status/paced11.png)

- The kornia-rs pin `4414701b` moved the paced VIO sum from 1.362 to 1.386 m and the SLAM sum
  from 1.404 to 1.600 m. Almost all of the SLAM rise is V2_03 (0.563 to 0.777). Without V2_03 the
  SLAM sum is 0.823 against 0.841. Three runs of each binary side by side on V2_03 give 0.734
  (0.671–0.798) on the old pin and 0.627 (0.532–0.633) on the new one, so the V2_03 row is run
  noise of about 0.3 m, and 0.563 no longer reproduces on the old pin either.
- Pacing drops 0.0–1.1 % of frames and moves the sum by 0.007 m (measured on the previous pin). It moves single sequences
  more: MH_02 0.077 to 0.095 (its 3 paced runs span 0.084–0.126), MH_03 0.113 to 0.128.

- VIO carries the goal (rule fixed in [#284](https://github.com/kornia/kornia-slam/issues/284)):
  - lower sum than SLAM;
  - 0 resets in 33 runs, with every frame and timestamp-paced;
  - faster than fair Basalt on 4 sequences, timestamp-paced on 2 cores: latency p50 16–28 ms
    against 37–40, CPU 24–34 ms per image against 53–67 (see Speed below);
  - identical results across runs with every frame fed.
- SLAM runs at 2.35x real time.

Reproduce: `scripts/eval/README.md` with `RUNS=3 CPUS=0,1` and `PACE=timestamps` (paced) or
`PACE=app` (every frame).

#### Speed (timestamp-paced, 2 cores)

Main's VIO preset against fair Basalt and two frontend arms (H1, P2; measured on an experiment branch, since deleted; findings: kornia-ai-docs `kornia-slam/findings-2026-12-08` (a private repository)), on MH_01, MH_03, V1_01 and
V2_03. Median of 3 runs, `PACE=timestamps` on cores 0–1, with no other SLAM run on the machine.

- Late frames: camera images without an output pose. For main these are the frames the pacer
  drops because they arrive more than one frame period late: every admitted frame got a pose in
  all 12 runs (0 errors). For Basalt, camera images without an output state.
- Latency: output time minus the frame's scheduled arrival. This is the like-for-like column.
- Frame time: wall time to process one frame. Main's p50 is 16–27 ms; Basalt's paced output has
  no per-frame time, so frame time is not compared.
- CPU: user plus system time over the camera images.
- ATE: these timestamp-paced runs, so it can differ from the table above.

| sequence | late frames, main / Basalt | latency p50, main / Basalt (ms) | latency p99, main / Basalt (ms) | CPU per image, main / Basalt (ms) | ATE, main / Basalt (m) |
|---|---:|---:|---:|---:|---:|
| MH_01_easy | 0.8 % / 0.4 % | 27.7 / 38.5 | 81.5 / 132.5 | 33.7 / 65.7 | 0.047 / 0.074 |
| MH_03_medium | 0.4 % / 0.4 % | 24.9 / 39.3 | 75.8 / 146.7 | 31.8 / 66.1 | 0.128 / 0.056 |
| V1_01_easy | 0.2 % / 0.3 % | 21.2 / 39.7 | 61.6 / 343.8 | 29.2 / 67.4 | 0.059 / 0.043 |
| V2_03_difficult | 0.0 % / 0.1 % | 16.0 / 37.0 | 39.4 / 78.2 | 23.7 / 53.4 | 0.378 / 0.444 |

- Main is faster than fair Basalt on all four: lower latency and about half the CPU.
- It drops more frames than Basalt on MH_01 (0.8 % against 0.4 %; the ranges of 3 runs overlap).
  So main does not yet meet the proposed speed line (open decision 4) on that sequence.
- Main has 0 resets in these 12 runs.
- The dense frontend arm (H1) is more accurate on this set (ATE sum 0.405 m, against main
  0.613 and Basalt 0.617). It drops 21–27 % of frames on MH_01, MH_03 and V1_01, at a
  latency p50 of 70–82 ms.
- The pattern-kernel arm (P2) runs within 3.3 ms of main's latency p50 and 2.1 ms of its CPU.

![speed of main, H1, P2 and fair Basalt](docs/img/status/speed.png)

![accuracy against speed on the 4 timed sequences](docs/img/status/tradeoff.png)

Reproduce: `scripts/eval/README.md` with `PACE=timestamps RUNS=3 CPUS=0,1` and
`configs/euroc-stereo-imu-vio.ron`, the binary under `/usr/bin/time` for CPU. Late frames are in
the `[summary] pacing_latency` line (`late_frames=N`), which every timestamp-paced run that
completes prints. The latency and frame-time percentiles are the `[summary] vio_frame` and
`pacing_latency` lines ([#320](https://github.com/kornia/kornia-slam/pull/320)).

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

Every row of the VI-BA column is arm FE: the four steps above, with revisit edges.

The VI-BA column has the settings of `scripts/lamaria/offline-ba.ron.in` since [#425](https://github.com/kornia/kornia-slam/pull/425): three outlier rounds ([#412](https://github.com/kornia/kornia-slam/pull/412)), the
measured pixel noise in the last round and a fisheye focal state ([#413](https://github.com/kornia/kornia-slam/pull/413)), and an accelerometer bias walk at
calibration / 10, on top of the gyro bias walk and the cost tolerance of [#400](https://github.com/kornia/kornia-slam/pull/400). One solve per sequence on main
f3070d9e. sequence_1_19 has no seed, was not re-run and keeps its old score. The column "before" has the settings of [#400](https://github.com/kornia/kornia-slam/pull/400).

Reproduce: `scripts/lamaria/reproduce.sh <seq>` with `SEED`, `LAMARIA_DATA`, `LAMARIA_EVAL`,
`LAMARIA_PY` and `CV2_PY` set (its header lists them). It runs the Python front end, revisits and pose
graph, then the four steps, with the run file `scripts/lamaria/offline-ba.ron.in`. The seeds are not
made by main yet: they come with the pose-graph inputs in the
[`lamaria-seeds-2026-12-14`](https://github.com/kornia/kornia-slam/releases/tag/lamaria-seeds-2026-12-14)
release (sequence_1_19 has none).

`reproduce.sh` now takes the tracks on the crops from `session-build --sift-tracks`. The VI-BA rows below
were measured with the tracks of `frontend.py`, so a run of the script can differ from them.

| sequence | VI-BA (main, arm FE) | before | reference `ba.py` |
|---|---:|---:|---:|
| R_11_5cp | 93.06 | 87.34 | 88.9 |
| sequence_1_20 | 88.31 | 90.18 | 87.1 |
| R_13_15cp | 77.56 | 75.82 | 81.5 |
| R_12_10cp | 70.88 | 71.40 | 63.7 |
| sequence_1_19 | 83.78 | 83.78 | 79.5 |
| sequence_5_11 | 74.06 | 70.46 | 77.1 |
| sequence_3_17 | 69.62 | 56.29 | 52.7 |
| sequence_3_18 | 87.33 | 66.57 | 32.1 |
| sequence_4_10 | 71.44 | 51.17 | 31.5 |
| sequence_4_11 | 80.12 | 43.58 | 9.9 |
| **mean** | **79.62** | 69.66 (65.23 before #400) | **60.40** |

- sequence_1_20 loses 1.9 points and R_12_10cp does not move. The other seven gain.
- Repeats that drop a random 1 % of the tracks give 88.2 on sequence_1_20, 81.1 on 4_11 and 86.9 on 3_18 (means of 3).
- The settings were chosen on these sequences, so the gain on new recordings may be smaller.
- A solve takes 5 to 34 minutes on 2 cores, measured with three other solves on the same machine.
  On four sequences that is 2.5 times as long as with the settings before.

By board challenge (the board ranks by the mean of five challenge means), arm FE: Short 86.04
(1_19, 1_20), Long 78.47 (3_17, 3_18), Low light 75.78 (4_10, 4_11), Moving platform 74.06 (5_11
only), Medium not measured. Board best per challenge on 2026-12-25: Short 94.1, Medium 86.8, Long
86.3, Low light 90.5, Moving platform 71.6 (ROADMAP.md, The gap).

![LaMAria by challenge: local score against the board's best entry](docs/img/status/challenges.png)

**Not on-device yet.** The seed poses and the tracks still come from the Python reference
rebuild ([#290](https://github.com/kornia/kornia-slam/issues/290),
[#291](https://github.com/kornia/kornia-slam/issues/291)). Reproduction from raw data alone, without
a seed file, is stage 2 of [#286](https://github.com/kornia/kornia-slam/issues/286).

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

### LaMAria: what separates us from the leaders (2026-12-25)

Ranked by how much we expect each one to matter. The ranking is a judgement; the numbers are
measured.

1. **Low light** ([#68](https://github.com/kornia/kornia-slam/issues/68)). Our largest gap to the board, 14 points to the top entry. At equal time
   between two images, the dark ones keep 0.40–0.46x the matches of sequence_1_20 and R_11_5cp. What is left on 4_10 is local
   length error and heading together: correcting either alone against ground truth removes 22 % of the error at most, both together 45 %.
2. **Correct matches over time** ([#306](https://github.com/kornia/kornia-slam/issues/306), [#396](https://github.com/kornia/kornia-slam/issues/396)). On the hard sequences a track averages 2.7
   keyframes, against 3.2–3.6 on sequence_1_20 and R_11_5cp. On 3_18, only 29 % of the matches 16
   keyframes apart and 15 % of those 32 apart agree with the seed pose; 4_11 is similar.
3. **Raw fisheye images** ([#394](https://github.com/kornia/kornia-slam/issues/394)). We use pinhole crops, and about 30 % of the raw keypoints lie
   outside them. With the settings of [#400](https://github.com/kornia/kornia-slam/pull/400), raw tracks raise 4_10 by 22 points and lower sequence_1_20 by
   14 ([#401](https://github.com/kornia/kornia-slam/pull/401)), so crops stay the default.
4. **The starting trajectory** ([#322](https://github.com/kornia/kornia-slam/issues/322)). The tracker seeds score 12–19 on the four hard sequences. Three outlier rounds
   repair most of what that costs offline ([#412](https://github.com/kornia/kornia-slam/pull/412)). The on-device tracker still needs a seed without resets ([#290](https://github.com/kornia/kornia-slam/issues/290)).
5. **Learned matching**, outside our rules today. Ariadne-S (second) appears to use it: its family
   says so, the entry itself does not. The top entry says nothing about its method. Classical entries reach about 78 overall and 85–90 on Low light, so this
   does not explain our 76 there.

If we matched the top entry's challenge scores (DCA-SLAM, mean 84.1), the five-challenge mean would gain 2.8 from
Low light, 1.6 from Long and 1.0 from Short. Part of the gap may be that the local sequences are harder
than the test set. We cannot tell before a first submission.

### LaMAria: the four hard sequences ([#289](https://github.com/kornia/kornia-slam/issues/289))

1. **Solved offline: good observations were dropped at a poor start** ([#412](https://github.com/kornia/kornia-slam/pull/412), [#413](https://github.com/kornia/kornia-slam/pull/413), [#425](https://github.com/kornia/kornia-slam/pull/425)).
   - Outliers are judged at the start poses. From ground truth, the same tracks of 4_11 score 76.6 instead of 43.1.
   - Taking dropped observations back in a second round lifts 4_11 from 43 to 58 and 3_18 from 68 to 87, but costs
     sequence_1_20 5.7 points (means of 3 runs).
   - Most of that loss came from the model: the pinhole focal state, the 1 px noise and the accelerometer walk did not
     fit. With all three corrected, sequence_1_20 loses 1.9 points, Long goes from 61.43 to 78.47 and Low light from 47.38
     to 75.78.
   - Points 2 and 3 are how we got here.
2. **The hard sequences sat in a wrong basin, not on a short budget.**
   - The yaw error is bowl-shaped and the tracks are short.
   - Starting from the reference poses lifts 3_17 to 68.1.
3. **A re-seed helps; more iterations do not.**
   - A second solve, re-seeded from the first, lifts the mean to 69.48 (3_18 74.4, 4_11 57.6,
     3_17 43.7) but costs sequence_1_20 9.8 points.
   - The same budget as one solve with a tighter tolerance gives 65.62, with no gain.
   - Deciding the dropped observations again gives 55–75 % of that gain on 3_18, 4_11 and 3_17. It
     costs sequence_1_20 6 points. Landmarks, velocities and biases from the re-seed change nothing.
4. **The yaw rate is almost free** ([#288](https://github.com/kornia/kornia-slam/issues/288)). Small changes to the tracks move the yaw drift by
   degrees, and the score with it. The pose graph and the solve already use edges from image
   revisits more than 30 s apart (26 on 3_17, 21 on 3_18, 17 on 4_11). They add 0.76 points to the
   mean of 10, and the drift remains: the revisits we find today do not fix it alone.
5. **The calibrated gyro bias walk is too loose, but a tighter one is not enough** ([#324](https://github.com/kornia/kornia-slam/issues/324)).
   - Against ground truth, the real bias drift over 300 s is 5–20x smaller than the calibration allows.
   - A walk of calibration / 10 with `relative_cost_tolerance: 1e-9` ([#400](https://github.com/kornia/kornia-slam/pull/400)) lifts Long from 41.90 to
     61.43 and the mean of 10 from 65.23 to 69.66 (sequence_1_19 held at its old score). It costs R_12_10cp 2.7
     points, R_13_15cp 2.5 and R_11_5cp 1.5. At the old tolerance the solve of 4_11 stopped early, and the mean
     was about 67.9.
   - The gyro has a real scale error of 0.1–0.3 %. Our solve finds it without ground truth, well on
     three of four sequences and only partly on 3_17. Correcting it does not raise the score, alone or
     with the tighter walk.
6. **Low light is not a sensor limit** ([#68](https://github.com/kornia/kornia-slam/issues/68)). Contrast, denoising, a higher keypoint cap and a
   shorter baseline do not close the gap for our SIFT front end, but other entries reach 85–90.
7. **Score noise is large.** The offline solve is deterministic, but removing a random 1 % of the
   keyframe pairs moves the score by 7–10 points on 3_18 and 4_11. Judge an arm on at least 3 such
   twins per sequence, not on one run.

## Next steps

The ranked tracks (T0–T6) and their exit lines are in [ROADMAP.md](ROADMAP.md). These are the
steps inside them, ordered by value per cost. Each step is an issue with a theory, a numeric
prediction and a pass line. Comment on the issue before you start, so work does not overlap.

Two mechanisms serve both LaMAria and EuRoC, so they come first:

- the patch tracker (EuRoC frontend; LaMAria raw fisheye and low light);
- lens-model window cameras (LaMAria rigs; EuRoC tracks in the image border).

**EuRoC milestones**

| milestone | exit line | main | experiment branch result (since deleted) |
|---|---|---|---|
| M1 | sum under fair Basalt's 1.198, timestamp-paced on 2 cores, no more late frames than Basalt, faster than Basalt | 1.386; faster than Basalt | 0.866 paced; drops 4–35 % of frames |
| M2 | every sequence at or under fair Basalt | 2 of 11 | 7 of 11 paced (9 with every frame) |
| M3 | every sequence at target (sum 0.599) | 0 of 11 | 1 of 11 |

- The frontend port reached M1's accuracy, measured on an experiment branch, since deleted; findings: kornia-ai-docs `kornia-slam/findings-2026-12-08` (a private repository). The normalised pattern kernel with a seed
  in every empty cell scores 0.826 on the sum of 11 and 0.614 on the sum of 10 (fair Basalt 1.198
  and 0.755), in three samples.
- It does not count. It is not on main, and it was not real time. Timestamp-paced on 2 cores, with the identical-output speed work so far
  (seeding per cell row, a pose table, patch tracks on 2 threads), the branch keeps the accuracy
  (sum 0.866, sum of 10 0.639) but drops 4–35 % of frames against Basalt's 0.1–0.4 %.
- M2, paced, misses MH_04 (1.01x), V1_01 (1.01x), V1_03 (1.06x) and V2_02 (1.14x).
- M3 has no measured path: ten sequences sit at 1.2x to 2.1x the target. Track density is
  flattening, so M3 needs another mechanism. Step 6 measures the floor first.

**EuRoC**

1. Rebuild the patch frontend from main, one opt-in knob per mechanism ([#299](https://github.com/kornia/kornia-slam/issues/299)): harness
   hooks, the normalised pattern kernel, a seed in every empty cell, the round trip. The deleted
   branch's numbers are the prediction.

   Exit: every-frame sum of 11 at 0.826 within the run-to-twin spread; defaults bit-identical.
2. Make it real time ([#254](https://github.com/kornia/kornia-slam/issues/254), [#303](https://github.com/kornia/kornia-slam/issues/303), [#308](https://github.com/kornia/kornia-slam/issues/308)).
   Measure first: frame time p50 and p99, CPU ms per frame and late frames for both systems,
   timestamp-paced on 2 cores, 4 sequences. Then, with identical output: seeding without the
   thread pool ([#313](https://github.com/kornia/kornia-slam/issues/313)), patch tracks on two flow workers ([#311](https://github.com/kornia/kornia-slam/issues/311)), the window's landmark
   blocks on two threads ([#312](https://github.com/kornia/kornia-slam/issues/312)), and a SIMD sample loop ([#308](https://github.com/kornia/kornia-slam/issues/308)).

   Exit: trajectories identical to the unoptimised knobs when every frame is fed (`PACE=app`);
   p50 frame time and CPU ms per frame under Basalt's on the 4 sequences, timestamp-paced.
   If the identical-output work stays slower than Basalt: a seeding ceiling from the frame
   budget ([#316](https://github.com/kornia/kornia-slam/issues/316)).
3. M1 gate, then promotion ([#226](https://github.com/kornia/kornia-slam/issues/226)): all 11 sequences, timestamp-paced, median of 3; then the
   shipped VIO preset (maintainer decision).

   Exit: sum under 1.198, sum of 10 under 0.755, no more late frames than Basalt, 0 resets; M1 on
   main and the table above updated.
4. Where the early-flight error enters. On MH_01 and MH_02 the trajectory takes a 0.06 to 0.10 m
   step 5 to 20 s after take-off. Measurement first ([#314](https://github.com/kornia/kornia-slam/issues/314)), then one fix card.

   Exit: the step under 0.03 m on both, in three samples.
5. M2: close the sequences still over fair Basalt. Still over fair Basalt: V1_01 (1.01x) and
   V2_02 (1.05x).
   - where the V1_01 error enters, at 60-70 s and 120-130 s ([#315](https://github.com/kornia/kornia-slam/issues/315)), measurement only;
   - where the error enters on MH_03, MH_04 and MH_05, drift or events
     ([#285](https://github.com/kornia/kornia-slam/issues/285), re-scoped to the VIO preset);
   - midpoint IMU interpolation
     ([#248](https://github.com/kornia/kornia-slam/issues/248)), the one open contributor item
     that acts on the VIO pipeline;
   - tracks in the image border that rectification crops (15–18 % of Basalt's tracks), after
     the lens-model window
     ([#290](https://github.com/kornia/kornia-slam/issues/290), first PR).

   Exit: 11 of 11 at or under fair Basalt, in run and twin.
6. M3 gate: the floor of our window on noise-free tracks ([#304](https://github.com/kornia/kornia-slam/issues/304)), measurement only.

   Exit: one number per sequence against its target. At or under target: track precision is the
   path, so the frontend work continues. Over target: the frontend cannot reach M3 alone, and
   the maintainers choose between a new mechanism and a restated target (open decisions).
7. SLAM task. These items act on `pipeline: OrbSlam`. They move the SLAM column, not the goal.
   - real time without losing V1_03
     ([#259](https://github.com/kornia/kornia-slam/issues/259),
     [#257](https://github.com/kornia/kornia-slam/issues/257));
   - match search after a frame gap ([#251](https://github.com/kornia/kornia-slam/issues/251));
   - velocity write-back bound ([#250](https://github.com/kornia/kornia-slam/issues/250));
   - stereo depth noise ([#249](https://github.com/kornia/kornia-slam/issues/249));
   - PGO cost in f64 ([#166](https://github.com/kornia/kornia-slam/issues/166)), also needed by
     the LaMAria pose-graph seed.

**LaMAria milestones**

The board ranks by the mean of five challenge means. Our local sequences by challenge, arm FE:
Short 86.04 (1_19, 1_20), Long 78.47 (3_17, 3_18), Low light 75.78 (4_10, 4_11), Moving platform
74.06 (5_11 only), Medium not measured. Low light is the largest gap. The goal is L6.

| milestone | exit line | today |
|---|---|---|
| L1 | hard sequences out of the wrong basin, offline chain: local mean ≥ 68.5 | 79.62; 79.15 on the nine re-run (sequence_1_19 has no seed and keeps its old score) |
| L2 | the same scores from one process, no Python: each challenge within 3 of L1 | not on-device |
| L3 | first test-set submission, Short challenge, accepted by the evaluator | none |
| L4 | finalisation within 10 % of the recording on 2 cores, 10 of 10 | 0 of 10 |
| L5 | top 3: mean of the five challenges above third place (81.8 on 2026-12-25; 80.1 on 2026-12-16) | |
| L6 | #1: mean of the five challenges above the top entry (84.1 on 2026-12-25; 81.5 on 2026-12-16) | |

**LaMAria**

1. L1 is reached on the offline chain ([#400](https://github.com/kornia/kornia-slam/pull/400), [#412](https://github.com/kornia/kornia-slam/pull/412), [#413](https://github.com/kornia/kornia-slam/pull/413), [#425](https://github.com/kornia/kornia-slam/pull/425)), and so are the next lines of T3, Long ≥ 65 and Low
   light ≥ 60. sequence_1_20 is 1.9 points lower than before. Next on accuracy:
   - low light ([#68](https://github.com/kornia/kornia-slam/issues/68), [#396](https://github.com/kornia/kornia-slam/issues/396)): longer tracks on 4_10 and 4_11;
   - R_12_10cp, which stays between 71 and 74 with every setting tried.
2. Score by board challenge ([#305](https://github.com/kornia/kornia-slam/issues/305)): add 2_11, 2_12 and 5_12 to the local set.

   Exit: two local sequences per challenge, and the challenge means in the table.
3. One-command reproduction, stage 1
   ([#286](https://github.com/kornia/kornia-slam/issues/286)).

   Exit: R_11_5cp at 93.06 ± 0.5 on a second checkout. This opens the LaMAria items to
   contributors.
4. A tracker that never resets on raw fisheye rigs
   ([#290](https://github.com/kornia/kornia-slam/issues/290)). Its PRs follow EuRoC step 3,
   because they change the same files:
   1. general-rig VIO with lens-model window cameras, bit-identical on `cameras: Stereo`;
   2. never restart: IMU-only frames, plus the rest-aware start
      ([#300](https://github.com/kornia/kornia-slam/issues/300)): zero velocity while IMU and
      images agree the rig is still. Fix the detector first: vote against the previous frame,
      and pin a state only after its IMU chunk is judged still. V2_03 no longer needs it (0.18
      to 0.25 without it);
   3. raw fisheye with the patch kernel of EuRoC step 1, after a diagnosis of R_11 240–477 s.

   Exit: one segment and a pose for every image on the 9 local sequences without a moving
   platform; seed CP on R_11 ≥ 61; frontend ≤ 20 ms on one core; EuRoC rows unchanged.
5. The refiner as a background thread
   ([#291](https://github.com/kornia/kornia-slam/issues/291)), in two parts:
   1. worker and schedule on replayed keyframe packets. This part is not blocked. Exit: refined
      CP within 2 of the offline solve on R_11_5cp and sequence_1_19, and the tracker's p95
      moves ≤ 2 ms.
   2. its inputs in Rust: keyframe tracks ([#306](https://github.com/kornia/kornia-slam/issues/306)), then revisit search and the
      pose-graph seed ([#307](https://github.com/kornia/kornia-slam/issues/307)). Exit: each within 2 CP of its Python part on the same
      seed.
6. L2 gate: the whole local set from one process, with no Python and no seed file.

   Exit: each challenge mean within 3 of the offline chain.
7. A first test-set submission: the Short challenge
   ([#78](https://github.com/kornia/kornia-slam/issues/78)), at L2. Checks before sending: pose
   stamps within 1 ms of the image stamps, every sequence of the challenge, throughput stated.

   Exit: accepted, with the test score beside the local Short mean. Another challenge follows
   when its local mean is within 5 of the board's third place.
8. Finalisation within 10 % of the recording on 2 cores
   ([#287](https://github.com/kornia/kornia-slam/issues/287)): measure on an idle machine, then
   move solve work into the recording.

   Exit: L4.
9. Constrain the flat yaw-rate mode, remaining arms
   ([#288](https://github.com/kornia/kornia-slam/issues/288)), if step 1 does not pass.

   Exit: sequence_1_20 ≥ 90 with a converged solve, controls within 2.
10. Later: the moving-platform case.

**Who can take what**

From the track table in [ROADMAP.md](ROADMAP.md). The data tier says what you need to download.
Open items carry `help wanted` and have no assignee ([search](https://github.com/kornia/kornia-slam/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee)); the others are reserved
or taken.

| track | `data:none` | `data:euroc` | `data:lamaria` |
|---|---|---|---|
| T0 Open the work | | [#301](https://github.com/kornia/kornia-slam/issues/301) (agent-ready), [#292](https://github.com/kornia/kornia-slam/issues/292) (agent-ready), [#302](https://github.com/kornia/kornia-slam/issues/302), [#328](https://github.com/kornia/kornia-slam/issues/328) | [#286](https://github.com/kornia/kornia-slam/issues/286), [#305](https://github.com/kornia/kornia-slam/issues/305), [#327](https://github.com/kornia/kornia-slam/issues/327) |
| T1 Shared frontend | [#303](https://github.com/kornia/kornia-slam/issues/303) (agent-ready), [#308](https://github.com/kornia/kornia-slam/issues/308) (agent-ready, after [#299](https://github.com/kornia/kornia-slam/issues/299)) | [#299](https://github.com/kornia/kornia-slam/issues/299), [#311](https://github.com/kornia/kornia-slam/issues/311), [#312](https://github.com/kornia/kornia-slam/issues/312), [#313](https://github.com/kornia/kornia-slam/issues/313), [#316](https://github.com/kornia/kornia-slam/issues/316), [#304](https://github.com/kornia/kornia-slam/issues/304) | |
| T2 Never-reset rig VIO | | [#248](https://github.com/kornia/kornia-slam/issues/248) (agent-ready), [#300](https://github.com/kornia/kornia-slam/issues/300) | [#290](https://github.com/kornia/kornia-slam/issues/290), [#325](https://github.com/kornia/kornia-slam/issues/325), [#214](https://github.com/kornia/kornia-slam/issues/214) |
| T3 Refiner accuracy | | | [#289](https://github.com/kornia/kornia-slam/issues/289), [#288](https://github.com/kornia/kornia-slam/issues/288), [#322](https://github.com/kornia/kornia-slam/issues/322), [#323](https://github.com/kornia/kornia-slam/issues/323), [#324](https://github.com/kornia/kornia-slam/issues/324), [#249](https://github.com/kornia/kornia-slam/issues/249), [#68](https://github.com/kornia/kornia-slam/issues/68) |
| T4 Refiner on-device | [#166](https://github.com/kornia/kornia-slam/issues/166) | | [#306](https://github.com/kornia/kornia-slam/issues/306), [#307](https://github.com/kornia/kornia-slam/issues/307), [#291](https://github.com/kornia/kornia-slam/issues/291), [#287](https://github.com/kornia/kornia-slam/issues/287) |
| T5 Submission | | | [#305](https://github.com/kornia/kornia-slam/issues/305), [#78](https://github.com/kornia/kornia-slam/issues/78), [#326](https://github.com/kornia/kornia-slam/issues/326) |
| T6 Docs and API | [#336](https://github.com/kornia/kornia-slam/issues/336), [#333](https://github.com/kornia/kornia-slam/issues/333), [#334](https://github.com/kornia/kornia-slam/issues/334), [#335](https://github.com/kornia/kornia-slam/issues/335) | [#330](https://github.com/kornia/kornia-slam/issues/330) | |

- EuRoC M2 measurements, after T1: [#285](https://github.com/kornia/kornia-slam/issues/285) (agent-ready), [#314](https://github.com/kornia/kornia-slam/issues/314), [#315](https://github.com/kornia/kornia-slam/issues/315).
- `data:lamaria` items need the LaMAria download and the evaluator setup. Until [#286](https://github.com/kornia/kornia-slam/issues/286) and
  [#327](https://github.com/kornia/kornia-slam/issues/327) land, maintainers run them.
- After EuRoC step 3: the patch kernel upstream in kornia-rs.
- `pipeline: OrbSlam` items are `lane:slam` (ROADMAP.md, SLAM items): off the goal path, lower
  review priority.

## Open decisions (maintainers)

Decided on 2026-12-08 (ROADMAP.md, Decisions): the goal is #1 on LaMAria; fair Basalt is the EuRoC
reference; there is no SLAM task goal for now, and `pipeline: OrbSlam` work is `lane:slam`.

1. **IMU noise per platform.** Calibrate noise values once per platform, or keep datasheet
   values only? If we calibrate, fair Basalt gets the same values and the target moves.
2. **EuRoC M3.** After the floor measurement (EuRoC step 6): keep 0.5x fair Basalt on all 11, or
   restate it?
3. **VIO boundary.** Is re-observing old landmarks from a local map, with no loop detection and no
   pose graph, inside the VIO task?
4. **Speed line.** Proposed: timestamp-paced on 2 cores, no more late frames than Basalt, and
   both p50 frame time and CPU ms per frame under Basalt's; each stage may use both cores.
5. **First LaMAria submission.** Short challenge only at L2, before the 10 % finalisation budget
   is met? Is an earlier format-check submission from the offline chain allowed?
6. **Cores for LaMAria L2 and L3.** One core for the pose plus one for the refiner, or more while
   accuracy is being proven? The rule caps recording at 4 cores.
7. **Promotion.** The shipped VIO preset after M1, and the patch kernel upstream in kornia-rs.
8. **CI.** Allow `pull_request_target` in Actions settings, so the issue-assignment gate can
   run.
9. **Dense seeding as the base.** On the deleted experiment branch it was worse than the sparse
   kernel on MH_02 and V1_01 and better on 7 sequences; accept it as the base of the [#299](https://github.com/kornia/kornia-slam/issues/299) rebuild?
10. **`wide` for the SIMD patch loop.** Already in the build through kornia-imgproc; proposed: put
    the kernel in kornia-imgproc and reuse its lanes.

## Measuring a change

1. State the theory and a numeric prediction on the issue (ROADMAP, "How we work").
2. Run the base and your branch with the same command and machine load; report medians.
3. A deterministic pipeline is judged with a perturbed twin (accelerometer noise x1.01). A gain
   inside the run-to-twin spread is not evidence.
4. Paste the rows you moved into the PR, with the commands used.
