# Results

Where kornia-slam stands on its two benchmarks. A PR that changes accuracy or speed compares
against these rows and, once merged, updates them. Direction and goals: [ROADMAP.md](ROADMAP.md).

Last update: 2026-12-06, main at `62989ed`.

## EuRoC (goal: causal ATE at half of Basalt's on all 11 sequences, faster than Basalt)

SE(3) ATE RMSE in metres, median of 3 paced runs on 2 cores, scored with `scripts/eval/score.py`.
VIO is `configs/euroc-stereo-imu-vio.ron` (`pipeline: Vio`, no loop closing), compared with Basalt's
VIO. SLAM is `configs/euroc-stereo-imu-loop.ron` (`pipeline: OrbSlam` with loop closing).

| sequence | Basalt | target | VIO | VIO / Basalt | SLAM |
|---|---:|---:|---:|---:|---:|
| MH_01_easy | 0.067 | 0.034 | 0.061 | 0.91 | 0.054 |
| MH_02_easy | 0.048 | 0.024 | 0.077 | 1.59 | 0.035 |
| MH_03_medium | 0.062 | 0.031 | 0.113 | 1.82 | 0.037 |
| MH_04_difficult | 0.114 | 0.057 | 0.128 | 1.12 | 0.281 |
| MH_05_difficult | 0.144 | 0.072 | 0.222 | 1.54 | 0.076 |
| V1_01_easy | 0.043 | 0.022 | 0.060 | 1.40 | 0.052 |
| V1_02_medium | 0.045 | 0.023 | 0.084 | 1.86 | 0.043 |
| V1_03_difficult | 0.053 | 0.027 | 0.101 | 1.91 | 0.132 |
| V2_01_easy | 0.039 | 0.020 | 0.051 | 1.31 | 0.045 |
| V2_02_medium | 0.049 | 0.025 | 0.081 | 1.65 | 0.087 |
| V2_03_difficult | 0.230 | 0.115 | 0.378 | 1.65 | 0.563 |
| **sum** | **0.894** | **0.447** | **1.355** | | **1.404** |

- VIO carries the goal (rule fixed in #284): lower sum, 0 resets in 33 runs, 0.89x real time
  (wall over data), identical results across runs. SLAM runs at 2.35x real time.
- Sequences at the target: 0 of 11. VIO under Basalt: 1 of 11 (MH_01).
- Largest VIO gaps to Basalt: V2_03, MH_05, MH_03, V1_03. SLAM is better on MH_02, MH_03, MH_05
  and V1_02, where loop closing helps; VIO is better on MH_04, V1_03 and V2_03.

Reproduce: `scripts/eval/README.md` with `PACE=app RUNS=3 CPUS=0,1`.

## LaMAria (goal: top 3 with the refined on-device trajectory, #78)

CP score from the official evaluator, on the training and validation sequences with local
ground truth. The board's top mean is 81.1 (test set; not directly comparable).

The trajectory comes from the offline global VI-BA (`offline-ba`) on a session built by
`session-build`, densified to every frame by `densify`, and scored by `scripts/lamaria/check.sh`.
The reference is the LaMAria baseline bundle adjustment (`ba.py`) on the same inputs.

| sequence | VI-BA, 300 iterations, default floor | VI-BA, 1000 iterations, `lambda_min: 1e-16` | reference `ba.py` |
|---|---:|---:|---:|
| R_11_5cp | 88.60 | 88.99 | 88.90 |
| sequence_1_20 | 91.99 | 86.11 | 87.10 |
| R_13_15cp | 49.09 | 78.31 | 81.50 |
| R_12_10cp | 37.27 | 74.17 | 63.70 |
| sequence_1_19 | 75.92 | 83.93 | 79.50 |
| sequence_5_11 | 63.28 | 70.70 | 77.10 |
| sequence_3_17 | 12.62 | 34.19 | 52.70 |
| sequence_3_18 | 20.99 | 50.57 | 32.10 |
| sequence_4_10 | 33.71 | 44.62 | 31.50 |
| sequence_4_11 | 25.75 | 33.06 | 9.90 |
| **mean** | **49.92** | **64.47** | **60.40** |

- Both changes matter. The 1000-iteration cap alone: R_13 49.1 to 73.7, R_12 37.3 to 56.0.
  `offline_ba.lambda_min: 1e-16` (#280) on top: R_13 78.3, R_12 74.2. The default damping floor
  held the solver on a low-curvature mode while every step was still accepted.
- sequence_1_20 drops 5.9: with the lower floor the solver converges further (lower final cost)
  along a constant yaw-rate mode that no loop constrains. The higher default score there came
  from an unconverged iterate.
- Revisit edges as relative-pose factors (not on main yet) add +0.76 mean (65.23).
- Hard sequences: 3_17, 3_18, 4_10, 4_11 stay under 51.
- One-command reproduction from raw data is still open (#286); the chain above runs today with
  local seeds and tracks.

## Measuring a change

1. State the theory and a numeric prediction on the issue (ROADMAP, "How we work").
2. Run the base and your branch with the same command and machine load; report medians.
3. Paste the rows you moved into the PR, with the commands used.
