# Results

Where kornia-slam stands on its two benchmarks. A PR that changes accuracy or speed compares
against these rows and, once merged, updates them. Direction and goals: [ROADMAP.md](ROADMAP.md).

Last update: 2026-12-06, main at `e91848f`.

## EuRoC (goal: causal ATE at half of Basalt's on all 11 sequences, faster than Basalt)

SE(3) ATE RMSE in metres, median of 3 paced runs on 2 cores, `configs/euroc-stereo-imu-loop.ron`,
scored with `scripts/eval/score.py`. Wall / data is the median wall time over the sequence length.

| sequence | Basalt | target | main | main / Basalt |
|---|---:|---:|---:|---:|
| MH_01_easy | 0.067 | 0.034 | 0.054 | 0.81 |
| MH_02_easy | 0.048 | 0.024 | 0.035 | 0.74 |
| MH_03_medium | 0.062 | 0.031 | 0.037 | 0.59 |
| MH_04_difficult | 0.114 | 0.057 | 0.281 | 2.47 |
| MH_05_difficult | 0.144 | 0.072 | 0.076 | 0.53 |
| V1_01_easy | 0.043 | 0.022 | 0.052 | 1.22 |
| V1_02_medium | 0.045 | 0.023 | 0.043 | 0.94 |
| V1_03_difficult | 0.053 | 0.027 | 0.132 | 2.48 |
| V2_01_easy | 0.039 | 0.020 | 0.045 | 1.15 |
| V2_02_medium | 0.049 | 0.025 | 0.087 | 1.78 |
| V2_03_difficult | 0.230 | 0.115 | 0.563 | 2.45 |
| **sum** | **0.894** | **0.447** | **1.404** | |

- Sequences at the target: 0 of 11. Under Basalt: 5 of 11.
- Speed: 2.35x real time (wall / data), so not yet causal at sensor rate on 2 cores.
- The largest gaps are MH_04, V1_03 and V2_03. Open issues for them: #251 (match search after a
  frame gap), #250 (velocity written back by local BA), #259 (async keyframe pose); diagnosis in #285.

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
