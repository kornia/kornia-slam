# Roadmap

This roadmap sets a direction, not a commitment. It holds the goal, the ranked VIO task, and how
we work. Per-item status lives in GitHub issue labels, not here. The tracking issue for the VIO
task is [#331](https://github.com/kornia/kornia-slam/issues/331).

**Work queues:** [open for agents](https://github.com/kornia/kornia-slam/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+label%3Aagent-ready+no%3Aassignee+-is%3Ablocked) · [open for contributors](https://github.com/kornia/kornia-slam/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee) · [good first issue](https://github.com/kornia/kornia-slam/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee) · [blocked](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+is%3Ablocked) · [in progress](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Astatus%3Ain-progress) · [needs dataset runs](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Astatus%3Aneeds-data)

**By data you need:** [no data](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Adata%3Anone) · [EuRoC](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Adata%3Aeuroc) · [LaMAria](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Adata%3Alamaria)

- How to pick up and land work: [CONTRIBUTING.md](CONTRIBUTING.md).
- Where we stand, what we learned, scores: [STATUS.md](STATUS.md).
- How the code is built, block by block: [ARCHITECTURE.md](ARCHITECTURE.md).

## Goal

**#1 on the [LaMAria leaderboard](https://www.lamaria.ethz.ch/leaderboard) by category mean,
with the refined on-device trajectory:** a real-time pose from our tracker, refined by a
background global visual-inertial BA in the same process, with a pose for every image.

- The board has no mean column. We rank by the mean of the five challenge scores. The top mean was
  81.5 on 2026-12-16. On 2026-12-25 it is 84.1 (DCA-SLAM), computed from the board.
- Top 3 is an intermediate milestone (L5). Third place on 2026-12-25: 81.8 (slopvib+RGB+bridge). It was 80.1 on
  2026-12-16.
- **EuRoC** is the regression gate and the proving ground for mechanisms that LaMAria shares.
  Milestone M1 (fair Basalt's sum, real time) is on the critical path, because the patch frontend
  is shared. M2 and M3 (every sequence at fair Basalt, then at half of it) stay as goals but rank
  behind every LaMAria step.

### The gap, by challenge

Local scores are on training and validation sequences with local ground truth. The board scores
the test set. The two are not directly comparable.

| challenge | local sequences | local CP (VI-BA, arm FE) | board best per challenge | board top entry by mean (DCA-SLAM) | local minus board best |
|---|---|---:|---:|---:|---:|
| Short | sequence_1_19, sequence_1_20 | 86.04 | 94.1 (CalibNeuralSLAM) | 91.1 | −8.1 |
| Medium | none yet ([#305](https://github.com/kornia/kornia-slam/issues/305)) | not measured | 86.8 (CalibNeuralSLAM) | 83.2 | — |
| Long | sequence_3_17, sequence_3_18 | 78.47 | 86.3 (DCA-SLAM) | 86.3 | −7.8 |
| Low light | sequence_4_10, sequence_4_11 | 75.78 | 90.5 (Ariadne-S) | 89.7 | −14.7 |
| Moving platform | sequence_5_11 only | 74.06 | 71.6 (slopvib+RGB+bridge) | 70.1 | +2.5 |
| **mean** | | not complete | | **84.1** | |

- Board numbers read on 2026-12-25. The best per challenge comes from different entries.
- Arm FE is the VI-BA on main with revisit edges (local mean 79.62 on 10 sequences, STATUS.md). On 2026-12-16 the
  local challenge means were Short 86.98, Long 61.43, Low light 47.38 and Moving platform 70.46 (mean 69.66).
- **Low light is the largest gap, then Short and Long.** Medium is not measured. The scored chain still uses Python
  seeds and tracks, so it is not on-device yet.
- Why we are behind, ranked: [STATUS.md](STATUS.md), "What separates us from the leaders". In
  short: low light, correct matches over time, raw fisheye input, then the starting trajectory.

![LaMAria by challenge: local score against the board's best entry](docs/img/status/challenges.png)

## Code freeze (2026-12-08)

- No `.rs`, config or script change reaches `main` until the maintainers start the next step from
  this roadmap. Docs, issues, labels and milestones still change.
- Unmerged experiment code was deleted, not merged. Its findings (logs, numbers, diagnoses) are
  saved in kornia-ai-docs, `kornia-slam/findings-2026-12-08` (a private repository). Each
  mechanism is an issue below, to be rebuilt from `main`, with the saved numbers as its
  prediction.

## Decisions (2026-12-08)

These are the defaults the roadmap uses. A maintainer can change them on the tracking issue.

- **Goal:** #1 on LaMAria by category mean, with the refined on-device trajectory. Top 3 is L5.
- **EuRoC role:** regression gate and proving ground. M1 stays on the critical path. M2 and M3
  rank behind every LaMAria step. Fair Basalt is the EuRoC reference.
- **OrbSlam (SLAM column) items:** kept open under `lane:slam`, off the goal path, reviewed at
  lower priority. Nothing a contributor already holds is closed. Since 2026-12-25 no new OrbSlam
  feature starts (next section).
- **Rules:** see [Rules](#rules).

## One motion estimator (2026-12-25)

**One estimator takes whichever sensors the robot has: cameras, IMU, wheels, lidar or a depth camera.
Every sensor is optional, the IMU too.** It is the `pipeline: Vio` window, made general. The plan, with a
pass line for each step, is [#426](https://github.com/kornia/kornia-slam/issues/426) (track T7).

- Each sensor counts once. If one fails, the others carry the position on.
- `pipeline: OrbSlam` is removed at the end, after everything that only it has today has a new home or is
  dropped by a written decision.
- Kept from `OrbSlam`: loops found by camera, and finding the position again after a loss. Both read what a
  keyframe holds: its own points and descriptors.
- Dropped with `OrbSlam`: the persistent map of points. The pose graph remembers the places.
- The shared pose graph stays behind the estimator and closes the loops.

![One motion estimator with optional sensors: what works today, what only OrbSlam has, what is missing](docs/img/status/one-estimator.png)

## VIO task: the tracks

Eight tracks. T0 to T6 are ranked by points per cost; T7 is a decision on the design. Each track is one
milestone with an exit line. Each
issue states its data tier, check command, numeric pass line, what blocks it, and its size.

| track | what | issues | exit line |
|---|---|---|---|
| **T0 Open the work** | reproduction, runners, eval scripts, setup guide | [#286](https://github.com/kornia/kornia-slam/issues/286), [#302](https://github.com/kornia/kornia-slam/issues/302), [#301](https://github.com/kornia/kornia-slam/issues/301), [#292](https://github.com/kornia/kornia-slam/issues/292), [#305](https://github.com/kornia/kornia-slam/issues/305), [#327](https://github.com/kornia/kornia-slam/issues/327), [#328](https://github.com/kornia/kornia-slam/issues/328), [PR #281](https://github.com/kornia/kornia-slam/pull/281), [PR #229](https://github.com/kornia/kornia-slam/pull/229) | a second checkout reproduces R_11_5cp at 93.06 ± 0.5 and the EuRoC VIO row |
| **T1 Shared frontend** | the patch tracker and its speed | [#299](https://github.com/kornia/kornia-slam/issues/299), [#303](https://github.com/kornia/kornia-slam/issues/303), [#308](https://github.com/kornia/kornia-slam/issues/308), [#311](https://github.com/kornia/kornia-slam/issues/311), [#312](https://github.com/kornia/kornia-slam/issues/312), [#313](https://github.com/kornia/kornia-slam/issues/313), [#316](https://github.com/kornia/kornia-slam/issues/316), [#304](https://github.com/kornia/kornia-slam/issues/304) | EuRoC M1: sum under 1.198 timestamp-paced on 2 cores, no more late frames than Basalt |
| **T2 Never-reset rig VIO** | raw fisheye, lens-model window cameras, rest start | [#290](https://github.com/kornia/kornia-slam/issues/290), [#325](https://github.com/kornia/kornia-slam/issues/325), [#300](https://github.com/kornia/kornia-slam/issues/300), [#214](https://github.com/kornia/kornia-slam/issues/214), [#248](https://github.com/kornia/kornia-slam/issues/248) | one segment on the 9 local sequences without a moving platform; seed CP on R_11_5cp ≥ 61; frontend ≤ 20 ms on one core |
| **T3 Refiner accuracy** | Long and Low light: raw fisheye input, start basin, yaw-rate mode, gyro model, dark images | [#289](https://github.com/kornia/kornia-slam/issues/289), [#288](https://github.com/kornia/kornia-slam/issues/288), [#322](https://github.com/kornia/kornia-slam/issues/322), [#323](https://github.com/kornia/kornia-slam/issues/323), [#324](https://github.com/kornia/kornia-slam/issues/324), [#249](https://github.com/kornia/kornia-slam/issues/249), [#68](https://github.com/kornia/kornia-slam/issues/68), [#394](https://github.com/kornia/kornia-slam/issues/394) | L1: local mean ≥ 68.5 with sequence_1_20 and R_11_5cp within 2 of today; then Long ≥ 65 and Low light ≥ 60. Reached on the offline chain on 2026-12-25 |
| **T4 Refiner on-device** | Rust tracks, Rust revisits and pose graph, background thread, time budget | [#306](https://github.com/kornia/kornia-slam/issues/306), [#307](https://github.com/kornia/kornia-slam/issues/307), [#166](https://github.com/kornia/kornia-slam/issues/166), [#291](https://github.com/kornia/kornia-slam/issues/291), [#287](https://github.com/kornia/kornia-slam/issues/287), [kornia-rs #1588](https://github.com/kornia/kornia-rs/issues/1588) | L2: the same scores from one process, no Python; L4: finalisation ≤ 10 % of the recording on 2 cores |
| **T5 Submission** | per-challenge scoring, Moving platform, uploads | [#305](https://github.com/kornia/kornia-slam/issues/305), [#78](https://github.com/kornia/kornia-slam/issues/78), [#326](https://github.com/kornia/kornia-slam/issues/326) | L3: first Short submission; L5: top 3; L6: #1 |
| **T6 Docs and API** | architecture, API docs, Python API | [ARCHITECTURE.md](ARCHITECTURE.md), [#336](https://github.com/kornia/kornia-slam/issues/336), [#333](https://github.com/kornia/kornia-slam/issues/333), [#334](https://github.com/kornia/kornia-slam/issues/334), [#335](https://github.com/kornia/kornia-slam/issues/335), [#330](https://github.com/kornia/kornia-slam/issues/330) | ARCHITECTURE.md on `main`; `cargo doc` clean with `missing_docs`; `pip install kornia-slam` runs EuRoC VIO from Python |
| **T7 One estimator** | IMU optional in the window, wheels and lidar in the window, camera loops in the shared graph, `OrbSlam` removed | [#426](https://github.com/kornia/kornia-slam/issues/426), [#186](https://github.com/kornia/kornia-slam/issues/186), [#196](https://github.com/kornia/kornia-slam/issues/196), [#424](https://github.com/kornia/kornia-slam/issues/424) | every sensor set in [#426](https://github.com/kornia/kornia-slam/issues/426) runs in one estimator, or a written decision says why not; it finds its position again after a loss; `OrbSlam` is removed |

Each track's code is listed in [ARCHITECTURE.md](ARCHITECTURE.md), "Where each roadmap track
touches the code".

### Milestones

| milestone | exit line |
|---|---|
| M1 | EuRoC sum under fair Basalt's 1.198, timestamp-paced on 2 cores, no more late frames than Basalt, faster than Basalt |
| L1 | hard sequences out of the wrong basin, offline chain: local mean ≥ 68.5 |
| L2 | the same scores from one process, no Python: each challenge within 3 of L1 |
| L3 | first test-set submission, Short challenge, accepted by the evaluator |
| L4 | finalisation within 10 % of the recording on 2 cores, 10 of 10 sequences |
| L5 | top 3: category mean above third place (81.8 on 2026-12-25) |
| L6 | #1: category mean above the top entry (84.1 on 2026-12-25) |

### Order

```mermaid
flowchart LR
    T0["T0 Open the work"] --> T1["T1 Shared frontend"]
    T0 --> T3["T3 Refiner accuracy"]
    T1 --> T2["T2 Never-reset rig VIO"]
    T3 --> T2
    T2 --> T4["T4 Refiner on-device"]
    T4 --> T5["T5 Submission"]
    T0 -.-> T6a["T6 Architecture and API docs"]
    T2 -.-> T6b["T6 Python API"]
    T0 -.-> T7a["T7 Window without an IMU"]
    T7a -.-> T7b["T7 Wheels, lidar, loops"]
    T2 -.-> T7b
```

- Critical path: T0, then T1 and T3 in parallel, then T2, T4 and T5.
- T3 runs on the offline chain now. It does not wait for T2 or T4.
- T6's architecture and API docs land with T0: a new contributor reads them first. The Python API
  follows once the `pipeline: Vio` API is stable, after T2.
- T7 does not block the goal. Two of its steps, raw-lens cameras and no restarts, are T2 itself. Its first
  step, a window without an IMU, needs nothing from T2. Wheels, lidar and loops follow T2.

## Take a task

Pick by the data you have. The check command and the pass line are on each issue. Open items
carry `help wanted` and have no assignee ([search](https://github.com/kornia/kornia-slam/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee)); the others are reserved or taken.

| data tier | what you need | check | issues (track) |
|---|---|---|---|
| `data:none` | the Rust toolchain only: unit and synthetic tests | `cargo test --workspace` (CONTRIBUTING.md, Local gate) | [#303](https://github.com/kornia/kornia-slam/issues/303) (T1), [#308](https://github.com/kornia/kornia-slam/issues/308) (T1), [#166](https://github.com/kornia/kornia-slam/issues/166) (T4), [#336](https://github.com/kornia/kornia-slam/issues/336), [#333](https://github.com/kornia/kornia-slam/issues/333), [#334](https://github.com/kornia/kornia-slam/issues/334), [#335](https://github.com/kornia/kornia-slam/issues/335) (T6), [#318](https://github.com/kornia/kornia-slam/issues/318), [#279](https://github.com/kornia/kornia-slam/issues/279) |
| `data:euroc` | the public EuRoC download | [scripts/eval/README.md](scripts/eval/README.md) | [#301](https://github.com/kornia/kornia-slam/issues/301), [#292](https://github.com/kornia/kornia-slam/issues/292), [#302](https://github.com/kornia/kornia-slam/issues/302), [#328](https://github.com/kornia/kornia-slam/issues/328) (T0); [#299](https://github.com/kornia/kornia-slam/issues/299), [#311](https://github.com/kornia/kornia-slam/issues/311), [#312](https://github.com/kornia/kornia-slam/issues/312), [#313](https://github.com/kornia/kornia-slam/issues/313), [#316](https://github.com/kornia/kornia-slam/issues/316), [#304](https://github.com/kornia/kornia-slam/issues/304) (T1); [#248](https://github.com/kornia/kornia-slam/issues/248), [#300](https://github.com/kornia/kornia-slam/issues/300) (T2); [#330](https://github.com/kornia/kornia-slam/issues/330) (T6) |
| `data:lamaria` | the LaMAria download and the evaluator setup ([#327](https://github.com/kornia/kornia-slam/issues/327), [#286](https://github.com/kornia/kornia-slam/issues/286)) | `scripts/lamaria/check.sh <seq> [window]` | [#286](https://github.com/kornia/kornia-slam/issues/286), [#305](https://github.com/kornia/kornia-slam/issues/305), [#327](https://github.com/kornia/kornia-slam/issues/327) (T0); [#290](https://github.com/kornia/kornia-slam/issues/290), [#325](https://github.com/kornia/kornia-slam/issues/325), [#214](https://github.com/kornia/kornia-slam/issues/214) (T2); [#289](https://github.com/kornia/kornia-slam/issues/289), [#288](https://github.com/kornia/kornia-slam/issues/288), [#322](https://github.com/kornia/kornia-slam/issues/322), [#323](https://github.com/kornia/kornia-slam/issues/323), [#324](https://github.com/kornia/kornia-slam/issues/324), [#249](https://github.com/kornia/kornia-slam/issues/249), [#68](https://github.com/kornia/kornia-slam/issues/68) (T3); [#306](https://github.com/kornia/kornia-slam/issues/306), [#307](https://github.com/kornia/kornia-slam/issues/307), [#291](https://github.com/kornia/kornia-slam/issues/291), [#287](https://github.com/kornia/kornia-slam/issues/287) (T4); [#78](https://github.com/kornia/kornia-slam/issues/78), [#326](https://github.com/kornia/kornia-slam/issues/326) (T5) |

- Comment on the issue before you start, so work does not overlap (CONTRIBUTING.md, Ask to be
  assigned).
- EuRoC M2 measurements, after T1: [#285](https://github.com/kornia/kornia-slam/issues/285), [#314](https://github.com/kornia/kornia-slam/issues/314), [#315](https://github.com/kornia/kornia-slam/issues/315).

## Rules

- No GPS.
- No joint solve over several sequences.
- No learned features.
- Calibration per recording.
- At most 4 cores while recording.

## How we work

- **Theory first.** Before any SLAM behaviour change, write the theory and a numeric
  prediction in the issue. A better number without a reason is not a fix.
- **Opt-in knobs.** New behaviour ships behind a config knob that defaults to the old
  behaviour. Defaults stay bit-identical.
- **Promotion via [#226](https://github.com/kornia/kornia-slam/issues/226).** A knob is promoted into a shipped config, or deleted, only after
  dataset runs tracked there.
- **Scoreboard.** A PR that changes accuracy or speed reports the [STATUS.md](STATUS.md)
  rows it moves, base against branch, with the commands used. A merged change updates them.
- **General purpose.** A new rig or dataset needs only its sensor model (calibration, IMU
  noise, frame rate). Thresholds come from the sensor model, not from per-dataset tuning.
- **Like for like.** VIO is compared with VIO, and SLAM with SLAM. A reference system gets the
  same sensor model, cores and pacing as ours.
- **Noise floor first.** A comparison states its run-to-run spread. A deterministic pipeline is
  run with a slightly perturbed twin. A gain inside the spread is not evidence.
- **Reference before the next lever.** When a lever fails, compare with a known-good external
  system (swap tracks or seeds) before trying another lever.

## Lanes

Lanes are issue labels. They sort issues by kind; the tracks above rank them.

- `lane:lamaria`, `lane:accuracy`, `lane:realtime`, `lane:reviewable`, `lane:upstream`: as before.
- `lane:slam` ([open](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Aslam)):
  `pipeline: OrbSlam` work. Off the goal path, lower review priority. No new features (T7).
- General kernels (solvers, camera models, image ops) move to
  [kornia-rs](https://github.com/kornia/kornia-rs): one implementation for every kornia user.

## SLAM items (`lane:slam`)

These act on `pipeline: OrbSlam`. They move the SLAM column of the EuRoC table, not the goal.
`OrbSlam` is to be removed (T7, [#426](https://github.com/kornia/kornia-slam/issues/426)): work that someone already holds is finished, and a new item needs a
maintainer's yes first.

- real time without losing V1_03: [#259](https://github.com/kornia/kornia-slam/issues/259), [#257](https://github.com/kornia/kornia-slam/issues/257);
- match search after a frame gap: [#251](https://github.com/kornia/kornia-slam/issues/251);
- velocity write-back bound: [#250](https://github.com/kornia/kornia-slam/issues/250);
- stereo depth noise: [#249](https://github.com/kornia/kornia-slam/issues/249) (also T3, because it touches the global VI-BA problem);
- map culling against the reference keyframe: [#144](https://github.com/kornia/kornia-slam/issues/144);
- keyframe management in one module: [#159](https://github.com/kornia/kornia-slam/issues/159);
- hot-path allocations and local BA cost: [#177](https://github.com/kornia/kornia-slam/issues/177), [#178](https://github.com/kornia/kornia-slam/issues/178);
- system refactors: [#232](https://github.com/kornia/kornia-slam/issues/232), [#233](https://github.com/kornia/kornia-slam/issues/233);
- thresholds from the sensor model: [#252](https://github.com/kornia/kornia-slam/issues/252);
- loop closing follow-ups: [#256](https://github.com/kornia/kornia-slam/issues/256), [#310](https://github.com/kornia/kornia-slam/issues/310);
- loop recognition off the tracking thread: [#254](https://github.com/kornia/kornia-slam/issues/254) (part B).

## Longer term

Parked under `vision`, not on the goal path:

- learned features and place recognition: XFeat [#49](https://github.com/kornia/kornia-slam/issues/49), DINOv3 descriptors [#48](https://github.com/kornia/kornia-slam/issues/48), CLIDD [#262](https://github.com/kornia/kornia-slam/issues/262);
- dynamic-object-aware tracking [#139](https://github.com/kornia/kornia-slam/issues/139);
- dense and TSDF maps from fixed poses [#141](https://github.com/kornia/kornia-slam/issues/141);
- monocular metric scale [#71](https://github.com/kornia/kornia-slam/issues/71);
- line features for low-texture scenes [#164](https://github.com/kornia/kornia-slam/issues/164);
- more sensors in the estimator, after T7: GNSS, radar, barometer, compass, tags [#186](https://github.com/kornia/kornia-slam/issues/186);
- a map anchored to the pose graph (submaps, save and load) [#187](https://github.com/kornia/kornia-slam/issues/187);
- Atlas, a manifold-native estimation foundation [#59](https://github.com/kornia/kornia-slam/issues/59);
- GPU acceleration of the per-frame hot paths;
- ROS 2 integration;
- embedded compute targets;
- a map server that exposes pose and map queries over MCP.

## Done

- The [#180 stack](https://github.com/kornia/kornia-slam/pull/180) (PRs
  [#209](https://github.com/kornia/kornia-slam/pull/209) to
  [#247](https://github.com/kornia/kornia-slam/pull/247)): general kernels moved to kornia-rs;
  opt-in knobs awaiting promotion in [#226](https://github.com/kornia/kornia-slam/issues/226); `pipeline: Vio(..)`; wheel odometry factors in the
  local VI-BA.
- The offline refiner for LaMAria
  ([#271](https://github.com/kornia/kornia-slam/pull/271) to
  [#275](https://github.com/kornia/kornia-slam/pull/275),
  [#280](https://github.com/kornia/kornia-slam/pull/280)): factory IMU clock offsets, offline
  VI-BA convergence and speed, `session-build` and `densify`, the LaMAria window check.
- The `pipeline: Vio` EuRoC preset and its score
  ([#295](https://github.com/kornia/kornia-slam/pull/295)), revisit edges as relative-pose factors
  ([#294](https://github.com/kornia/kornia-slam/pull/294)), the LM step trace
  ([#296](https://github.com/kornia/kornia-slam/pull/296)), the status page
  ([#297](https://github.com/kornia/kornia-slam/pull/297),
  [#298](https://github.com/kornia/kornia-slam/pull/298)), VIO speed and paced accuracy against
  fair Basalt ([#319](https://github.com/kornia/kornia-slam/pull/319),
  [#320](https://github.com/kornia/kornia-slam/pull/320),
  [#321](https://github.com/kornia/kornia-slam/pull/321)).
- Per-sensor input API ([#163](https://github.com/kornia/kornia-slam/issues/163)) and the Pixi environment ([#77](https://github.com/kornia/kornia-slam/issues/77)).
