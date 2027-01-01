# Architecture

This page shows how kornia-slam is built: the crates, the two online pipelines, the offline
refiner, the threads and the configuration. Each diagram has a table that names the module that
owns each block, the state it owns, and the thread it runs on. Every path is a link, so the
doc-link check in CI fails when a module moves.

Read this page with [ROADMAP.md](ROADMAP.md) (what we build next) and [STATUS.md](STATUS.md)
(where we stand). Code conventions are in [CLAUDE.md](CLAUDE.md). Every run-file key is in
[docs/run-file.md](docs/run-file.md).

State on `main` at `2b54aa8` (2026-12-08). Blocks that do not exist yet are marked "planned",
with their issue.

## 1. Workspace map

```mermaid
flowchart LR
    subgraph ws["kornia-slam workspace"]
        app["kornia-slam-app (binary: kornia-slam)"]
        slam["kornia-slam"]
        factors["kornia-factors"]
        sensors["kornia-sensors"]
    end
    subgraph krs["kornia-rs crates"]
        k3d["kornia-3d"]
        kalg["kornia-algebra"]
        kimg["kornia-image"]
        kproc["kornia-imgproc"]
        kbow["kornia-bow"]
        kio["kornia-io"]
        kten["kornia-tensor"]
    end
    faer["faer (sparse and dense Cholesky)"]
    py["scripts/eval and scripts/lamaria (Python, bash)"]

    py -->|"runs the binary"| app
    app --> slam
    app --> sensors
    app --> kio
    app --> kten
    slam --> factors
    slam --> sensors
    slam --> kproc
    slam --> kbow
    slam --> faer
    factors --> sensors
    sensors --> k3d
    sensors --> kalg
    sensors --> kimg
    factors --> k3d
    slam --> k3d
```

| block | module path | state it owns | thread |
|---|---|---|---|
| kornia-sensors | [crates/kornia-sensors/src/lib.rs](crates/kornia-sensors/src/lib.rs) | none: types only. `SensorRig` and `ImuCalibration` ([rig.rs](crates/kornia-sensors/src/rig.rs)), IMU samples, noise and `PreintegratedImu` ([imu.rs](crates/kornia-sensors/src/imu.rs)), the rig calibration file ([rig_calibration.rs](crates/kornia-sensors/src/rig_calibration.rs)), wheel types ([wheel.rs](crates/kornia-sensors/src/wheel.rs)) | caller's |
| kornia-factors | [crates/kornia-factors/src/lib.rs](crates/kornia-factors/src/lib.rs) | none: residuals, Jacobians and information matrices. The caller owns states and solver. Preintegrated IMU factor ([inertial/preintegration.rs](crates/kornia-factors/src/inertial/preintegration.rs)), reprojection ([reprojection.rs](crates/kornia-factors/src/reprojection.rs)), relative pose ([relative_pose.rs](crates/kornia-factors/src/relative_pose.rs)), wheel odometry ([wheel_odometry.rs](crates/kornia-factors/src/wheel_odometry.rs)) | caller's |
| kornia-slam | [crates/kornia-slam/src/lib.rs](crates/kornia-slam/src/lib.rs) | the runtime: `SlamSystem` (OrbSlam), `VioSystem` (Vio), the offline global VI-BA | see section 6 |
| kornia-slam-app | [apps/kornia-slam-app/src/main.rs](apps/kornia-slam-app/src/main.rs) | the CLI: run file, frame sources, pacing, output files, subcommands `offline-ba`, `session-build`, `session-slice`, `densify` | main thread |
| eval scripts | [scripts/eval/README.md](scripts/eval/README.md) | EuRoC runs and scores (`run.sh`, `evaluate.py`, `score.py`) | separate processes |
| LaMAria scripts | [scripts/lamaria/check.sh](scripts/lamaria/check.sh) | one-line CP score of a window or a trajectory; the Python reference rebuild in [scripts/lamaria/sd_ref](scripts/lamaria/sd_ref/README.md) | separate processes |

- The app is a composition root. It wires sources to the library and writes outputs. It is never
  a second pipeline (CLAUDE.md, Architecture).
- The app also uses `kornia-3d`, `kornia-algebra`, `kornia-image` and `kornia-imgproc`, and has
  optional `rerun` (feature `viz`, default on), `sensor-oak` (feature `oakd`) and `nokhwa`
  (feature `uvc`). The diagram leaves those edges out.
- kornia-rs is pinned to one git revision for all its crates ([Cargo.toml](Cargo.toml)).

## 2. `pipeline: Vio` data flow

Sliding-window stereo odometry, a Basalt-style fixed-lag smoother. The IMU is optional. It builds no
map and closes no loops. It carries the EuRoC goal.

```mermaid
flowchart LR
    src["Frame source (EuRoC, LaMAria, ...)"] --> rect["Stereo rectification"]
    src -->|"IMU samples"| imuq["IMU queue"]
    rect -->|"rectified pair"| vsys["VioSystem::process_stereo"]
    vsys --> fe["Flow frontend: two-camera KLT, round trip, row gate"]
    fe -->|"observations"| win["Window: predict, add observations"]
    imuq --> pre["IMU preintegration"]
    pre --> win
    mot["Constant-velocity edge (no IMU)"] --> win
    win --> kf["Keyframes and landmarks"]
    kf --> lin["Linearize: IMU or motion edges, landmark Schur blocks"]
    lin --> lm["LM solve, dense Cholesky"]
    lm --> marg["Marginalize oldest states into the prior"]
    marg --> out["Pose; velocity and biases with an IMU"]
    out --> traj["--trajectory-out, --vio-states"]
    patch["Patch tracker (planned, #299)"] -.-> fe
```

| block | module path | state it owns | thread |
|---|---|---|---|
| frame source | [apps/kornia-slam-app/src/source/mod.rs](apps/kornia-slam-app/src/source/mod.rs), e.g. [source/euroc.rs](apps/kornia-slam-app/src/source/euroc.rs), [source/lamaria.rs](apps/kornia-slam-app/src/source/lamaria.rs) | file readers, the source's `SensorRig` | main |
| stereo rectification | [apps/kornia-slam-app/src/source/mod.rs](apps/kornia-slam-app/src/source/mod.rs) (`Rectification`), tables in [crates/kornia-slam/src/rectify.rs](crates/kornia-slam/src/rectify.rs) | rectification maps, fixed-point tables | main |
| pacing | [apps/kornia-slam-app/src/pace.rs](apps/kornia-slam-app/src/pace.rs) | wall-clock start; drops frames that arrive late | main |
| Vio run loop | [apps/kornia-slam-app/src/vio.rs](apps/kornia-slam-app/src/vio.rs) | output files, `[summary] vio` lines | main |
| `VioSystem` | [crates/kornia-slam/src/odometry/system.rs](crates/kornia-slam/src/odometry/system.rs) | the rig, last pair stamp, last output; validates input | main |
| `SlidingWindowOdometry` | [crates/kornia-slam/src/odometry/mod.rs](crates/kornia-slam/src/odometry/mod.rs) | IMU queue, segment count, counters; restarts the window | main |
| flow frontend | [crates/kornia-slam/src/odometry/frontend.rs](crates/kornia-slam/src/odometry/frontend.rs), on [tracking/flow_tracker.rs](crates/kornia-slam/src/tracking/flow_tracker.rs) and [tracking/optical_flow.rs](crates/kornia-slam/src/tracking/optical_flow.rs) | track set, left-right partners, per-track templates | main (flow on 1 thread) |
| window | [crates/kornia-slam/src/odometry/window.rs](crates/kornia-slam/src/odometry/window.rs) | states, poses, IMU and motion edges, keyframe set, observations | main |
| first state | [crates/kornia-slam/src/odometry/init.rs](crates/kornia-slam/src/odometry/init.rs), [crates/kornia-slam/src/odometry/moving_start.rs](crates/kornia-slam/src/odometry/moving_start.rs) | attitude from the first accelerometer sample, at rest; with `initialization: Inertial` the first 10 to 30 frames check it and, if it is wrong, solve velocity, gravity and biases anew; without an IMU the first camera is the world | main |
| keyframes, landmarks | [crates/kornia-slam/src/odometry/keyframes.rs](crates/kornia-slam/src/odometry/keyframes.rs), [odometry/landmarks.rs](crates/kornia-slam/src/odometry/landmarks.rs) | keyframe rule; host-anchored landmarks, never shared with a map | main |
| linearize | [crates/kornia-slam/src/odometry/linearize.rs](crates/kornia-slam/src/odometry/linearize.rs) | variable order, IMU, motion and landmark rows | main |
| LM solve | [crates/kornia-slam/src/odometry/solve.rs](crates/kornia-slam/src/odometry/solve.rs) | damping; reduced system | main |
| marginalization | [crates/kornia-slam/src/odometry/marginalize.rs](crates/kornia-slam/src/odometry/marginalize.rs) | dense marginal prior at first-estimate Jacobians | main |
| IMU preintegration | [crates/kornia-sensors/src/imu.rs](crates/kornia-sensors/src/imu.rs) (`PreintegratedImu`), residuals in [crates/kornia-factors/src/inertial/preintegration.rs](crates/kornia-factors/src/inertial/preintegration.rs) | delta and covariance per edge | main |
| motion edge | [crates/kornia-slam/src/odometry/motion.rs](crates/kornia-slam/src/odometry/motion.rs) | none; without an IMU it predicts the next pose and ties it to the last one | main |
| settings | [crates/kornia-slam/src/odometry/config.rs](crates/kornia-slam/src/odometry/config.rs) (`VioPipeline`, `VioTuning`) | IMU noise source, visual Jacobian mode, start at rest or in motion; tuning is Rust-only | none |
| trajectory file | [apps/kornia-slam-app/src/trajectory.rs](apps/kornia-slam-app/src/trajectory.rs) | `# segment N` line at each restart | main |

- The window needs a rectified stereo pair. Without an IMU each frame is a pose, tied to the last one
  by a constant-velocity edge, and the trajectory is the left camera's. Raw fisheye rigs and lens-model window
  cameras are planned ([#290](https://github.com/kornia/kornia-slam/issues/290), [#325](https://github.com/kornia/kornia-slam/issues/325)).
- An interval without IMU samples does not restart the window: it goes on at its last speed and turn
  rate, and the images hold the pose.
- On `main` the window restarts from the origin after a failure. Each restart starts a new
  segment. A tracker that never resets is [#290](https://github.com/kornia/kornia-slam/issues/290).
- The patch tracker ([#299](https://github.com/kornia/kornia-slam/issues/299)) replaces the KLT step inside the flow frontend. It is not on `main`.

## 3. `pipeline: OrbSlam` data flow

The ORB-SLAM3-style path: ORB features, a persistent map, local BA, and optional loop closing. It
is the SLAM column of the EuRoC table and the LaMAria seed tracker today. Work on it is
`lane:slam`, off the goal path.

```mermaid
flowchart LR
    src["Frame source"] --> sys["SlamSystem::process_stereo / process_rig"]
    imu["IMU samples"] --> inert["Inertial: buffer, preintegration, init"]
    sys --> fe["ORB frontend: extract, stereo depth, fisheye mapping"]
    fe --> trk["Tracker: flow tracks, pose estimation"]
    inert --> trk
    trk --> pol["Keyframe policy"]
    pol -->|"keyframe job"| lmw["Local mapping worker"]
    lmw --> grow["Growth and culling"]
    lmw --> lba["Local VI-BA (Schur)"]
    grow --> map[("Map")]
    lba --> map
    map --> trk
    pol --> lc["Loop closer"]
    lc --> pr["Place recognition (bag of words)"]
    pr --> ver["Verification, episode consistency"]
    ver --> fus["Fusion"]
    fus --> pgo["Pose graph solve (sparse PGO)"]
    pgo -->|"correction at a frame boundary"| map
    trk --> out["Trajectory, session recording"]
```

| block | module path | state it owns | thread |
|---|---|---|---|
| run loop | [apps/kornia-slam-app/src/run.rs](apps/kornia-slam-app/src/run.rs) | per-frame loop, outputs, shutdown summary | main |
| `SlamSystem` | [crates/kornia-slam/src/system/mod.rs](crates/kornia-slam/src/system/mod.rs), built in [system/build.rs](crates/kornia-slam/src/system/build.rs) | runtime state, mode transitions, estimator state ([system/estimator.rs](crates/kornia-slam/src/system/estimator.rs)), recovery ([system/recovery.rs](crates/kornia-slam/src/system/recovery.rs)) | main (tracking thread) |
| ORB frontend | [crates/kornia-slam/src/frontend/mod.rs](crates/kornia-slam/src/frontend/mod.rs), stereo matching in [stereo.rs](crates/kornia-slam/src/stereo.rs), rig geometry in [rig.rs](crates/kornia-slam/src/rig.rs) | ORB detector (kornia-imgproc), feature sets | main; ORB extraction uses rayon's global pool (see [tracking/flow_pool.rs](crates/kornia-slam/src/tracking/flow_pool.rs)) |
| tracker | [crates/kornia-slam/src/tracking/tracker.rs](crates/kornia-slam/src/tracking/tracker.rs), [tracking/pose_estimation/mod.rs](crates/kornia-slam/src/tracking/pose_estimation/mod.rs), [tracking/motion.rs](crates/kornia-slam/src/tracking/motion.rs), [tracking/local_map.rs](crates/kornia-slam/src/tracking/local_map.rs) | track set, pose estimator, motion model | main; flow on `klt-flow-N` workers when `WindowedU8.threads` > 1 |
| flow-first tracking | [crates/kornia-slam/src/tracking/flow_first.rs](crates/kornia-slam/src/tracking/flow_first.rs), tallies in [tracking/flow_counters.rs](crates/kornia-slam/src/tracking/flow_counters.rs) | `flow.first` settings and tallies, the deferred capture until ORB runs | main |
| keyframe policy | [crates/kornia-slam/src/tracking/policy.rs](crates/kornia-slam/src/tracking/policy.rs) | keyframe and short-loss rules | main |
| relocalization | [crates/kornia-slam/src/tracking/relocalization.rs](crates/kornia-slam/src/tracking/relocalization.rs) | hypotheses while lost | main |
| inertial | [crates/kornia-slam/src/inertial/mod.rs](crates/kornia-slam/src/inertial/mod.rs), [inertial/initialization/mod.rs](crates/kornia-slam/src/inertial/initialization/mod.rs) | IMU buffer, preintegration windows, bias and gravity estimates | main |
| local mapping worker | [crates/kornia-slam/src/mapping/local_mapping.rs](crates/kornia-slam/src/mapping/local_mapping.rs), [mapping/keyframe_mapping.rs](crates/kornia-slam/src/mapping/keyframe_mapping.rs) | pending job, results channel, carried calibration | `kornia-local-mapping` (default `Asynchronous`) |
| growth, culling | [crates/kornia-slam/src/mapping/growth.rs](crates/kornia-slam/src/mapping/growth.rs), [mapping/culling.rs](crates/kornia-slam/src/mapping/culling.rs) | none: they return requests | `kornia-local-mapping` |
| local VI-BA | [crates/kornia-slam/src/mapping/ba/mod.rs](crates/kornia-slam/src/mapping/ba/mod.rs), [mapping/ba/schur.rs](crates/kornia-slam/src/mapping/ba/schur.rs), [mapping/ba/marginalization.rs](crates/kornia-slam/src/mapping/ba/marginalization.rs) | none: solves on a map snapshot | `kornia-local-mapping` |
| map | [crates/kornia-slam/src/mapping/map/mod.rs](crates/kornia-slam/src/mapping/map/mod.rs) | keyframes, map points, IMU factors, world epoch (behind `Arc<Mutex<Map>>`) | shared |
| loop closer | [crates/kornia-slam/src/loop_closure/closer.rs](crates/kornia-slam/src/loop_closure/closer.rs), [loop_closure/verification.rs](crates/kornia-slam/src/loop_closure/verification.rs), [loop_closure/episode.rs](crates/kornia-slam/src/loop_closure/episode.rs), [loop_closure/fusion.rs](crates/kornia-slam/src/loop_closure/fusion.rs) | bag-of-words database, acceptance history | main |
| place recognition | [crates/kornia-slam/src/loop_closure/place_recognition.rs](crates/kornia-slam/src/loop_closure/place_recognition.rs) | keyframe database on the kornia-bow vocabulary | main |
| pose graph | [crates/kornia-slam/src/graph/camera.rs](crates/kornia-slam/src/graph/camera.rs), [graph/sparse_pgo.rs](crates/kornia-slam/src/graph/sparse_pgo.rs) | graph built per solve | main, or `slam-loop-closing` |
| range pose graph | [crates/kornia-slam/src/graph/mod.rs](crates/kornia-slam/src/graph/mod.rs) | body poses and [front-end](crates/kornia-slam/src/fusion/mod.rs) edges of any source, solved in f64; used by the fusion runner | the caller's |
| depth clouds | [crates/kornia-slam/src/range3d/mod.rs](crates/kornia-slam/src/range3d/mod.rs) | `DepthToCloud`: a mask buffer; `level_mount`: none. Nothing in the app uses them yet | the caller's; the filter uses the current rayon pool |
| loop solve worker | [crates/kornia-slam/src/loop_closure/worker.rs](crates/kornia-slam/src/loop_closure/worker.rs) | one solve in flight, result channel | `slam-loop-closing` (opt-in; default `Synchronous`) |
| shutdown trajectory | [crates/kornia-slam/src/trajectory.rs](crates/kornia-slam/src/trajectory.rs) | frames re-anchored to their keyframe's final pose | main |
| session recording | [crates/kornia-slam/src/mapping/session.rs](crates/kornia-slam/src/mapping/session.rs), file in [apps/kornia-slam-app/src/session.rs](apps/kornia-slam-app/src/session.rs) | keyframes, landmarks and IMU of the run (`--session-out`) | main |

## 4. Refiner chain: today and target

The LaMAria trajectory is a refined trajectory: a seed, then an offline global visual-inertial BA,
then a pose at every image. Today the chain is several processes, and some are Python. The target
is one process, all Rust, with the refiner on a background thread.

**Today** (STATUS.md, LaMAria). Python blocks are marked `[Py]`.

```mermaid
flowchart LR
    seed["Seed trajectory: a tracker run at every image"] --> sift["[Py] sd_ref/frontend.py: RootSIFT keyframe tracks"]
    seed --> rev["[Py] sd_ref/revisit.py: revisit edges"]
    sift --> rev
    rev --> pgo["[Py] sd_ref/pgo.py: pose graph on the seed"]
    sift --> npz["[Py] sd_ref/npz_extra_tracks.py"]
    pgo -->|"keyframe poses"| sb["session-build (Rust)"]
    npz -->|"--extra-tracks"| sb
    rev -->|"--revisit"| sb
    sb -->|"session (CBOR)"| oba["offline-ba: global VI-BA (Rust)"]
    oba -->|"keyframe poses"| den["densify (Rust)"]
    seed -->|"--frames"| den
    den --> chk["check.sh: official evaluator (Python, cvg/lamaria)"]
```

**Target** (T2 and T4 in [ROADMAP.md](ROADMAP.md)).

```mermaid
flowchart LR
    subgraph bg_thread["refiner thread (#291), same process"]
        bg["Keyframe packets"] --> tr["Keyframe tracks in Rust (#306)"]
        tr --> rv["Revisit search and pose-graph seed in Rust (#307, needs #166)"]
        rv --> gba["Global VI-BA (global_vi_ba)"]
        gba --> dn["Densify in process"]
    end
    vio["Never-reset rig VIO (#290)"] -->|"pose at every image"| out["Trajectory"]
    vio -->|"keyframes"| bg
    dn --> out
    out --> chk["check.sh: official evaluator (scoring only)"]
```

| block | module path | replaced by | state it owns | thread |
|---|---|---|---|---|
| seed tracker | `pipeline: OrbSlam` with `cameras: Rig`, template [scripts/lamaria/lamaria-rig.ron.in](scripts/lamaria/lamaria-rig.ron.in) | [#290](https://github.com/kornia/kornia-slam/issues/290) (never-reset rig VIO, T2) | see section 3 | main |
| `[Py]` keyframe tracks | [scripts/lamaria/sd_ref/frontend.py](scripts/lamaria/sd_ref/frontend.py), [sd_ref/npz_extra_tracks.py](scripts/lamaria/sd_ref/npz_extra_tracks.py) | [#306](https://github.com/kornia/kornia-slam/issues/306) | RootSIFT tracks at keyframe lags 1 to 32 and across cameras | separate process |
| `[Py]` revisit edges | [scripts/lamaria/sd_ref/revisit.py](scripts/lamaria/sd_ref/revisit.py) | [#307](https://github.com/kornia/kornia-slam/issues/307) | candidate pairs, PnP relative poses | separate process |
| `[Py]` pose-graph seed | [scripts/lamaria/sd_ref/pgo.py](scripts/lamaria/sd_ref/pgo.py) | [#307](https://github.com/kornia/kornia-slam/issues/307) (Rust PGO needs [#166](https://github.com/kornia/kornia-slam/issues/166)) | keyframe poses | separate process |
| `[Py]` reference BA | [scripts/lamaria/sd_ref/ba.py](scripts/lamaria/sd_ref/ba.py) | none: the reference we compare with, not part of our chain | pyceres problem | separate process |
| session build | [apps/kornia-slam-app/src/session_build.rs](apps/kornia-slam-app/src/session_build.rs) | input step of [#291](https://github.com/kornia/kornia-slam/issues/291) | ORB matches gated by epipolar geometry, extra tracks, revisit edges | main |
| session | [crates/kornia-slam/src/mapping/session.rs](crates/kornia-slam/src/mapping/session.rs) | keyframe packets of [#291](https://github.com/kornia/kornia-slam/issues/291) | `SessionDump`: keyframes, landmarks, IMU, revisit edges | none |
| global VI-BA | [crates/kornia-slam/src/mapping/global_vi_ba/mod.rs](crates/kornia-slam/src/mapping/global_vi_ba/mod.rs), [problem.rs](crates/kornia-slam/src/mapping/global_vi_ba/problem.rs), [imu_edges.rs](crates/kornia-slam/src/mapping/global_vi_ba/imu_edges.rs), [revisit.rs](crates/kornia-slam/src/mapping/global_vi_ba/revisit.rs), [reduced.rs](crates/kornia-slam/src/mapping/global_vi_ba/reduced.rs), [gauge.rs](crates/kornia-slam/src/mapping/global_vi_ba/gauge.rs), [conditioning.rs](crates/kornia-slam/src/mapping/global_vi_ba/conditioning.rs) | stays; runs on the [#291](https://github.com/kornia/kornia-slam/issues/291) thread | problem, LM state, report | main, plus `offline_ba.threads` scoped threads for landmark work |
| offline-ba entry | [apps/kornia-slam-app/src/main.rs](apps/kornia-slam-app/src/main.rs) (`run_offline_ba`) | [#291](https://github.com/kornia/kornia-slam/issues/291) | output files | main |
| densify | [apps/kornia-slam-app/src/densify.rs](apps/kornia-slam-app/src/densify.rs) | in process under [#291](https://github.com/kornia/kornia-slam/issues/291) | keyframe corrections, interpolated per frame | main |
| scoring | [scripts/lamaria/check.sh](scripts/lamaria/check.sh), [scripts/lamaria/cpwindow.py](scripts/lamaria/cpwindow.py) | stays (scoring is not on the device) | output folder per run | separate process |

- The Python reference rebuild is described in [scripts/lamaria/sd_ref/README.md](scripts/lamaria/sd_ref/README.md).
  It was written from the SLAM Dunk paper only. No SLAM Dunk code was read: that code is AGPL.
- A refiner check on public data (`session-build` and `offline-ba` on EuRoC) is
  [#328](https://github.com/kornia/kornia-slam/issues/328).

## 5. Range path: planar lidar, the runner and its loops

This path does not need a camera. It is a library path today: no run file or app uses it yet. The
example [carmen_slam.rs](crates/kornia-slam/examples/carmen_slam.rs) runs it on CARMEN logs and scores
the relations.

```mermaid
flowchart LR
    scan["2D scan, deskewed by the caller"] --> odo["PlanarOdometry"]
    prior["motion prior: wheels, or GyroHeading"] --> odo
    other["another front end"] -->|"keyframe, edge"| runner
    odo -->|"FrontEndUpdate: keyframe, edge, health"| runner["FusionRunner: one PoseGraph"]
    wheels["wheel motion"] -->|"edge between nodes"| runner
    runner -->|"pose, map from odom"| caller["caller"]
    runner -->|"LoopTask"| closer["LoopCloser, then the solve"]
    closer -->|"LoopResult"| runner
```

| block | module path | state it owns | thread |
|---|---|---|---|
| front-end contract | [crates/kornia-slam/src/fusion/mod.rs](crates/kornia-slam/src/fusion/mod.rs) | none: types only. `Keyframe`, `Edge`, `Health`, `FrontEndUpdate` | caller's |
| planar odometry | [crates/kornia-slam/src/planar/odometry.rs](crates/kornia-slam/src/planar/odometry.rs) | the map of the last scans, its likelihood grids, the stored keyframes | caller's; the matcher uses the current rayon pool |
| recovery | [crates/kornia-slam/src/planar/recovery.rs](crates/kornia-slam/src/planar/recovery.rs) | none: how far to search, and when a match is not trusted | caller's |
| loop closer | [crates/kornia-slam/src/planar/closer.rs](crates/kornia-slam/src/planar/closer.rs) | its grids | the task's |
| runner | [crates/kornia-slam/src/fusion/runner.rs](crates/kornia-slam/src/fusion/runner.rs) | the lidar front end, the pose graph, the scans of all keyframes | caller's; `LoopTask::run` on any thread |
| gyro heading | [crates/kornia-slam/src/planar/gyro.rs](crates/kornia-slam/src/planar/gyro.rs) | the gyro's bias and recent angles | caller's |
| wheel and lidar calibration | [crates/kornia-slam/src/calibration/mod.rs](crates/kornia-slam/src/calibration/mod.rs) | `OnlineCalibration`: the latest motion pairs and the values in use. `WheelLidarSolver`: none | caller's; meant for a background thread |

- Contract: a front end reports keyframes, and edges whose information comes from its sensor data
  alone, zero where the data fixes nothing. The graph never reads sensor data.
- The covariance of a planar match is not information: the matcher penalises poses away from the
  motion prior and looks only inside its window. The information of an edge comes from a refinement
  of the match on the scan alone.
- Each sensor counts once. Two nodes that follow each other in time get one wheel edge, beside the
  scan edge. Where the scan leaves a direction open, the lidar's pose rests on the wheels already;
  the wheel edge then holds that pose. Wheels that disagree with the scan edge slipped, and their
  covariance grows until it explains the difference.
- `GyroHeading` makes a prior. It may be the runner's motion only while no other front end uses that
  gyro, or the gyro would count twice.
- A loop is looked for over the whole uncertainty of the pose, summed along the best chain of edges,
  without a preference for the expected place. It is taken only if one place alone explains the last
  scans, most returns lie on the old map, and the place agrees with the uncertainty. A pose more
  uncertain than the widest search closes no loop. After each solve, a loop that the others
  contradict is taken out.
- The front end's own world never jumps. A correction moves the map from odom transform.
- Lidar yaw, wheel radius, track width and clock offset are constants, solved from scan motion against
  wheel motion. A value the drive did not show keeps its old value, with the reason. Online, a value
  moves by a bounded step per keyframe. Nothing calls it from the planar front end yet.
- Keyframes hold the scan in the laser frame, for loop closing and for a map rebuilt after a
  correction. `PlanarOdometry` holds them until its caller drops them with `forget_keyframes_before`.
  `FusionRunner` holds those of the whole drive, so its memory grows with it. With `retire_covered` (off
  by default) a loop takes the lidar's old keyframes around it out of the graph where newer ones cover them,
  except the oldest at each place: their number then grows with the places seen. Keyframes of other front
  ends stay, and grow with the drive.
- A scan that matches nowhere doubles the search window, up to 1 m and 45 degrees. If that finds
  nothing, the health is `Lost` and no scan is added until a scan matches in one place only, or
  until `reset`. All places along a corridor look alike, so a front end that is lost there stays lost
  until a `reset`.

## 6. Threads and time budgets

```mermaid
flowchart TB
    subgraph vio_proc["kornia-slam, pipeline: Vio"]
        vmain["main: read source, rectify, pace, flow, window solve, write"]
    end
    subgraph orb_proc["kornia-slam, pipeline: OrbSlam"]
        omain["main: read source, ORB, track, loop recognition"]
        olm["kornia-local-mapping: growth, culling, local VI-BA"]
        olc["slam-loop-closing: pose graph solve (opt-in)"]
        oflow["klt-flow-N: flow shards (opt-in)"]
        omain --> olm
        omain --> olc
        omain --> oflow
    end
    subgraph oba_proc["kornia-slam offline-ba"]
        bmain["main: LM loop, reduced solve"]
        bthr["scoped threads: landmark work (offline_ba.threads)"]
        bmain --> bthr
    end
    subgraph target["target, one process (#291)"]
        tvio["tracker thread: rig VIO"]
        tref["refiner thread: tracks, revisits, PGO, global VI-BA"]
        tvio -->|"keyframe packets"| tref
    end
```

| thread | module path | runs | when |
|---|---|---|---|
| main (Vio) | [crates/kornia-slam/src/odometry/mod.rs](crates/kornia-slam/src/odometry/mod.rs) | the whole Vio step: flow on 1 thread, the solve's Cholesky on the calling thread | every `pipeline: Vio` run |
| main (OrbSlam) | [crates/kornia-slam/src/system/mod.rs](crates/kornia-slam/src/system/mod.rs) | ORB extraction, tracking, loop recognition, map writeback at frame boundaries | every `pipeline: OrbSlam` run |
| `kornia-local-mapping` | [crates/kornia-slam/src/mapping/local_mapping.rs](crates/kornia-slam/src/mapping/local_mapping.rs) | keyframe insertion, growth, culling, local VI-BA | `LocalMappingMode::Asynchronous` (default) |
| `slam-loop-closing` | [crates/kornia-slam/src/loop_closure/worker.rs](crates/kornia-slam/src/loop_closure/worker.rs) | one pose-graph solve at a time | `LoopClosingExecution` other than `Synchronous` (opt-in) |
| `klt-flow-N` | [crates/kornia-slam/src/tracking/flow_pool.rs](crates/kornia-slam/src/tracking/flow_pool.rs) | flow shards; shard 0 runs inline | `FlowKernel::WindowedU8` with `threads` > 1 |
| scoped landmark threads | [crates/kornia-slam/src/mapping/global_vi_ba/reduced.rs](crates/kornia-slam/src/mapping/global_vi_ba/reduced.rs) | per-landmark linearization and Schur blocks | `offline-ba` with `offline_ba.threads` > 1 |
| refiner thread | planned ([#291](https://github.com/kornia/kornia-slam/issues/291)) | the refiner chain of section 4 | LaMAria target |

Budgets. Each line is a goal or a milestone exit line from [ROADMAP.md](ROADMAP.md) or
[STATUS.md](STATUS.md).

| budget | value | measured today |
|---|---|---|
| EuRoC VIO, timestamp-paced | 2 cores; no more late frames than fair Basalt; faster than Basalt (M1) | latency p50 16–28 ms against Basalt's 37–40; CPU 24–34 ms per image against 53–67; late frames 0.0–0.8 % against 0.1–0.4 % (4 sequences, STATUS.md) |
| perception hot path | ≤ 20 ms per frame on one core (T2 exit) | not measured on LaMAria rigs |
| LaMAria while recording | at most 4 cores (project rule) | not on-device yet |
| LaMAria finalisation | within 10 % of the recording length on 2 cores, 10 of 10 sequences (L4, [#287](https://github.com/kornia/kornia-slam/issues/287)) | 0 of 10 |

## 7. Configuration: run file to pipeline

```mermaid
flowchart LR
    ron["Run file (RON), e.g. configs/euroc-stereo-imu-vio.ron"] --> rc["RunConfig"]
    rc --> srcc["source: SourceConfig"]
    rc --> rigc["rig_calibration (optional file)"]
    rc --> rect["rectification"]
    rc --> sysc["system: SystemConfig"]
    rc --> obac["offline_ba: OfflineBaConfig"]
    srcc --> fs["FrameSource and SensorRig"]
    rigc --> fs
    sysc --> sel{"pipeline"}
    sel -->|"OrbSlam(..)"| orb["SlamSystem::build"]
    sel -->|"Vio(..)"| vio["VioSystem::build"]
    fs --> orb
    fs --> vio
    obac --> oba["offline-ba subcommand"]
```

| block | module path | state it owns | thread |
|---|---|---|---|
| run file | [configs](configs) (shipped presets), reference in [docs/run-file.md](docs/run-file.md) | none | none |
| `RunConfig` | [apps/kornia-slam-app/src/config.rs](apps/kornia-slam-app/src/config.rs) | source, system, rig calibration path, `offline_ba`, rectification; relative paths resolved against the run file | main |
| `SourceConfig` | [apps/kornia-slam-app/src/source/mod.rs](apps/kornia-slam-app/src/source/mod.rs) | one variant per source: EuRoC, Hilti, LaMAria, MCAP, OAK-D, TUM-VI, UVC | main |
| rig calibration file | [crates/kornia-sensors/src/rig_calibration.rs](crates/kornia-sensors/src/rig_calibration.rs) | cameras, IMU extrinsic, noise and bias limits | main |
| `SystemConfig` | [crates/kornia-slam/src/system/config/mod.rs](crates/kornia-slam/src/system/config/mod.rs) | `version`, `sensors`, `pipeline` (`PipelineDefinition::OrbSlam` or `Vio`) | none |
| validation | [crates/kornia-slam/src/system/validation.rs](crates/kornia-slam/src/system/validation.rs), file loading in [system/file.rs](crates/kornia-slam/src/system/file.rs) | `ConfigError` | main |
| pipeline selection | [apps/kornia-slam-app/src/main.rs](apps/kornia-slam-app/src/main.rs) | a Vio pipeline goes to `vio::run`, else `SlamSystem::build` | main |
| `OrbSlamPipeline` | [crates/kornia-slam/src/system/config/mod.rs](crates/kornia-slam/src/system/config/mod.rs) | frontend, flow, keyframes, mapping, loop closing, tracking loss, tracking | none |
| `VioPipeline` | [crates/kornia-slam/src/odometry/config.rs](crates/kornia-slam/src/odometry/config.rs) | `imu_noise`, `visual_jacobians`, `initialization` | none |
| `OfflineBaConfig` | [crates/kornia-slam/src/mapping/global_vi_ba/mod.rs](crates/kornia-slam/src/mapping/global_vi_ba/mod.rs) | iterations, outlier stages, damping, calibration states, threads | none |

- `SlamSystem::build` refuses a Vio pipeline and `VioSystem::build` refuses an OrbSlam one.
- `tuning` fields (`OrbTuning`, `VioTuning`) are set from Rust only. A run file always uses
  their defaults.
- New behaviour ships as an opt-in knob whose default keeps results bit-identical
  ([ROADMAP.md](ROADMAP.md), How we work).

## Where each roadmap track touches the code

| track | blocks | paths |
|---|---|---|
| T0 Open the work | eval and LaMAria scripts, reproduction | [scripts/eval](scripts/eval/README.md), [scripts/lamaria/check.sh](scripts/lamaria/check.sh), [scripts/lamaria/sd_ref](scripts/lamaria/sd_ref/README.md) |
| T1 Shared frontend | Vio flow frontend, flow shards, window solve speed | [odometry/frontend.rs](crates/kornia-slam/src/odometry/frontend.rs), [tracking/flow_tracker.rs](crates/kornia-slam/src/tracking/flow_tracker.rs), [tracking/flow_pool.rs](crates/kornia-slam/src/tracking/flow_pool.rs), [tracking/optical_flow.rs](crates/kornia-slam/src/tracking/optical_flow.rs), [odometry/linearize.rs](crates/kornia-slam/src/odometry/linearize.rs), [odometry/solve.rs](crates/kornia-slam/src/odometry/solve.rs) |
| T2 Never-reset rig VIO | Vio window cameras, restart rule, first state, IMU interpolation, LaMAria source | [odometry/mod.rs](crates/kornia-slam/src/odometry/mod.rs), [odometry/window.rs](crates/kornia-slam/src/odometry/window.rs), [odometry/init.rs](crates/kornia-slam/src/odometry/init.rs), [odometry/moving_start.rs](crates/kornia-slam/src/odometry/moving_start.rs), [rig.rs](crates/kornia-slam/src/rig.rs), [kornia-sensors imu.rs](crates/kornia-sensors/src/imu.rs), [source/lamaria.rs](apps/kornia-slam-app/src/source/lamaria.rs) |
| T3 Refiner accuracy | global VI-BA problem, IMU edges, gauge, revisit factors | [mapping/global_vi_ba](crates/kornia-slam/src/mapping/global_vi_ba/mod.rs), [problem.rs](crates/kornia-slam/src/mapping/global_vi_ba/problem.rs), [imu_edges.rs](crates/kornia-slam/src/mapping/global_vi_ba/imu_edges.rs), [gauge.rs](crates/kornia-slam/src/mapping/global_vi_ba/gauge.rs) |
| T4 Refiner on-device | session build, keyframe tracks, revisits, pose graph, refiner thread | [session_build.rs](apps/kornia-slam-app/src/session_build.rs), [mapping/session.rs](crates/kornia-slam/src/mapping/session.rs), [graph/sparse_pgo.rs](crates/kornia-slam/src/graph/sparse_pgo.rs), [densify.rs](apps/kornia-slam-app/src/densify.rs); Python blocks to replace in [sd_ref](scripts/lamaria/sd_ref/README.md) |
| T5 Submission | trajectory files, scoring | [trajectory.rs](apps/kornia-slam-app/src/trajectory.rs), [scripts/lamaria/check.sh](scripts/lamaria/check.sh) |
| T6 Docs and API | crate docs, this page, Python bindings (planned crate) | [kornia-slam lib.rs](crates/kornia-slam/src/lib.rs), [kornia-sensors lib.rs](crates/kornia-sensors/src/lib.rs), [kornia-factors lib.rs](crates/kornia-factors/src/lib.rs), [app main.rs](apps/kornia-slam-app/src/main.rs) |
| T7 One estimator | the window's optional sensors, wheel and relative-pose factors, front-end updates, the shared graph | [odometry/window.rs](crates/kornia-slam/src/odometry/window.rs), [system/validation.rs](crates/kornia-slam/src/system/validation.rs), [wheel_odometry.rs](crates/kornia-factors/src/wheel_odometry.rs), [relative_pose.rs](crates/kornia-factors/src/relative_pose.rs), [fusion/mod.rs](crates/kornia-slam/src/fusion/mod.rs), [planar/gyro.rs](crates/kornia-slam/src/planar/gyro.rs), [graph/mod.rs](crates/kornia-slam/src/graph/mod.rs) |
