# Roadmap

This roadmap sets a direction, not a commitment. It holds goals, lanes and how we work.
Per-item status lives in GitHub issue labels, not here.

**Work queues:** [ready for agents](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Aagent-ready+label%3Astatus%3Aready+-is%3Ablocked) · [ready](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Astatus%3Aready+-is%3Ablocked) · [blocked](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+is%3Ablocked) · [in progress](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Astatus%3Ain-progress) · [needs dataset runs](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Astatus%3Aneeds-data)

How to pick up and land work: [CONTRIBUTING.md](CONTRIBUTING.md). Where we stand, what we
learned and what comes next: [STATUS.md](STATUS.md).

## Vision

kornia-slam grows from a visual-inertial SLAM library into a general SLAM stack: more
sensors, richer maps, embedded targets, and a map that other systems and agents can query.

Deployment realism guides the backlog and evaluation, from studies of industrial and
egocentric deployments. Public benchmarks are the yardstick: results are reported like for
like, with the commands that reproduce them.

- Dynamic-object-aware tracking ([#139](https://github.com/kornia/kornia-slam/issues/139))
- Long-sequence consistency ([#140](https://github.com/kornia/kornia-slam/issues/140))
- Dense/TSDF consistency from fixed poses ([#141](https://github.com/kornia/kornia-slam/issues/141))
- Monocular metric scale ([#71](https://github.com/kornia/kornia-slam/issues/71))
- Place recognition and loop features ([#48](https://github.com/kornia/kornia-slam/issues/48))
- Appearance-robust relocalization ([#68](https://github.com/kornia/kornia-slam/issues/68))
- Egocentric evaluation on LaMAria ([#78](https://github.com/kornia/kornia-slam/issues/78))
- Multi-camera + IMU ([#138](https://github.com/kornia/kornia-slam/issues/138))

## Goals, scores and next steps

The goals, the scoreboard, what we have learned and the ordered next steps live on one page:
[STATUS.md](STATUS.md). This file keeps the direction, the lanes and how we work.

## Lanes

Each lane links its open issues. Status, owner and dependencies are on the issues. Dependencies
are native GitHub "blocked by" relationships, which also link issues in other repositories.

- **Reviewable code** ([open](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Areviewable)).
  Code that people and agents can review and change safely: small modules, clear state
  ownership, tests for every review follow-up. Why: every other lane lands faster on it.
- **Accuracy** ([open](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Aaccuracy)).
  Lower causal error on EuRoC: preintegration, tracking safety, sensor-model noise,
  thresholds from the sensor model. Why: the goal is half of Basalt's error.
- **Real time** ([open](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Arealtime)).
  Hold the frame budget on 2 cores: workers off the tracking thread, no hot-path
  allocations, a fair speed protocol. Why: an accurate result that misses the frame rate
  is not causal.
- **LaMAria** ([open](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Alamaria)).
  Raw fisheye rigs, calibration over time, and a global stage that joins segments.
  Why: egocentric data breaks assumptions that EuRoC does not test.
- **Upstream** ([kornia-slam](https://github.com/kornia/kornia-slam/issues?q=is%3Aopen+label%3Alane%3Aupstream),
  [kornia-rs](https://github.com/kornia/kornia-rs/issues?q=is%3Aopen+label%3Alane%3Aupstream)).
  General kernels (solvers, camera models, image ops) move to
  [kornia-rs](https://github.com/kornia/kornia-rs). Why: one implementation, shared by
  every kornia user.

## How we work

- **Theory first.** Before any SLAM behaviour change, write the theory and a numeric
  prediction in the issue. A better number without a reason is not a fix.
- **Opt-in knobs.** New behaviour ships behind a config knob that defaults to the old
  behaviour. Defaults stay bit-identical.
- **Promotion via [#226](https://github.com/kornia/kornia-slam/issues/226).** A knob is
  promoted into a shipped config, or deleted, only after dataset runs tracked there.
- **Scoreboard.** A PR that changes accuracy or speed reports the [STATUS.md](STATUS.md)
  rows it moves, base against branch, with the commands used. A merged change updates them.
- **General purpose.** A new rig or dataset needs only its sensor model (calibration, IMU
  noise, frame rate). Thresholds come from the sensor model, not from per-dataset tuning.

## Longer term

- GPU acceleration of the per-frame hot paths (feature extraction, matching, KLT), starting
  with the KLT frontend from Rerun's
  [slam-rs](https://github.com/rerun-io/examples-monorepo/tree/main/packages/slam-rs)
- Match ORB-SLAM3 on trajectory accuracy and tracking robustness
- Pluggable feature frontend for non-ORB and learned features, e.g. XFeat ([#49](https://github.com/kornia/kornia-slam/issues/49))
- Pluggable place recognition, including learned global descriptors such as DINOv3 ([#48](https://github.com/kornia/kornia-slam/issues/48))
- Multi-camera rigs (2+ cameras) ([#138](https://github.com/kornia/kornia-slam/issues/138))
- [Atlas](https://github.com/kornia/kornia-slam/issues/59), a manifold-native estimation and
  factor-graph foundation for BA, VI-BA and pose-graph optimization
- Per-sensor input API ([#163](https://github.com/kornia/kornia-slam/issues/163))
- Pixi environment for reproducible builds ([#77](https://github.com/kornia/kornia-slam/issues/77))
- ROS 2 integration via [ros2_rust](https://github.com/ros2-rust/ros2_rust) ([#75](https://github.com/kornia/kornia-slam/issues/75))
- RGB-D, LiDAR and GNSS estimators, and estimator fusion in odometry ([#186](https://github.com/kornia/kornia-slam/issues/186))
- Map representations beyond sparse landmarks: dense, TSDF, voxel, Gaussian splats ([#141](https://github.com/kornia/kornia-slam/issues/141))
- Embedded compute targets alongside desktop and server
- A map server that exposes pose and map queries over MCP
- Agentic SLAM: agents that monitor subsystems at runtime, switch strategies and tune parameters

## Done

The [#180 stack](https://github.com/kornia/kornia-slam/pull/180) (PRs [#209](https://github.com/kornia/kornia-slam/pull/209) to [#247](https://github.com/kornia/kornia-slam/pull/247)) landed on main:

- [#180](https://github.com/kornia/kornia-slam/pull/180) split into stacked, reviewable PRs
- General kernels moved to kornia-rs: Fisheye624, `Pose3d::camera_centre`, two-camera
  triangulation, rig PnP, analytic pose refine, dense Cholesky and Schur complement, table
  remap, GFTT and sub-pixel corners, window-only LK
- Opt-in, awaiting promotion in [#226](https://github.com/kornia/kornia-slam/issues/226):
  pose-inertial tracking, coast-speed gate, background loop closing, keyframe growth on the
  mapping worker, flow-first tracking, relocalization while lost and into an older segment,
  online and offline calibration states, rig tracking on raw fisheye cameras
- Sliding-window stereo-inertial odometry as its own pipeline (`pipeline: Vio(..)`)
- Wheel odometry factors in the local VI-BA

The offline refiner for LaMAria landed in
[#271](https://github.com/kornia/kornia-slam/pull/271) to
[#275](https://github.com/kornia/kornia-slam/pull/275) and
[#280](https://github.com/kornia/kornia-slam/pull/280): factory IMU clock offsets, offline
VI-BA convergence and speed (gain-ratio damping, conditioning gate, `fix_poses`, landmark work
on N threads, `lambda_min`), `session-build` and `densify` subcommands, and the LaMAria
window check script.

See the closing comment on [#180](https://github.com/kornia/kornia-slam/pull/180) for details.
