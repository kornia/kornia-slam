# Roadmap

This roadmap will keep evolving. It sets a direction, not a commitment.

## Deployment realism

Themes derived from ongoing studies of industrial and egocentric deployments. These guide our backlog and evaluation, not parity with MicroAGI microSLAM or any external system, and we do not claim SOTA.

- Dynamic‑object‑aware tracking — https://github.com/kornia/kornia-slam/issues/139
- Long‑sequence consistency — https://github.com/kornia/kornia-slam/issues/140
- Dense/TSDF consistency from fixed poses — https://github.com/kornia/kornia-slam/issues/141
- Monocular scale (already covered) — https://github.com/kornia/kornia-slam/issues/71
- Place recognition / loop features — https://github.com/kornia/kornia-slam/issues/48
- Appearance‑robust relocalization — https://github.com/kornia/kornia-slam/issues/68
- LaMAria / egocentric evaluation — https://github.com/kornia/kornia-slam/issues/78
- Multi‑camera + IMU — https://github.com/kornia/kornia-slam/issues/138

## Now — EuRoC first, then LaMAria

Goal: on all 11 EuRoC sequences, causal error under paced replay (each pose written once, when its
frame is tracked; frames fed at sensor rate on 2 cores) at half of Basalt's, compared VIO against VIO
and SLAM against SLAM, and faster than Basalt. LaMAria
([#78](https://github.com/kornia/kornia-slam/issues/78)) follows.

How changes land: theory and numeric predictions before any SLAM change; each new behaviour ships
behind a config knob that defaults to the old behaviour; a knob is promoted into a shipped config or
deleted only after dataset runs (tracked in [#226](https://github.com/kornia/kornia-slam/issues/226)).
General purpose: a new rig or dataset should need its sensor model only (calibration, IMU noise, frame rate).

### Reviewable code
- [x] #180 split into stacked PRs (#209-#247) and its general kernels moved to kornia-rs
      (Fisheye624, `Pose3d::camera_centre`, two-camera triangulation, rig PnP, analytic pose refine,
      dense Cholesky and Schur complement, table remap, GFTT and sub-pixel corners, window-only LK)
- [ ] Evaluate every opt-in knob of the stack on datasets; promote or delete it ([#226](https://github.com/kornia/kornia-slam/issues/226))
- [ ] Review follow-ups that still need tests (#259)

### Accuracy
- [ ] Pose-inertial tracking on every frame (built, `tracking.pose_inertial`; to evaluate in [#226](https://github.com/kornia/kornia-slam/issues/226))
- [ ] Preintegration: midpoint sample interpolation, interval endpoints, then the online clock offset (#248)
- [ ] Tracking safety: refuse implausible coasts (built, `max_coast_speed_mps`), bound the velocity that bundle adjustment writes back (#250)
- [ ] Match search that widens with the predicted motion after a frame gap (V2_03) (#251)
- [ ] Stereo depth noise from disparity in local BA and outlier erase (#249)
- [ ] Derive the remaining hand-set thresholds from the sensor model and the estimate's covariance (#252)
- [ ] One pose-only refiner on the analytic refine; ORB-SLAM3 growth matcher order (#257)
- [ ] Loop PGO in f64 ([#166](https://github.com/kornia/kornia-slam/issues/166))

### Real time
- [x] Loop closing on a background worker (built, opt-in; promotion in [#226](https://github.com/kornia/kornia-slam/issues/226))
- [x] Keyframe growth on the mapping worker (built, opt-in)
- [ ] Skip wasted feature extraction: ORB only where needed, KLT between (built, `flow.first`; promotion in [#226](https://github.com/kornia/kornia-slam/issues/226))
- [ ] Loop bookkeeping at the end of a run and loop counters in the summary (#256, #255)
- [ ] Fair speed protocol, bounded worker pools, loop recognition off the tracking thread (#254)
- [ ] Local BA cost on keyframe frames ([#178](https://github.com/kornia/kornia-slam/issues/178)); tracking hot-path allocations ([#177](https://github.com/kornia/kornia-slam/issues/177))

### LaMAria
- [ ] Global stage: a VIO that never resets, then a background global graph and bounded global VI-BA (#253)
- [ ] Raw fisheye cameras: rig tracking built; KLT seeds on fisheye ([#214](https://github.com/kornia/kornia-slam/issues/214))
- [ ] Calibration over time: online and offline calibration states built (opt-in, [#226](https://github.com/kornia/kornia-slam/issues/226))

## Next — complete the SLAM stack

- [ ] GPU acceleration of the per-frame hot paths (feature extraction, matching, KLT
      tracking), starting with the KLT frontend from Rerun's
      [slam-rs](https://github.com/rerun-io/examples-monorepo/tree/main/packages/slam-rs)
- [ ] Relocalization on tracking loss, robust to appearance change (day/night, lighting) —
      measure the degradation first. Relocalization while lost and into an older segment are built (opt-in) ([#68](https://github.com/kornia/kornia-slam/issues/68))
- [ ] Metric scale for monocular maps: Sim3 loop closure, and AprilTag anchoring
      ([#71](https://github.com/kornia/kornia-slam/issues/71), [#72](https://github.com/kornia/kornia-slam/pull/72))
- [ ] Match ORB-SLAM3 on trajectory accuracy and tracking robustness
- [ ] Upstream general-purpose code (solvers, camera models, image ops) to
      [kornia-rs](https://github.com/kornia/kornia-rs). Done for the #180 kernels; open:
      generalised P3P/UPnP (kornia-rs#1477), sparse PGO in f64 (kornia-rs#1478), NEON `pyrdown_u8` (kornia-rs#1479),
      serde on camera types ([kornia-rs#1452](https://github.com/kornia/kornia-rs/issues/1452)),
      per-image f32 LK pyramid ([kornia-rs#1453](https://github.com/kornia/kornia-rs/issues/1453)),
      marginal prior factor ([kornia-rs#1454](https://github.com/kornia/kornia-rs/issues/1454)),
      analytic refine as `refine_pose_lm` ([kornia-rs#1455](https://github.com/kornia/kornia-rs/issues/1455))

## Library structure

- [ ] Pluggable feature frontend for non-ORB and learned features, e.g. XFeat ([#49](https://github.com/kornia/kornia-slam/issues/49))
- [ ] Pluggable place recognition, including learned global descriptors such as DINOv3
      ([#48](https://github.com/kornia/kornia-slam/issues/48))
- [ ] Multi-camera rigs (2+ cameras), ported from Rerun's
      [slam-rs](https://github.com/rerun-io/examples-monorepo/tree/main/packages/slam-rs).
      Rig description, rig calibration file and rig tracking are on main; one rig type and file (#258)
- [ ] Explore [Atlas](https://github.com/kornia/kornia-slam/issues/59), a manifold-native estimation and factor-graph foundation, as
      the base for BA, VI-BA and pose-graph optimization
- [ ] Split `SlamSystem` into tracking, mapping, inertial, and loop-closing subsystems
      ([#232](https://github.com/kornia/kornia-slam/issues/232), [#233](https://github.com/kornia/kornia-slam/issues/233))
- [ ] Per-sensor input API ([#163](https://github.com/kornia/kornia-slam/issues/163))
- [ ] `mapping/ba` on the shared `solver/` modules (#260)
- [x] Sliding-window stereo-inertial odometry as its own pipeline, `pipeline: Vio(..)` beside
      `OrbSlam(..)` (`kornia_slam::odometry`); not yet scored on datasets
- [x] Wheel odometry factors in the local VI-BA (`process_wheel`; no app wheel source yet)

## Tooling and integrations

- [ ] Pixi environment and tasks for reproducible cross-platform builds
      ([#77](https://github.com/kornia/kornia-slam/issues/77), [#79](https://github.com/kornia/kornia-slam/pull/79))
- [ ] ROS 2 integration via [ros2_rust](https://github.com/ros2-rust/ros2_rust)
      ([#75](https://github.com/kornia/kornia-slam/issues/75))

## Experimental — sensors, maps, agents

- [ ] RGB-D, LiDAR and GNSS estimators, estimator fusion in odometry
- [ ] Map representations beyond sparse landmarks — dense, TSDF, voxel, Gaussian splats ([#141](https://github.com/kornia/kornia-slam/issues/141))
- [ ] Embedded compute targets alongside desktop/server
- [ ] Map server exposing pose and map queries over MCP
- [ ] Agentic SLAM — agents monitoring subsystems at runtime, switching strategies and tuning parameters
