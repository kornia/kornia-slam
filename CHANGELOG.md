# Changelog

All notable changes to kornia-slam are recorded here, newest first. Each entry is
written for users of the `kornia-slam` and `kornia-sensors` crates and the
`kornia-slam` CLI — what changed and why it matters, not a raw commit dump.

<!-- When cutting a release, move the curated items from [Unreleased] into a new
     dated section and reset [Unreleased]. Keep the link references at the bottom
     in sync so each version links to its diff. -->

## [Unreleased]

**`pipeline: Vio` can start in motion.** The default, `initialization: Rest`, takes one accelerometer sample as gravity and
the velocity as zero, which is wrong on a recording that starts in motion. `Inertial` checks that start: it solves the first
velocity, gravity direction and biases from the first 10 to 30 stereo pairs and the IMU over them, also when only the left
image has tracks. A window that they refute starts again from the solved state; any other goes on with the same estimates as
`Rest`. The first pose comes after that check, at the start and after every restart: at the 10th pair at the earliest,
unless a gap in the IMU ends the check sooner.
`OdometryCounters::last_start` and the app's status line say how the window started, and `inertial_starts` and
`inertial_fallbacks` count both. Breaking change for exhaustive `VioPipeline` literals — add
`initialization: VioInitialization::Rest`.

**LaMAria offline chain: new default settings.** `scripts/lamaria/offline-ba.ron.in` now solves in three outlier
rounds, weights the images by their measured noise in the last one, scales the raw fisheye image with the focal
state, and holds the accelerometer bias walk at a tenth of the calibration. The mean score of nine local sequences
rises from 68.1 to 79.2. A solve takes longer. The defaults of the binary do not change.

**Smoothed trajectory for library callers.** `SlamSystem::process_with_trajectory` takes a `Capture` (mono, stereo
or rig) and returns, with the tracking result, a `TrajectoryAnchor`: the frame's pose and those of its reference
keyframe and that keyframe's parent, copied before the mapper can correct them. Pass it to
`KeyframeAnchoredTrajectory::record_anchor` and read `final_poses` at the end, as `--trajectory-smoothed` does. A caller
that culls keyframes passes the removed ones to `KeyframeAnchoredTrajectory::record_cull`, with the poses read just
before the cull, so their frames follow every correction up to it, through the nearest ancestor still in the map. A
removed keyframe without one, such as the first keyframe after `evict_oldest_keyframes`, keeps its link as recorded,
or none if it had none; its frames then keep the pose they were tracked with, and `final_poses` counts them.

**Corrected first visual-inertial pose.** The frame on which inertial initialization succeeds is now returned, and
written to the trajectory, in the aligned world; before, its pose was still in the world from before the alignment.

**Rust 1.95.** The crates and the app need Rust 1.95 or newer, set by kornia-rs.

**`pipeline: Vio` without an IMU.** With `sensors: ( cameras: Stereo, imu: false )` the sliding window runs on the
images alone; before, such a run file was refused. Each frame is then a pose, tied to the last one by a
constant-velocity edge, which also carries the pose for up to 0.5 s when too few landmarks are in view. The trajectory
is the left camera's. The new preset is `configs/euroc-stereo-vo.ron`. Runs with an IMU are unchanged. Breaking:
`OdometryOutput::velocity_world` and `bias` are now `Option`, `None` without an IMU, and `VioTuning` has three new
fields. The `--vio-states` columns of the velocity and the biases are `NaN` without an IMU.

**A gap in the IMU no longer restarts the `Vio` window.** Over a frame interval that the samples do not cover (one
would stand for a time more than 25 ms away), the window goes on at its last speed and turn rate, with the noise of a
constant-velocity edge and the random walk of the bias, and the images hold the pose. With fewer than 3 landmarks in
view for 0.5 s it restarts as before. `OdometryCounters::imu_gaps` and the `vio` summary line count these intervals. A
start or a restart needs an accelerometer sample within 25 ms of its frame.

**The `Vio` window no longer restarts because of one badly placed landmark.** A visual measurement takes its
derivatives at the first estimate of its poses. When that estimate put the point near the camera's image plane, this
one measurement could make the marginalized block indefinite, and the window restarted while moving. A measurement
whose first estimate puts the point farther from its pixel than the image diagonal is now left out.

**The `Vio` window keeps going when a marginalized block is indefinite.** It computes the prior again without the
landmarks that leave with that frame. Before, it restarted and lost its world, speed and biases.
`OdometryCounters::marg_indefinite` counts these frames; `resets` no longer does.

**Wheel and lidar calibration.** `calibration` solves lidar yaw, wheel scale, track width and clock offset from a
drive, offline or in bounded steps; a value the drive did not show stays, with the reason.

**Lidar SLAM with loop closing.** `fusion::FusionRunner` runs the planar lidar front end, joins its keyframes
and those of any other front end in one pose graph with an edge from the wheels, and closes loops with
`planar::LoopCloser`. The search and the solve are a `LoopTask` for a background thread; each correction
reports its size. The `carmen_slam` example runs all of it on CARMEN logs and scores the relations of Kümmerle
et al. (2009). With `FusionConfig::retire_covered`, off by default, keyframes of the lidar that newer ones cover
leave the graph after a loop, so that they grow with the places seen and not with the rounds driven;
`FusionRunner::retired` names them. Keyframes of other front ends stay.

**Planar lidar odometry.** `planar::PlanarOdometry` matches a 2D scan against the recent ones, from a motion
prior such as the wheels'. It refines every match below the grid cell,
searches wider when the prior is uncertain or a scan matches nowhere, reports `Lost` when that fails, and
restarts with `reset`. Every added scan is a `fusion::Keyframe`; `front_end_update` gives the result in the terms
of the pose graph, with the information of the scan alone. `planar::GyroHeading` takes the heading of the motion
from a gyro.

**Pose graph for any sensor.** `graph::PoseGraph` holds body poses of any front end and edges between them, in
f64. An edge may leave directions open, as a 2D lidar does, and carries a robust kernel of its own. The graph
refuses to solve while a keyframe is free to move, and names it; `PoseGraph::uncertainty_of` gives the
uncertainty of a keyframe relative to every other. `fusion` holds the types a front end reports in:
`Keyframe`, `Edge`, `Health`, `FrontEndUpdate`. Nothing in the app uses it yet.
`PoseGraph::remove_keyframes` takes keyframes out and leaves what their edges said in edges of the new kind
`EdgeKind::Condensed`, at most one between two keyframes: at an optimum the others stay where they are.

**Clouds from a depth camera.** `range3d::DepthToCloud` turns depth images into clouds without flying pixels,
judged by the noise of the sensor. `range3d::level_mount` corrects roll, pitch and height of the camera's mount
by the floor that a cloud sees. Nothing in the app uses them yet.

**Offline global VI-BA for whole recordings.** `offline-ba` refines a session written by the new
`session-build` subcommand (tracks plus seed poses), and `densify` puts a pose on every tracker frame from
the refined keyframes. New opt-in `offline_ba` knobs: gain-ratio damping, a conditioning gate, `fix_poses`,
landmark work on N `threads`, and `lambda_min`, the floor of the LM damping (default `1e-9`, unchanged
results; must lie in (0, 1e-3]). A floor near `1e-16`, Ceres' bound, lets the solver keep moving along
low-curvature modes. `raw_fisheye_noise` (default `false`) reads sigmas and outlier thresholds in raw image
pixels, for tracks measured on an equidistant fisheye image. Aria recordings now apply the factory IMU
clock offsets with the rectification.
`session-build --sift-tracks` (off by default) matches SIFT between the cameras and across the keyframe lags,
with the settings of `scripts/lamaria/sd_ref/frontend.py` but without doubling the images first, so the tracks no
longer need Python and OpenCV.

**Outlier rounds in the offline VI-BA.** The solve drops observations by their error at its start poses, so a
poor start drops good ones for good. With `offline_ba.outlier_rounds` above 1 (default `1`, unchanged
results), each solve that did not fail then takes back every dropped observation within `outlier_px` of the
solved states and runs both outlier stages again. `OfflineBaReport::later_rounds` says what came back. Code
that builds `OfflineBaConfig` or `OfflineBaReport` without `..Default::default()` must add the new field.

**Measured pixel noise and a fisheye focal in the offline VI-BA.** Two opt-in settings, both off by default.
`offline_ba.measured_noise_last_round` weights the last outlier round by the reprojection noise measured on the
round before, under a Cauchy kernel, instead of by 1 px. `offline_ba.calibration.camera_lens: Equidistant` lets
the focal state scale the raw image of a fisheye lens, as heat does, instead of the rectified one.

**Run counters in `[summary]`, and a per-frame trace.** Six counter groups now print one `[summary]` line
each, only when the run file turns their stage on: `coast` (any non-default `tracking_loss` field), `reseed`
(`tracking_loss.reseed.keep_inertial`), `relocalization` (non-default `tracking_loss.relocalization` or
`reseed.relocalize_when_lost`), `loop` (loop closing enabled, so the shipped `*-loop.ron` presets gain this
line), `ba_writeback` (non-default `mapping.local_ba` or `tracking.snapback_fix`) and `growth_queue`
(`mapping.keyframe_growth: Mapping`). A default run's stderr is unchanged. The library reads them all through
`SlamSystem::stage_counters()`; a local-BA merge refused for a stale world frame, dropped silently before, is
now counted. CLI: `--trace-out FILE` writes one `key=value` line per processed frame (status, skip reason,
keyframe, map points, times, position and the cumulative counter fields), and `--trace-frames FROM..TO` limits
it to a source frame range (`TO` excluded; `FROM..`, `..TO` and `N` also work).

**Renamed: `kornia_sensors::imu::ImuCalib` is now `ImuNoise`.** It holds only the noise densities, and the old
name read like `ImuCalibration` (noise plus `T_BC`). Fields and serialized form are unchanged; rename the type
in your code.

**Removed: `kornia_slam::loop_closure::optimize_pose_graph`.** Since the closer moved to its pose graph it was
used only as a test oracle. Loop closing has one entry point: the closer's pose graph, whose default
`ScalarWeights` information gives the same output bits.

**Removed: the CLI's own trajectory scoring.** `--evaluate`, `--eval-out`, their `kornia_slam_raw.csv` and
`kornia_slam_aligned.csv` files and the stderr "Trajectory Evaluation" block are gone. They paired each pose
with the nearest ground truth, with no time limit, after a Sim(3) alignment: a second scorer beside
`scripts/eval/evaluate.py`. Write `--trajectory-out` and score it with `scripts/eval/evaluate.py`, which
reports SE(3) and Sim(3) ATE. `scripts/eval/run.sh` drops `EVALUATE`, and `evaluate.py` drops `--fmt kornia`,
`--log` and `--nearest-gt`, which read those files.

**Stereo-inertial VIO as its own pipeline, scored on EuRoC.** `pipeline: Vio(..)` runs the
sliding-window odometry of `kornia_slam::odometry` (a Basalt-style fixed-lag smoother) on a rectified stereo
pair and the IMU, beside `OrbSlam(..)`; it builds no map and closes no loops. Default runs are unchanged: the
default pipeline is still `OrbSlam` and its config header text is the same. Its EuRoC preset
`configs/euroc-stereo-imu-vio.ron` is scored on all 11 sequences
([#295](https://github.com/kornia/kornia-slam/pull/295); scores in [STATUS.md](STATUS.md)).
- `VioSystem::build(config, rig)` runs it; `SlamSystem::build` refuses a Vio pipeline
  (`ConfigError::PipelineNotOrbSlam`) and `VioSystem::build` an OrbSlam one (`PipelineNotVio`). The Vio
  pipeline needs `sensors: (cameras: Stereo, imu: true)`. `VioPipeline` sets the IMU noise (`Rig` or
  `Explicit`) and where the visual Jacobians are evaluated (`FirstEstimate`, the default, `Current` or
  `BasaltHybrid`).
- `PipelineDefinition::{orb, orb_mut}` give the OrbSlam settings without a pattern that a new variant breaks.
- CLI: a Vio run file writes `--trajectory-out` with a `# segment N` line each time the window restarts from
  the origin. The segments share no frame: `scripts/eval` refuses a trajectory with more than one segment
  (generic TUM readers skip the line), and `[summary] vio segments=N` says how many a run had.
  `--vio-states` adds velocity, biases, counts and the segment. `[summary] vio` lines report the
  estimator's counters.
  `--trajectory-smoothed`, `--trajectory-exclude-coasted`, `--session-out` and `--rerun-stream` read OrbSlam
  state and are refused under Vio.

**Opt-in bridge bias from the IMU's random walk (not scored on datasets).**
`tracking_loss.reseed.bridge_bias: ImuRandomWalk` makes a bridged re-seed's gap add the rig's bias random
walk over the gap (`bias_noise * sqrt(gap)`) instead of the fixed 0.2 m/s^2 and 0.08 rad/s; the default
`Fixed` keeps them. For the EuRoC IMU at a 10 s gap the walk is about 21x (accel) and 1300x (gyro) tighter,
because the constants model the kept estimate's error, not drift. Only `keep_inertial` runs bridge, so
default runs are unchanged. `ImuRandomWalk` without `reseed.keep_inertial` is refused
(`BridgeBiasWithoutKeptInertialState`). Library users: `RecoveryConfig` gains `bridge_bias` (`BridgeBias`).

**IMU bias limits travel with the rig calibration.** The largest accelerometer and gyroscope biases a
re-seed keeps (0.5 m/s^2, 0.3 rad/s) were crate constants; they are now `ImuBiasLimits` on
`ImuCalibration`, read through `SensorRig::imu_bias_limits()`, and the rig calibration file carries them as
`imu_bias_limits: Some((accel: .., gyro: ..))` beside `imu_noise`. A file without the field loads the old
values, so default runs are unchanged; non-finite or non-positive limits are refused
(`RigCalibrationError::InvalidImuBiasLimits`). `--write-rig-calibration` now writes the field, and the
file is `deny_unknown_fields`, so a binary older than this change refuses a rig file that contains
`imu_bias_limits`; delete the field to read such a file with an older binary. Library users:
`ImuCalibration` and `RigCalibration` gain a field.

**Coast speed cap in the run file.** `tracking_loss.reseed.max_coast_speed_mps` (default 4.0, finite and
positive) replaces the fixed walking speed a coast may imply before a re-seed distrusts it, used by the
runaway check, the coast plausibility test and an unbridged re-seed's position bound. A car or a fast
drone sets its own; the default is the old constant, so default runs are unchanged. The re-seed header
line names it only off 4.0. Library users: `RecoveryConfig` gains `max_coast_speed_mps`.

**Breaking: optical flow is configured in its own typed `flow` section.** The twelve flat flow fields of
`frontend: Orb((..))` move to `pipeline: OrbSlam((flow: (..)))`, and a knob that only one LK kernel reads now
exists only inside that kernel, so the parser refuses what `validate` used to. Flow runs on every frame and
seeds ORB, so `first: Off` keeps the other knobs. Defaults are unchanged and the default config header is
byte-identical; a run file that sets a flat field fails with an unknown-field error. No file in `configs/`
set one.

| Flat field (`frontend: Orb((..))`) | Typed field (`flow: (..)`) |
| --- | --- |
| `klt_first: Disabled` | `first: Off` |
| `klt_first: Enabled(min_tracks: N)` | `first: Enabled((min_tracks: N))` |
| `flow_pose: P` | `first: Enabled((min_tracks: N, pose: P))` (needs `first`) |
| `klt_prediction` | `prediction` |
| `gyro_guess` | `gyro_guess` |
| `klt_rig: PrimaryOnly \| AllCameras` | `cameras: PrimaryOnly \| AllCameras` |
| `adopt_landmarks` | `adopt_landmarks` |
| `klt_kernel: F32` | `kernel: F32` (window 21) |
| `klt_kernel: FixedPointU8, klt_window: W` | `kernel: FixedPointU8((window: W))` |
| `klt_kernel: WindowedU8, klt_window: W` | `kernel: WindowedU8((window: W, ..))` |
| `flow_threads: T` | `kernel: WindowedU8((threads: T))` |
| `klt_retry: R` | `kernel: WindowedU8((retry: R))` |
| `forward_backward: F` | `kernel: WindowedU8((forward_backward: F))` |
| `track_refill: R` | `kernel: WindowedU8((refill: R))` |

Library users: `OrbSlamPipeline` gains `flow: FlowConfig` (`FlowKernel`, `FixedPointFlow`, `WindowedFlow`,
`FlowOnlyFrames`, `KLT_WINDOW`); `OrbFrontendConfig` keeps `n_keypoints` and `stereo_close_depth`. `KltRig`
is renamed `FlowCameras`; `KltFirst::Disabled` is `KltFirst::Off` and `Enabled` carries `FlowOnlyFrames`.
`ConfigError::FrontendKnobNeeds` is `FlowKnobNeeds`, kept for the five rules the types cannot carry
(threads need `AllCameras` on a rig, `AllCameras` needs a rig, `gyro_guess` needs `prediction` or
`WindowedU8`, `adopt_landmarks` with `Mapping` growth needs `WindowedU8`, `first` with `AllCameras` needs
pinhole rig images).

**Wheel odometry reaches local VI-BA (unit-tested only).** `SlamSystem::process_wheel(&[WheelMeasurement])`
buffers encoder samples; with `rig.wheels` set, each pair of consecutive keyframes they cover becomes a
`WheelOdomFactor` built from `kornia_sensors::wheel::WheelPreintegration`, and local visual-inertial BA adds
it with a Huber kernel (chi² 12.59). Each factor spans the keyframe stamps exactly: the sample interval around
a stamp is split there (`WheelPreintegration::integrate_until`, new), or the last rates are held to it when no
later sample has arrived. An interval with more than 0.5 s between samples, or from the newest sample to the
keyframe, gets no factor. The seed keyframes start the chain; a tracking reset, a re-seed or a relocalization
jump breaks it, and an anchor keyframe leaves it open, as each does the IMU edge. The covariance is handed to
the factor in start-frame axes and rotated once, inside the factor. Without wheels nothing changes. No source
in the CLI produces wheel samples yet. `KeyframeJob` gains `wheel_factors`, `BuildError` gains `Wheel`, and
`WheelError` gains `NoRates`.

**Anchor keyframes, a re-seed's own window and propagated merges, opt-in (not scored on datasets).** Three
knobs, each off by default, so default runs are unchanged bit for bit; the config header names one only
when it is set.
- `tracking_loss.keyframes_while_lost: Anchor`: a keyframe inserted while coasting is an anchor: held fixed
  in every local BA window and outside the inertial initialization window, with no IMU edge; the next
  tracked keyframe bridges it with one edge from the last tracked keyframe. Anchors only grow the map: no
  local-mapping job, no place-recognition candidate, and no landmark adoption as flow tracks. The offline BA
  and the session dump do not carry the flag. The default `Enabled` keeps today's lost keyframes.
- `tracking_loss.reseed.own_window_keyframes: N`: a re-seed that keeps the inertial state tracks and grows
  only against its own keyframes until it holds `N` (ORB-SLAM3 starts a new Atlas map when lost); an
  adopted relocalization lifts it. Needs `reseed.keep_inertial`; `N` is 0 or in `[2, 100]` (the seed is the
  first of the `N`).
- `mapping.local_ba.merge: PropagateToNewer`: a local-BA merge also carries the newest solved keyframe's
  correction to the keyframes inserted during the solve (pose rigidly, velocity re-predicted on the IMU
  edge, bias, their own landmarks). It stops at an anchor and at a re-seeded segment's first keyframe. Needs
  an IMU, and is refused with `online_calibration` (`PropagatedMergeWithOnlineCalibration`): it re-predicts
  at the factory calibration.

Library users: exhaustive struct literals need the new pub fields. `Keyframe` gains `anchor` and
`segment_start`; `TrackingLossConfig` gains `keyframes_while_lost`; `RecoveryConfig` gains
`own_window_keyframes`; `LocalMapSelectionConfig` gains `window_start_kf`; `LocalBaConfig` and
`LocalBaParams` gain `merge`; `KeyframeBaCorrection` gains `propagated`. `ConfigError` gains
`OwnWindowWithoutKeptInertialState` and `PropagatedMergeWithOnlineCalibration`.

**Opt-in keyframe growth on the mapping worker and a per-camera baseline gate.** `mapping.keyframe_growth:
Mapping` moves keyframe growth (pair triangulation of new landmarks) from the tracking thread to the
local-mapping worker, queued ahead of local BA; the default `Tracking` grows inline as before. The
queue holds at most 4 keyframes and a waiting BA runs after at most 4 of them; a full queue, or a stopped
worker, grows the keyframe on the tracking thread, and `SlamSystem::finish` waits for the queued growth.
`mapping.growth_neighbours: OrbSlam3(covisible: n)` uses ORB-SLAM3's lists instead of the ten most recent
keyframes: triangulation against the previous keyframe's n best covisible keyframes plus the previous-keyframe
chain, and fusion against those, their 20 best covisible each, then temporal keyframes. With
`adopt_landmarks`, worker growth requires `klt_kernel: WindowedU8`. `mapping.growth_min_baseline_ratio` (default 0.0, off) skips a pair whose baseline is
below that fraction of the scene depth, measured per rig camera. Growth no longer panics on a map lock
poisoned by another thread; the tracking thread's own map locks still do. Defaults are unchanged bit for
bit.

**ORB-SLAM3 tracker rules, opt-in (not scored on datasets).** Five knobs, each off by default, so default
runs are unchanged; the config header names one only when it is set.
- `keyframes.rules: OrbSlam3(max_frames: N)`: ORB-SLAM3's inertial `NeedNewKeyFrame` (reference ratio
  0.75/0.9, close stereo points, 0.5 s bound, 0.25 s before IMU initialization). After a relocalization a
  map of more than `N` keyframes waits `N` frames, as in ORB-SLAM3. Needs an IMU and `N >= 1`; the 0.5 s
  bound replaces `max_frames_between`/`max_interval_sec` as the IMU-edge bound.
- `tracking.local_map: OrbSlam3`: ORB-SLAM3's inertial local keyframes (every voted keyframe, one new
  covisible neighbour each, the 20 newest), and tracking against the most-voted keyframe. A write-back that
  corrects an older most-voted reference moves the pose only; the frame takes the last keyframe's velocity
  and bias, as ORB-SLAM3 does. Needs an IMU. Up to 2 x 80 covisibility scans per tracked frame; the
  per-frame cost is not measured.
- `tracking.frame_velocity: PropagatedFromKeyframe`: the frame prediction starts from the keyframe's
  velocity propagated on the IMU to the previous frame, with the keyframe's bias. Needs an IMU and
  `tracking.pose_inertial: Off`.
- `tracking.snapback_fix: AnchorNextFrame`: the first frame after a local-BA write-back is solved from the
  corrected keyframe held fixed. A reset, give-up or relocalization drops the pending anchor. Needs an IMU and
  `tracking.pose_inertial: Off`.
- `mapping.keyframe_observations: PnpInliers | PnpInliersClaimed`: a new keyframe links only the tracked
  matches within the final PnP gate (`final_reproj_threshold_px`); `PnpInliersClaimed` also keeps the dropped
  features from stereo seeding, including the outliers a pose-inertial solve drops. The frame's inlier count
  is capped at the matches handed on.

Library users: exhaustive struct literals need the new pub fields. `Estimate` gains `withheld` and
`most_voted_keyframe`; `KeyframeEvidence` gains `ref_points_min_obs`, `tracked_close`, `untracked_close`,
`recently_lost`, `imu_initialized`, `mono_inertial`, `secs_since_last_kf`, `frames_since_reloc` and
`map_keyframes`; `KeyframePolicy` gains `rules`; `LocalMapSelectionConfig` gains `rules`;
`MapProjectionConfig` gains `keyframe_observations`; `TrackingConfig` gains `local_map`, `frame_velocity` and
`snapback_fix`; `MappingConfig` gains `keyframe_observations`. `select_local_map_points` returns a
`LocalMapSelection`.

**Pose-inertial weights follow the map's ORB scale factor.** The pose-inertial solve weighted a keypoint
at octave `o` by `1.2^(-2o)` from a hard-coded constant; it now reads the map's `ScalePyramid`, as the
stereo overlap matcher does. The default pyramid is 1.2, so default solves are unchanged bit for bit.

**Rig calibration files carry wheel odometry.** `--write-rig-calibration` on a rig with wheels dropped the
wheel kinematics, noise and base-to-camera extrinsic. `RigCalibration` now has an optional `wheels` field,
written and read back bit for bit and validated on load; files without it still load. As for the IMU, the
source decides whether the run has wheels and the file what they are.

**faer 0.24, one dense factor and one Schur elimination from kornia-3d.** kornia-slam now uses faer 0.24,
as the pinned kornia-3d does, so the build holds one faer. The local VI-BA's reduced-system factor, its
newest-keyframe covariance, the calibrated damped step and the offline BA's calibration border now run on
`kornia_3d::linalg::dense_llt::DenseLlt`. The marginal boundary prior eliminates the frozen keyframe through
`kornia_3d::linalg::schur::schur_complement`. Each swap is bit-equal to the faer solve it replaces. The local
VI-BA still reads faer's global parallelism and never sets it; the offline BA stays sequential. The faer 0.24
kernels themselves move the local VI-BA's default solves in the last bits (largest relative difference
6e-14 on the test fixtures, iteration counts unchanged), so its golden fingerprints were re-pinned. The
pose-graph solve is unchanged. A frozen block that is not positive definite is still refused. A non-finite
one now reports `MarginalizationError::NonFinite` instead of `NotPositiveDefinite`; both drop the prior.

**Default change: the local VI-BA always keeps one keyframe fixed (not scored on datasets).** A
visual-inertial problem has a 4-DOF gauge, translation and yaw about gravity. When a local VI-BA window
held every keyframe of its snapshot, all of them were free and only the Levenberg-Marquardt damping held
that gauge, so the whole window could drift. The oldest snapshot keyframe now stays fixed, as in
ORB-SLAM3 (`Nd = min(KFs - 2, maxOpt)`). A snapshot reaches this only when it holds at most
`mapping.local_ba.active_keyframes` keyframes: no active keyframe has an IMU edge to an older one, and no
older keyframe observes a landmark of the window. On a default inertial run that needs a broken IMU chain
and no covisibility with the map before it. It also applies to the first windows after a held or
unbridged `tracking_loss.reseed.keep_inertial` re-seed: the seed keyframe, at velocity zero by
construction, is now fixed, as in ORB-SLAM3. The visual-only local BA is unchanged.

**Local BA settings in the configuration file.** `mapping.local_ba` holds `active_keyframes` (3),
`max_iterations` (50) and `initial_lambda` (1.0): the window's active keyframes, and the VI-BA iteration cap
and initial damping. The defaults are the previous constants, so default solves are unchanged bit for bit.
`active_keyframes` must be in 1..=100 (the reduced system is `15 · active_keyframes` square, 18 MB at 100),
`max_iterations` at least 1, and `initial_lambda` finite and positive. The config header prints a
`local BA` line only when one is set. Library users pass `&mapping::ba::LocalBaParams` to
`run_local_ba_with` and `run_local_inertial_ba_with`, and select the window with
`local_window_of(&map, params.active_keyframes, neighbors)`; the old functions use the defaults.

**Octave-weighted reprojection residuals (opt-in, not scored).** `mapping.local_ba.visual_information`
(`Unit` by default, unchanged bit for bit) set to `OctaveScaled` weights each VI-BA reprojection residual by
the pixel sigma of its keypoint's octave, `factor^octave` px from the map's `ScalePyramid` (ORB-SLAM3's
`invSigma2`). Unit weights over-trust a keypoint found at a coarse level by `factor^(2·octave)`, 12.8 times
at octave 7 for 1.2. The Huber knee then applies to the whitened residual. The visual-only local BA has no
per-observation weight and ignores the setting. It has no effect on keyframes taken from an optical-flow
frame: their features carry octave 0, or none, and weigh 1 px. `ViBaParams::observation_sigma_px` carries
the sigmas; a non-empty vector of the wrong length, or with a value that is not finite or below
`MIN_OBSERVATION_SIGMA_PX` (1e-3 px), returns `ViBaError::InvalidObservationSigma` before the solve
allocates anything.

**Local VI-BA outlier erase (opt-in, not scored).** `mapping.local_ba.outlier_erase` (`Off` by default,
unchanged bit for bit) set to `ChiSquare(())` unlinks, after an accepted VI-BA merge, each window observation
whose residual at the solution fails ORB-SLAM3's 95 % χ² test (`LocalInertialBA`): 5.991 for a reprojection
row, 1.5 times that for a landmark nearer than 10 m along the camera axis, and 7.815 with a stereo depth row.
A landmark the write-back guard kept at its old position (behind an observing camera, or flung far) is not
tested, and its observations stay linked. A landmark left with a weighted view count of 2 or less (a stereo view counts 2) is retired. The
thresholds bound a χ² whitened by the keypoint's octave sigma, so the test always whitens by it: with
`visual_information: Unit` the solve's residual in px² is divided by `factor^(2·octave)`; tested raw, a
coarse keypoint would be erased that many times too readily. The local-mapping worker erases after it
merges; `Map::apply_ba_update` alone does not. A refused merge erases nothing; the visual-only local BA
erases nothing. Refused without an IMU; the thresholds must be finite and positive,
`close_factor` at least 1. The config header names it when set. `ViBaParams::report_residuals` and
`ViBaResult::residuals` expose each observation's residual at the solution; `LocalBaMergeResult::erase`
reports what the erase did. `ChiSquareErase`, `ObservationResidual`, `EraseReport` and `ErasedTested` are
`#[non_exhaustive]`: from Rust, set `ChiSquareErase`'s fields on `ChiSquareErase::default()`.

**Marginal prior on the local VI-BA boundary (opt-in, not scored).** `mapping.local_ba.boundary`
(`ScaledEdge` by default, unchanged bit for bit) set to `Marginal(())` replaces ORB-SLAM3's 1e-2-scaled
boundary IMU edge with a 15x15 marginal prior on the oldest active keyframe. As a keyframe freezes, it is
eliminated from the prior on it, its IMU edge and a pose pseudo-prior of `frozen_pose_sigma_m` (0.002) and
`frozen_pose_sigma_rad` (0.001), as in OKVIS; visual factors never enter it. The edge enters with the Huber
weight the solve gave it, so an outlier edge is not counted at full information (the fallback's boundary
edge with the weight of its scaled information), and it replaces only that
one edge: another IMU edge from a fixed keyframe into the window stays in the solve. The prior's constant
(the cost of everything it eliminated) stays out of the solve's cost and convergence test. The map keeps the
prior with its world epoch: a later window chains an older prior onto its boundary over the keyframes
between, which the window then captures as fixed context, at most 100 (`MAX_PRIOR_CHAIN_KEYFRAMES`);
`local_window_for` selects that window. A window with no usable prior (none yet, another world epoch, a
longer chain, not finite, moved over 0.5 m or 10 degrees or a bias over 0.02 from its linearization point,
on a keyframe the window frees, or on the boundary keyframe after this solve repropagated the boundary edge)
solves with the scaled edge and starts a new chain from its own result; one that builds no prior clears a
stored prior inside its active set, and one that fails after repropagating the boundary edge clears the
prior that edge's old preintegration went into. A prior from a solve captured before a keyframe removal is
not stored. With a prior applied the convergence test divides the decrease by `max(|cost|, 1)`, as the
prior's part of the cost can be negative. Refused without an IMU; both sigmas and their information `sigma^-2`
must be finite and positive. The config header names it when set.

**Larger local VI-BA window for strongly tracked keyframes (opt-in, not scored).**
`mapping.local_ba.large_window` (`Off` by default) set to
`Enabled(min_tracked_inliers, active_keyframes, max_iterations, initial_lambda)` solves a keyframe tracked
with more than `min_tracked_inliers` PnP inliers in a window of its own size, iteration cap and initial
damping (ORB-SLAM3's `bLarge`: 100 inliers, 25 keyframes, 4 iterations). VI-BA only, so refused without
an IMU. Its `active_keyframes` is capped at 100 like the window's and must not be below it; `max_iterations`
at least 1, `initial_lambda` finite and positive. With `boundary: Marginal`, a large window with more active
keyframes than the window's can take the stored prior's keyframe into its active set; it then starts a new
chain at its own boundary rather than keep that prior. At the window's own size the boundary keyframe is
unchanged and the prior is carried.

**Online calibration states in the local VI-BA (opt-in, not scored).**
`mapping.local_ba.online_calibration` holds three states, each off when `None` (the default; the plain
solver runs, unchanged bit for bit): `camera_rotation` (camera 0's IMU-camera rotation offset, which
enters the IMU residual as `T_bc · Exp(−θ)`, so keyframe poses stay in the camera frame; each other
camera's offset to camera 0), `camera_focal` (each camera's focal scale) and `gyro_intrinsics` (the
symmetric correction `ω ← (I + S) ω`, applied by re-integrating each IMU edge from its raw samples; a
window with an edge without samples leaves the gyro state out, counted in
`LocalBaStats::calibration_edges_without_samples`). Their columns border the reduced keyframe system, the
landmarks eliminated as before. Each state has a value prior to the factory value (`value_sigma_deg`,
`value_sigma`, `sigma`) and the camera states a step prior to the estimate the solve starts from
(`step_sigma_deg`, `step_sigma`), so the estimate is a filter across windows; every sigma and its information
`sigma^-2` must be finite and positive. A step that would make a focal scale `1 + s` non-positive or a value non-finite is refused
like a rising cost. The states are estimated only when the oldest free keyframe moves at 0.2 m/s or
faster and the window holds `active_keyframes` free keyframes (VINS-Fusion's gate); otherwise the carried
estimate enters as constants. While the focal state is estimated, stereo depth rows stay out of the solve
(counted in `depth_rows_gated`), since a depth measured under the factory focal would pull the focal
back; the rotation and gyro states and a gated solve keep them, a gated solve reading each depth and its sigma
at the carried focal scale. The estimate lives on the local-mapping
worker, is kept only when the solve's merge is accepted, and starts again from the factory value after a
map reset or a give-up re-seed. It stays inside the local VI-BA: tracking, IMU initialization, full
inertial BA and loop-closure BA keep the factory calibration, while the local VI-BA writes the map back
under the estimate, so with a state away from the factory value the two disagree (a 0.5 % focal is about
1.6 px at 320 px from the centre); sharing the estimate with them is not in this release. With `boundary:
Marginal` the boundary prior is formed under the calibration the solve reads the edge at, and stamped
with it: a solve under another calibration does not reuse it, as it does not reuse one whose edge was
repropagated. Nor does it move such a prior on by eliminating more edges, which would
join the two models under the new stamp, nor walk a prior over the snapshot's edges while it
re-integrates its own (the gyro state); the solve falls back. Needs an IMU; the public `run_local_inertial_ba_with` does not solve a window with
a state on, as it carries no estimate. No clock-offset state: it needs midpoint re-integration, which is
not in this release.

**Session recording and an offline global visual-inertial BA (opt-in, not scored).** The CLI's
`--session-out <file>` records the run (`SlamSystem::set_session_recording`; off by default, when a
run keeps nothing for it). The file is created when the run starts, so a path that cannot be written fails
before the run; a failed write at shutdown is reported after the summary and evaluation, which still
print, and the run then exits non-zero. The dump is a versioned CBOR `SessionDump` (version 2): the live
keyframes, each stamped with the seconds its frame was processed at and an integer `timestamp_ns` (the
source's own stamp for EuRoC and Hilti files, else the nearest ns), tagged with the map seed it was built
after, whether that seed's world was the inertially aligned one at the dump, and whether the online IMU
chain restarted at it (a relocalization jump); their undistorted observations with octave and stereo
depth; the landmarks; the rig, with no camera-to-IMU extrinsic when it has none; the pyramid factor;
gravity; and the IMU samples the live buffer kept. `kornia-slam --config <run> offline-ba --session <file>
--trajectory-out <file>` then solves one global VI-BA over it (`mapping::global_vi_ba`, after
ORB-SLAM3's `FullInertialBA`: landmarks eliminated by Schur, a sparse keyframe system, an IMU edge per
consecutive keyframe pair of one IMU-initialised seed with no chain restart between them, re-integrated
once its bias moves past the first-order range; a gauge prior per connected component on position and
yaw, and on roll, pitch and, without a depth row, scale for a component with no IMU edge, rebuilt when
an outlier stage splits a component; a 10 px then a 3 px outlier stage, the second within any iteration
budget) and writes each keyframe's solved body pose, `timestamp_ns tx ty tz qx qy qz qw`, the stamp
exactly as the dump holds it; `--report` adds the counters as JSON. A session with no stamped keyframe,
a failed report write, or an online-only flag (`--session-out`, `--evaluate`, `--eval-out`, `--debug`,
`--write-rig-calibration`) with the subcommand is an error. Its settings are the run file's `offline_ba`
section, which the online run never uses but which is validated with the run file: `max_iterations`,
`relative_cost_tolerance`, `outlier_px`, `tight_outlier_px`, `tighten_from_iteration`,
`landmark_damping_floor`, and `calibration` with `time_slices` and the optional states `camera_rotation`
and `camera_focal` (one per camera and time slice, a value prior per slice and a random walk between
slices; a focal scale at or below zero in any slice is refused) and `gyro_intrinsics`, on the online
states' prior types. The observations are weighted by `mapping.local_ba.visual_information` and the depths
as in the local VI-BA (dropped only with a focal state). A dump of another version, a non-finite or
degenerate value (named by field), an observation naming a landmark or camera the dump does not hold, a
dump without an IMU extrinsic, more than 10 000 keyframes, more than 2^25 landmark observer pairs, or a
reduced system, factor or calibration border past 2^25 entries is refused; the factor's nonzeros are
counted from the elimination tree before faer builds its symbolic structure. A truncated or malformed
file is an error. Each capped array holds at most 2^25 values (256 MB), but several are live at once
(the reduced system, its factor, the border and its solve), so a solve at the caps can peak at a few GB.
The solve runs on one thread with faer's `Par::Seq` passed to every call; faer's global parallelism is
not touched. The dump holds no tracked frames, so the output has keyframe poses only, and no clock-offset
state (it needs midpoint re-integration).

Breaking: `KeyframeJob` replaces `newest_marginal` with `local_ba: LocalBaParams` (whose `newest_marginal`
it was). `MappingConfig` gains `local_ba` and is no longer `Eq`. `ViBaParams` gains
`observation_sigma_px` and `report_residuals`, `ViBaResult` gains `residuals`, `LocalBaParams` and
`LocalBaConfig` gain `outlier_erase`, `boundary` and `large_window`, `ViBaParams` also gains `boundary`
and `prior`, `KeyframeJob` gains `tracked_inliers`, `LocalBaMergeResult` gains `erase`, and `ViBaError` gains
`InvalidObservationSigma`. `LocalBaParams` and `LocalBaConfig` also gain `online_calibration`,
`LocalBaStats` gains `calibration_gated`, `calibration_columns` and `calibration_edges_without_samples`,
and `MarginalPrior` gains `calibration`; a struct literal must set the new fields or use
`..Default::default()`. A `Rig` selection refuses a rig of more than 256 cameras (an observation's camera
index is a `u8`).

**After a give-up, a re-seeding frame can relocalize into an older part of the map (opt-in, not scored).**
`tracking_loss.reseed.relocalize_when_lost` (`false` by default, unchanged bit for bit) makes each frame of
a re-seed that keeps the inertial state try relocalization before it seeds a new map. A pose against a
keyframe of an older map segment (a segment begins at each seed of the map) is adopted however far it lies
from the coasted pose: after a give-up the coast's error against that segment is unknown, so the
relocalization's inlier count is the only check. A pose against the segment just lost must still lie within
`relocalization.max_jump_m`. The adopted frame tracks on with no seed keyframe, and the camera-frame velocity
is kept across the jump. The next keyframe gets no IMU edge from the keyframe before it. In the loop
closer's pose graph it joins the keyframe it relocalized against by a loop edge at the loop sigmas, with no
odometry edge across the jump, so a later loop that corrects the given-up segment no longer drags the
keyframes after the jump with it. When that keyframe leaves the map, the edge starts at the nearest live
keyframe of its own odometry chain instead (newer first, never across a re-seed or an earlier rejoin); with
none, the keyframe takes an odometry edge from the keyframe before at sigmas no
smaller than the jump from the coasted pose (and `relocalization.max_jump_m`) and its rotation. When culled
keyframes move their gaps onto one keyframe, it keeps the larger of each sigma; a re-seed after the
relocalization gives it an odometry edge at those sigmas instead of the loop edge. The keyframe also rejoins the older segment, so a loss before it leaves the segments as
they were. A `while_lost` relocalization adopted before that keyframe moves the loop edge, and the rejoin,
to the keyframe it relocalized against. Under `keyframes.stillness` the still-device detector is not reset
by the jump, as it is not by a give-up: the adopted frame has no last keyframe, so the detector's run ends,
and the first tracked frame asks for a keyframe on quality, which the `Gate` never withholds. The knob needs `reseed.keep_inertial` and loop closing's vocabulary, and validation refuses it
without either. It fires only on the give-up frame and the frames of a stalled seed. On the first give-up
every keyframe is in the segment just lost, so a jump past `max_jump_m` is adopted only from the second
give-up on. Each tried frame costs up to 5 candidate solves. A false relocalization moves the trajectory by
any distance and is not detected; whether the knob helps on real sequences is untested.
`RunCounters::relocalizations_after_give_up` counts adoptions, and the CLI appends it to the
`[summary] tracking` line only when it is not 0. The config header's `re-seed` line ends with
`, relocalizes when lost` when the knob is set.

Breaking: `RecoveryConfig` gains the public field `relocalize_when_lost`; a struct literal must set it or use
`..Default::default()`. `ConfigError` gains `LostRelocalizationWithoutKeptInertialState`.

**Relocalization can run on every lost frame, and draw its hypotheses on the whole rig (opt-in, not scored).**
`tracking_loss.relocalization` holds three settings whose defaults are the previous behaviour, unchanged
bit for bit. `while_lost` (`false`) also tries relocalization while the IMU is trusted. By default a lost
frame only tries it while the IMU is not trusted, and coasts otherwise. With `while_lost` a relocalized
frame does not end the loss: the lost clock runs on until a frame is tracked (one the pose gate accepts),
and a loss past its grace period gives up instead of relocalizing again. An adopted pose keeps the inertial
state. Under `reseed.keep_inertial` it also drops the tilt history, whose force was rotated by the attitude
before the jump. Its world velocity turns with the pose, so the camera-frame velocity is unchanged. The next
frames, up to the next keyframe, take their velocity and bias from the coast and the last keyframe, not
from the relocalization keyframe, even when that is the last keyframe, whose stored velocity is from before
the jump; a local-BA correction of such a reference moves the tracking pose and leaves the velocity. The
first keyframe after the jump gets no IMU edge from the keyframe before it, which would hold the jump rigid:
it starts the next edge, and joins the keyframe before it in the loop closer's pose graph at no less than
`max_jump_m` and the relocalization's rotation. `solver` (`PrimaryEpnp`) picks how hypotheses are drawn.
`PrimaryAp3p` uses AP3P on the primary
camera: three points per sample, not five, so at one inlier in five, 300 draws hold a clean sample with
probability 0.91 instead of 0.09. `RigAp3p` matches the features of every rig camera. It draws AP3P on the
camera with the most matches through `kornia_3d::pnp::rig::ransac_lifted_ap3p`, scores the hypothesis on
the rays of every camera, and refines it by rig PnP on its RANSAC inliers, keeping the refined pose only when
it keeps at least as many inliers within the refine's final threshold, so a frame whose primary camera sees
too little can still relocalize. Its ray residuals assume square pixels (`fx` scales both axes). `max_jump_m` (`0.5`) is the farthest a relocalized pose may lie from the coasted one. It
replaces the constant `RELOCALIZATION_MAX_JUMP_M`, and is the only check on an adopted pose. Each
non-default knob needs loop closing's vocabulary, and the config header prints a `relocalization` line
only when one is set. `RunCounters::relocalizations_while_lost` counts adoptions made while the IMU was
trusted. The CLI appends it to the `[summary] tracking` line only when it is not 0.

Breaking: `TrackingLossConfig` gains the public field `relocalization` (`system::LostRelocalization`) and
`tracking::relocalization::RelocalizationConfig` gains `solver`
(`tracking::relocalization::RelocalizationSolver`); a struct literal must set them or use
`..Default::default()`. `ConfigError` gains `RelocalizationWithoutVocabulary`.

**The still-device detector's view check starts at a carried keyframe.** When a run is carried across
a keyframe inserted on a still frame, the rotation integrated for the gyro view check now starts at
that keyframe's stamp. Before, the first chunk after the carry also counted the rotation from before
the keyframe, which could close a still run early (one extra keyframe, never a false "still").

**A still-device detector can hold back keyframes while the rig rests (opt-in, not scored).**
`keyframes.stillness` (`Off` by default, unchanged bit for bit) runs a detector that judges each
frame still when no voter says moving and one vouches for rest: the image, or a quiet IMU when the
frame has no image vote, once the inertial state is initialized and only inside a run the image
already vouched for (constancy cannot tell rest from constant velocity, so it only carries rest the
image observed forward). The image vote is the median of `d² / 2` over at least 20 primary-camera
matches against the last keyframe, `d` the pixel displacement, assuming 1 px of keypoint noise per
view; it is still under `ln 4 + 3.09 · 2 / √n` (2.0 px of shift at 100 matches, 2.35 px at 20).
The IMU judges the run since the last keyframe in 0.5 s chunks by constancy tests at 99.9 %, and
once the gyro bias is known, by the rotation integrated since the keyframe, using only samples up
to the frame's stamp; it vouches for a frame only up to the judged end plus the gap of a sample hole
(5 sample periods), as later samples are untested. Under `Gate` the config header prints
`max_interval_sec` as "a time ask after N s", since a still frame defers it. Any "moving" vote
closes the run until the next keyframe. `Observe` only counts; `Gate` withholds bound asks (the
frame and time bounds, and keyframes while lost) on still frames until a heartbeat: 3 s after the
last keyframe once the inertial schedule settled, 0.5 s before. Quality asks (reference ratio,
empty reference, parallax) always insert. Limits: windowed-flow frames (`klt_first` on
`WindowedU8` with `AnalyticGn`) give no image vote, since their matches index flow seeds, so a run
of those alone is never still; on the lost path the IMU only carries a run the image opened before
the loss; without an IMU `Gate` lets no bound ask through while the image says
still, as the heartbeat bounds an IMU edge. `SlamSystem::run_counters().stillness`
(`system::StillnessCounters`) tallies the detector, and the CLI prints a `[summary] stillness`
line only when it ran; the `[summary] tracking` line is unchanged.

Breaking: `KeyframePolicy` gains the public field `stillness` (`tracking::Stillness`); a struct
literal must set it or use `..KeyframePolicy::default()`. `KeyframePolicy::asks` and
`tracking::KeyframeAsks` split the keyframe decision into bound and quality asks;
`should_insert_with` returns `asks(..).any()`, the same decision as before.

**Tracking judges each pose against the IMU, and a refused frame changes nothing it should not.**
With an IMU, a tracked pose is now tested against the inertial prediction before it becomes the
state: `δ = Log(T_pred⁻¹ T)`, with `T_pred` predicted from the last keyframe's state over this
frame's window, against that prediction's covariance (the local VI-BA's newest
keyframe marginal, propagated along the keyframe IMU edges and this frame's window) plus the
pose's own visual covariance, at χ²₆ 99.9 % times a consistency scale read from the last 200
accepted frames (after OpenVINS). A refused pose coasts as a tracker reject does. A frame's
optical-flow tracks, velocity, bias and pose-inertial prior are now written only once its pose is
accepted. The rest of the tracking-loss policy moves into the run file, and the tracking
estimators gain opt-in modes.

Behaviour changes on the default path:
- `tracking_loss.pose_gate` defaults to `Innovation((mode: Reject))`. A pose is judged only when the
  IMU is initialized and trusted and predicted this frame, a VI-BA marginal chains to the last
  keyframe, and 50 accepted frames fed the scale; runs without an IMU are not judged and are
  unchanged bit for bit. A judged pose or covariance that is not finite, or a statistic that
  overflows, is refused, even while the scale warms up. A lock-free flow frame (`klt_first`, `WindowedU8`, `AnalyticGn`) is not
  judged: its matches index the flow seeds, not an ORB frame's keypoints.
  A flow frame the gate refuses counts as `FlowCounters::flow_refused`, so the flow buckets still
  sum to the deferred frames.
  When the ORB extraction a refused flow frame needs fails, the frame's innovation and
  pose-inertial tallies and the covariance trust are restored with its velocity and bias, so
  the retry counts once.
  The VI-BA marginal is kept with the world epoch its merge wrote into; after a loop correction,
  an inertial alignment or a map reset it is not propagated (the gate fails open) until the next
  VI-BA reports one. Local BA then also computes the newest keyframe's marginal: one more
  undamped system build and dense Cholesky per VI-BA (about +5 ms at 5 keyframes on the unit
  fixture). **Not scored on a dataset**: the expected refusal rate is about 1 in 1000 judged frames
  on a consistent sequence; `Observe` and `Disabled` remain selectable.
- A frame stamped at or before the previous processed frame is refused with
  `ProcessError::NonMonotonicTimestamp`, before any state changes. The CLI skips such frames,
  reports the first, and prints `[summary] input frames_skipped_stamp_not_advancing=N`; EuRoC and
  TUM-VI stamps strictly increase, so their runs are unaffected.
- Stored poses stay rigid: a rotation whose defect `max |RᵀR − I|` exceeds 1e-6 is projected onto
  SO(3) (`Pose3d::orthonormalized`) at the BA and pose-graph writebacks, the reference
  correction, both motion models and the rig PnP start. One f32 round trip leaves about 1e-7 and
  100 trips do not compound it, so only a genuinely scaled rotation changes.
- An IMU sample whose gyro or accel reading is not finite is dropped at the buffer, as one with a
  non-finite timestamp already was: it would enter every window and keyframe edge spanning it.
- With `frontend.klt_prediction` enabled, a lost frame searches the full optical-flow pyramid
  instead of the shallow predicted one.

Opt-in (defaults unchanged, not scored on a dataset):
- `tracking.imu_trust: Covariance(search_sigmas)` trusts the IMU prediction while that many
  propagated pixel sigmas fit inside the widest projection search, instead of after a fixed time
  since initialization; a frame whose window held no IMU sample (a visual guess) is not trusted.
- `tracking.pose_inertial: LastKeyframe | OrbSlam3` refines each tracked pose with ORB-SLAM3's
  pose-inertial solve (the idea of PR #195, credit Astik), with
  `tracking.pose_inertial_min_inliers: Visual | WithPrediction`. The pose gate judges the visual
  pose before the solve (the fused pose already holds the inertial prior), and the solve runs
  only on a pose the gate accepts. An accepted solve keeps only its inlier matches, as ORB-SLAM3 drops
  the solve's outliers.
- `tracking_loss.reseed: (keep_inertial: true)` keeps gravity, the biases and the metric scale
  across a give-up of an inertially initialized map from a stereo or rig capture, so the next
  map tracks inertially at once. It starts at the coasted pose, with its velocity and an IMU
  edge bridging from the last keyframe at 100x covariance, when the coast averaged under 4 m/s
  over the gap and over the last 10 s (a world or loop correction restarts both windows, a
  relocalization the runaway one); otherwise at the last tracked camera centre with the gyro
  attitude, at rest, unbridged. A seed tilted more than 10 deg from the measured specific force
  is levelled about its centre when that force is within 0.151 m/s² of g (a sustained
  acceleration is not a tilt), and a bias outside 0.5 m/s² or 0.3 rad/s is zeroed and holds the
  seed unbridged. A give-up before an accepted VIBA2 starts cold, as ORB-SLAM3 resets before it.
  `seed: Held` always holds the seed. `min_seed_points` and `min_cold_start_points` (both 50 by
  default) set the stereo points a re-seed and a cold start need. With the default
  `keep_inertial: false` a give-up resets as before.
- After a kept re-seed, the pose-graph odometry edge into the new map's first keyframe takes the
  larger of its drift sigmas and the gap's: the bridge edge's preintegrated position and
  rotation sigmas, the position plus `0.1 m/s · t + ½ · 0.2 m/s² · t²` for the anchor velocity
  and accel bias errors over the bridge's `t` and the rotation plus `0.08 rad/s · t`, or when
  unbridged 4 m/s times the time `t` since the last keyframe (for a held seed, since its pose
  was last tracked) and a rotation sigma of `σ_g √t + 0.3 rad/s · t` (at least the levelling
  angle of a levelled seed). A culled re-seed keyframe's gap moves to the next live keyframe,
  keeping the larger sigmas. Without a re-seed the graph is unchanged.
- `SlamSystem::run_counters()` reports the estimators' decisions; the CLI prints a
  `[summary] tracking` line when any is non-zero, which with the default gate is every
  inertial run.

Breaking: `OrbTuning::loss_recovery` is removed; its five settings are
`OrbSlamPipeline::tracking_loss.grace` (RON `tracking_loss: (grace: (...))`), range-checked
(`min_keyframes_for_grace` at most 1000), and the
run header prints them only when they differ from the defaults. New configuration sections
`tracking_loss` (with `tracking_loss.reseed`: `system::{RecoveryConfig, SeedPlacement}`) and
`tracking`. New variants `ProcessError::NonMonotonicTimestamp`,
`ConfigError::{InertialKnobWithoutImu, HeldSeedWithoutKeptInertialState,
PoseInertialMinInliersWithoutSolve, PoseInertialWithLockFreeFlow}` and `MapProjectionRejectReason::{RotationGap, TranslationGap}`.
`kornia-factors` gains `preintegration::propagate_state_covariance` (a non-finite input gives a
non-finite covariance, `None` only for a singular finite Jacobian) and
`reprojection::residual_and_pose_jacobian`; `ViBaParams::newest_marginal` and
`ViBaResult::newest_marginal` are new, and `LocalBaMergeResult` gains `newest_marginal` and
`world_epoch`.

**Loop closing solves through a pose graph and can run in the background.**
Accepted loops are solved on a pose graph of the map's keyframes, built at each
solve. With the default `graph: (information: ScalarWeights)` the solve is
bit-identical to `optimize_pose_graph`'s; `Drift(odometry, loop_sigma_m,
loop_sigma_rad, loop_cauchy_scale)` makes odometry edges a random walk in path
and puts loop edges under a Cauchy kernel. `Drift` has no defaults: every field
is written out, and the sigmas are range-checked. `execution` picks where the
solve runs: `Synchronous` (default) as before; `Asynchronous` on a
`slam-loop-closing` thread, written back at a frame boundary; and
`AsynchronousReplay(frames: N)`, solved inline and written back `N` frames
later through the background path, so background runs replay identically;
`FollowMapping` follows the local-mapping execution. The background modes are
opt-in: they differ from `Synchronous` in that the camera follows the
correction most of its local landmarks take, fusion is planned on a copy of the
loop neighbourhoods and re-checked at writeback, and keyframes created during
the solve are not fused. `SlamSystem::finish()` writes back a solve still in
flight at the end of a run; the CLI calls it after the last frame.
`LoopClosingConfig` gains an odometry consistency gate (`odometry_gate`) and a
temporal consistency rule (`temporal_consistency`), both `Disabled` by default
and set from Rust only; `LoopOdometryGate::sim_fitted()` is fitted on one
simulated run. With debug on, `[loop-reject]`, `[loop-time]` and, for the
background modes, `[loop-apply]` lines report each rejected candidate and
where a loop's time went. `Map::apply_graph_correction` writes a solve made
from an earlier snapshot, and `Map::merge_map_points_by_records` merges two
landmarks at a cost independent of the map's size.

Behaviour changes on the default path:
- A solve that is not usable now reports `PgoFailed` with the reason before
  `Accepted { applied: false }`; before, it was a silent `applied: false`.
- A solve stopped at the iteration cap without converging is now written back
  when its cost and the new loop's residual both fell, with the default
  `ScalarWeights` as with `Drift`; before, every capped solve was refused. The
  f32 solve reaches its optimum, then trades noise near its stop rule until the
  cap. A capped solve whose cost or new loop's residual did not fall is still
  refused, and solves that converge are unchanged.
- After a map reset or a keyframe removal, loops whose keyframes left the map
  are dropped before the next solve; before, every later solve failed with
  `MissingLoopKeyframe`.

Breaking: `LoopClosingMode::Enabled` gains the `graph` and `execution` fields
(both optional in RON), and `LoopClosingMode` is no longer `Eq`. The
replayed background execution is `AsynchronousReplay`; the name `Deferred`
used on development branches is refused.
`PoseGraphCorrectionError::ObsoleteWorldFrame` and `BuildError::LoopWorker` are
new variants. `LoopClosingConfig` gains `odometry_gate`, `temporal_consistency`
and `graph`. The configuration header prints the pose-graph information and a
non-default execution on the loop-closing line. None of this has been
evaluated on datasets in this change.

**Optical-flow-first tracking, off by default.** Three new `frontend: Orb(..)`
knobs; each default reproduces the previous behaviour, and the configuration
header prints a line only for a knob away from its default:
- `klt_first: Disabled` (default) or `Enabled(min_tracks: N)`: a frame between
  keyframes is tracked from its optical-flow survivors alone, without ORB,
  when at least `N` of them carry a map point; ORB runs when that pose is
  refused, too few survivors remain, or a keyframe is due. A multi-camera rig
  and a raw fisheye primary extract ORB on every frame. `SlamSystem::flow_counters` reports what became
  of the deferred frames, and the CLI prints them as one `[summary] flow` line
  at the end of a `klt_first` run.
- `klt_kernel: F32` (default, kornia-imgproc's f32 LK) or `FixedPointU8`.
- `klt_prediction: Disabled` (default) or `Enabled(max_level, max_iter)`: with
  a trusted inertial prediction, flow starts each track at its map point
  projected at the predicted pose and searches fewer pyramid levels. Raw
  fisheye primaries keep the full search.

The flow pyramid of the current frame is kept for the next one, with
bit-identical flow; `SlamSystem::tracking_timings` reports the pyramid build
and the LK solve. These knobs have not been evaluated on datasets in this
change; `klt_first` stays off in every shipped configuration.

**Window-only optical flow, off by default.** `klt_kernel: WindowedU8` runs
optical flow on cached per-track templates with kornia-imgproc's window-only
fixed-point LK, on long-lived flow workers, one shard each. Nine new
`frontend: Orb(..)` knobs; each default reproduces the previous behaviour, and
the header prints a line only for a knob away from its default:
- `flow_threads: 1` (default): threads of the `WindowedU8` flow step, the
  tracking thread included: 1, the rig's camera count, or one more. Above 1
  it needs `WindowedU8` and `klt_rig: AllCameras` on a rig.
- `klt_rig: PrimaryOnly` (default) or `AllCameras`: flow tracks every rig
  camera, and `klt_first` then reaches a multi-camera rig; `AllCameras` needs
  `sensors.cameras: Rig`. `klt_first` with `AllCameras` is refused on raw
  fisheye rig cameras; the default frontend and `PrimaryOnly` build on them.
- `klt_window: 21` (default): LK window side, odd, at most 63; other sizes
  need `FixedPointU8` or `WindowedU8`.
- `klt_retry: Off` (default) or `CoarseLevel(max_level)`,
  `forward_backward: Off` (default) or `Enabled(max_round_trip_px, max_iter,
  every_n_frames)`, `track_refill: Off` (default) or `Enabled(per_camera,
  min_spacing_px, refill_below, border_px)` (Shi-Tomasi and sub-pixel corners
  from kornia-imgproc): need `WindowedU8`.
- `adopt_landmarks: false` (default): new keyframe landmarks become tracks.
- `gyro_guess: Off` (default) or `RotatedRay`: a track without a map point
  starts at its last ray rotated by the gyro; on `F32` and `FixedPointU8` it
  rides the trusted predicted search, so it needs `klt_prediction`.
- `flow_pose: RansacPnp` (default) or `AnalyticGn(max_iter)`: a flow-only
  frame's pose by Gauss-Newton from the prediction (kornia-3d's
  `refine_pose_lm_analytic`), RANSAC PnP below `min_inliers`; on `WindowedU8`
  it reads the tracks' stored landmark positions without the map lock, and
  the flow step, the seeds and the track update of a warm flow-only frame
  allocate nothing (landmark adoption after a keyframe does).

`TrackingTimings` gains the `flow_*` stages and per-shard `shards`;
`BuildError::FlowPool` reports a flow worker that cannot start. These knobs
have not been evaluated on datasets in this change.

**One guided epipolar matcher for keyframe growth and the rig overlap.** Both
now match descriptors, guard the epipole and gate on the octave-scaled
chi-square band with one implementation; keyframe growth is bit-identical.
The rig overlap triangulates with kornia-3d's two-camera midpoint
triangulation and per-octave thresholds, and gains the epipole guard, so
`cameras: Rig` overlap matches and their landmarks change. Mono and stereo
runs are unchanged. A failed frame preparation now leaves the frontend
observation of the last frame intact.

**A sensor rig is a list of cameras.** `SensorRig` now holds `cameras()`, the
primary first, each a `RigCamera` with its lens model (`kornia_3d::camera::Camera`:
pinhole, Kannala-Brandt or Fisheye624), its image size and its pose
`primary_from_camera` in the primary frame. Build one with
`SensorRig::mono(model, size)`, `SensorRig::rectified_stereo(camera, size, baseline_m)`
or `SensorRig::from_cameras(cameras)`, which refuses a list that is not a rig
(`RigError`). The fields `camera`, `stereo_baseline_m` and `fisheye` and the
constructors `new`, `with_stereo_baseline` and `with_fisheye` are removed:
read `rig.primary().pinhole()`, `rig.rectified_stereo_baseline_m()` and
`rig.primary().is_fisheye()` instead. A rig is stereo only when it is exactly a
rectified pair, and only `cameras: Stereo` runs it as one. `ConfigError::FisheyeStereo`
is removed: a fisheye camera is never part of a rectified pair, so stereo over it
is `MissingSensor("stereo cameras")`. Mono, stereo and fisheye runs are unchanged.

**A rig calibration file any source can load.** `kornia_sensors::rig_calibration`
(feature `serde`) reads and writes a RON file with each camera's lens model
(`Pinhole`, `KannalaBrandt` or `Fisheye624`), image size and `primary_from_camera`,
plus the primary's `camera_to_body` and the IMU noise; `RigCalibration::to_sensor_rig`
builds a rig from the file alone, refusing non-rigid transforms, unusable intrinsics or
IMU noise, and a written file reads back bit-equal. In the app,
a run file's `rig_calibration` replaces the source's cameras (it must hold as many
cameras as the source yields images per frame, each of the source's image size), and its IMU extrinsic and noise when
the source has an IMU; `--write-rig-calibration <path>` writes the opened source's rig
as such a file and exits. Omitted, every source keeps its own calibration.

**Tracking a non-rectified multi-camera rig.** `cameras: Rig` tracks every camera
of the source's rig, each with its own lens model and extrinsic, without
rectification (ORB-SLAM3's non-rectified stereo): the first two cameras are matched
and triangulated inside the image region they share, and tracking, mapping and
bundle adjustment observe a landmark once per keyframe and rig camera. Rig cameras
may be pinhole (with radtan distortion) or raw fisheye. Feed a capture with
`SlamSystem::process_rig(timestamp, &[images…])`, one image per camera in rig order.
Breaking for code that matches or builds these types: `CameraSelection::Rig` and
`ProcessError::{RigRequired, NotARig, RigImageCount, RigSizeMismatch}` are new
variants, `Frame` gains the field `rig: RigFeatures`, `LandmarkObservation`
gains `camera`, `ViBaParams` gains `rig_views` and `observation_views`, and
`tracking::local_map::landmarks_in_frustum` takes the camera's raw fisheye model
(`None` keeps the old pinhole test). The selection, not the rig, decides the layout: a rectified pair
selected as `Rig` takes rig captures only.

**EuRoC as a two-camera rig, and a LaMAria source.** In the app, `cameras: Rig` on
EuRoC yields raw cam0 + cam1, each with its own radtan model and `T_BS`. The new
`Lamaria` source reads the pinhole ASL export (or raw Aria fisheye images with
`images: RawFisheye`) and offers both SLAM cameras as a rig; both sources build
their rig through the same checks a rig calibration file passes. Examples:
`configs/euroc-rig-imu-loop.ron`, `configs/lamaria-mono-imu.ron`,
`configs/lamaria-rig-imu.ron`. The Hilti reader no longer parses its unused `cam1`
stream; a calibration file with a `cam1` block still loads.

Every default is unchanged: runs that do not select `Rig` behave as before.

**Fixed-point table rectification.** `kornia_slam::rectify::StereoRemap` rectifies a
raw stereo pair through precomputed kornia-imgproc remap tables on the calling thread,
without allocating; `RemapQuantisation::Q10Trunc` gives the same bytes as
`StereoRectifier::rectify_left` / `rectify_right`. The app's run-file key
`rectification: FixedPoint` selects it for the EuRoC, MCAP and OAK-D stereo sources;
the default, `RemapF32`, is the previous path.

**Bundle adjustment is grouped under `mapping::ba`.** A move with no change in
behaviour: `kornia_slam::mapping::bundle_adjustment` is now
`kornia_slam::mapping::ba`, and `kornia_slam::mapping::vi_ba_schur` is
`kornia_slam::mapping::ba::schur`. Item names are unchanged, so only the module
path in a `use` needs editing.

**IMU, wheel-odometry and stationary factors move to a new `kornia-factors` crate.**
Their residuals, Jacobians, information matrices and the Huber cost the VI-BA
factors share no longer live inside `kornia-slam`'s mapping module, so another
estimator or solver can use them without the SLAM pipeline.
`kornia_slam::mapping::vi_ba_schur::ImuFactor` is now
`kornia_factors::inertial::preintegration::ImuFactor`, built with
`ImuFactor::new(from, to, preintegrated)`;
`kornia_slam::mapping::wheel_odom` is now `kornia_factors::wheel_odometry`,
`kornia_slam::mapping::stationary` is `kornia_factors::inertial::stationary`, the
keyframe state the inertial factors read is `kornia_factors::inertial::NavState`, and
the SE(3) relative-pose residual the wheel and stationary factors share is
`kornia_factors::relative_pose::residual_and_jacobian`. `WheelOdomMeasurement`
now holds the `kornia_sensors::wheel::PlanarMotion` that `WheelPreintegration`
produces: `WheelOdomMeasurement::new(motion)` replaces `new(delta, covariance)`,
and `delta` / `covariance` are read through `motion`.

**Stereo-inertial tracking rides through fast motion instead of resetting.**
Once the IMU has settled, a tracking failure now coasts on the inertial
prediction for up to 5 s (was 1 s, ORB-SLAM3's `time_recently_lost`), keeps
inserting stereo keyframes at the predicted pose every 0.2 s so the map covers
the view the camera turned to, and widens the projection search at once
rather than over several seconds (without a settled IMU it still widens
gradually: a wide search around a constant-velocity guess accepts wrong
matches). On EuRoC V2_03 stereo+IMU the system no
longer resets (21 resets before, ATE 1.66 m → 0.88 m with synchronous
mapping); the other ten sequences are unchanged. `MapProjectionConfig::max_search_scale` is renamed
`lost_search_scale`, and `TrackingLossRecoveryPolicy` gains
`keyframe_interval_while_lost_sec`.

**Visual tracking relocalizes against the map.** When tracking fails without a
settled IMU (stereo or mono only, or before inertial initialization), each lost
frame is scored against the keyframe database, matched against the best
candidates, solved with PnP RANSAC and refined against the candidate's local
map; 50 inliers resume tracking where the map already was instead of starting
a new one. It uses the loop closer's vocabulary, so it runs when loop closing
is enabled. On EuRoC V2_03 stereo-only, resets drop from 22 to 18 (ATE
1.72 m → 1.27 m).

**Weak pose estimates no longer teleport the trajectory.** With a settled IMU,
a frame now needs 15 inliers (ORB-SLAM3's inertial threshold) instead of 10
before its visual pose replaces the inertial prediction
(`MapProjectionConfig::min_inliers_with_prediction`), and a relocalized pose
more than 0.5 m from the motion model is refused. On EuRoC stereo+IMU the
largest frame-to-frame jump against ground truth drops from 1.30 m to 0.04 m on
V2_01 and from 1.01 m to 0.51 m on V2_03; jumps above 30 cm on V2_03 go from 15
to 5.

**Monocular initialization no longer waits forever on a stale reference.** A
bootstrap reference that fails to match more than ten frames in a row is
replaced by the current frame. EuRoC MH_02 and MH_05 previously never
initialized in mono or mono+IMU (0% of frames tracked); they now track 95–99%
of frames, and V1_03 mono goes from 10% to 83%.

**TUM-VI sequences.** The app reads TUM-VI's `dataset-*_512_16` exports
(`source: TumVi((data: …))`), monocular on the raw fisheye with the IMU, and
evaluates against motion capture. 16-bit images are reduced to 8 bits, and the
Hilti reader gains the IMU when its images are not rotated.

**Mono+IMU keeps mapping while it coasts too.** Keyframes inserted at the
inertial prediction while lost now include monocular ones, which local mapping
triangulates against their neighbours. On EuRoC mono+IMU, ATE drops from
0.96 m to 0.33 m on V1_02, 1.51 m to 0.62 m on V1_03 and 1.72 m to 0.79 m on
V2_01, with fewer resets; jumps above 30 cm rise on V1_03 and V2_01, where the
coasted pose snaps back as vision returns.

**EuRoC stereo pairs are matched by timestamp.** The source paired left and
right images by position, which is off by one frame for all of MH_04 and
drifts through V2_03's dropped left frames; stereo results on those two
sequences were invalid.

**Runs are defined by a configuration file.** The CLI takes one RON run file,
`kornia-slam --config run.ron`, with a `source` (EuRoC, Hilti, MCAP, OAK-D or
UVC: paths, frame range, calibration) and a `system` (sensors, ORB settings,
keyframe policy, local-mapping execution, loop closing). `configs/` has an
example per source, and relative paths resolve against the run file. Invalid
settings, and sensors the source cannot provide, are rejected before any data
is read. `--evaluate` refuses a source without ground truth instead of scoring
the trajectory against itself. **Breaking (CLI):** the source subcommands
(`euroc`, `hilti`, `mcap`, `oakd`, `uvc`) and their flags, and
`--n-keypoints`, `--local-mapping`, `--vocab`, `--apply-pgo`, `--stereo` and
`--imu`, are removed: `euroc --data D --stereo --imu` becomes
`source: Euroc((data: "D"))` with
`system: (version: 1, sensors: (cameras: Stereo, imu: true))`.

**One configuration, one construction call, one processing call.**
`SlamSystem::build(config, rig)` assembles the system from a `SystemConfig` and
the source's calibrated `SensorRig`; `SlamSystem::process` takes a `SensorFrame`
of images and IMU samples. The system now owns ORB extraction, stereo matching,
fisheye keypoint mapping and frame history; `frontend_observation()` exposes
the raw-image keypoints and extraction time, and `tracking_duration()` the time
spent in tracking and mapping. `SystemConfig` loads from RON behind the
optional `serde` feature. Algorithm tuning (two-view initialization, map
projection, loss recovery, loop correction) is set from Rust through
`OrbSlamPipeline::tuning` and kept out of the file format. Loop closing is one
setting, `Enabled(vocabulary: …)`: accepted loops are always corrected, and it
needs stereo or IMU input. Stereo systems back-project close keypoints within
35 baselines by default (`frontend.stereo_close_depth`); `SlamConfig` left this
off unless the caller set it. `kornia-sensors` gains `SensorFrame`, so sources
can produce input without depending on `kornia-slam`, and `SensorRig` gains an
optional fisheye model for sources that supply raw fisheye images.
**Breaking (library):**

| Removed | Replacement |
| --- | --- |
| `SlamConfig`, `SlamSystem::new`, `SlamSystem::with_rig` | `SlamSystem::build(SystemConfig, SensorRig)` |
| `SlamConfig::{two_view_init, map_projection, tracking_loss_recovery}` | `OrbSlamPipeline::tuning` |
| `SlamConfig::{keyframe_policy, local_mapping}` | `OrbSlamPipeline::{keyframes, mapping.execution}` |
| `SlamConfig::stereo_close_depth_m` (default off) | `OrbFrontendConfig::stereo_close_depth` (default 35 baselines) |
| `SlamConfig::pgo`, `SlamSystem::set_vocabulary` | `LoopClosingMode::Enabled { vocabulary }`, with `tuning.loop_correction` |
| `SlamConfig::debug` | `SlamSystem::set_debug` |
| `SlamSystem::set_imu_extrinsics` | IMU calibration on the `SensorRig` |
| `SlamSystem::process_frame` (prepared features) | `SlamSystem::process(SensorFrame)` |
| `LoopClosingConfig::require_imu_initialized` | derived from the rig |
| `kornia_slam::initialization::inertial` and its re-exports (`ImuInitializer`, `ImuInitConfig`, `ImuInitResult`, `AlignedTrackingState`) | `kornia_slam::inertial`, which also owns the runtime IMU state |

`SlamSystem` no longer accepts features computed outside it; such callers pass
images, or compose the tracking and mapping building blocks directly, which
remain public. `TwoViewInitConfig::default()` now carries the triangulation
gates the runtime used (`max_midpoint_gap` 0.25, `max_reprojection_error` 3.0).

**Loop correction replays identically.** Loop-verification RANSAC now uses a
fixed seed, so runs with loop correction and synchronous local mapping
reproduce exactly.

**Keyframe culling.** The keyframe count no longer has to grow without bound.
`mapping::culling::cull_redundant_keyframes` removes keyframes whose live
landmarks are, by at least 90 %, each seen by three other keyframes at most one
pyramid level coarser (ORB-SLAM3's local-mapping code; set
`scale_level_tolerance = 0` for its paper's "same or finer scale"), never the
first keyframe nor the newest few. Removal is a canonical map operation, `Map::remove_keyframe`:
every landmark record, reference and derived geometry is repaired, and the IMU
edges on each side are merged into one, re-preintegrated from their raw samples
(ORB-SLAM3's `MergePrevious`); a keyframe at an end of the IMU chain is refused.
Wheel-odometry factors, which the caller holds, are composed across a removed
keyframe (`WheelOdomFactor::compose`, with first-order covariance
propagation), or the keyframe is kept. Opt-in: nothing calls it by default.
Landmarks are not bounded by it: a retired landmark keeps its slot in
`Map::map_points` (ids are never compacted or reused) and `remove_keyframe`
walks every slot, so a map that only ever culls still grows by one slot per
landmark created, and each removal costs time in that count. A long-running
caller still needs a whole-map reset (`clear_active`) on some bound, such as
`map_points().len()`. The `max_merged_imu_span_sec` default (3 s) is
ORB-SLAM3's limit for an initialized IMU; cull before initialization only with
0.5 s. In stereo keyframes the redundancy count covers every live landmark
unless `stereo_close_depth_m` is set: set it to the frontend's stereo close
depth for ORB-SLAM3's rule, which counts only close stereo points so that far
and mono-only points cannot cull the keyframe holding the only close ones.
`KeyframeRemoval`, what `remove_keyframe` reports, is `#[non_exhaustive]`.
**Behaviour change for culling callers:** keyframe slots were stable before
(nothing removed a keyframe); `remove_keyframe` shifts every slot after the
removed one down, so a caller that enables culling must not hold slot
positions across it (keyframe ids keep their meaning). Otherwise additive.

**Parallax-based keyframe insertion.** `KeyframePolicy::min_parallax_px`
inserts a keyframe once the median rotation-compensated parallax since the last
one reaches a threshold (`tracking::median_parallax_px` measures it;
`tracking::median_compensated_parallax_px` is the same median over pixel
pairs a caller already has), so with `max_frames_between = usize::MAX` a
parked camera stops adding keyframes. The reference-ratio and weak-tracking
rules still apply. Off by default, so insertion is unchanged; `SlamSystem`
measures parallax only when it is set. In a system file it is
`keyframes.min_parallax_px` (`None` by default, checked finite and positive
when set). `KeyframePolicy::max_interval_sec` forces a keyframe once that long
has passed since the last one (`keyframes.max_interval_sec`, `None` by
default). An inertial system with `max_frames_between = usize::MAX` needs it,
and is refused without it (`ConfigError::UnboundedInertialKeyframes`): IMU
samples are buffered until the next keyframe, so a parked rig with no bound
would buffer and rescan the whole stop and bridge it with one IMU edge.
ORB-SLAM3 forces a keyframe every 0.5 s in its inertial modes.
**Breaking:** `KeyframePolicy` gains two public fields, so a struct literal
needs `..KeyframePolicy::default()`. `should_insert_with` takes the new
`KeyframeEvidence`; `should_insert` is unchanged.

**Local BA no longer copies the whole map.** Each local bundle adjustment
captured every keyframe, landmark and IMU factor under the map lock, so its
cost, and the stall it caused tracking, grew with the map. It now captures only
the local window. `BaUpdate::keyframe_biases` reads the bias an update would
write on each captured keyframe, so a caller can refuse an implausible one
before `Map::apply_ba_update`. **Breaking:** `Map::ba_snapshot` takes a
`BaWindow`; use `mapping::bundle_adjustment::local_window` for the standard
selection.

**Wheel odometry in visual-inertial BA.** A ground robot can now constrain
local VI-BA with the planar base motion its wheels measure between keyframes.
`mapping::wheel_odom::WheelOdomFactor` carries the `(dx, dy, dθ)` delta and its
covariance, holds z, roll and pitch stiff, takes the base-to-camera extrinsic
at each end (a moving head makes it time-varying), and has an optional Huber
kernel. Its Jacobians are analytic. The covariance is over `(dx, dy, dθ)` in
base-i axes; `WheelOdomMeasurement::information` rotates it into the
residual's predicted base-j axes, so the chi² is the Mahalanobis distance of
the planar error whatever the turn between the keyframes. With no factors the
solve is unchanged, bit for bit. `visual_inertial_bundle_adjust` refuses a
factor with a non-finite delta or extrinsic or a covariance that is not
positive definite; `run_local_inertial_ba` drops such a factor
(`WheelOdomFactor::is_valid`) instead of losing the whole window update.
**Breaking:** `run_local_inertial_ba` takes a `wheel_factors` slice (indexed
by `Frame::idx`) and `visual_inertial_bundle_adjust` a `wheel_edges` slice
(indexed by keyframe slot); pass `&[]` to keep the old behaviour. `ViBaError`
gains five variants (`WheelFactorOutOfRange`, `InvalidWheelCovariance`,
`NonFiniteWheelFactor`, `WheelFactorSelfLoop`, `InvalidWheelHuber`): a factor
that links a keyframe to itself, or whose Huber threshold or out-of-plane
sigma is not finite and positive, is refused too. The workspace version moves
to 0.2.0.

**Stationary edges for parked robots.** Two keyframes of one stop can now be
linked without IMU preintegration. `mapping::stationary::StationaryFactor`
(with `StationaryGyro`) constrains zero relative pose, zero velocity at both
ends, bias continuity with a random walk scaled by the span, and, when the
caller supplies the mean raw gyro rate of the still span, the gyro bias to that
mean (variance `σ_g²/T + σ_bg²·span/12`); there is deliberately no
accelerometer row, as tilt and accelerometer bias are not separable at rest.
Its pose Jacobians are analytic (the wheel factor's with identity extrinsics)
and checked numerically. It has no span limit:
`cull_redundant_keyframes` composes two stationary factors through a removed
keyframe (`StationaryFactor::compose`) however long the parked span, while
`max_merged_imu_span_sec` keeps capping IMU merges only, so a parked map no
longer fills with keyframes whose ~10 s IMU edges cannot merge. A keyframe at
the boundary between a stationary factor and an IMU edge is removable too: the
stationary factor is dropped and the IMU edge moves onto the still neighbour
(`Map::remove_keyframe_beside_still`, with `StillNeighbour` / `StillSide`),
keeping its interval and samples, so the boundaries every stop leaves no longer
pin keyframes until the map is dropped. Boundaries are judged after every other
candidate, each once per call, so a stop's chain is composed before an IMU edge
takes it over; only a bare chain end is kept.
`KeyframeCullReport::stationary_edges_merged` and
`stationary_boundaries_removed` count both. An IMU edge whose bias link spans
still time outside its samples (a tail edge after a stop, or one moved across
a boundary) records it in `ImuFactor::bias_walk_extra_s`; keyframe merges and
VI-BA repropagation re-preintegrate through `ImuFactor::repreintegrate`, which
adds that walk back (`PreintegratedImu::widen_bias_walk`), instead of
rebuilding a bias link from the samples alone that was orders of magnitude too
stiff. Like wheel factors, stationary factors are held by the
caller, keyed by `Frame::idx`; `bundle_adjustment::local_window_with_neighbors`
captures a window in which a stationary neighbour of the active keyframes is
fixed context, and `run_local_inertial_ba` drops an invalid factor
(`StationaryFactor::is_valid`) instead of losing the window update. With no
stationary factors every solve and every cull is unchanged.
**Breaking:** `visual_inertial_bundle_adjust` takes a `stationary_edges` slice
(after `wheel_edges`), `run_local_inertial_ba` a `stationary_factors` slice
and `cull_redundant_keyframes` an `Option<&mut Vec<StationaryFactor>>` (pass
`&[]` / `None` for the old behaviour); `ViBaError` gains
`StationaryFactorOutOfRange` and `InvalidStationaryFactor`; `map::ImuFactor`
gains the public field `bias_walk_extra_s` (set it to `0.0` for an ordinary
edge) and `KeyframeRemovalError` the variant `InvalidStillNeighbour`. Additive:
`local_window_with_neighbors`, `KeyframeCullReport::stationary_edges_merged`
(the report is `#[non_exhaustive]`), and `kornia_sensors::imu::ImuCalib`
derives `PartialEq`. All of this rides on the already-breaking 0.2.0; none of
it belongs in a 0.1.x.

**A parked window no longer turns a keyframe.** A landmark seen from one
place has no observable depth, and a parked window sees every landmark from
one place. VI-BA inverted each landmark's 3×3 block undamped, so the point
step could fling such a landmark millions of metres out along its ray (or
behind the camera), and the result was written back to the map. When a later
keyframe measured that landmark by stereo, its depth residual was ~1e8 sigma,
and the cheapest way the solver found to lower it was to turn a keyframe by
~90°; downstream this was a VIO pose refused as an 80° jump after hours
parked. Four guards, each with a regression test (the end-to-end one turns a
keyframe by 137° with them reverted):
- the landmark blocks are Marquardt-damped like the keyframe system. This
  bounds the point step (undamped, a parked chain flung landmarks ~1e7 times
  their depth) but does not make the depth observable: over many parked
  windows a depth-free landmark still drifts out along its ray, to tens or
  hundreds of times its depth. The depth gate below is what keeps a landmark
  that got far from turning a keyframe when stereo next measures it;
- a stereo depth row is left out of the solve when, at the start, the
  landmark's depth in that camera is outside `(0, 10·d + 1 m)` for measured
  depth `d` (`ViBaParams::depth_gate_factor`, default 10; NaN, zero and
  negative values are refused with `ViBaError::InvalidDepthGateFactor`,
  `f64::INFINITY` keeps only the behind-the-camera check). A free landmark
  whose every depth row lies beyond that bound is first moved along the ray
  of its best measured observation to the measured depth, and its rows then
  enter the solve: reprojection rows constrain only its bearing, so a gated
  landmark would otherwise stay wrong (and gated) in every later window,
  including the moving ones after the robot drives off. The move needs
  corroboration, so a one-off bad stereo match cannot pull a correct landmark
  onto itself: a second gated depth row that agrees with the moved position
  within three combined sigmas, or a starting depth more than 100 times the
  gate's bound (the ~1e7 m flings). Otherwise the rows are only gated. The
  second row is not required to come from a different viewpoint, so a
  mismatch that repeats in every frame of a parked window (repetitive
  texture, a reflection) corroborates itself and still moves the landmark,
  as it did before corroboration was required;
- a step may not move a landmark from in front of an observing camera to
  behind it: a free landmark whose own step does that keeps its old position
  for that step, and a step whose camera motion does it is refused (λ grows)
  unless every observation that flips is a Huber outlier, so one mismatched
  near-plane association cannot stall a moving window;
- `run_local_inertial_ba` does not write back a landmark the solve left behind
  any observer, or whose distance from its nearest observer grew more than
  tenfold and beyond 50 m; it keeps its old position. This catches a fling
  in one solve, not a slow drift (each window may grow a landmark almost
  tenfold). `cull_landmarks` also retires a landmark farther than 10 km from
  every keyframe observing it (it already retired one behind an observer).

The solve now reports what it did: `ViBaResult` gains `initial_cost`,
`depth_rows_gated`, `points_reseeded`, `cheirality_rejections` and
`cheirality_points_held`, and
the update
`run_local_inertial_ba` returns carries them, with the write-back guard's
count, in `BaUpdate::solve_stats` (`LocalBaStats`; `None` from the visual
solvers).

**The stereo depth row's pose Jacobian is right for a rotated camera.** Its
translation part was `(0, 0, 1/σ)`, which holds only when the camera's
rotation is the identity; under the solver's right perturbation it is row 2
of the rotation, `(r20, r21, r22)/σ`, as the reprojection rows and the
depth row's own point Jacobian already had. With the wrong column, every
rotated keyframe's Gauss-Newton step from a stereo depth row pushed its
translation along the wrong axis. A numeric-differentiation test pins it.
Expect small changes in VI-BA results on stereo-inertial data.

**Huber costs match their weights.** Every robustified VI-BA term (reprojection,
stereo depth, IMU navigation block, wheel, stationary) weighted its normal
equations by Huber's `w = min(1, √(k/s))` but scored the LM step with
`½·w·s`, which for an outlier is `½√(k s)`: not the objective `w` is the
derivative of, so steps were accepted and refused on the wrong numbers. The
cost is now Huber's `½ρ(s)` (`s` inside the threshold, `2√(k s) − k` past it),
whose gradient is the weighted one; tests check the numeric derivative of the
shared Huber objective, and of the IMU, wheel and stationary costs, against
their normal equations. Inlier costs are unchanged; outlier costs
are higher, so reported costs are not comparable with earlier builds.

**Stationary initialization refuses inputs that gave a NaN state.** A
non-finite or negative `max_gravity_norm_error` is refused
(`StationaryInitError::InvalidTolerance`), so is a zero specific force (an
infinite tolerance let it through to a division by zero) and a non-finite mean
gyro rate (`StationaryInitError::NonFiniteGyro`).

**Breaking (all within 0.2.0):** `ViBaParams` gains `depth_gate_factor`, so a
struct literal needs `..ViBaParams::default()`. `ViBaResult` is
`#[non_exhaustive]`. As the 0.2.0 notes promise, the new public types are
`#[non_exhaustive]` too, each with a constructor: `WheelOdomMeasurement`
(`new`, `with_out_of_plane_sigmas`), `WheelOdomFactor` (`new`),
`StationaryFactor` (`new`, `with_gyro`), `StationaryGyro` (`new`),
`KeyframeEvidence` (`new`, `with_median_parallax_px`, `Default`),
`KeyframeCullingConfig` (`Default`) and
`StillNeighbour` (`new`). Code outside the crate can no longer build them with
a struct literal (functional update `..Default::default()` included); it
starts from the constructor and sets the public fields
(`tests/non_exhaustive_api.rs` builds each one that way). `StillSide`, a
two-valued enum, stays exhaustive.

**`merge_imu_edges = false` keeps stationary boundaries.** Culling removed a
keyframe at the boundary between a stationary and an IMU edge, moving its IMU
edge onto the still neighbour, even with `merge_imu_edges` off; it now keeps
it (counted in `kept_for_edges`).

**The IMU buffer stays bounded while bootstrap fails.** `SlamSystem` dropped
buffered IMU samples only once a map existed or a monocular bootstrap
reference was stored, so a rig that could not bootstrap (a dark room: too few
stereo points, or no keypoints at all) buffered every sample for as long as
that lasted. Samples older than the current frame are now dropped on every
failed stereo bootstrap and whenever no monocular reference is held. While a
monocular reference is held the samples since it are still kept, as the first
edge needs them.

**Inertial initialization while stationary.** A stereo-inertial rig no
longer has to move before the IMU joins the estimate: the motion-based
initializer needs displacement to see gravity, but a stereo map is already
metric, so a still window is enough. `ImuInitializer::initialize_stationary`
takes the window's `ImuWindowStats` (mean and vector spread of the raw
samples) and returns an ordinary `ImuInitResult` for `apply_initialization`:
gravity from the mean specific force through the newest keyframe's attitude
and `T_BC`, gyro bias from the mean rate, zero velocities, and the
accelerometer bias corrected along gravity by `|f| - g` (the across-gravity
part is unobservable at rest and stays at the prior). Deciding that the window
was still is left to the caller. Monocular windows and a mean specific force
far from standard gravity are refused (`StationaryInitError`). Both new types
are `#[non_exhaustive]`. Additive; no existing signature changes.

**Solver diagnostics are opt-in.** The per-solve diagnostic lines of BA,
VI-BA and IMU initialization (including refused IMU
alignments and rejected IMU inits) print to stderr only when the
`KORNIA_SLAM_DEBUG` environment variable is set; it is read once, at the first
diagnostic, so set it before starting. They were unconditional, about a
hundred unbuffered writes a keyframe, which on an embedded host logging to
eMMC blocked the solve thread for seconds. `SlamSystem::set_debug` does not
control them (it never did). Faults still print unconditionally: a panicked
local-mapping worker, and the first singular IMU covariance VI-BA falls back
from (later ones only with the variable set).

## [0.1.0] — 2026-09-27

First public release. The API will change between minor versions through the 0.x
series.

**Visual and visual-inertial SLAM on kornia-rs.** An ORB-based pipeline for
monocular, stereo and stereo-inertial input, built on the kornia-rs 0.2 crates.
The `kornia-slam` crate owns the runtime: tracking, local mapping with bundle
adjustment (including visual-inertial BA with IMU initialization), and loop closing
through DBoW2 place recognition, Sim(3) verification and pose-graph optimization.

**IMU processing in `kornia-sensors`.** IMU preintegration, noise models and
calibration types, usable independently of the SLAM runtime.

**The `kornia-slam` CLI** (`kornia-slam-app`, not published to crates.io) runs the
pipeline on EuRoC, Hilti and MCAP recordings, and live on UVC cameras and Luxonis
OAK-D (behind the `uvc` and `oakd` features). It has a terminal UI, Rerun streaming,
and ATE/RPE evaluation against ground truth. Prebuilt binaries for linux x86_64 and
aarch64 (glibc 2.35+: Ubuntu 22.04 and later, Jetson JetPack 6) are attached to the
GitHub release.

**Integrations.** [INTEGRATIONS.md](INTEGRATIONS.md) shows how to run kornia-slam as a
visual-inertial odometry task inside [Copper](https://github.com/copper-project/copper-rs)
through `cu-kornia-vio`.

**Development.** A Pixi environment with the standard lint and test tasks. The
minimum supported Rust version of the library crates is 1.89, set by kornia-rs;
building the CLI needs 1.91 because of Rerun.

[Unreleased]: https://github.com/kornia/kornia-slam/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kornia/kornia-slam/releases/tag/v0.1.0
