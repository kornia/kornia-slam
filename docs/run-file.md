# Run file reference

A run file is a [RON](https://github.com/ron-rs/ron) file that `kornia-slam --config FILE` reads. It names the data to read and the system to run on it. This page lists every section and key, with its type, default, effect, the pipeline that reads it and the files in [`configs/`](../configs) that set it.

Where the code says it, this page follows the types in [`crates/kornia-slam/src/system/config/mod.rs`](../crates/kornia-slam/src/system/config/mod.rs) (the `system` section) and in [`apps/kornia-slam-app/src/config.rs`](../apps/kornia-slam-app/src/config.rs) and [`apps/kornia-slam-app/src/source/`](../apps/kornia-slam-app/src/source) (the rest). For the command line, see [apps/kornia-slam-app/README.md](../apps/kornia-slam-app/README.md#command-line).

## Reading this page

- **Pipeline**: `Vio` is the sliding-window stereo odometry, with or without an IMU (`pipeline: Vio(..)`). `OrbSlam` is the ORB-SLAM-style runtime (`pipeline: OrbSlam(..)`, the default). `both` means the key is read whichever pipeline runs. `offline-ba` marks keys that only the `offline-ba` subcommand reads.
- **Default**: what the key takes when you omit it. Every omitted key takes its default, except the ones marked **required**.
- **Set by**: the `configs/*.ron` files that write the key. A dash means no shipped config sets it.
- Unknown keys are an error (`deny_unknown_fields`), and so is an invalid value. Both are reported before any data is read.
- **Opt-in knobs** are settings whose default reproduces the behaviour before the setting existed. A test in [`system/config/tests.rs`](../crates/kornia-slam/src/system/config/tests.rs) pins each group that the tables mark "opt-in" (the tests are named in [Defaults that reproduce main](#defaults-that-reproduce-main)). A run file that sets none of them behaves as the code did before they were added. A knob that needs the IMU or the loop-closing vocabulary is an error without it; the "Needs" notes say which.

### RON spelling

| You write | Example |
| --- | --- |
| A struct: parentheses, `key: value` pairs, trailing comma allowed | `sensors: ( cameras: Stereo, imu: true )` |
| A unit variant: its name | `loop_closing: Disabled` |
| A struct variant: its name, then the fields in single parentheses | `loop_closing: Enabled(vocabulary: "../weights/ORBvoc.txt")` |
| A newtype variant that wraps a struct: its name, then the struct in two parentheses | `frontend: Orb(( n_keypoints: 3000 ))`, `pipeline: Vio(())`, `first: Enabled(( min_tracks: 80 ))` |
| An omitted section | `pipeline: OrbSlam(())` takes every default |
| An optional value | `calib: "x.yaml"` (no `Some(..)`); write `None` or omit the key for no value |

A run file reads `Option` values without `Some(..)`. A file that `kornia_slam::SystemConfig::from_ron_file` reads (the library, not the app) does not: there you write `min_parallax_px: Some(10.0)`. Its top-level value is the `system` struct itself, `(version: 1, ...)`, not a run file.

Relative paths (`data`, `path`, `calib`, `vocabulary`, `rig_calibration`, and so on) resolve against the run file's directory.

## Top level

A run file has these keys.

| Key | Type | Default | What it does | Pipeline | Set by |
| --- | --- | --- | --- | --- | --- |
| `source` | enum [`SourceConfig`](#source) | **required** | Where the frames and IMU samples come from. | both | every config |
| `system` | struct [`SystemConfig`](#system) | `(version: 1)`: `OrbSlam`, one camera, no IMU | The sensors and the pipeline. | both | all but `uvc.ron` |
| `rig_calibration` | optional path | none | A rig calibration RON (`kornia_sensors::rig_calibration`). Its cameras replace the source's, and its camera-to-body extrinsic and IMU noise replace the source's when the rig has an IMU. The camera count and image sizes must match the source's. `--write-rig-calibration` writes one from a source. | both | - |
| `offline_ba` | struct [`OfflineBaConfig`](#offline_ba) | every key at its default | Settings of the `offline-ba` subcommand. An online run never reads them, but an invalid section refuses the run file. | offline-ba | - |
| `rectification` | enum | `RemapF32` | How a raw stereo pair is rectified: `RemapF32` (kornia-rs `remap_u8` on the f32 maps) or `FixedPoint` (precomputed fixed-point tables; the same bytes as `RemapF32`). Only for sources that rectify a raw pair (`Euroc`, `Mcap`, `Oakd`); another source with a non-default value is an error. | both | `euroc-stereo-imu-vio.ron` (`FixedPoint`) |

## `source`

One variant of `SourceConfig`. Each variant's keys are below. Paths are `PathBuf`; `usize` and `u32` are counts; a frame range (`start_frame`, `max_frames`) applies to the source's frames.

### `Euroc`

An EuRoC MAV sequence; stereo and IMU calibration come from its `sensor.yaml` files. Set by `euroc*.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `data` | path | **required** | Sequence root, such as `MH_01_easy/`. | all `euroc*.ron` |
| `start_frame` | usize | `0` | First frame to read. | `euroc.ron` |
| `max_frames` | usize | `0` | Frames to read; `0` reads them all. | `euroc.ron` |

### `Lamaria`

A LaMAria sequence: `data` holds `aria/{cam0,cam1,imu0}`. Supports `Mono` and `Rig`, not `Stereo`. Set by `lamaria-*.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `data` | path | **required** | Sequence root. | `lamaria-*.ron` |
| `calib` | path | **required** | `pinhole_calibrations/<seq>.json`. | `lamaria-*.ron` |
| `factory_calib` | optional path | none | The Aria factory calibration record from the `.vrs` header; it rectifies the raw IMU samples. | `lamaria-*.ron` |
| `imu_time_offset_ns` | i64 | `0` | Added to every IMU timestamp, in ns. | - |
| `camera` | usize | `0` | Camera of a monocular run: `0` (left SLAM camera) or `1` (right). | - |
| `start_frame`, `max_frames` | usize | `0`, `0` | Frame range; `0` for `max_frames` reads all. | - |
| `start_sec`, `end_sec` | optional f64 | none | A short-experiment window in seconds since the first frame. Frames before `start_sec` are skipped (their IMU too, except the interval up to the first kept frame); frames after `end_sec` are not read. Combines with the frame range by taking the narrower one. | - |
| `images` | enum | `Pinhole` | `Pinhole` reads the pinhole ASL export under `data`. `RawFisheye(calib: .., root: ..)` reads raw 640x480 Aria fisheye images (`calib` is `aria_calibrations/<seq>.json`, `root` the ASL extraction of the `.vrs`); the IMU still comes from `data`. Raw fisheye needs `cameras: Rig`. | - |

### `Hilti`

A Hilti-Trimble SLAM Challenge sequence extracted to the EuRoC-style layout. Monocular raw fisheye. Set by `hilti.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `data` | path | **required** | Extracted sequence root, with `cam0/` and `imu0/`. | `hilti.ron` |
| `calib` | path | **required** | Kalibr camera-IMU chain YAML. | `hilti.ron` |
| `start_frame`, `max_frames` | usize | `0`, `0` | Frame range. | - |
| `rotate_180` | bool | `true` | The sensors are mounted inverted; set `false` when the extraction already rotated the images. The IMU needs `false`. | `hilti.ron` (`true`) |

### `TumVi`

A TUM-VI sequence (`dataset-room1_512_16/`), monocular on the raw fisheye. Set by `tumvi-imu.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `data` | path | **required** | Sequence root, with `mav0/` and `dso/camchain.yaml`. | `tumvi-imu.ron` |
| `start_frame`, `max_frames` | usize | `0`, `0` | Frame range. | - |

### `Mcap`

A bubbaloop MCAP recording. No IMU. Stereo needs `calib`. Set by `mcap-stereo.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `path` | path | **required** | The `.mcap` file. | `mcap-stereo.ron` |
| `channel` | string | `"mono_left"` | Channel suffix to read; the left channel with stereo. | `mcap-stereo.ron` |
| `right_channel` | string | `"mono_right"` | The right channel with stereo. | `mcap-stereo.ron` |
| `calib` | optional path | none | Stereo calibration YAML; **required** with `cameras: Stereo`. | `mcap-stereo.ron` |
| `start_frame`, `max_frames` | usize | `0`, `0` | Frame range. | - |

### `Oakd`

A live OAK-D (CamB + CamC). Needs `--features oakd`. Set by `oakd-*.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `max_frames` | usize | `0` | `0` runs until stopped. | - |
| `width`, `height` | u32 | `640`, `400` | Streamed resolution; a `calib` YAML's resolution wins. A 4:3 or narrower size needs `calib`. | - |
| `fps` | f32 | `30.0` | Frame rate. | `oakd-*.ron` |
| `imu_hz` | u32 | `200` | IMU rate in Hz when `imu: true`; at most 400. | `oakd-stereo-imu.ron` |
| `calib` | optional path | none | Stereo calibration YAML that overrides the factory calibration. | - |

### `Uvc`

A live UVC camera. Monocular, no IMU. Needs `--features uvc`. Set by `uvc.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `index` | u32 | `0` | Device index (`/dev/video0`). | `uvc.ron` |
| `width`, `height` | u32 | `640`, `480` | Stream size; must match the intrinsics. | `uvc.ron` |
| `max_frames` | usize | `0` | `0` runs until stopped. | - |
| `fx`, `fy`, `cx`, `cy` | f64 | **required** | Pinhole intrinsics in pixels. | `uvc.ron` |
| `k1`, `k2`, `p1`, `p2` | f64 | `0.0` | Radial and tangential distortion. | - |

## `system`

`SystemConfig`. Unknown keys are an error. Read by both pipelines.

| Key | Type | Default | What it does | Pipeline | Set by |
| --- | --- | --- | --- | --- | --- |
| `version` | u32 | **required** | Schema version. This build reads `1`. A run file for another version is reported as such. | both | all but `uvc.ron` |
| `sensors` | struct | `(cameras: Mono, imu: false)` | The sensors the pipeline consumes. The source supplies their data and calibration. | both | all but `hilti.ron`, `uvc.ron` |
| `sensors.cameras` | `Mono`, `Stereo` or `Rig` | `Mono` | `Mono`: the primary camera. `Stereo`: a rectified pair; the right image adds depth. `Rig`: every camera of the source's rig, each with its own model and extrinsic (ORB-SLAM3's non-rectified stereo). | both (`Vio` needs `Stereo`) | `Mono`: `euroc.ron`, `lamaria-mono-imu.ron`, `tumvi-imu.ron`. `Stereo`: `euroc-stereo-imu-*.ron`, `mcap-stereo.ron`, `oakd-*.ron`. `Rig`: `euroc-rig-imu-loop.ron`, `lamaria-rig-imu.ron` |
| `sensors.imu` | bool | `false` | Use the IMU. The source must provide one. | both | `true`: `euroc-stereo-imu-*.ron`, `euroc-rig-imu-loop.ron`, `lamaria-*.ron`, `tumvi-imu.ron`, `oakd-stereo-imu.ron`. `false`: `euroc.ron`, `euroc-stereo-vo.ron` |
| `pipeline` | `OrbSlam(..)` or `Vio(..)` | `OrbSlam(())` | The graph family and its settings. | both | `OrbSlam`: `euroc.ron`, `euroc-*-loop.ron`, `lamaria-*.ron`, `hilti.ron`. `Vio`: `euroc-stereo-imu-vio.ron`, `euroc-stereo-vo.ron` |

`pipeline: Vio` needs `cameras: Stereo` and runs with or without the IMU. `pipeline: OrbSlam` with loop closing needs stereo or the IMU.

### `pipeline: Vio(..)`

The sliding-window odometry (`VioPipeline`). It needs `cameras: Stereo`; the IMU is optional. There is no map and no loop closing. The estimator's other constants (`VioTuning`, Basalt's EuRoC values) are set from Rust only. No test pins the `Vio` defaults against an earlier build, except `initialization` (`the_vio_window_starts_at_rest_by_default_and_from_motion_with_an_imu`).

| Key | Type | Default | What it does | Pipeline | Set by |
| --- | --- | --- | --- | --- | --- |
| `imu_noise` | `Rig` or `Explicit(..)` | `Rig` | The IMU noise densities the estimator preintegrates with. `Rig` uses the rig's datasheet values. `Explicit((gyro_noise: .., accel_noise: .., gyro_bias_noise: .., accel_bias_noise: ..))` sets them (rad/s/√Hz, m/s²/√Hz, rad/s²/√Hz, m/s³/√Hz). All four values are required and must be positive. `Explicit` needs the IMU. | Vio | - (`Vio(())`) |
| `visual_jacobians` | `FirstEstimate`, `Current` or `BasaltHybrid` | `FirstEstimate` | Where the visual rows' Jacobians are evaluated. `FirstEstimate`: each pose at its first estimate once it is in the prior. `Current`: at its current value. `BasaltHybrid`: Basalt's split, the projection at the current state and the absolute-pose chain at the first estimate. | Vio | - (`Vio(())`) |
| `initialization` | `Rest` or `Inertial` | `Rest` | Where the first state comes from, at the first pair and after every restart of the window. `Rest`: one accelerometer sample taken as gravity, velocity zero. `Inertial`: for a recording that starts in motion. The window starts as with `Rest`, but gives no pose until the first pairs have checked it: velocity, gravity direction and biases are solved from them and the IMU, as soon as the standard deviation of the solved velocity is at most 0.05 m/s, at the 10th pair at the earliest and the 30th at the latest (0.45 to 1.45 s at 20 Hz). At the 30th pair a less certain solve still counts if it refutes the window. A gap in the IMU ends the check at once, also before the 10th pair. If the window's velocity is off by more than 0.05 m/s and five times the solve's uncertainty, the window starts again from the solved state and runs through those pairs at once, which can take longer than a frame period. Otherwise it goes on, with the same estimates as `Rest`; so it does when the pairs determine no state or the IMU has a gap. The status line says which, with the reason. `Inertial` needs the IMU. | Vio | - (`Vio(())`) |

### `pipeline: OrbSlam(..)`

`OrbSlamPipeline`. Every key is optional. `tuning` is set from Rust only and not part of the file.

| Section | What it holds |
| --- | --- |
| [`frontend`](#frontend) | ORB keypoint budget and the stereo close-depth rule. |
| [`flow`](#flow) | Optical flow: kernel, flow-first tracking, prediction. |
| [`keyframes`](#keyframes) | When a keyframe is inserted. |
| [`mapping`](#mapping) | Local mapping thread and the local BA window. |
| [`loop_closing`](#loop_closing) | Place recognition and pose-graph correction. |
| [`tracking_loss`](#tracking_loss) | Coasting, re-seeding, relocalization and the pose gate. |
| [`tracking`](#tracking) | Per-frame estimators. |

#### `frontend`

`Orb(( .. ))`, the only variant. Opt-in: every key defaults to the pre-config behaviour (`frontend_defaults_reproduce_main`).

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `n_keypoints` | usize | `1000` | Keypoints extracted per image, in `100..=10000`. Large fisheye images need about 3000 to bootstrap. | `euroc.ron` (`1000`), `hilti.ron` (`3000`) |
| `stereo_close_depth` | `Baselines(f64)`, `Metres(f64)` or `Disabled` | `Baselines(35.0)` | Stereo keypoints closer than this are back-projected directly into map points at each keyframe (ORB-SLAM3's `ThDepth`; about 35 baselines for EuRoC). Unused without stereo. `Disabled` lets stereo points enter by triangulation only. | `euroc.ron` (`Baselines(35.0)`) |

#### `flow`

Optical flow runs on every frame and seeds ORB with its survivors. `first` decides whether it also replaces ORB between keyframes, so the other keys act with `first: Off` too. Opt-in: the defaults reproduce the flat settings the flow config replaced (`flow_defaults_reproduce_the_flat_fields`, `the_window_only_flow_knobs_default_off`). Set by no shipped config.

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `first` | `Off` or `Enabled(( min_tracks: usize, pose: .. ))` | `Off` | `Enabled` tracks a frame from its flow survivors alone, without ORB, unless a keyframe is due, the flow-only pose is refused, or fewer than `min_tracks` survivors carry a map point (`min_tracks` above 0, **required**). `pose` is `RansacPnp` (default: epipolar filter, then RANSAC PnP) or `AnalyticGn(max_iter: n)` (Gauss-Newton from the prediction, `n` at least 1). A multi-camera rig extracts ORB on every frame unless `cameras: AllCameras`. |
| `prediction` | `Disabled` or `Enabled(max_level: n, max_iter: n)` | `Disabled` | Flow from a trusted inertial prediction: each track starts at its map point projected at the predicted pose, and LK searches pyramid levels `0..=max_level` with `max_iter` iterations (above 0). Raw fisheye primaries keep the full search. |
| `gyro_guess` | `Off` or `RotatedRay` | `Off` | Start pixel of a track without a map-point prediction: the previous pixel, or the previous ray rotated by the preintegrated gyro rotation. `RotatedRay` needs `prediction` or the `WindowedU8` kernel. |
| `cameras` | `PrimaryOnly` or `AllCameras` | `PrimaryOnly` | The rig cameras that flow tracks. `AllCameras` needs `sensors.cameras: Rig`. |
| `adopt_landmarks` | bool | `false` | Tracks start from the landmarks each new keyframe creates. With `mapping.keyframe_growth: Mapping` it needs the `WindowedU8` kernel. |
| `kernel` | `F32`, `FixedPointU8(( window: n ))` or `WindowedU8(( .. ))` | `F32` | The pyramidal LK implementation. `F32`: kornia-imgproc's f32 LK, window 21 (a unit variant: `F32`, no parentheses). `FixedPointU8`: OpenCV's scheme (u8 pyramid, i16 Scharr, Q14 windows). `WindowedU8`: window-only fixed-point LK on cached per-track templates. |

`kernel: FixedPointU8(( window: n ))`: `window` is the LK window side, odd, in `3..=63`, default `21`.

`kernel: WindowedU8(( .. ))` keys:

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `window` | usize | `21` | LK window side, odd, in `3..=63`. |
| `threads` | usize | `1` | Threads the flow step runs on, the tracking thread included: `1`, the rig's camera count, or one more; at most 4. More than 1 needs `flow.cameras: AllCameras` on a rig. |
| `retry` | `Off` or `CoarseLevel(max_level: n)` | `Off` | A second, coarser search for the tracks that failed at the first (VINS-Fusion's retry); `n` at least 1. |
| `forward_backward` | `Off` or `Enabled(max_round_trip_px: f32, max_iter: n, every_n_frames: n)` | `Off` | Solve each track back into the previous frame and drop one whose round trip exceeds `max_round_trip_px`, on frames whose index is a multiple of `every_n_frames`. |
| `refill` | `Off` or `Enabled(per_camera: n, min_spacing_px: f32, refill_below: f32, border_px: n)` | `Off` | Shi-Tomasi refill of a camera's tracks to `per_camera` when fewer than `refill_below` (a fraction in `(0, 1]`) are left. |

#### `keyframes`

`KeyframePolicy`. The defaults are the frame-count policy. Set by `euroc.ron`.

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `min_frames_between` | usize | `3` | Minimum frame gap before a keyframe may be inserted; at least 1 and at most `max_frames_between`. | `euroc.ron` |
| `max_frames_between` | usize | `8` | Force a keyframe at this gap; `usize::MAX` removes the bound. | `euroc.ron` |
| `ref_ratio` | f64 | `0.6` | Inlier-ratio threshold against the reference keyframe's tracked map points, in `[0, 1]`. | `euroc.ron` |
| `min_parallax_px` | optional f64 | none | Insert once the median rotation-compensated parallax since the last keyframe reaches this many pixels (VINS-Mono uses 10 px at 460 px focal length). | `euroc.ron` (`None`) |
| `max_interval_sec` | optional f64 | none | Force a keyframe once this many seconds have passed. With the IMU, a keyframe policy with `max_frames_between: usize::MAX` and no `max_interval_sec` is refused. | - |
| `stillness` | `Off`, `Observe` or `Gate` | `Off` | The still-device detector. `Observe` runs and counts. `Gate` withholds bound asks (frame, time, lost-interval keyframes) while still, up to a heartbeat. Opt-in (`keyframes_stillness_defaults_to_off`). | - |
| `rules` | `Kornia` or `OrbSlam3(max_frames: n)` | `Kornia` | Which insertion rules apply. `OrbSlam3` is ORB-SLAM3's `NeedNewKeyFrame` inertial branches; the other keys except `stillness` are ignored. Needs the IMU. | - |

#### `mapping`

`MappingConfig`. Set by `euroc.ron` (`execution`).

| Key | Type | Default | What it does | Set by |
| --- | --- | --- | --- | --- |
| `execution` | `Synchronous` or `Asynchronous` | `Asynchronous` | `Synchronous` maps on the tracking thread before each frame returns, so runs replay identically. `Asynchronous` uses a background worker. | `euroc.ron` (`Asynchronous`) |
| `local_ba` | struct | see [`local_ba`](#mappinglocal_ba) | The local BA / VI-BA window and its solve. | - |
| `growth_neighbours` | `RecentTen` or `OrbSlam3(covisible: n)` | `RecentTen` | Which keyframes a new keyframe triangulates and fuses against. `OrbSlam3` uses ORB-SLAM3's covisibility lists (`covisible` is 10, or 30 monocular, at least 1). | - |
| `keyframe_growth` | `Tracking` or `Mapping` | `Tracking` | The thread keyframe growth and forward fusion run on: the tracking thread, or queued to local mapping ahead of the keyframe's BA. | - |
| `growth_min_baseline_ratio` | f64 | `0.0` | Smallest baseline, as a fraction of the camera's median scene depth in the new keyframe, from which a keyframe pair grows map points; `0.0` is off; at least 0. | - |
| `keyframe_observations` | `AllMatches`, `PnpInliers` or `PnpInliersClaimed` | `AllMatches` | Which tracked matches a new keyframe links. `PnpInliers` keeps only matches inside the final PnP gate. `PnpInliersClaimed` also keeps the dropped matches' features claimed at the keyframe. Opt-in (`keyframe_observations_default_to_all_matches_and_print_nothing`). | - |

##### `mapping.local_ba`

`LocalBaConfig`. The defaults are the literals the local BA used before its settings existed: 3 active keyframes, a VI-BA cap of 50 iterations from λ 1 (`local_ba_defaults_reproduce_main`). Set by no shipped config.

| Key | Type | Default | What it does | Needs |
| --- | --- | --- | --- | --- |
| `active_keyframes` | usize | `3` | Newest keyframes optimized; older ones enter as fixed context. In `1..=100`. ORB-SLAM3 uses 10. | - |
| `max_iterations` | usize | `50` | Levenberg-Marquardt iteration cap of one VI-BA solve; at least 1. | - |
| `initial_lambda` | f64 | `1.0` | LM damping a VI-BA solve starts from; above 0. | - |
| `visual_information` | `Unit` or `OctaveScaled` | `Unit` | Reprojection weight by keypoint octave. `OctaveScaled` weighs `factor^octave` px, as ORB-SLAM3's `invSigma2`. VI-BA only. | - |
| `outlier_erase` | `Off` or `ChiSquare(( .. ))` | `Off` | After an accepted VI-BA merge, unlink the window observations whose residual fails ORB-SLAM3's 95 % χ² test. Keys of `ChiSquare`: `reprojection_chi2` (`5.991`), `stereo_chi2` (`7.815`), `close_factor` (`1.5`, at least 1), `close_range_m` (`10.0`). | IMU |
| `boundary` | `ScaledEdge` or `Marginal(( .. ))` | `ScaledEdge` | What the VI-BA window puts between the frozen past and its oldest active keyframe. `ScaledEdge`: ORB-SLAM3's 1e-2-scaled boundary edge. `Marginal`: a marginal prior on the oldest active keyframe; keys `frozen_pose_sigma_m` (`0.002`) and `frozen_pose_sigma_rad` (`0.001`). | IMU |
| `large_window` | `Off` or `Enabled(min_tracked_inliers: n, active_keyframes: n, max_iterations: n, initial_lambda: f)` | `Off` | ORB-SLAM3's larger VI-BA window for a keyframe tracked with more than `min_tracked_inliers` PnP inliers. All four keys are required; `active_keyframes` is at most 100 and not below the window's own. ORB-SLAM3 uses 100 (75 monocular), 25, 4, 1e-2. | IMU |
| `online_calibration` | struct | all three `None` | Calibration states the VI-BA estimates online: `camera_rotation: (step_sigma_deg, value_sigma_deg)`, `camera_focal: (step_sigma, value_sigma)`, `gyro_intrinsics: (sigma)`. Each is off when `None`; every sigma is above 0. The estimate stays inside the local VI-BA. Opt-in (`online_calibration_is_off_by_default_and_checked`). | IMU |
| `merge` | `SnapshotOnly` or `PropagateToNewer` | `SnapshotOnly` | Whether a merge also corrects the keyframes inserted during the solve. Not with `online_calibration`. | IMU |

#### `loop_closing`

`LoopClosingMode`. Set by `euroc.ron`, `euroc-stereo-imu-loop.ron`, `euroc-rig-imu-loop.ron`.

| Value | What it does | Set by |
| --- | --- | --- |
| `Disabled` (default) | No vocabulary is loaded and no recognition or correction runs. | `euroc.ron` |
| `Enabled(vocabulary: path, graph: .., execution: ..)` | Place recognition over every keyframe, then verification, fusion and pose-graph correction of accepted loops. Needs stereo cameras or the IMU. With the IMU, corrections wait for inertial initialization. | `euroc-stereo-imu-loop.ron`, `euroc-rig-imu-loop.ron` (`vocabulary` only) |

| Key of `Enabled` | Type | Default | What it does |
| --- | --- | --- | --- |
| `vocabulary` | path | **required** | A DBoW2 `ORBvoc.txt` or a `.bin` from `convert_orbvoc`, chosen by extension. Not empty. |
| `graph` | struct | `(information: ScalarWeights)` | The pose graph an accepted loop solves. `information: ScalarWeights` uses `w * I` from the code's pose-graph settings. `information: Drift(odometry: (translation_m2_per_m, rotation_rad2_per_m, floor_m, floor_rad), loop_sigma_m, loop_sigma_rad, loop_cauchy_scale)` models odometry as a random walk in path and loop edges at the verified pose's noise under a Cauchy kernel; every field is required. |
| `execution` | `FollowMapping`, `Synchronous`, `AsynchronousReplay(frames: n)` or `Asynchronous` | `Synchronous` | Where an accepted loop's solve runs. `Synchronous`: inside the keyframe that accepted the loop. `Asynchronous`: on a background thread, written back at the first frame boundary after it ends. `AsynchronousReplay`: solved inline, written back `frames` (at least 1) frames later, for reproducible runs of the background path. `FollowMapping`: `Synchronous` with synchronous mapping, else `Asynchronous`. |

#### `tracking_loss`

What the system does while tracking is lost. `TrackingLossConfig`. Opt-in: the defaults reproduce the base (`tracking_loss_defaults_reproduce_the_base`, `the_reseed_defaults_start_cold_and_print_nothing`, `relocalization_defaults_reproduce_the_base`). Set by no shipped config.

| Key | Type | Default | What it does | Needs |
| --- | --- | --- | --- | --- |
| `grace` | struct | see below | How long tracking coasts before the map is reset. | - |
| `grace.min_keyframes_for_grace` | usize | `10` | A map with at most this many keyframes resets at once on a loss; at most 1000. | - |
| `grace.timeout_imu_sec` | f64 | `5.0` | Grace period once the IMU has been initialized for `min_imu_confidence_sec`; at least 0. | - |
| `grace.timeout_visual_sec` | f64 | `0.5` | Grace period otherwise; at least 0. | - |
| `grace.min_imu_confidence_sec` | f64 | `2.0` | How long the IMU must be initialized before `timeout_imu_sec` applies; at least 0. | - |
| `grace.keyframe_interval_while_lost_sec` | f64 | `0.2` | Seconds between keyframes inserted at the IMU-predicted pose while coasting; above 0. | - |
| `keyframes_while_lost` | `Enabled` or `Anchor` | `Enabled` | `Enabled`: a full BA state with an IMU edge. `Anchor`: held fixed in every BA, with no IMU edge. | - |
| `reseed` | struct | see below | How the map is re-seeded after a give-up. | - |
| `reseed.keep_inertial` | bool | `false` | Keep gravity, biases and metric scale across a give-up when the capture is metric and an accepted VIBA2 refined the map. | IMU |
| `reseed.relocalize_when_lost` | bool | `false` | Relocalize once lost against any older segment, up to 5 candidate solves per frame. | `keep_inertial`, `loop_closing` |
| `reseed.min_seed_points` | usize | `50` | Fewest stereo points that start a map while the inertial state is kept; at least 1. | - |
| `reseed.min_cold_start_points` | usize | `50` | Fewest stereo points that seed a map from a cold start; at least 1. | - |
| `reseed.seed` | `CoastedIfPlausible` or `Held` | `CoastedIfPlausible` | Where a kept re-seed starts: at the coasted pose with an IMU bridge when plausible, or always held at the last tracked position. | `Held`: IMU, `keep_inertial` |
| `reseed.own_window_keyframes` | usize | `0` | With `N` above 0, a re-seeded segment tracks and grows only against its own keyframes until it holds `N`. `0` or in `2..=100`. | `keep_inertial` |
| `reseed.max_coast_speed_mps` | f64 | `4.0` | Fastest average speed, m/s, a coast may imply and still be trusted; above 0. | - |
| `reseed.bridge_bias` | `Fixed` or `ImuRandomWalk` | `Fixed` | The bias error a bridge edge adds over the gap. | `keep_inertial` for `ImuRandomWalk` |
| `pose_gate` | `Disabled` or `Innovation(( mode: .. ))` | `Innovation(( mode: Reject ))` | Whether a tracked pose that disagrees with the inertial prediction is rejected (99.9 % χ² innovation test). `mode` is `Observe` (counts and logs) or `Reject` (coasts). Without an IMU nothing is judged. **On by default**, so a run with the IMU can differ from a run with `Disabled`. | - |
| `relocalization.while_lost` | bool | `false` | Relocalize on every lost frame, also while the IMU is trusted; otherwise only while it is not. | `loop_closing` |
| `relocalization.solver` | `PrimaryEpnp`, `PrimaryAp3p` or `RigAp3p` | `PrimaryEpnp` | How a relocalization hypothesis is drawn. | `loop_closing` for a non-default value |
| `relocalization.max_jump_m` | f64 | `0.5` | Farthest a relocalized pose may lie from the coasted one, metres; above 0. | `loop_closing` for a non-default value |

#### `tracking`

`TrackingConfig`. The defaults are the behaviour before these settings existed. Set by no shipped config.

| Key | Type | Default | What it does | Needs |
| --- | --- | --- | --- | --- |
| `pose_inertial` | `Off`, `LastKeyframe` or `OrbSlam3` | `Off` | A pose-inertial solve per frame (ORB-SLAM3's `PoseInertialOptimizationLast{Frame,KeyFrame}`). `Off`: visual-only PnP. | IMU |
| `imu_trust` | `TimeSinceInit` or `Covariance(search_sigmas: f64)` | `TimeSinceInit` | How far the inertial prediction is trusted: by time since initialization, or by its propagated covariance. | IMU |
| `pose_inertial_min_inliers` | `Visual` or `WithPrediction` | `Visual` | The inlier bar after the pose-inertial solve. | a `pose_inertial` mode other than `Off` |
| `local_map` | `Kornia` or `OrbSlam3` | `Kornia` | How tracking picks its local keyframes. `OrbSlam3` follows `UpdateLocalKeyFrames` and costs more per frame. Default pinned by `local_map_defaults_to_kornia_and_prints_nothing`. | IMU |
| `frame_velocity` | `KeyframeVelocity` or `PropagatedFromKeyframe` | `KeyframeVelocity` | The velocity a frame's prediction starts from. | IMU, and `pose_inertial: Off` |
| `snapback_fix` | `Off` or `AnchorNextFrame` | `Off` | What follows a local-BA write-back that moved the reference keyframe. | IMU, and `pose_inertial: Off` |

## `offline_ba`

`OfflineBaConfig`: the settings of the `offline-ba` subcommand (`offline-ba` only). An online run never reads them, but they are validated with the run file. No shipped config sets any of them. Every calibration state is off by default.

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `max_iterations` | usize | `60` | LM iteration cap; `0` writes the start back out. |
| `relative_cost_tolerance` | f64 | `1e-7` | Stop once an accepted step lowers the cost by less than this fraction; above 0. |
| `outlier_px` | f64 | `10.0` | Observations above this reprojection error (px) are dropped; above 0. |
| `tight_outlier_px` | f64 | `3.0` | The tighter threshold used from `tighten_from_iteration` on; above 0 and at most `outlier_px`. |
| `tighten_from_iteration` | usize | `8` | First LM iteration (1-based) of the tight stage; at least 1. |
| `outlier_rounds` | usize | `1` | Times the solve runs through its two outlier stages. Before each round after the first, every dropped observation within `outlier_px` of the solved states comes back. `max_iterations` bounds each round. If the first iteration of the solve does not factorise, the solve is an error. If the first round fails later, the solve ends at its last accepted poses; if a later round fails, or its system cannot be set up, that round is undone and the result is that of the round before (`stop=factorisation_failed` in both cases). At least 1. |
| `measured_noise_last_round` | bool | `false` | Weight the last outlier round's reprojection residuals by the noise measured on the round before, under a Cauchy kernel at 2.385 sigma (95 % Gaussian efficiency), instead of by 1 px. Tracks with a stereo depth are left out of the measurement; without other tracks the weights stay. Needs `outlier_rounds` of 2 or more. |
| `landmark_damping_floor` | f64 | `0.01` | Landmark damping floor, a fraction of its largest Hessian diagonal entry; in `(0, 1]`. |
| `fix_poses` | bool | `false` | Hold every keyframe pose at its start; only landmarks, velocities, biases and calibration states move. |
| `export` | `Solved` or `FactoryRig` | `Solved` | Which body poses the solve returns. `FactoryRig`: body poses that give the primary camera's solved pose under the factory extrinsic, for an evaluator that composes body poses with the factory rig. |
| `calibration` | struct | see below | Calibration states the solve estimates; each is off when `None`. |
| `calibration.time_slices` | usize | `8` | Equal time slices the recording is cut into for the camera states; in `1..=64`. |
| `calibration.camera_rotation` | optional `(step_sigma_deg, value_sigma_deg)` | none | Per camera, the rotation of its extrinsic to the body, per slice. |
| `calibration.camera_focal` | optional `(step_sigma, value_sigma)` | none | Per camera, the focal scale relative to the factory focal, per slice. |
| `calibration.camera_lens` | `Pinhole` or `Equidistant` | `Pinhole` | The lens whose image `camera_focal` scales; `Equidistant` needs `camera_focal`. `Pinhole`: the rectified image. `Equidistant`: the raw image of a fisheye with radius `f·θ`, as heat does; on the rectified image the change grows towards the edges. |
| `calibration.gyro_intrinsics` | optional `(sigma)` | none | The symmetric gyro correction `ω ← (I + S) ω`, one for the recording. |
| `imu_noise` | optional struct of four noise densities | none | IMU noise of the solve in place of the session's. A loose bias walk absorbs a slow scale error, so a recording-level solve may want tighter walks than the datasheet's. Fields as in `Vio`'s `Explicit` noise. |
| `reprojection_cauchy_px` | optional f64 | none | Cauchy scale (px at octave 0) on the reprojection term in place of the online Huber. Above 0. |
| `raw_fisheye_noise` | bool | `false` | The session's pixels come from an equidistant fisheye image of the same focal, written as pinhole pixels. Sigmas and outlier thresholds then count raw image pixels, so a wide-angle observation is not over-weighted. |
| `imu_edge` | optional struct | none | An IMU edge model in place of the preintegrated information and the session's gravity. Parts, each off when `None`: `bias_chunk_sec`, `chunk_walk: (gyro, accel)`, `whitening: (rotation, velocity, position)` with each an `(a, b)` pair, and `gravity_magnitude`. |
| `min_parallax_deg` | f64 | `0.0` | Landmarks whose active rays span less than this angle lose every observation; `0` is off; at least 0. |
| `min_landmark_depth_m` | f64 | `0.0` | Landmarks nearer than this along the axis of any active view lose every observation; `0` is off; at least 0. |
| `lambda_update` | `Decade` or `GainRatio` | `Decade` | How the LM damping moves between trials. `Decade`: `λ / 10` after an accepted step, `λ · 10` after a refused one. `GainRatio`: Nielsen's gain-ratio rule, as Ceres. |
| `lambda_min` | f64 | `1e-9` | Smallest LM damping, in `(0, 1e-3]` (the starting damping). A floor that binds while the gain ratio is near 1 holds the step along a low-curvature mode to a fixed fraction of its length. |
| `reintegrate_for_camera_states` | bool | `true` | Re-integrate every IMU edge at every trial when only camera states are on; `false` re-integrates only for gyro states. |
| `threads` | usize | `1` | Threads for the landmark linearization, elimination and back-substitution; in `1..=64`. Above 1 the result is deterministic but not bit-identical to one thread. |
| `trace` | bool | `false` | Report each accepted step's size and kernel share, and probe lower dampings every 25 iterations (extra solves, not applied): slower, same result. |
| `revisit_edges` | optional `(sigma_rot_deg, sigma_trans_m, cauchy_scale)` | none | Weights of the session's revisit edges; `None` leaves them out. All three above 0. |

## Defaults that reproduce main

These tests in [`crates/kornia-slam/src/system/config/tests.rs`](../crates/kornia-slam/src/system/config/tests.rs) pin the "opt-in" claim for each group. Each asserts that the default value of a group gives the runtime settings, and the printed header, that the code had before the group existed.

| Group | Test |
| --- | --- |
| `frontend`, `flow.kernel`, `flow.prediction`, `flow.first` | `frontend_defaults_reproduce_main` |
| every other `flow` key | `flow_defaults_reproduce_the_flat_fields`, `the_window_only_flow_knobs_default_off` |
| `tracking.local_map` | `local_map_defaults_to_kornia_and_prints_nothing` |
| `mapping.keyframe_observations` | `keyframe_observations_default_to_all_matches_and_print_nothing` |
| `tracking_loss` (`grace`, `keyframes_while_lost`) | `tracking_loss_defaults_reproduce_the_base` |
| `tracking_loss.reseed` | `the_reseed_defaults_start_cold_and_print_nothing`, `the_coast_speed_cap_is_checked_and_named_off_its_default`, `the_bridge_bias_defaults_to_the_fixed_sigmas_and_is_named_off_them` |
| `tracking_loss.relocalization` | `relocalization_defaults_reproduce_the_base` |
| `mapping.local_ba` | `local_ba_defaults_reproduce_main` |
| `mapping.local_ba.online_calibration` | `online_calibration_is_off_by_default_and_checked` |
| `keyframes.stillness` | `keyframes_stillness_defaults_to_off` |
| `mapping.growth_min_baseline_ratio` | `the_growth_baseline_ratio_defaults_off_and_is_range_checked` |
| `loop_closing.Enabled.execution` | `default_loop_closing_execution_is_synchronous` |
| `pipeline` | `default_pipeline_is_orb_slam` |

`tracking_loss.pose_gate` is not an opt-in knob: its default rejects (`the_default_gate_rejects`). The run-file-level defaults of `source`, `rig_calibration`, `offline_ba` and `rectification` are tested in [`apps/kornia-slam-app/src/config/tests.rs`](../apps/kornia-slam-app/src/config/tests.rs).

## Examples

The shipped configs, from smallest to largest:

- [`configs/euroc-stereo-imu-vio.ron`](../configs/euroc-stereo-imu-vio.ron): the `Vio` pipeline on EuRoC, with `rectification: FixedPoint`.
- [`configs/euroc-stereo-imu-loop.ron`](../configs/euroc-stereo-imu-loop.ron): `OrbSlam` with stereo, the IMU and loop closing.
- [`configs/euroc.ron`](../configs/euroc.ron): the common `OrbSlam` keys at their defaults, with a comment per key.

A run file that turns on the ORB-SLAM3-style inertial tracking knobs and the offline solver damping:

```ron
(
    source: Euroc(( data: "../data/euroc/MH_01_easy" )),
    system: (
        version: 1,
        sensors: ( cameras: Stereo, imu: true ),
        pipeline: OrbSlam((
            tracking: ( pose_inertial: OrbSlam3 ),
            mapping: ( local_ba: ( active_keyframes: 10 ) ),
        )),
    ),
    offline_ba: ( lambda_update: GainRatio, lambda_min: 1e-9 ),
)
```
