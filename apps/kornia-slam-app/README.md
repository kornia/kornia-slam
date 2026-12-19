# kornia-slam-app

This package is the composition root for the `kornia-slam` executable. It wires one of two pipelines to seven interchangeable frame sources. The pipelines are the ORB-SLAM-style `OrbSlam` runtime (`kornia_slam::SlamSystem`, the default) and the sliding-window stereo-inertial odometry `Vio` (`kornia_slam::odometry::VioSystem`). The sources are offline EuRoC MAV image sequences, LaMAria (Aria SLAM cameras and IMU), extracted Hilti-Trimble challenge sequences (raw fisheye), TUM-VI sequences (raw fisheye), offline MCAP recordings (e.g. bubbaloop captures), a live OAK-D camera, and any UVC-class camera (laptop webcams, USB cams, CSI-to-UVC adapters on a Pi…). All feed the same frame loop, and the TUI / Rerun visualizers work for any of them on the `OrbSlam` pipeline. Sources supply calibrated, synchronized images and IMU samples (rectified for stereo); feature extraction, stereo matching and fisheye keypoint mapping happen in the library. EuRoC, MCAP, and OAK-D support a **stereo mode** (see below) that yields metric depth; LaMAria supports a two-camera **rig**; Hilti, TUM-VI and UVC are monocular only. `pipeline: Vio` needs `sensors: (cameras: Stereo, imu: true)`; `configs/euroc-stereo-imu-vio.ron` is the shipped example.

## Run files

A run is described by one RON file passed with `--config`: the `source` to read and the `system` to run on it.

```ron
(
    source: Euroc((data: "../data/euroc/MH_01_easy", max_frames: 500)),
    system: (version: 1, sensors: (cameras: Stereo, imu: true)),
)
```

```bash
cargo run --release -p kornia-slam-app -- --config run.ron
```

- **`source`** is one of `Euroc`, `Hilti`, `Lamaria`, `TumVi`, `Mcap`, `Oakd` or `Uvc`, with the dataset path or device settings, frame range (`start_frame`, `max_frames`; 0 = all) and, where needed, a calibration file. Each source's options are documented in its module under [`src/source/`](src/source).
- **`system`** selects the sensors and the pipeline. `pipeline: OrbSlam((..))` (the default) holds the ORB settings, keyframe policy, local mapping (execution and the local BA window, `mapping.local_ba`), loop closing and tracking-loss handling. `pipeline: Vio((..))` runs the sliding-window odometry and takes only `imu_noise` and `visual_jacobians`. Omitted, the default `OrbSlam` pipeline runs on a single camera. Lower-level algorithm thresholds are not part of the file; library users set them in Rust.
- `system.version` is required; other omitted fields keep their defaults. Unknown fields and invalid values are rejected before any data is read, and selecting a sensor the source cannot provide fails with an explicit error.
- Three more top-level keys sit beside `source` and `system`: `rig_calibration` (a rig calibration RON that replaces the source's cameras and IMU extrinsic and noise), `offline_ba` (settings of the `offline-ba` subcommand; an invalid section refuses every run of the file) and `rectification` (`RemapF32`, the default, or `FixedPoint`; only for sources that rectify a raw stereo pair: `Euroc`, `Mcap`, `Oakd`).
- Relative paths (datasets, recordings, calibration, vocabulary) resolve against the run file's directory.
- Loop closing needs an ORB vocabulary (DBoW2 `ORBvoc.txt`, or a `.bin` from `convert_orbvoc`) and stereo or IMU input.

Every key, with its type, default and the configs that set it, is in the run-file reference: [docs/run-file.md](../../docs/run-file.md).

[`configs/`](../../configs) has one example per source; the data paths are placeholders:

| File | Run |
| --- | --- |
| `euroc.ron` | EuRoC, monocular; lists the common `OrbSlam` settings (keypoints, keyframe gaps, mapping execution, loop closing) at their defaults |
| `euroc-stereo-imu-loop.ron` | EuRoC, stereo + IMU with loop closing |
| `euroc-stereo-imu-vio.ron` | EuRoC, stereo + IMU sliding-window odometry (`pipeline: Vio`); the goal pipeline, with `rectification: FixedPoint` |
| `euroc-rig-imu-loop.ron` | EuRoC raw cam0 + cam1 as a two-camera rig, IMU, loop closing |
| `lamaria-mono-imu.ron` | LaMAria pinhole export, left SLAM camera + IMU |
| `lamaria-rig-imu.ron` | LaMAria pinhole export, both SLAM cameras as a rig + IMU |
| `hilti.ron` | Hilti fisheye sequence, 3000 keypoints |
| `tumvi-imu.ron` | TUM-VI fisheye sequence with the IMU |
| `mcap-stereo.ron` | MCAP recording, rectified stereo |
| `oakd-stereo.ron` | Live OAK-D stereo (`--features oakd`) |
| `oakd-stereo-imu.ron` | Live OAK-D stereo + IMU (`--features oakd`) |
| `uvc.ron` | Live UVC camera (`--features uvc`) |

Sensors each source can provide:

| Source | Stereo | Rig | IMU |
| --- | --- | --- | --- |
| `Euroc` | yes | yes (raw cam0 + cam1) | yes |
| `Lamaria` | no | yes (both SLAM cameras) | yes |
| `Mcap` | yes, with `calib` | no | no |
| `Oakd` | yes | no | yes |
| `Hilti` | no | no | with `rotate_180: false` |
| `TumVi` | no | no | yes |
| `Uvc` | no | no | no |

`cameras: Rig` tracks every camera of the source with its own model and extrinsic, without rectification (ORB-SLAM3's non-rectified stereo).

`Oakd` requires `--features oakd` and `Uvc` requires `--features uvc`; a run file naming them in a build without the feature fails with a message saying which. The default build needs no extra system dependencies.

## Command line

```text
kornia-slam [--config FILE] [options] [SUBCOMMAND ...]
```

`--config` names the run file. Every run and every subcommand needs it, except `session-slice` and `densify`, which read no run file. The command-line options shape the outputs and the display; the run file shapes the run. The app does not score itself: `scripts/eval/evaluate.py` scores the `--trajectory-out` file against ground truth.

### Options of an online run

| Option | What it does | `OrbSlam` | `Vio` |
| --- | --- | --- | --- |
| `--trajectory-out FILE` | One line per scored frame, `timestamp_ns tx ty tz qx qy qz qw`: the body (IMU) pose in the world when the rig has an IMU, else the camera pose. Scored frames are the tracked ones, the trusted frames coasted on the IMU and the re-seed frames carried on it. | yes | yes |
| `--trajectory-exclude-coasted` | Leave the inertial coasts and re-seed frames out of `--trajectory-out` and `--trajectory-smoothed`. | yes | refused |
| `--trajectory-smoothed FILE` | Like `--trajectory-out`, written at shutdown with each frame re-anchored to its reference keyframe's final pose (ORB-SLAM3's `SaveTrajectoryEuRoC`). | yes | refused |
| `--vio-states FILE` | Like `--trajectory-out`, each line followed by `vx vy vz bgx bgy bgz bax bay baz landmarks obs_left obs_right rows_left rows_right keyframe segment`. | refused | yes |
| `--tracks-out FILE` | The tracks each pair gave the window: a line `frame <timestamp_ns>`, then `<camera> <track> <x_px> <y_px>` per track, in the rectified images (camera 0 left; a track has its left track's id in both cameras). A pair whose frontend failed has no `frame` line. `[summary] vio_tracks frames_written=N` counts the `frame` lines. `scripts/eval/track_metrics.py` summarizes it. | refused | yes |
| `--tracks-in FILE` | Feeds each pair the tracks of its frame in a file of the `--tracks-out` layout (lines sorted by camera, then track; a track id names one track for the whole run and is never reused, because the window joins every observation of an id), in place of the flow frontend; a pair the file has no frame for gets no estimate (`[summary] vio_tracks untracked=N`). Needs, and is needed by, `frontend: Inject`. | refused | yes |
| `--session-out FILE` | Records the session (keyframes, landmarks, IMU samples) for `offline-ba`; see below. | yes | refused |
| `--trace-out FILE` | One `key=value` line per processed frame; see below. | yes | refused |
| `--trace-frames RANGE` | Trace only some source frames; needs `--trace-out`. | yes | refused |
| `--pace-timestamps` | Replay at the source's own pace; see [Pacing](#pacing). | yes | yes |
| `--write-rig-calibration FILE` | Write the opened source's rig as a rig calibration RON, then exit. Feed it back with the run file's `rig_calibration`. | yes | yes |
| `--no-tui`, `--debug`, `--rerun-stream` | Display; see [Visualizers](#visualizers). | yes | `--no-tui` only |

On `Vio`, `--trajectory-out` and `--vio-states` write one row for every pair that gives an estimate. A refused option ends the run before any output file is opened. The messages are `pipeline Vio does not take --FLAG; score --trajectory-out instead` and `--vio-states needs pipeline: Vio(..)` (likewise for `--tracks-out` and `--tracks-in`).

`--trace-out FILE` writes one line per processed frame, as `key=value` fields: `frame timestamp_ns status skip kf pts frame_ms fe_ms x y z` (`x y z` in the frame of `--trajectory-out`), then the cumulative fields of the run's `[summary]` counter lines. `--trace-frames FROM..TO` keeps the source frames `FROM` to `TO - 1` (the index of the `[  idx]` status line that `--no-tui` prints); `FROM..`, `..TO` and a bare `N` also work. `--trace-frames` without `--trace-out` is an error.

### Recording a session and solving it offline

`--session-out FILE` records the run for an offline pass. The run opens `FILE` for writing at startup and writes the CBOR session at shutdown. If the run ends on an error after the loop starts, the session so far is still written.

Known issue ([#318](https://github.com/kornia/kornia-slam/issues/318)): the app creates `FILE` before it opens the input source. A run file that fails to parse or validate leaves `FILE` alone. A failure after that (a wrong dataset path, an unreadable `rig_calibration`, a missing vocabulary or a system that does not build) leaves an empty `FILE` and destroys the session that was there. Write each attempt to a new path until #318 is fixed. A `Vio` run refuses `--session-out` before it touches `FILE`, so a refused run keeps an existing file.

`offline-ba` then runs one global visual-inertial BA over the recording, with the run file's `offline_ba` settings, instead of an online run:

```bash
kornia-slam --config configs/euroc-stereo-imu-loop.ron --session-out run.cbor
kornia-slam --config configs/euroc-stereo-imu-loop.ron offline-ba --session run.cbor --trajectory-out offline.txt
```

### Subcommands

A subcommand runs no online pass. It refuses the options of an online run (`--session-out`, `--debug`, `--trajectory-out` and its companions, `--vio-states`, `--pace-timestamps`, `--trace-out`, `--trace-frames`, `--write-rig-calibration`) with `<subcommand> does not take --FLAG`. The `--trajectory-out` that `offline-ba` takes goes after the subcommand name.

| Subcommand | Reads | Writes |
| --- | --- | --- |
| `offline-ba --session FILE --trajectory-out FILE [--report FILE] [--landmark-costs FILE]` | the run file (`offline_ba` settings and the local-BA visual error model) and a session | Each keyframe's solved body pose as `timestamp_ns tx ty tz qx qy qz qw` (world from body), sorted by time. `--report` writes the solve's counters as JSON; `--landmark-costs` writes `landmark cost active_observations` per session landmark. Needs `pipeline: OrbSlam`. |
| `session-slice --session FILE --from-sec S --to-sec S --out FILE` | a session only (no run file) | The keyframes stamped in `S..=S` (the session's clock), as a smaller session; for break-case fixtures. |
| `session-build --poses FILE [--extra-tracks FILE] [--no-orb] [--revisit FILE.npz] --out FILE` | a run file with a `Lamaria` source with pinhole images (`images: Pinhole`), and keyframe poses | A session built from given keyframe poses, for `offline-ba`. `--poses` is `timestamp_ns tx ty tz qx qy qz qw` per line (world from body); each stamp must name a cam0 image within 1 ms. `--extra-tracks` adds tracks matched outside the epipolar gate (`track timestamp_ns camera u v octave` per line). `--no-orb` skips the ORB matching, so only `--extra-tracks` become landmarks. `--revisit` is an `.npz` of `a_ns`, `b_ns` and `b_from_a` revisit edges. |
| `densify --keyframes FILE --frames FILE --out FILE` | pose files only (no run file) | One pose per tracker frame, in the frame of the refined keyframes: each keyframe's correction (refined pose times the inverse tracker pose) is interpolated between keyframes and applied to the tracker's poses; no IMU is used. `--keyframes` holds the refined keyframe poses and `--frames` the tracker poses at every frame, both `timestamp_ns tx ty tz qx qy qz qw` (world from body); each keyframe stamp must be a stamp of `--frames`. |

`offline-ba` writes the source's own stamp (EuRoC, Hilti, TUM-VI and LaMAria: the dataset's; OAK-D: the device clock). A keyframe from a source without nanosecond stamps (MCAP, UVC) has no row. `session-build`, `offline-ba` and `densify` form the refiner chain: tracker poses, then a session, then a global solve, then a pose at every frame.

`offline_ba: (trace: true)` (off by default) adds a per-step `trace` and, every 25 iterations, damping `probes` to the `--report` file; the solve is slower and its trajectory is unchanged. The other `offline_ba` keys (`max_iterations`, `lambda_min`, `lambda_update`, and more) are in [docs/run-file.md](../../docs/run-file.md#offline_ba).

### Pacing

By default the loop feeds at most 30 frames per second, as fast as the pipeline allows. `--pace-timestamps` instead processes each frame no earlier than its source timestamp after the first frame's, as a live sensor would deliver it. A frame that is more than one frame period late is dropped. Its IMU samples are kept, so the next frame still integrates the gap. Use it for any speed or latency claim: an unpaced run measures throughput, not whether the pipeline keeps up.

### The `[summary]` lines

At the end of a run the app prints `[summary]` lines on stderr (the TUI restores the terminal first). Each line is `[summary] <group> key=value ...`. `scripts/eval/score.py` merges every field into one dict, so the keys are unique across lines.

Both pipelines print:

| Line | Fields |
| --- | --- |
| `input` | `frames_skipped_stamp_not_advancing`: frames whose stamp did not advance, skipped and counted. Printed only when above 0. |
| `trajectory` | `poses_written`, `poses_non_finite`: lines of `--trajectory-out`. Printed when that option is given. |
| `pacing` | `frames_dropped_late`. With `--pace-timestamps`, always on `OrbSlam` (plus `source_ms_total`, `source_ms_max`: time spent reading the source); on `Vio` only when above 0. |

`OrbSlam` also prints:

| Line | When | What |
| --- | --- | --- |
| `tracking` | only when an estimator decided something | pose-inertial solves, innovation-gate verdicts, `imu_trust_lost` |
| `stillness` | `keyframes.stillness` is not `Off` | still frames and runs, withheld keyframe asks, heartbeat keyframes |
| `flow` | `flow.first` is on | flow-only frames, refusals, seeds, inliers |
| `coast` | `tracking_loss` differs from its default | lost runs, give-ups, coast frames by kind, keyframes while lost |
| `reseed` | `tracking_loss.reseed.keep_inertial` | kept and cold re-seeds, bridges, own windows |
| `relocalization` | a `relocalization` knob is set | attempts, candidates, refused jumps, adopted poses |
| `loop` | loop closing is enabled | candidates, verify rejects, accepted and applied loops |
| `ba_writeback` | `mapping.local_ba` or `tracking.snapback_fix` differs from its default | local-BA merges, refusals, corrected keyframes |
| `growth_queue` | `mapping.keyframe_growth: Mapping` | queued growth jobs, queue full, queue peak, lag |
| `trace` | `--trace-out` | `rows_written` |
| `trajectory_smoothed` | `--trajectory-smoothed` | `smoothed_frames`, `smoothed_unanchored`, `smoothed_unreferenced`, `smoothed_non_finite` |

The groups a run file turns on are the counter fields that `--trace-out` rows carry.

`Vio` prints:

| Line | Fields |
| --- | --- |
| `vio_run` | `processed`: pairs that gave a pose. |
| `vio_frame` | `frame_ms_p50`, `frame_ms_p99`, `frame_ms_max`: wall time of each pair handed to the system, in ms. |
| `pacing_latency` | `latency_ms_p50`, `latency_ms_p99`, `latency_ms_max`, `late_frames`. Only with `--pace-timestamps`. The latency of a pose is the instant it is output minus the pair's scheduled arrival; a pair that gives no pose adds no sample; `late_frames` is the number of dropped frames. |
| `vio` | `frames`, `poses`, `keyframes`, `solves`, `solve_failures`, `resets`, `errors` (pairs the estimator saw and gave no estimate for), `iterations_mean`, `rejected_steps`, `landmarks_mean`, `rows_left_mean`, `rows_right_mean`, `stereo_links`, `fb_rejects`, `row_gate_rejects`, `movement_rejects`, `landmarks_fixed`, `marg_pinv`, `marg_indefinite`, and the chi-square means `imu_chi2_nav`, `imu_chi2_marg`, `bias_walk_chi2`, `visual_chi2`. |
| `vio_ms`, `vio_flow_ms`, `vio_solve_ms` | `mean`, `max` in ms: per-pair total, flow step and solve. |
| `vio` (second line) | `segments`: estimates carry a segment number; each window restart starts a new one. |

Percentiles use the nearest-rank method on the recorded per-pair times (`p50` is the median, `p99` the 99th, `max` the largest) and print with one decimal. `vio_frame` times only pairs the pacer admitted; a pair dropped late has no sample. The per-pair time includes the status line and the `--trajectory-out` write.

On `OrbSlam` the per-frame times are in the `--trace-out` rows (`frame_ms`, `fe_ms`), not in a percentile line.

## EuRoC dataset

Download the EuRoC MAV dataset from the OpenVINS dataset guide:
<https://docs.openvins.com/gs-datasets.html#gs-data-euroc>

Standard directory layout:

```text
V1_01_easy/
└── mav0/
    ├── cam0/
    │   ├── data.csv
    │   ├── sensor.yaml
    │   └── data/
    │       ├── 1403636579763555584.png
    │       └── ...
    ├── cam1/                          (stereo)
    ├── imu0/                          (IMU)
    └── state_groundtruth_estimate0/   (scripts/eval)
        └── data.csv
```

`mav0/cam0/{data.csv,sensor.yaml}` and the PNGs under `data/` are always required; `cam1/` with stereo cameras, `imu0/` with the IMU; `scripts/eval/evaluate.py` reads the ground truth.

[Machine Hall sequences](https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f) (MH_01–MH_05) are recommended for initial testing.

```bash
cargo run --release -p kornia-slam-app -- --config configs/euroc.ron
```

## OAK-D camera

The `oakd` feature drives the camera through [`sensor-oak`](https://github.com/kornia/sensor-rt) on [depthai-rs](https://github.com/kornia/depthai-rs) (depthai-core v3.7.1). CamB + CamC stream as a time-synced raw pair and are rectified on the host with the **factory calibration read from the device**; mono drops the right view. With `imu: true` the on-board IMU is read at `imu_hz` (default 200, max 400), on the frames' clock and rotated into the CamB optical frame by the EEPROM extrinsics; the IMU lever arm is not on the EEPROM and is taken as zero.

depthai-core has to be built once:

- `oakd-vendored` builds it from depthai-rs's pinned source into `~/.cache/kornia-depthai` (needs `cmake` ≥ 3.20, `ninja`, a C++17 compiler; 10–30 min). Each depthai-core translation unit takes 1–2 GB, so on a RAM-limited machine cap the jobs with `DEPTHAI_JOBS=4`.
- `oakd` alone links an existing install prefix given by `DEPTHAI_PREFIX` (see the depthai-rs README).
- Non-root access needs the udev rule from the [depthai docs](https://docs.luxonis.com/software/depthai/manual-install/#Linux).

The binary loads `libdepthai-core.so` and its `libusb-1.0.so` at run time:

```bash
P=~/.cache/kornia-depthai/v3.7.1/x86_64-unknown-linux-gnu
export LD_LIBRARY_PATH=$P/lib:$P/build/vcpkg_installed/x64-linux/lib
export DEPTHAI_TELEMETRY=0  # depthai-core reports usage to Luxonis unless disabled

DEPTHAI_JOBS=4 cargo run --release -p kornia-slam-app --features oakd-vendored -- \
  --config configs/oakd-stereo-imu.ron
```

| Config | Sensors |
| --- | --- |
| `oakd-stereo.ron` | Stereo |
| `oakd-stereo-imu.ron` | Stereo + IMU |

Drop the `sensors` line for mono. `calib: "<yaml>"` overrides the factory calibration (see [Calibration YAML](#calibration-yaml)); its `width`/`height` then win over the run file's.

## Stereo mode

Selecting `cameras: Stereo` in the configuration opens a left/right pair instead of a single image. Each rectified pair is matched along its rows (`compute_stereo_matches`) to recover per-keypoint disparity, and `depth = bf / disparity` (with `bf = fx · baseline`) gives **metric** depth. This makes initialization metric (no scale ambiguity) and feeds depth into bundle adjustment.

| Source  | How rectification is obtained                                            | Run-file settings                    |
| ------- | ------------------------------------------------------------------------ | ------------------------------------ |
| `Euroc` | From `cam0`/`cam1` `sensor.yaml` (intrinsics + `T_BS`), computed in-proc | none                                 |
| `Mcap`  | From a calibration YAML; left/right channels paired by timestamp         | `calib`, optionally `right_channel`  |
| `Oakd`  | Factory calibration read off the device; CamB+CamC rectified online      | optionally `calib` to override       |

EuRoC is already rectifiable from its `sensor.yaml`, so it needs no `calib`. MCAP records **raw** (unrectified) frames, so it needs a calibration YAML; a live OAK-D reads its own.

### Calibration YAML

The YAML holds per-camera pinhole intrinsics plus 8-coefficient OpenCV distortion `[k1, k2, p1, p2, k3, k4, k5, k6]`, and the left→right extrinsic (row-major 3×3 rotation, translation in metres). Both views are assumed calibrated at the same `width`×`height`:

```yaml
width: 640
height: 400
left:
  fx: 452.1
  fy: 452.1
  cx: 320.5
  cy: 200.2
  distortion: [-0.045, 0.012, 0.0001, -0.0002, 0.0, 0.0, 0.0, 0.0]
right:
  fx: 451.8
  fy: 451.8
  cx: 318.9
  cy: 199.7
  distortion: [-0.043, 0.010, 0.0001, -0.0001, 0.0, 0.0, 0.0, 0.0]
r_left_to_right: [1, 0, 0, 0, 1, 0, 0, 0, 1]   # row-major 3x3
t_left_to_right_m: [-0.075, 0, 0]              # baseline in metres
```

For an MCAP recorded from an OAK-D this is the device's factory calibration dumped to this schema.

### Examples

```bash
# EuRoC stereo + IMU with loop closing, scored against ground truth:
cargo run --release -p kornia-slam-app -- \
    --config configs/euroc-stereo-imu-loop.ron --trajectory-out traj.txt
pip install -r scripts/eval/requirements.txt   # once: evo and its dependencies
python scripts/eval/evaluate.py /path/to/MH_01_easy traj.txt

# EuRoC stereo + IMU sliding-window odometry (pipeline: Vio), paced at the
# sequence's own clock; prints the frame-time and latency percentiles:
cargo run --release -p kornia-slam-app -- \
    --config configs/euroc-stereo-imu-vio.ron --pace-timestamps --trajectory-out traj.txt
python scripts/eval/evaluate.py /path/to/MH_01_easy traj.txt

# Offline MCAP stereo (raw OAK-D recording + calibration):
cargo run --release -p kornia-slam-app -- --config configs/mcap-stereo.ron

# Live OAK-D stereo (free the device first if a daemon holds it, e.g.
# `bubbaloop node stop oak-camera`):
cargo run --release -p kornia-slam-app --features oakd-vendored -- \
    --config configs/oakd-stereo.ron
```

## UVC camera

Any UVC-class device works (built-in laptop webcam, USB camera, CSI-to-UVC adapter on a Raspberry Pi). Unlike EuRoC and OAK-D, there's no on-device calibration, so the run file gives the intrinsics (`fx`, `fy`, `cx`, `cy` and optional distortion) — they have to match the resolution the device actually streams at (nokhwa picks the closest supported mode if the exact one is missing).

```bash
# /dev/video0 at 640x480, rough pinhole calibration (see configs/uvc.ron):
cargo run --release -p kornia-slam-app --features uvc -- --config configs/uvc.ron
```

## Visualizers

The TUI is the default — just run the app. Override with one of:

- `--rerun-stream` — spawn a Rerun viewer and stream image / keypoints / trajectory / camera / map points (requires `--features viz`, default on). Disables the TUI.
- `--no-tui` — fall back to plain stderr status lines (no TUI, no Rerun).
- `--debug` — show the debug panel inside the TUI (or extra diagnostic lines on stderr in `--no-tui` mode). Toggle live with the `d` key while the TUI is running.

While the TUI runs, stderr goes to `tui_stderr.log` in the working directory, and the `[summary]` lines print on the restored terminal when the run ends. `pipeline: Vio` never starts the TUI: it prints one status line per pair on stderr, and it refuses `--rerun-stream` and `--debug`.

## Local checks

```bash
cargo fmt -p kornia-slam-app -- --check
cargo clippy -p kornia-slam-app --all-targets -- -D warnings
cargo run -p kornia-slam-app -- --help
```
