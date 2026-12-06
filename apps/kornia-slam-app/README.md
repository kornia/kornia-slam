# kornia-slam-app

This package is the composition root for the `kornia-slam` executable. It wires the
`kornia_slam::SlamSystem` runtime to six interchangeable frame sources — offline EuRoC MAV image sequences, extracted Hilti-Trimble challenge sequences (raw fisheye), TUM-VI sequences (raw fisheye), offline MCAP recordings (e.g. bubbaloop captures), a live OAK-D camera, and any UVC-class camera (laptop webcams, USB cams, CSI-to-UVC adapters on a Pi…). All feed the same `SlamSystem::process` loop, and the TUI / Rerun visualizers work for any of them. Sources supply calibrated, synchronized images and IMU samples (rectified for stereo); feature extraction, stereo matching and fisheye keypoint mapping happen in the library. EuRoC, MCAP, and OAK-D additionally support a **stereo mode** (see below) that yields metric depth; Hilti, TUM-VI and UVC are monocular only.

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
- **`system`** selects the sensors, ORB settings, keyframe policy, local mapping (execution and the local BA window, `mapping.local_ba`) and loop closing. Omitted, the default monocular pipeline runs. Lower-level algorithm thresholds are not part of the file; library users set them in Rust.
- `system.version` is required; other omitted fields keep their defaults. Unknown fields and invalid values are rejected before any data is read, and selecting a sensor the source cannot provide fails with an explicit error.
- Relative paths (datasets, recordings, calibration, vocabulary) resolve against the run file's directory.
- Loop closing needs an ORB vocabulary (DBoW2 `ORBvoc.txt`, or a `.bin` from `convert_orbvoc`) and stereo or IMU input.

[`configs/`](../../configs) has one example per source; the data paths are placeholders:

| File | Run |
| --- | --- |
| `euroc.ron` | EuRoC, monocular; lists every system setting with its default |
| `euroc-stereo-imu-loop.ron` | EuRoC, stereo + IMU with loop closing |
| `euroc-stereo-imu-vio.ron` | EuRoC, stereo + IMU sliding-window odometry (`pipeline: Vio`) |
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

Command-line options are only about output and display: `--trajectory-out FILE` and its companions, and the visualizer flags below. The app does not score itself: `scripts/eval/evaluate.py` scores the `--trajectory-out` file against ground truth.

`--trace-out FILE` writes one line per processed frame, as `key=value` fields: `frame timestamp_ns status skip kf pts frame_ms fe_ms x y z` (`x y z` in the frame of `--trajectory-out`), then the cumulative fields of the run's `[summary]` counter lines. `--trace-frames FROM..TO` keeps the source frames `FROM` to `TO - 1` (the index of the `[  idx]` status line); `FROM..`, `..TO` and a bare `N` also work. Neither flag is taken by `pipeline: Vio` or the subcommands.

`--session-out FILE` records the run for an offline pass: the file is created at startup and written at shutdown (CBOR). `offline-ba --session FILE --trajectory-out FILE [--report FILE]` then runs one global visual-inertial BA over that recording with the run file's `offline_ba` settings, instead of an online run, and writes each keyframe's solved body pose as `timestamp_ns tx ty tz qx qy qz qw` (for EuRoC and Hilti, the dataset's own stamp). The online-only flags are refused with `offline-ba`:

```bash
kornia-slam --config configs/euroc-stereo-imu-loop.ron --session-out run.cbor
kornia-slam --config configs/euroc-stereo-imu-loop.ron offline-ba --session run.cbor --trajectory-out offline.txt
```

`offline_ba: (trace: true)` (off by default) adds a per-step `trace` and, every 25 iterations, damping `probes` to the `--report` file; the solve is slower and its trajectory is unchanged.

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

## Local checks

```bash
cargo fmt -p kornia-slam-app -- --check
cargo clippy -p kornia-slam-app --all-targets -- -D warnings
cargo run -p kornia-slam-app -- --help
```
