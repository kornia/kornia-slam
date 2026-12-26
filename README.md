<div align="center">

<img src="assets/kornia-slam-logo.png" alt="kornia-slam" width="300">

# kornia-slam

Real-time visual-inertial SLAM in Rust, built on [kornia-rs](https://github.com/kornia/kornia-rs).

</div>

> **v0.1 — early release.** The API will change between minor versions.

<table>
  <tr>
    <td><img src="assets/demo-euroc-mh01.gif" alt="kornia-slam stereo-inertial on EuRoC MH_01_easy"></td>
    <td><img src="assets/demo-euroc-v101.gif" alt="kornia-slam stereo-inertial on EuRoC V1_01_easy"></td>
  </tr>
  <tr>
    <td align="center">EuRoC MH_01_easy</td>
    <td align="center">EuRoC V1_01_easy</td>
  </tr>
</table>

<sub>Stereo + IMU at 2× speed. Each shows the map and trajectory, the left camera with its ORB
keypoints, and a follow view.</sub>

## Features

- Two pipelines: `Vio`, a sliding-window stereo odometry with or without an IMU (the goal pipeline), and `OrbSlam`, a monocular, stereo or visual-inertial ORB SLAM with a persistent map
- Local bundle adjustment, including visual-inertial BA
- Place recognition (DBoW2) and loop closure with pose-graph optimization
- Offline refiner subcommands: `session-build`, `offline-ba` (global visual-inertial BA) and `densify`
- Sources: EuRoC, LaMAria, TUM-VI, Hilti, MCAP, OAK-D, UVC webcams
- Terminal UI, Rerun streaming, TUM trajectory output scored by `scripts/eval/evaluate.py`

Where we stand, what we learned and what comes next: [STATUS.md](STATUS.md). Direction: [ROADMAP.md](ROADMAP.md). How the code is laid out: [ARCHITECTURE.md](ARCHITECTURE.md). Every run-file key: [docs/run-file.md](docs/run-file.md).

## Install

### Prebuilt binaries (v0.1.0)

Linux x86_64 and aarch64 builds need glibc 2.35+ (Ubuntu 22.04+, Jetson JetPack 6):

```bash
TARGET=x86_64-unknown-linux-gnu   # or aarch64-unknown-linux-gnu
NAME=kornia-slam-v0.1.0-$TARGET
curl -L --remote-name-all https://github.com/kornia/kornia-slam/releases/download/v0.1.0/$NAME.tar.gz{,.sha256}
sha256sum -c $NAME.tar.gz.sha256
tar -xzf $NAME.tar.gz

# stereo + IMU on an EuRoC sequence; --evaluate aligns the trajectory to
# ground truth, prints ATE/RPE and writes kornia_slam_raw.csv and kornia_slam_aligned.csv
./$NAME/kornia-slam euroc --data /path/to/MH_01_easy --stereo --imu --evaluate
```

The archive holds the binary, `README.md`, `CHANGELOG.md` and `LICENSE`.

The v0.1.0 binary predates run files: it takes a source subcommand and flags
(`kornia-slam --help`, `kornia-slam euroc --help`) rather than the `--config`
run files described below. It has no `--trajectory-out`, no `Vio` pipeline and
no `offline-ba`, `session-build` or `densify` subcommands; for those, build
from source. Global options go before the subcommand, e.g. loop
closing with the vocabulary from [Quick start](#quick-start):
`kornia-slam --vocab /path/to/ORBvoc.txt --apply-pgo euroc …`.

It is built with the default features: Rerun streaming (`--rerun-stream`, which
needs the `rerun` 0.29.2 viewer on `PATH`, e.g. `pip install rerun-sdk==0.29.2`)
is in, live OAK-D and UVC cameras are not. Build from source with
`--features oakd-vendored` or `--features uvc` for those; OAK-D has extra prerequisites,
see [apps/kornia-slam-app](apps/kornia-slam-app/README.md#oak-d-camera).

### From source

The app and the libraries need Rust 1.95+. Build and run with Cargo as in
[Quick start](#quick-start), or with [Pixi](https://pixi.sh), which provides the
toolchain:

```bash
pixi run rust-run -- --config configs/euroc.ron
pixi run rust-lint
pixi run rust-test
```

## Quick start

Download a [EuRoC](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)
sequence (ASL format) to `data/euroc/MH_01_easy`, or edit the `data` path in
the run file, then:

```bash
# monocular
cargo run --release -p kornia-slam-app -- --config configs/euroc.ron

# stereo + IMU sliding-window odometry (pipeline: Vio), scored against ground truth
cargo run --release -p kornia-slam-app -- --config configs/euroc-stereo-imu-vio.ron --trajectory-out traj.txt
pip install -r scripts/eval/requirements.txt   # once: evo and its dependencies
python scripts/eval/evaluate.py /path/to/MH_01_easy traj.txt

# the same window from the images alone, no IMU
cargo run --release -p kornia-slam-app -- --config configs/euroc-stereo-vo.ron --trajectory-out traj.txt

# stereo + IMU ORB SLAM with loop closing
cargo run --release -p kornia-slam-app -- --config configs/euroc-stereo-imu-loop.ron --trajectory-out traj.txt
```

The `Vio` pipeline needs no vocabulary. Loop closing in the `OrbSlam` pipeline needs ORB-SLAM3's vocabulary: extract `Vocabulary/ORBvoc.txt.tar.gz`
from [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) to `weights/ORBvoc.txt`.

A run file names the source and the system to run on it; see
[apps/kornia-slam-app](apps/kornia-slam-app/README.md#run-files). Every key, with its type
and default, is in [docs/run-file.md](docs/run-file.md).

More sources, the command-line options, the subcommands and the `[summary]` lines the app
prints: [apps/kornia-slam-app](apps/kornia-slam-app/README.md).

To run and score benchmark series on EuRoC and TUM-VI, see [scripts/eval](scripts/eval/README.md).

## Library

The workspace has three library crates and one app: `kornia-slam` (the runtimes and the
algorithms), `kornia-sensors` (rig calibration, IMU and wheel types) and `kornia-factors`
(residuals and Jacobians). The block diagrams and the module map are in
[ARCHITECTURE.md](ARCHITECTURE.md).

Both pipelines follow one pattern: a system configuration and the source's calibrated rig build
a system, which then takes IMU samples and images as they arrive and returns poses. Feature
extraction, stereo matching and frame history are the system's; sources supply synchronized,
calibrated (and, for stereo, rectified) images.

`OrbSlam`, through `SlamSystem`:

```rust,ignore
use kornia_slam::{CameraSelection, SensorSelection, SlamSystem, SystemConfig};

let config = SystemConfig {
    sensors: SensorSelection { cameras: CameraSelection::Stereo, imu: true },
    ..SystemConfig::default()
};
let mut system = SlamSystem::build(config, rig)?; // rig: kornia_slam::SensorRig
for (idx, frame) in frames.enumerate() {
    system.process_imu(&frame.imu);
    let result = system.process_stereo(frame.timestamp_sec, &frame.left, &frame.right)?;
    println!("{idx}: {:?} {:?}", result.status, result.pose_world_to_cam);
}
```

`Vio`, through `VioSystem` (`kornia_slam::odometry`). Pick it with `pipeline: Vio(..)`; it needs
a rectified stereo pair. The IMU is optional: without one (`imu: false`) `process_imu` does nothing,
and the output has no velocity and no bias:

```rust,ignore
use kornia_slam::odometry::VioSystem;

// config.pipeline is PipelineDefinition::Vio(..), sensors Stereo, with or without the IMU
let mut vio = VioSystem::build(config, rig)?;
for frame in frames {
    vio.process_imu(&frame.imu);
    let out = vio.process_stereo(frame.timestamp_sec, &frame.left, &frame.right)?;
    println!("{:?} segment={}", out.pose_world_to_cam, out.segment);
}
```

`SlamSystem` refuses a `Vio` config and `VioSystem` refuses an `OrbSlam` one. With the `serde`
feature, `SystemConfig::from_ron_file` reads a RON file whose top-level value is the `system`
section of a run file, `(version: 1, ...)`. Unlike a run file, it spells optional values with
`Some(..)`. The run-file keys are in [docs/run-file.md](docs/run-file.md). The offline global
visual-inertial BA is `kornia_slam::mapping::global_vi_ba::offline_visual_inertial_ba`.

## Integrations

- **[Copper](https://github.com/copper-project/copper-rs):** stereo visual-inertial odometry as
  Copper tasks via [cu-kornia-vio](https://github.com/kornia/cu-kornia-vio). See
  [INTEGRATIONS.md](INTEGRATIONS.md#copper) for setup, graph wiring and timing requirements.

## Development

With [Pixi](https://pixi.sh), which sets up the toolchain for you:

```bash
pixi run rust-lint           # fmt + clippy + check
pixi run rust-test           # workspace tests
pixi shell                   # drop into the environment
```

Or with a Rust toolchain (1.95+) installed yourself:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
```

## Paper

**Kornia-SLAM: An End-to-End Visual-Inertial SLAM System in Rust**\
Christie J. Purackal, Edgar Riba, Astik Srivastava.\
Rust for Robotics workshop at IROS 2026 (preprint).\
[Paper (PDF)](https://github.com/kornia/kornia-slam/releases/download/v0.1.0/kornia-slam-iros2026-r4r-paper.pdf) · [Poster (PDF)](https://github.com/kornia/kornia-slam/releases/download/v0.1.0/kornia-slam-iros2026-r4r-poster.pdf)

The paper's EuRoC results come from the August 2026 code, before v0.1.0. To cite
kornia-slam, use GitHub's "Cite this repository" button, which reads
[CITATION.cff](CITATION.cff).

## License

Apache-2.0
