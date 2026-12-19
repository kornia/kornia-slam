//! `--tracks-out` and `--tracks-in` through the run loop.

use kornia_slam::odometry::{Observation, VioFrontend};

use super::*;
use crate::tracks::{FrameTracks, TrackWriter, read_tracks};

fn injected_system() -> VioSystem {
    let config = SystemConfig {
        sensors: SensorSelection {
            cameras: CameraSelection::Stereo,
            imu: true,
        },
        pipeline: PipelineDefinition::Vio(VioPipeline {
            frontend: VioFrontend::Inject,
            ..VioPipeline::default()
        }),
        ..SystemConfig::default()
    };
    VioSystem::build(config, rig()).unwrap()
}

/// The trajectory and track file of one run, with the tracks it wrote.
fn run(
    name: &str,
    system: &mut VioSystem,
    injected: Option<FrameTracks>,
) -> (VioReport, String, String, FrameTracks) {
    let trajectory = temp_file(&format!("{name}-traj"));
    let tracks = trajectory.with_file_name("tracks.txt");
    let mut outputs = VioOutputs {
        trajectory: Some(TrajectoryWriter::create(&trajectory, None).unwrap()),
        tracks: Some(TrackWriter::create(&tracks).unwrap()),
        injected,
        ..VioOutputs::default()
    };
    let mut stream = Stream(VecDeque::from([
        Ok(pair(0, 1.0, 0.9..1.0)),
        Ok(pair(1, 1.05, 1.0..1.05)),
        Ok(pair(2, 1.10, 1.05..1.10)),
        Ok(pair(3, 1.15, 1.10..1.15)),
    ]));
    let report = run_loop(&mut stream, system, &mut outputs, false);
    outputs.trajectory.take().unwrap().finish().unwrap();
    outputs.tracks.take().unwrap().finish().unwrap();
    let trajectory_text = std::fs::read_to_string(&trajectory).unwrap();
    let tracks_text = std::fs::read_to_string(&tracks).unwrap();
    let frames = read_tracks(&tracks).unwrap();
    std::fs::remove_dir_all(trajectory.parent().unwrap()).unwrap();
    assert!(report.error.is_none());
    (report, trajectory_text, tracks_text, frames)
}

/// A run's dump, replayed, gives the same trajectory and the same dump.
#[test]
fn a_dump_replays_into_the_same_run() {
    let (flow, flow_traj, flow_tracks, frames) = run("flow", &mut system(), None);
    assert_eq!(frames.len(), 4, "{flow_tracks}");
    let (inject, inject_traj, inject_tracks, _) =
        run("inject", &mut injected_system(), Some(frames));
    assert_eq!(inject.processed, flow.processed);
    assert_eq!(inject.untracked, 0);
    assert_eq!(inject_traj, flow_traj);
    assert_eq!(inject_tracks, flow_tracks);
}

/// A pair the file has no frame for, and a frame whose tracks the window
/// refuses, get no estimate and no dump line.
#[test]
fn untracked_and_refused_frames_write_no_dump_line() {
    let track = |landmark| Observation {
        landmark,
        camera: 0,
        pixel: [10.0, 20.0],
    };
    let frames = FrameTracks::from([
        (1_000_000_000, Vec::new()),
        (1_100_000_000, vec![track(2), track(1)]),
        (1_150_000_000, Vec::new()),
    ]);
    let (report, _, tracks, written) = run("refused", &mut injected_system(), Some(frames));
    assert_eq!(report.untracked, 1);
    assert_eq!(report.errors, 1);
    let stamps: Vec<i64> = written.into_keys().collect();
    assert_eq!(stamps, [1_000_000_000, 1_150_000_000], "{tracks}");
}
