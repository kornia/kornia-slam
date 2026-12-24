//! `--session-out`: records an online run for the `offline-ba` subcommand and
//! writes it as CBOR at shutdown; `offline-ba` reads it back. A file is
//! untrusted input: its version is read first, and a malformed file is an
//! error, never a panic.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use kornia_3d::pose::Pose3d;
use kornia_sensors::imu::ImuMeasurement;
use kornia_slam::SlamSystem;
use kornia_slam::mapping::global_vi_ba::OfflineBaReport;
use kornia_slam::mapping::session::{ImuSample, SESSION_DUMP_VERSION, SessionDump};

type Error = Box<dyn std::error::Error>;

/// The IMU stream as it was fed (the one input the system does not keep),
/// each frame's source stamp, and the file the session goes to.
pub struct SessionRecorder {
    out: BufWriter<File>,
    imu: Vec<ImuSample>,
    /// `(seconds as fed, source ns)`, ascending: the system keeps seconds only.
    frames: Vec<(f64, i64)>,
}

impl SessionRecorder {
    /// Creates `path` and its parent directory now, so a path that cannot be
    /// written fails before the run rather than after it.
    pub fn create(path: &Path) -> Result<Self, Error> {
        Ok(Self {
            out: create_file(path)?,
            imu: Vec::new(),
            frames: Vec::new(),
        })
    }

    /// Notes the source's stamp of a frame fed at `timestamp_sec`, when it
    /// has one. Frames come in time order.
    pub fn note_frame(&mut self, timestamp_sec: f64, timestamp_ns: Option<i64>) {
        if let Some(ns) = timestamp_ns
            && self.frames.last().is_none_or(|&(t, _)| t < timestamp_sec)
        {
            self.frames.push((timestamp_sec, ns));
        }
    }

    /// Records the samples fed with one frame as the live buffer keeps them:
    /// a non-finite stamp or reading is skipped and a late sample goes in at
    /// its sorted position. Of equal stamps the first stays, the one the
    /// integrator uses, so the stream stays strictly increasing.
    pub fn record(&mut self, samples: &[ImuMeasurement]) {
        let finite = |m: &&ImuMeasurement| {
            m.timestamp.is_finite()
                && [m.gyro, m.accel]
                    .iter()
                    .all(|v| v.to_array().iter().all(|c| c.is_finite()))
        };
        for sample in samples.iter().filter(finite) {
            let at = self.imu.partition_point(|s| s.t < sample.timestamp);
            if self.imu.get(at).is_some_and(|s| s.t == sample.timestamp) {
                continue;
            }
            self.imu.insert(
                at,
                ImuSample {
                    t: sample.timestamp,
                    gyro: sample.gyro.to_array(),
                    accel: sample.accel.to_array(),
                },
            );
        }
    }

    /// Samples recorded so far.
    #[cfg(test)]
    pub fn imu_len(&self) -> usize {
        self.imu.len()
    }

    /// Writes the session `system` recorded; returns its keyframe count.
    pub fn write(self, system: &SlamSystem) -> Result<usize, Error> {
        let Self { out, imu, frames } = self;
        let dump = system
            .session_dump(imu, |t| source_ns(&frames, t))
            .ok_or("the system did not record a session")?;
        write_to(out, &dump)?;
        Ok(dump.keyframes.len())
    }
}

/// The source stamp in `frames` of the frame fed at exactly `timestamp_sec`.
fn source_ns(frames: &[(f64, i64)], timestamp_sec: f64) -> Option<i64> {
    frames
        .binary_search_by(|(t, _)| t.total_cmp(&timestamp_sec))
        .ok()
        .and_then(|at| frames.get(at))
        .map(|&(_, ns)| ns)
}

/// `path` created for writing, with its parent directory.
fn create_file(path: &Path) -> Result<BufWriter<File>, Error> {
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    Ok(BufWriter::new(File::create(path)?))
}

fn write_to(mut out: BufWriter<File>, dump: &SessionDump) -> Result<(), Error> {
    ciborium::into_writer(dump, &mut out)?;
    out.flush()?;
    Ok(())
}

/// Writes `dump` as CBOR, creating the parent directory.
pub fn write_dump(path: &Path, dump: &SessionDump) -> Result<(), Error> {
    write_to(create_file(path)?, dump)
}

/// Writes the offline solve's counters as JSON, creating the parent
/// directory; a failed final write is an error, not a truncated file.
pub fn write_report(path: &Path, report: &OfflineBaReport) -> Result<(), Error> {
    let mut out = create_file(path)?;
    serde_json::to_writer_pretty(&mut out, report)?;
    out.flush()?;
    Ok(())
}

/// Writes `landmark cost active_observations` per landmark, creating the
/// parent directory.
pub fn write_landmark_costs(path: &Path, costs: &[(f64, usize)]) -> Result<(), Error> {
    let mut out = create_file(path)?;
    for (l, (cost, active)) in costs.iter().enumerate() {
        writeln!(out, "{l} {cost:.9e} {active}")?;
    }
    out.flush()?;
    Ok(())
}

/// The keyframes of `dump` stamped in `from_sec..=to_sec`, the landmarks
/// they observe, and the IMU samples from the stamp of the keyframe before
/// the span (dropped from the slice) to its end, and the revisit edges
/// between kept keyframes. The first kept keyframe has no IMU edge to an
/// earlier one.
pub fn slice(dump: &SessionDump, from_sec: f64, to_sec: f64) -> SessionDump {
    let in_span = |t: f64| t >= from_sec && t <= to_sec;
    let keyframes: Vec<_> = dump
        .keyframes
        .iter()
        .filter(|kf| in_span(kf.timestamp_sec))
        .cloned()
        .collect();
    let kept: std::collections::BTreeSet<u64> = keyframes.iter().map(|kf| kf.kf_idx).collect();
    let observed: std::collections::BTreeSet<u32> = keyframes
        .iter()
        .flat_map(|kf| kf.observations.iter().map(|obs| obs.landmark))
        .collect();
    let imu_from = dump
        .keyframes
        .iter()
        .map(|kf| kf.timestamp_sec)
        .filter(|&t| t < from_sec)
        .reduce(f64::max)
        .unwrap_or(from_sec);
    SessionDump {
        version: dump.version,
        rig: dump.rig.clone(),
        scale_factor: dump.scale_factor,
        keyframes,
        landmarks: dump
            .landmarks
            .iter()
            .filter(|lm| observed.contains(&lm.idx))
            .copied()
            .collect(),
        imu: dump
            .imu
            .iter()
            .filter(|s| s.t >= imu_from && s.t <= to_sec)
            .copied()
            .collect(),
        gravity_world: dump.gravity_world,
        revisit_edges: dump
            .revisit_edges
            .iter()
            .filter(|e| kept.contains(&e.kf_i) && kept.contains(&e.kf_j))
            .copied()
            .collect(),
    }
}

/// Reads a session written by [`SessionRecorder::write`].
pub fn read(path: &Path) -> Result<SessionDump, Error> {
    parse(&std::fs::read(path)?)
}

/// Parses a dump, refusing another version before the full parse. A
/// declared length is never trusted for an allocation: serde preallocates at
/// most 1 MiB per sequence and ciborium reads strings in segments.
fn parse(bytes: &[u8]) -> Result<SessionDump, Error> {
    #[derive(serde::Deserialize)]
    struct VersionProbe {
        version: u32,
    }
    let probe: VersionProbe = ciborium::from_reader(bytes)?;
    if probe.version != SESSION_DUMP_VERSION {
        return Err(format!(
            "session dump version {} is not the version this build reads ({SESSION_DUMP_VERSION})",
            probe.version
        )
        .into());
    }
    Ok(ciborium::from_reader(bytes)?)
}

/// Writes `timestamp_ns tx ty tz qx qy qz qw` per keyframe of `session`
/// with a stamp, by time, the stamp exactly as the dump holds it: the body
/// pose in the world, `T_wb`, from the solved `T_bw` in `body_poses` (dump
/// order). Returns the rows written.
pub fn write_keyframe_trajectory(
    path: &Path,
    session: &SessionDump,
    body_poses: &[Pose3d],
) -> Result<usize, Error> {
    let mut rows: Vec<(i64, Pose3d)> = session
        .keyframes
        .iter()
        .zip(body_poses)
        .filter_map(|(kf, pose_bw)| Some((kf.timestamp_ns?, pose_bw.inverse())))
        .collect();
    rows.sort_by_key(|&(ns, _)| ns);
    let mut out = create_file(path)?;
    for (timestamp_ns, pose_wb) in &rows {
        writeln!(
            out,
            "{}",
            crate::trajectory::format_line(*timestamp_ns, pose_wb)
        )?;
    }
    out.flush()?;
    Ok(rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_slam::mapping::session::{
        SessionCamera, SessionKeyframe, SessionLandmark, SessionObservation, SessionPose,
        SessionRelativePose, SessionRig,
    };

    /// Keyframe `k` at `k` s observes landmarks `k` and `k + 1`.
    fn dump() -> SessionDump {
        let identity = SessionPose {
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0; 3],
        };
        let observation = |landmark| SessionObservation {
            landmark,
            camera: 0,
            octave: 0,
            u: 1.0,
            v: 2.0,
            depth: Some(3.5),
        };
        SessionDump {
            version: SESSION_DUMP_VERSION,
            rig: SessionRig {
                cameras: vec![SessionCamera {
                    fx: 242.0,
                    fy: 242.0,
                    cx: 390.0,
                    cy: 292.0,
                    width: 780,
                    height: 584,
                    primary_from_camera: identity,
                }],
                camera_to_body: Some(identity),
                imu_noise: [1.7e-4, 7.8e-4, 2.4e-4, 6.4e-3],
            },
            scale_factor: 1.2,
            keyframes: (0..5u32)
                .map(|k| SessionKeyframe {
                    kf_idx: 10 * u64::from(k),
                    timestamp_sec: f64::from(k),
                    timestamp_ns: Some(1_000_000_000 * i64::from(k)),
                    pose_cw: identity,
                    velocity_world: [0.0; 3],
                    bias_gyro: [0.0; 3],
                    bias_accel: [0.0; 3],
                    segment: 0,
                    imu_initialized: true,
                    imu_chain_start: false,
                    observations: vec![observation(k), observation(k + 1)],
                })
                .collect(),
            landmarks: (0..6u32)
                .map(|idx| SessionLandmark {
                    idx,
                    position_world: [f64::from(idx), 0.0, 4.0],
                })
                .collect(),
            imu: (0..=32u32)
                .map(|i| ImuSample {
                    t: 0.125 * f64::from(i),
                    gyro: [0.0; 3],
                    accel: [0.0, 9.81, 0.0],
                })
                .collect(),
            gravity_world: [0.0, 9.81, 0.0],
            revisit_edges: Vec::new(),
        }
    }

    fn encoded(dump: &SessionDump) -> Vec<u8> {
        let mut bytes = Vec::new();
        ciborium::into_writer(dump, &mut bytes).unwrap();
        bytes
    }

    /// Keyframe `k` at `k` s observes landmarks `k` and `k + 1`; IMU every
    /// 0.125 s, so the span ends fall on samples exactly. The slice is a
    /// dump this build reads back.
    #[test]
    fn a_slice_keeps_its_span_its_landmarks_and_the_imu_from_the_keyframe_before() {
        let sliced = slice(&dump(), 1.5, 3.0);
        let stamps: Vec<f64> = sliced.keyframes.iter().map(|kf| kf.timestamp_sec).collect();
        assert_eq!(stamps, vec![2.0, 3.0]);
        let landmarks: Vec<u32> = sliced.landmarks.iter().map(|lm| lm.idx).collect();
        assert_eq!(landmarks, vec![2, 3, 4]);
        assert_eq!(sliced.imu.first().map(|s| s.t), Some(1.0));
        assert_eq!(sliced.imu.last().map(|s| s.t), Some(3.0));
        assert_eq!(parse(&encoded(&sliced)).unwrap(), sliced);
    }

    #[test]
    fn a_dump_survives_a_round_trip() {
        let dump = dump();
        assert_eq!(parse(&encoded(&dump)).unwrap(), dump);
        let path = std::env::temp_dir().join(format!("session-{}.cbor", std::process::id()));
        write_dump(&path, &dump).unwrap();
        let back = read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back.unwrap(), dump);
    }

    /// A dump without revisit edges is written as before the field existed,
    /// so older dumps read as having none; edges round-trip, and a slice
    /// keeps those between its keyframes.
    #[test]
    fn revisit_edges_are_optional_round_trip_and_slice() {
        let plain = encoded(&dump());
        assert!(!plain.windows(13).any(|w| w == b"revisit_edges"));
        assert!(parse(&plain).unwrap().revisit_edges.is_empty());
        let edge = |kf_i, kf_j| SessionRelativePose {
            kf_i,
            kf_j,
            i_from_j: SessionPose {
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                translation: [1.0, 2.0, 3.0],
            },
        };
        let mut edged = dump();
        edged.revisit_edges = vec![edge(30, 20), edge(40, 0)];
        assert_eq!(parse(&encoded(&edged)).unwrap(), edged);
        assert_eq!(slice(&edged, 1.5, 3.0).revisit_edges, vec![edge(30, 20)]);
    }

    /// The file is created when recording starts; a full disk at shutdown
    /// is an error the caller reports, not a lost run.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_session_file_is_created_up_front_and_a_failed_write_is_an_error() {
        let blocked = std::env::temp_dir().join(format!("session-block-{}", std::process::id()));
        std::fs::write(&blocked, b"a file, not a directory").unwrap();
        let refused = SessionRecorder::create(&blocked.join("run.cbor"));
        std::fs::remove_file(&blocked).unwrap();
        assert!(refused.is_err());

        let full = SessionRecorder::create(Path::new("/dev/full")).unwrap();
        assert!(write_to(full.out, &dump()).is_err());
    }

    #[test]
    fn a_truncated_dump_is_an_error() {
        let bytes = encoded(&dump());
        for len in [0, 1, bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                parse(&bytes[..len]).is_err(),
                "{len} of {} bytes",
                bytes.len()
            );
        }
    }

    /// A map `{version: 1, keyframes: [2^64 - 1 items...]}` ending after the
    /// count: refused without reserving the declared length.
    #[test]
    fn a_dump_declaring_a_huge_count_is_an_error() {
        let mut bytes = vec![0xa2, 0x67];
        bytes.extend_from_slice(b"version");
        bytes.push(SESSION_DUMP_VERSION as u8);
        bytes.push(0x69);
        bytes.extend_from_slice(b"keyframes");
        bytes.push(0x9b);
        bytes.extend_from_slice(&[0xff; 8]);
        assert!(parse(&bytes).is_err());
    }

    #[test]
    fn another_version_is_refused_before_the_full_parse() {
        let mut dump = dump();
        dump.version = SESSION_DUMP_VERSION + 1;
        let error = parse(&encoded(&dump)).unwrap_err().to_string();
        assert!(error.contains("version"), "{error}");
        // Only the version is read: the rest need not be a dump at all.
        let mut bytes = vec![0xa1, 0x67];
        bytes.extend_from_slice(b"version");
        bytes.push(0x01);
        let error = parse(&bytes).unwrap_err().to_string();
        assert!(error.contains("version 1"), "{error}");
    }

    /// The recorder keeps what the live buffer keeps: a non-finite stamp or
    /// reading is skipped, a late sample goes in at its sorted position, and
    /// of equal stamps the first stays (the one the integrator uses).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_recorder_keeps_the_samples_the_live_buffer_keeps() {
        let sample = |timestamp: f64, ax: f64| ImuMeasurement {
            timestamp,
            gyro: kornia_algebra::Vec3F64::ZERO,
            accel: kornia_algebra::Vec3F64::new(ax, 0.0, 9.81),
        };
        let mut recorder = SessionRecorder::create(Path::new("/dev/null")).unwrap();
        recorder.record(&[sample(1.0, 0.0), sample(f64::NAN, 0.0), sample(3.0, 0.0)]);
        recorder.record(&[
            sample(2.0, 0.0),
            sample(3.0, 7.0),
            sample(4.0, f64::INFINITY),
        ]);
        let stamps: Vec<f64> = recorder.imu.iter().map(|s| s.t).collect();
        assert_eq!(stamps, [1.0, 2.0, 3.0]);
        assert_eq!(recorder.imu[2].accel[0], 0.0);
    }

    /// A report that cannot be written in full is an error.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_report_write_is_an_error() {
        let report = OfflineBaReport::default();
        assert!(write_report(Path::new("/dev/full"), &report).is_err());
    }

    /// A solve of one round reports nothing about later ones.
    #[test]
    fn a_report_names_later_rounds_only_when_they_ran() {
        let mut report = OfflineBaReport::default();
        let json = |r: &OfflineBaReport| serde_json::to_string(r).unwrap();
        assert!(!json(&report).contains("later_rounds"));
        report.later_rounds.push(Default::default());
        assert!(json(&report).contains("later_rounds"));
    }

    /// A EuRoC stamp reaches the trajectory exactly: through f64 seconds it
    /// came back 256 ns off.
    #[test]
    fn a_source_stamp_reaches_the_trajectory_exactly() {
        let ns: i64 = 1_403_636_579_763_555_584;
        let t = ns as f64 * 1e-9;
        let frames = [(t - 0.05, ns - 50_000_000), (t, ns)];
        assert_eq!(source_ns(&frames, t), Some(ns));
        assert_eq!(source_ns(&frames, t + 1e-6), None);

        let mut dump = dump();
        dump.keyframes.truncate(1);
        dump.keyframes[0].timestamp_sec = t;
        dump.keyframes[0].timestamp_ns = Some(ns);
        let path = std::env::temp_dir().join(format!("trajectory-ns-{}.txt", std::process::id()));
        write_keyframe_trajectory(&path, &dump, &[Pose3d::IDENTITY]).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(text.starts_with("1403636579763555584 "), "{text}");
    }

    /// The trajectory's directory is created, as the session's is.
    #[test]
    fn the_keyframe_trajectory_creates_its_directory() {
        let dump = dump();
        let poses = vec![Pose3d::IDENTITY; dump.keyframes.len()];
        let dir = std::env::temp_dir().join(format!("trajectory-dir-{}", std::process::id()));
        let path = dir.join("nested").join("offline.txt");
        let rows = write_keyframe_trajectory(&path, &dump, &poses);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(rows.unwrap(), dump.keyframes.len());
    }

    #[test]
    fn the_keyframe_trajectory_is_the_inverse_body_pose_by_time() {
        let mut dump = dump();
        dump.keyframes.swap(0, 3);
        dump.keyframes[1].timestamp_sec = f64::NAN;
        dump.keyframes[1].timestamp_ns = None;
        let poses: Vec<Pose3d> = dump
            .keyframes
            .iter()
            .map(|kf| {
                Pose3d::new(
                    kornia_algebra::Mat3F64::IDENTITY,
                    kornia_algebra::Vec3F64::new(-kf.timestamp_sec, 0.0, 0.0),
                )
            })
            .collect();
        let path = std::env::temp_dir().join(format!("trajectory-{}.txt", std::process::id()));
        let rows = write_keyframe_trajectory(&path, &dump, &poses).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(rows, 4);
        let stamps: Vec<&str> = text.lines().filter_map(|l| l.split(' ').next()).collect();
        assert_eq!(stamps, ["0", "2000000000", "3000000000", "4000000000"]);
        assert!(
            text.lines()
                .nth(1)
                .unwrap()
                .starts_with("2000000000 2.000000000 ")
        );
    }
}
