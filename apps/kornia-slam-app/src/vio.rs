//! The `pipeline: Vio(..)` run: the source's stereo pairs or two-camera rig
//! frames and IMU through [`VioSystem`], its poses to `--trajectory-out` and
//! `--vio-states`, its flow observations to `--vio-tracks`.

use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use kornia_sensors::SensorRig;
use kornia_slam::odometry::{OdometryOutput, TrackDeath, TrackPoint, VioError, VioSystem};
use kornia_slam::system::PipelineDefinition;
use kornia_slam::{ProcessError, SystemConfig};

use crate::Args;
use crate::pace::TimestampPacer;
use crate::source::{FrameItem, FrameSource};
use crate::summary;
use crate::trajectory::TrajectoryWriter;

type Error = Box<dyn std::error::Error>;

/// Where a Vio run's estimates go.
struct VioOutputs {
    /// `--trajectory-out`: the body pose of every estimated frame.
    trajectory: Option<TrajectoryWriter>,
    /// `--vio-states`: the same rows, each followed by [`state_columns`].
    states: Option<TrajectoryWriter>,
    /// `--vio-tracks`: every estimated frame's flow observations, written
    /// by [`write_tracks`].
    tracks: Option<BufWriter<std::fs::File>>,
}

#[derive(Default)]
struct VioReport {
    processed: usize,
    /// Pairs the estimator saw and gave no estimate for.
    errors: usize,
    repeated_stamps: usize,
    frames_dropped_late: usize,
    /// Segments with an estimate: one more than the last segment number.
    segments: u32,
    /// An error that ended the loop; returned after the summary and flush.
    error: Option<Error>,
}

/// Runs the Vio pipeline over `source` and prints its `[summary]` lines.
/// Status lines go to stderr; the flags that read OrbSlam state were refused
/// by [`refuse_pipeline_flags`] before any output was opened.
pub fn run(
    args: &Args,
    system: SystemConfig,
    rig: SensorRig,
    source: &mut dyn FrameSource,
) -> Result<(), Error> {
    let mut system = VioSystem::build(system, rig).map_err(|e| e.to_string())?;
    let camera_to_body = system.rig().camera_to_body();
    let open = |flag: &str, path: &str| {
        TrajectoryWriter::create(std::path::Path::new(path), camera_to_body)
            .map_err(|error| format!("{flag} {path}: {error}"))
    };
    let mut outputs = VioOutputs {
        trajectory: args
            .trajectory_out
            .as_deref()
            .map(|path| open("--trajectory-out", path))
            .transpose()?,
        states: args
            .vio_states
            .as_deref()
            .map(|path| open("--vio-states", path))
            .transpose()?,
        tracks: args
            .vio_tracks
            .as_deref()
            .map(|path| -> Result<_, Error> {
                let mut file = BufWriter::new(
                    std::fs::File::create(path)
                        .map_err(|error| format!("--vio-tracks {path}: {error}"))?,
                );
                writeln!(
                    file,
                    "# stamp_ns camera track u v has_landmark own death \
                     [death rows: round_trip_px back_ok fwd_iters fwd_err]"
                )?;
                Ok(file)
            })
            .transpose()?,
    };
    let mut report = run_loop(source, &mut system, &mut outputs, args.pace_timestamps);
    let finished = finish(&system, outputs, &report);
    match report.error.take() {
        Some(error) => Err(error),
        None => finished,
    }
}

/// Feeds every pair of `source` to `system`; an error ends the loop into
/// the report. Unpaced, at most 30 pairs per second are processed, as in
/// the OrbSlam run; under `--pace-timestamps` each waits for its source time.
fn run_loop(
    source: &mut dyn FrameSource,
    system: &mut VioSystem,
    outputs: &mut VioOutputs,
    pace_timestamps: bool,
) -> VioReport {
    let target_dt = Duration::from_secs_f64(1.0 / 30.0);
    let mut last_pair_walltime = Instant::now();
    let mut pacer = pace_timestamps.then(TimestampPacer::default);
    let mut report = VioReport::default();
    loop {
        let item = match source.next_frame() {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(error) => {
                report.error = Some(error.into());
                break;
            }
        };
        if let Some(pacer) = pacer.as_mut() {
            std::thread::sleep(pacer.delay(item.timestamp_sec, Instant::now()));
            if !pacer.admit(item.timestamp_sec, Instant::now()) {
                // Its IMU still spans the gap to the next pair.
                system.process_imu(&item.imu_samples);
                report.frames_dropped_late += 1;
                continue;
            }
        } else {
            let elapsed = last_pair_walltime.elapsed();
            if elapsed < target_dt {
                std::thread::sleep(target_dt - elapsed);
            }
            last_pair_walltime = Instant::now();
        }
        if let Err(error) = step(item, system, outputs, &mut report) {
            report.error = Some(error);
            break;
        }
    }
    report
}

/// One pair: estimate it, print its status line and write its rows. An
/// input error other than a repeated stamp ends the run.
fn step(
    item: FrameItem,
    system: &mut VioSystem,
    outputs: &mut VioOutputs,
    report: &mut VioReport,
) -> Result<(), Error> {
    let FrameItem {
        idx,
        timestamp_sec,
        timestamp_ns,
        image,
        right_image,
        rig_images,
        imu_samples,
    } = item;
    system.process_imu(&imu_samples);
    let result = match (right_image, rig_images.as_slice()) {
        (Some(right), _) => system.process_stereo(timestamp_sec, &image, &right),
        (None, [other]) => system.process_rig(timestamp_sec, &[&image, other]),
        _ => return Err("pipeline Vio needs a stereo pair or a two-camera rig frame".into()),
    };
    let output = match result {
        Ok(output) => output,
        Err(VioError::Input(ProcessError::NonMonotonicTimestamp { .. })) => {
            report.repeated_stamps += 1;
            return Ok(());
        }
        Err(VioError::Input(error)) => return Err(error.into()),
        Err(VioError::Odometry(error)) => {
            report.errors += 1;
            eprintln!("[{idx:>5}] Vio no estimate: {error}");
            return Ok(());
        }
    };
    report.processed += 1;
    report.segments = output.segment + 1;
    eprintln!(
        "[{idx:>5}] Vio segment={} landmarks={:<5} rows={}/{} kf={}",
        output.segment,
        output.landmarks,
        output.rows[0],
        output.rows[1],
        u8::from(output.keyframe)
    );
    let timestamp_ns = timestamp_ns.unwrap_or_else(|| (timestamp_sec * 1e9).round() as i64);
    if let Some(writer) = outputs.trajectory.as_mut() {
        writer.segment(output.segment)?;
        writer.write(timestamp_ns, &output.pose_world_to_cam)?;
    }
    if let Some(writer) = outputs.states.as_mut() {
        writer.segment(output.segment)?;
        writer.write_with(
            timestamp_ns,
            &output.pose_world_to_cam,
            &state_columns(&output),
        )?;
    }
    if let Some(file) = outputs.tracks.as_mut() {
        write_tracks(file, timestamp_ns, system.tracks(), system.track_deaths())?;
    }
    Ok(())
}

fn finish(system: &VioSystem, outputs: VioOutputs, report: &VioReport) -> Result<(), Error> {
    eprintln!("[summary] vio_run processed={}", report.processed);
    if report.repeated_stamps > 0 {
        eprintln!(
            "[summary] input frames_skipped_stamp_not_advancing={}",
            report.repeated_stamps
        );
    }
    if report.frames_dropped_late > 0 {
        eprintln!(
            "[summary] pacing frames_dropped_late={}",
            report.frames_dropped_late
        );
    }
    eprintln!("{}", summary::format_vio(system.counters(), report.errors));
    eprintln!("[summary] vio segments={}", report.segments);
    for writer in [outputs.trajectory, outputs.states].into_iter().flatten() {
        eprintln!(
            "[summary] trajectory poses_written={} poses_non_finite={}",
            writer.written(),
            writer.non_finite()
        );
        writer.finish()?;
    }
    if let Some(mut file) = outputs.tracks {
        file.flush()?;
    }
    Ok(())
}

/// One `--vio-tracks` row per observation: `stamp_ns camera track u v
/// has_landmark own death`, `death` `-`; then one row per track the frame
/// dropped, at its last pixel, `death` the reason, followed by the failed
/// round trip `round_trip_px back_ok fwd_iters fwd_err` (`-` unless `fb`).
/// Output only; the estimator does not read it.
fn write_tracks(
    out: &mut impl Write,
    timestamp_ns: i64,
    tracks: impl Iterator<Item = TrackPoint>,
    deaths: impl Iterator<Item = (TrackPoint, TrackDeath)>,
) -> std::io::Result<()> {
    let rows = tracks
        .map(|t| (t, None))
        .chain(deaths.map(|(t, death)| (t, Some(death))));
    for (t, death) in rows {
        write!(
            out,
            "{timestamp_ns} {} {} {:.2} {:.2} {} {} {}",
            t.camera,
            t.track,
            t.pixel[0],
            t.pixel[1],
            u8::from(t.has_landmark),
            u8::from(t.own),
            death.map_or("-", TrackDeath::as_str)
        )?;
        match (death, death.and_then(TrackDeath::round_trip)) {
            (None, _) => writeln!(out)?,
            (Some(_), Some(r)) => writeln!(
                out,
                " {:.3} {} {} {:.2}",
                r.distance_px,
                u8::from(r.back_ok),
                r.forward_iterations,
                r.forward_error
            )?,
            (Some(_), None) => writeln!(out, " - - - -")?,
        }
    }
    Ok(())
}

/// The `--vio-states` columns after the pose: `vx vy vz bgx bgy bgz bax bay
/// baz landmarks obs_left obs_right rows_left rows_right keyframe segment
/// links`, velocity in the world frame (m/s), biases in rad/s and m/s².
fn state_columns(vio: &OdometryOutput) -> String {
    let (v, g, a) = (vio.velocity_world, vio.bias.gyro, vio.bias.accel);
    format!(
        " {:.6} {:.6} {:.6} {:.7} {:.7} {:.7} {:.6} {:.6} {:.6} {} {} {} {} {} {} {} {}",
        v.x,
        v.y,
        v.z,
        g.x,
        g.y,
        g.z,
        a.x,
        a.y,
        a.z,
        vio.landmarks,
        vio.observations[0],
        vio.observations[1],
        vio.rows[0],
        vio.rows[1],
        u8::from(vio.keyframe),
        vio.segment,
        vio.links
    )
}

/// The flags `pipeline` does not read are refused rather than ignored:
/// `--vio-states` under OrbSlam, the flags that read OrbSlam state under Vio.
pub fn refuse_pipeline_flags(args: &Args, pipeline: &PipelineDefinition) -> Result<(), String> {
    if pipeline.orb().is_some() {
        return match (&args.vio_states, &args.vio_tracks) {
            (Some(_), _) => Err("--vio-states needs pipeline: Vio(..)".into()),
            (_, Some(_)) => Err("--vio-tracks needs pipeline: Vio(..)".into()),
            (None, None) => Ok(()),
        };
    }
    #[cfg(feature = "viz")]
    let rerun = args.rerun_stream;
    #[cfg(not(feature = "viz"))]
    let rerun = false;
    let given = [
        ("--trajectory-smoothed", args.trajectory_smoothed.is_some()),
        (
            "--trajectory-exclude-coasted",
            args.trajectory_exclude_coasted,
        ),
        ("--session-out", args.session_out.is_some()),
        ("--rerun-stream", rerun),
        ("--debug", args.debug),
    ];
    match given.iter().find(|(_, set)| *set) {
        Some((flag, _)) => Err(format!(
            "pipeline Vio does not take {flag}; score --trajectory-out instead"
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use kornia_3d::camera::PinholeCamera;
    use kornia_3d::pose::Pose3d;
    use kornia_algebra::Vec3F64;
    use kornia_image::{Image, ImageSize};
    use kornia_sensors::imu::{ImuBias, ImuMeasurement};
    use kornia_slam::odometry::VioPipeline;
    use kornia_slam::{CameraSelection, SensorSelection};

    use super::*;
    use crate::source::SourceError;

    const SIZE: ImageSize = ImageSize {
        width: 376,
        height: 240,
    };

    fn rig() -> SensorRig {
        let camera = PinholeCamera {
            fx: 435.0,
            fy: 435.0,
            cx: 188.0,
            cy: 120.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        SensorRig::rectified_stereo(camera, SIZE, 0.11).with_imu(Pose3d::IDENTITY)
    }

    fn system() -> VioSystem {
        let config = SystemConfig {
            sensors: SensorSelection {
                cameras: CameraSelection::Stereo,
                imu: true,
            },
            pipeline: PipelineDefinition::Vio(VioPipeline::default()),
            ..SystemConfig::default()
        };
        VioSystem::build(config, rig()).unwrap()
    }

    /// A still pair at `t` with gravity samples every 5 ms over `imu` (s).
    fn pair(idx: usize, t: f64, imu: std::ops::Range<f64>) -> FrameItem {
        let black = Image::from_size_val(SIZE, 0u8).unwrap();
        let n = ((imu.end - imu.start) / 0.005).round() as usize;
        let imu_samples = (1..=n)
            .map(|k| ImuMeasurement {
                timestamp: imu.start + k as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect();
        FrameItem {
            idx,
            timestamp_sec: t,
            timestamp_ns: None,
            image: black.clone(),
            right_image: Some(black),
            rig_images: Vec::new(),
            imu_samples,
        }
    }

    struct Stream(VecDeque<Result<FrameItem, SourceError>>);

    impl FrameSource for Stream {
        fn rig(&self) -> SensorRig {
            rig()
        }

        fn n_frames_hint(&self) -> Option<usize> {
            None
        }

        fn next_frame(&mut self) -> Result<Option<FrameItem>, SourceError> {
            self.0.pop_front().transpose()
        }
    }

    fn temp_file(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vio-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("t.tum")
    }

    /// The third pair has no IMU interval, so the window restarts and the
    /// trajectory marks the new segment before its row.
    #[test]
    fn a_restart_in_the_stream_writes_a_segment_line() {
        let path = temp_file("segment");
        let mut stream = Stream(VecDeque::from([
            Ok(pair(0, 1.0, 0.9..1.0)),
            Ok(pair(1, 1.05, 1.0..1.05)),
            Ok(pair(2, 1.10, 1.10..1.10)),
        ]));
        let mut system = system();
        let mut outputs = VioOutputs {
            trajectory: Some(TrajectoryWriter::create(&path, None).unwrap()),
            states: None,
            tracks: None,
        };
        let report = run_loop(&mut stream, &mut system, &mut outputs, false);
        outputs.trajectory.take().unwrap().finish().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert!(report.error.is_none());
        assert_eq!(report.processed, 3, "{text}");
        assert_eq!(report.segments, 2, "{text}");
        let firsts: Vec<&str> = text.lines().map(|l| l.split(' ').next().unwrap()).collect();
        assert_eq!(
            firsts,
            ["1000000000", "1050000000", "#", "1100000000"],
            "{text}"
        );
        assert!(text.contains("# segment 1\n"), "{text}");
    }

    /// A source error ends the loop into the report, so the caller still
    /// prints the summary and flushes the writers before returning it.
    #[test]
    fn a_source_error_mid_run_ends_into_the_report() {
        let mut stream = Stream(VecDeque::from([
            Ok(pair(0, 1.0, 0.9..1.0)),
            Err(SourceError::other("disk gone")),
            Ok(pair(1, 1.05, 1.0..1.05)),
        ]));
        let mut outputs = VioOutputs {
            trajectory: None,
            states: None,
            tracks: None,
        };
        let report = run_loop(&mut stream, &mut system(), &mut outputs, false);
        assert_eq!(report.processed, 1);
        assert!(report.error.unwrap().to_string().contains("disk gone"));
    }

    #[test]
    fn the_state_columns_end_with_the_segment_and_links() {
        let output = OdometryOutput {
            timestamp_sec: 1.0,
            pose_world_to_cam: Pose3d::IDENTITY,
            velocity_world: Vec3F64::new(1.0, 0.0, 0.0),
            bias: ImuBias::default(),
            keyframe: true,
            optimized: true,
            segment: 2,
            landmarks: 40,
            observations: [50, 30],
            rows: [80, 60],
            links: 25,
        };
        assert_eq!(
            state_columns(&output),
            " 1.000000 0.000000 0.000000 0.0000000 0.0000000 0.0000000 \
             0.000000 0.000000 0.000000 40 50 30 80 60 1 2 25"
        );
    }

    #[test]
    fn the_track_rows_carry_the_stamp_and_both_flags() {
        let points = [
            TrackPoint {
                track: 7,
                camera: 0,
                pixel: [10.0, 20.25],
                own: true,
                has_landmark: true,
            },
            TrackPoint {
                track: 7,
                camera: 1,
                pixel: [3.5, 4.0],
                own: false,
                has_landmark: false,
            },
        ];
        let mut out = Vec::new();
        let round_trip = kornia_slam::odometry::RoundTrip {
            distance_px: 0.7341,
            back_ok: true,
            forward_iterations: 5,
            forward_error: 3.254,
        };
        let deaths = [
            (points[0], TrackDeath::ForwardBackward(round_trip)),
            (points[1], TrackDeath::RowGate),
        ];
        write_tracks(
            &mut out,
            1_050_000_000,
            points.into_iter(),
            deaths.into_iter(),
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "1050000000 0 7 10.00 20.25 1 1 -\n1050000000 1 7 3.50 4.00 0 0 -\n\
             1050000000 0 7 10.00 20.25 1 1 fb 0.734 1 5 3.25\n\
             1050000000 1 7 3.50 4.00 0 0 row_gate - - - -\n"
        );
    }
}
