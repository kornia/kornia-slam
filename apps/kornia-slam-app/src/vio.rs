//! The `pipeline: Vio(..)` run: the source's stereo pairs, and its IMU when
//! selected, through [`VioSystem`], its poses to `--trajectory-out` and
//! `--vio-states`.

use std::time::{Duration, Instant};

use kornia_algebra::Vec3F64;
use kornia_sensors::SensorRig;
use kornia_slam::odometry::{OdometryOutput, VioError, VioSystem, WindowStart};
use kornia_slam::{ProcessError, SystemConfig};

use crate::pace::TimestampPacer;
use crate::source::{FrameItem, FrameSource};
use crate::summary;
use crate::trajectory::TrajectoryWriter;

type Error = Box<dyn std::error::Error>;

/// Where a Vio run's estimates go.
struct VioOutputs {
    /// `--trajectory-out`: the body pose of every estimated frame, the left
    /// camera's without an IMU.
    trajectory: Option<TrajectoryWriter>,
    /// `--vio-states`: the same rows, each followed by [`state_columns`].
    states: Option<TrajectoryWriter>,
}

#[derive(Default)]
struct VioReport {
    processed: usize,
    /// Pairs the estimator saw and gave no estimate for.
    errors: usize,
    repeated_stamps: usize,
    frames_dropped_late: usize,
    /// Wall time of each pair handed to the system, ms: frame-time
    /// percentiles need more than a mean.
    frame_ms: Vec<f64>,
    /// Under `--pace-timestamps`: how far each pose lies behind its pair's
    /// arrival time, ms (output instant minus scheduled arrival). Pairs that
    /// give no pose add no sample.
    latency_ms: Vec<f64>,
    /// Segments with an estimate: one more than the last segment number.
    segments: u32,
    /// An error that ended the loop; returned after the summary and flush.
    error: Option<Error>,
}

/// Runs the Vio pipeline over `source` and prints its `[summary]` lines.
/// Status lines go to stderr; the flags that read OrbSlam state were refused
/// by the binary before any output was opened.
///
/// `trajectory_out` takes the pose of every estimated frame (the body, or the
/// left camera without an IMU) and `vio_states` the same rows with the state
/// appended; `pace_timestamps` processes each frame no earlier than its source
/// timestamp.
///
/// # Errors
///
/// The system cannot be built, an output cannot be written, or the source or
/// the estimator fails mid-run.
pub fn run(
    system: SystemConfig,
    rig: SensorRig,
    source: &mut dyn FrameSource,
    trajectory_out: Option<&str>,
    vio_states: Option<&str>,
    pace_timestamps: bool,
) -> Result<(), Error> {
    let mut system = VioSystem::build(system, rig).map_err(|e| e.to_string())?;
    let camera_to_body = system.rig().camera_to_body();
    let open = |flag: &str, path: &str| {
        TrajectoryWriter::create(std::path::Path::new(path), camera_to_body)
            .map_err(|error| format!("{flag} {path}: {error}"))
    };
    let mut outputs = VioOutputs {
        trajectory: trajectory_out
            .map(|path| open("--trajectory-out", path))
            .transpose()?,
        states: vio_states
            .map(|path| open("--vio-states", path))
            .transpose()?,
    };
    let mut report = run_loop(source, &mut system, &mut outputs, pace_timestamps);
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
        let timestamp_sec = item.timestamp_sec;
        let processed = report.processed;
        let begin = Instant::now();
        let stepped = step(item, system, outputs, &mut report);
        let end = Instant::now();
        report.frame_ms.push(ms(end - begin));
        // Output latency counts only pairs that produced a pose.
        if let Some(pacer) = pacer.as_ref().filter(|_| report.processed > processed) {
            report
                .latency_ms
                .push(ms(pacer.lateness(timestamp_sec, end)));
        }
        if let Err(error) = stepped {
            report.error = Some(error);
            break;
        }
    }
    report
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// `p50=.. p99=.. max=..` of `values` under `name` (nearest rank), with
/// keys unique across the `[summary]` lines, which score.py merges.
fn percentiles(name: &str, values: &[f64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = |q: f64| {
        let n = sorted.len();
        if n == 0 {
            return 0.0;
        }
        sorted[((q * n as f64).ceil() as usize).clamp(1, n) - 1]
    };
    format!(
        "{name}_p50={:.1} {name}_p99={:.1} {name}_max={:.1}",
        rank(0.50),
        rank(0.99),
        rank(1.0)
    )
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
        imu_samples,
        ..
    } = item;
    system.process_imu(&imu_samples);
    let Some(right) = right_image else {
        return Err("pipeline Vio needs a rectified stereo pair from the source".into());
    };
    let output = match system.process_stereo(timestamp_sec, &image, &right) {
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
    if report.segments != output.segment + 1 {
        report.segments = output.segment + 1;
        match system.counters().last_start {
            Some(WindowStart::Inertial { velocity_sigma }) => eprintln!(
                "[{idx:>5}] Vio window started again from the solved state, velocity uncertainty {velocity_sigma:.3} m/s"
            ),
            Some(WindowStart::Confirmed) => {
                eprintln!("[{idx:>5}] Vio window started at rest, confirmed by the first frames");
            }
            Some(WindowStart::Rest(reason)) => {
                eprintln!("[{idx:>5}] Vio window started at rest, unchecked: {reason}");
            }
            _ => {}
        }
    }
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
    eprintln!(
        "[summary] vio_frame {}",
        percentiles("frame_ms", &report.frame_ms)
    );
    if !report.latency_ms.is_empty() {
        eprintln!(
            "[summary] pacing_latency {} late_frames={}",
            percentiles("latency_ms", &report.latency_ms),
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
    Ok(())
}

/// The `--vio-states` columns after the pose: `vx vy vz bgx bgy bgz bax bay
/// baz landmarks obs_left obs_right rows_left rows_right keyframe segment`,
/// velocity in the world frame (m/s), biases in rad/s and m/s²; velocity and
/// biases are NaN without an IMU.
fn state_columns(vio: &OdometryOutput) -> String {
    let unknown = Vec3F64::new(f64::NAN, f64::NAN, f64::NAN);
    let v = vio.velocity_world.unwrap_or(unknown);
    let (g, a) = vio.bias.map_or((unknown, unknown), |b| (b.gyro, b.accel));
    format!(
        " {:.6} {:.6} {:.6} {:.7} {:.7} {:.7} {:.6} {:.6} {:.6} {} {} {} {} {} {} {}",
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
        vio.segment
    )
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use kornia_3d::camera::PinholeCamera;
    use kornia_3d::pose::Pose3d;
    use kornia_image::{Image, ImageSize};
    use kornia_sensors::imu::{ImuBias, ImuMeasurement};
    use kornia_slam::odometry::{VioInitialization, VioPipeline};
    use kornia_slam::system::PipelineDefinition;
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

    fn system(initialization: VioInitialization) -> VioSystem {
        let config = SystemConfig {
            sensors: SensorSelection {
                cameras: CameraSelection::Stereo,
                imu: true,
            },
            pipeline: PipelineDefinition::Vio(VioPipeline {
                initialization,
                ..VioPipeline::default()
            }),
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

    /// Nearest rank: p50 of 1..=100 is 50, p99 is 99; empty prints zeros.
    #[test]
    fn percentiles_take_the_nearest_rank() {
        let values: Vec<f64> = (1..=100).rev().map(f64::from).collect();
        assert_eq!(
            percentiles("x", &values),
            "x_p50=50.0 x_p99=99.0 x_max=100.0"
        );
        assert_eq!(percentiles("x", &[]), "x_p50=0.0 x_p99=0.0 x_max=0.0");
    }

    /// The third pair comes after a long hole in the IMU and its images show
    /// nothing, so the window restarts and the trajectory marks the new segment
    /// before its row.
    #[test]
    fn a_restart_in_the_stream_writes_a_segment_line() {
        let path = temp_file("segment");
        let mut stream = Stream(VecDeque::from([
            Ok(pair(0, 1.0, 0.9..1.0)),
            Ok(pair(1, 1.05, 1.0..1.05)),
            Ok(pair(2, 1.70, 1.60..1.70)),
        ]));
        let mut system = system(VioInitialization::Rest);
        let mut outputs = VioOutputs {
            trajectory: Some(TrajectoryWriter::create(&path, None).unwrap()),
            states: None,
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
            ["1000000000", "1050000000", "#", "1700000000"],
            "{text}"
        );
        assert!(text.contains("# segment 1\n"), "{text}");
    }

    /// `Inertial` writes no row for the pairs it waits for. Black images give
    /// no state, so the 30th starts the window at rest.
    #[test]
    fn an_inertial_start_gives_its_first_row_after_the_wait() {
        let path = temp_file("inertial");
        let mut stream = Stream(
            (0..31)
                .map(|k| (k, 1.0 + 0.05 * k as f64))
                .map(|(k, t)| Ok(pair(k, t, t - 0.05..t)))
                .collect(),
        );
        let mut system = system(VioInitialization::Inertial);
        let mut outputs = VioOutputs {
            trajectory: Some(TrajectoryWriter::create(&path, None).unwrap()),
            states: None,
        };
        let report = run_loop(&mut stream, &mut system, &mut outputs, false);
        outputs.trajectory.take().unwrap().finish().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert!(report.error.is_none());
        assert_eq!((report.processed, report.segments), (2, 1), "{text}");
        let firsts: Vec<&str> = text.lines().map(|l| l.split(' ').next().unwrap()).collect();
        assert_eq!(firsts, ["2450000000", "2500000000"], "{text}");
        assert_eq!(system.counters().inertial_fallbacks, 1);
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
        };
        let report = run_loop(
            &mut stream,
            &mut system(VioInitialization::Rest),
            &mut outputs,
            false,
        );
        assert_eq!(report.processed, 1);
        assert!(report.error.unwrap().to_string().contains("disk gone"));
    }

    #[test]
    fn the_state_columns_end_with_the_segment() {
        let output = OdometryOutput {
            timestamp_sec: 1.0,
            pose_world_to_cam: Pose3d::IDENTITY,
            velocity_world: Some(Vec3F64::new(1.0, 0.0, 0.0)),
            bias: Some(ImuBias::default()),
            keyframe: true,
            optimized: true,
            segment: 2,
            landmarks: 40,
            observations: [50, 30],
            rows: [80, 60],
        };
        assert_eq!(
            state_columns(&output),
            " 1.000000 0.000000 0.000000 0.0000000 0.0000000 0.0000000 \
             0.000000 0.000000 0.000000 40 50 30 80 60 1 2"
        );
        let without_imu = OdometryOutput {
            velocity_world: None,
            bias: None,
            ..output
        };
        assert_eq!(
            state_columns(&without_imu),
            format!("{} 40 50 30 80 60 1 2", " NaN".repeat(9))
        );
    }
}
