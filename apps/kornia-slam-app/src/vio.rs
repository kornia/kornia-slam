//! The `pipeline: Vio(..)` run: the source's stereo pairs and IMU through
//! [`VioSystem`], its poses to `--trajectory-out` and `--vio-states`.

use std::time::Instant;

use kornia_sensors::SensorRig;
use kornia_slam::odometry::{OdometryOutput, VioError, VioSystem};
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
    };
    let mut pacer = args.pace_timestamps.then(TimestampPacer::default);
    let mut report = VioReport::default();
    while let Some(item) = source.next_frame()? {
        if let Some(pacer) = pacer.as_mut() {
            std::thread::sleep(pacer.delay(item.timestamp_sec, Instant::now()));
            if !pacer.admit(item.timestamp_sec, Instant::now()) {
                // Its IMU still spans the gap to the next pair.
                system.process_imu(&item.imu_samples);
                report.frames_dropped_late += 1;
                continue;
            }
        }
        step(item, &mut system, &mut outputs, &mut report)?;
    }
    finish(&system, outputs, &report)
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
    Ok(())
}

/// The `--vio-states` columns after the pose: `vx vy vz bgx bgy bgz bax bay
/// baz landmarks obs_left obs_right rows_left rows_right keyframe segment`,
/// velocity in the world frame (m/s), biases in rad/s and m/s².
fn state_columns(vio: &OdometryOutput) -> String {
    let (v, g, a) = (vio.velocity_world, vio.bias.gyro, vio.bias.accel);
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

/// The flags `pipeline` does not read are refused rather than ignored:
/// `--vio-states` under OrbSlam, the flags that read OrbSlam state under Vio.
pub fn refuse_pipeline_flags(args: &Args, pipeline: &PipelineDefinition) -> Result<(), String> {
    if pipeline.orb().is_some() {
        return match args.vio_states {
            Some(_) => Err("--vio-states needs pipeline: Vio(..)".into()),
            None => Ok(()),
        };
    }
    #[cfg(feature = "viz")]
    let rerun = args.rerun_stream;
    #[cfg(not(feature = "viz"))]
    let rerun = false;
    let given = [
        ("--evaluate", args.evaluate),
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
    use kornia_3d::pose::Pose3d;
    use kornia_algebra::Vec3F64;
    use kornia_sensors::imu::ImuBias;

    use super::*;

    #[test]
    fn the_state_columns_end_with_the_segment() {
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
        };
        assert_eq!(
            state_columns(&output),
            " 1.000000 0.000000 0.000000 0.0000000 0.0000000 0.0000000 \
             0.000000 0.000000 0.000000 40 50 30 80 60 1 2"
        );
    }
}
