//! The online run: the per-frame loop over a source, then the shutdown
//! summary, session write and evaluation.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_slam::system::SkipKind;
use kornia_slam::trajectory::KeyframeAnchoredTrajectory;
use kornia_slam::{LoopClosureEvent, ProcessError, SlamSystem, TrackingResult, TrackingStatus};

use crate::datasets::euroc::GroundTruthPose;
use crate::evaluation::{self, associate_gt};
use crate::pace::TimestampPacer;
use crate::source::{FrameItem, FrameSource};
use crate::trajectory::{TrajectoryWriter, is_finite_pose, world_from_frame};
use crate::utils::trajectory_point_from_pose;
use crate::{session, summary, tui};

#[cfg(feature = "viz")]
use crate::utils::{
    log_camera_to_rerun, log_frame_to_rerun, log_map_points_to_rerun, log_trajectory_to_rerun,
};

type Error = Box<dyn std::error::Error>;

/// Where a run's per-frame output goes.
pub struct RunOutputs {
    /// The terminal UI; `None` streams status lines to stderr.
    pub tui: Option<(tui::Tui, tui::TuiApp, tui::StderrGuard)>,
    #[cfg(feature = "viz")]
    pub rerun: Option<Rerun>,
    session: Option<session::SessionRecorder>,
    session_path: String,
    /// `--evaluate`: the estimates paired with ground truth so far.
    evaluation: Option<Evaluation>,
    n_frames_hint: Option<usize>,
    trajectory: Vec<[f32; 3]>,
    scored: ScoredOutputs,
}

/// Where the scored frames go: `--trajectory-out`, `--trajectory-smoothed`
/// and `--evaluate` all see the same frames, as body poses.
#[derive(Default)]
pub struct ScoredOutputs {
    /// Whether the trusted inertial coasts and re-seed frames are scored;
    /// off under `--trajectory-exclude-coasted`.
    pub include_coasted: bool,
    /// `T_BC`; `None` without an IMU, when the camera pose is scored.
    pub camera_to_body: Option<Pose3d>,
    pub writer: Option<TrajectoryWriter>,
    /// `--trajectory-smoothed`: the frames, and the file they go to at
    /// shutdown, opened before the run.
    pub smoothed: Option<(KeyframeAnchoredTrajectory, TrajectoryWriter)>,
}

impl RunOutputs {
    /// Feeds one scored frame to the trajectory writers and the evaluation.
    fn score(
        &mut self,
        system: &SlamSystem,
        timestamp_sec: f64,
        timestamp_ns: i64,
        pose_world_to_cam: &Pose3d,
    ) -> std::io::Result<()> {
        let scored = &mut self.scored;
        if let Some(writer) = scored.writer.as_mut() {
            writer.write(timestamp_ns, pose_world_to_cam)?;
        }
        if let Some(evaluation) = self.evaluation.as_mut() {
            let body_to_camera = scored.camera_to_body.map(|t_bc| t_bc.inverse());
            let body = world_from_frame(pose_world_to_cam, body_to_camera.as_ref());
            evaluation.push(timestamp_sec, &body);
        }
        if let Some((smoothed, _)) = scored.smoothed.as_mut()
            && is_finite_pose(pose_world_to_cam)
        {
            let reference = system.current_keyframe_idx();
            let ids: Vec<usize> = reference
                .into_iter()
                .chain(smoothed.last_reference())
                .collect();
            let poses = system.keyframe_poses_of(&ids);
            smoothed.record(timestamp_ns, pose_world_to_cam, reference, &poses);
        }
        Ok(())
    }
}

/// Whether a frame is scored: every tracked frame, plus the trusted inertial
/// coasts and the re-seed frames carried on the IMU when coasted frames are
/// included. A bootstrap skip holds the pose from before the loss and a
/// visual or runaway coast has no metric motion, so neither is ever scored.
pub fn writes_scored_pose(
    status: TrackingStatus,
    skip: Option<SkipKind>,
    include_coasted: bool,
) -> bool {
    status != TrackingStatus::Skipped
        || (include_coasted
            && matches!(
                skip,
                Some(SkipKind::Coasting {
                    inertial: true,
                    trusted: true
                }) | Some(SkipKind::Reseeding)
            ))
}

/// `--rerun-stream`: the viewer and the camera it draws.
#[cfg(feature = "viz")]
pub struct Rerun {
    pub stream: rerun::RecordingStream,
    pub camera: kornia_3d::camera::PinholeCamera,
}

impl RunOutputs {
    pub fn new(
        tui: Option<(tui::Tui, tui::TuiApp, tui::StderrGuard)>,
        session: Option<session::SessionRecorder>,
        session_path: String,
        evaluation: Option<Evaluation>,
        n_frames_hint: Option<usize>,
        scored: ScoredOutputs,
    ) -> Self {
        Self {
            tui,
            #[cfg(feature = "viz")]
            rerun: None,
            session,
            session_path,
            evaluation,
            n_frames_hint,
            trajectory: Vec::new(),
            scored,
        }
    }
}

/// Each estimate paired with the nearest ground-truth pose.
pub struct Evaluation {
    ground_truth: Vec<GroundTruthPose>,
    out_dir: PathBuf,
    est_positions: Vec<Vec3F64>,
    gt_positions: Vec<Vec3F64>,
}

impl Evaluation {
    pub fn new(ground_truth: Vec<GroundTruthPose>, out_dir: PathBuf) -> Self {
        Self {
            ground_truth,
            out_dir,
            est_positions: Vec::new(),
            gt_positions: Vec::new(),
        }
    }

    /// Pairs the body pose `T_wb` at `timestamp_sec` with the nearest
    /// ground-truth pose; a diverged pose is left out.
    fn push(&mut self, timestamp_sec: f64, world_from_body: &Pose3d) {
        if !is_finite_pose(world_from_body) {
            return;
        }
        if let Some(gt) = associate_gt(timestamp_sec, &self.ground_truth) {
            let gt_position = Vec3F64::new(gt.tx, gt.ty, gt.tz);
            self.est_positions.push(world_from_body.translation);
            self.gt_positions.push(gt_position);
        }
    }
}

/// How the loop ended.
#[derive(Default)]
pub struct RunReport {
    pub processed: usize,
    pub repeated_stamps: usize,
    /// `--pace-timestamps`: what the pacer saw; `None` unpaced.
    pub pacing: Option<PacingReport>,
    /// An error that ended the loop: with a recording, the session so far is
    /// still written before it is returned.
    pub error: Option<Error>,
}

/// `--pace-timestamps`: frames refused for lateness, and the time spent
/// reading frames, which the per-frame `ms` leaves out.
#[derive(Default)]
pub struct PacingReport {
    pub frames_dropped_late: usize,
    pub source: Duration,
    pub source_max: Duration,
}

enum Next {
    Continue,
    Stop,
}

/// Feeds every frame of `source` to `system`. An error the terminal UI
/// raises returns at once; any other ends the loop into the report.
/// Unpaced, at most 30 frames per second are processed; under
/// `--pace-timestamps` each frame waits for its source time instead.
pub fn run_loop(
    source: &mut dyn FrameSource,
    system: &mut SlamSystem,
    outputs: &mut RunOutputs,
    pace_timestamps: bool,
) -> Result<RunReport, Error> {
    let target_dt = Duration::from_secs_f64(1.0 / 30.0);
    let mut last_frame_walltime = Instant::now();
    let mut pacer = pace_timestamps.then(TimestampPacer::default);
    let mut report = RunReport {
        pacing: pace_timestamps.then(PacingReport::default),
        ..Default::default()
    };
    loop {
        let read_start = Instant::now();
        let next = source.next_frame();
        if let Some(pacing) = report.pacing.as_mut() {
            let read = read_start.elapsed();
            pacing.source += read;
            pacing.source_max = pacing.source_max.max(read);
        }
        let item = match next {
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
                drop_late(item, system, outputs, &mut report);
                // Frames can stay late for long, and Quit must still be read.
                if let Next::Stop = poll_tui(system, outputs)? {
                    break;
                }
                continue;
            }
        } else {
            let now = Instant::now();
            let elapsed = now.duration_since(last_frame_walltime);

            if elapsed < target_dt {
                std::thread::sleep(target_dt - elapsed);
            }

            last_frame_walltime = Instant::now();
        }
        if let Next::Stop = step(item, system, outputs, &mut report)? {
            break;
        }
    }
    Ok(report)
}

/// A frame the pacer refused: its image is never tracked, but its IMU
/// samples still reach the system and the recording, so the next frame's
/// preintegration spans the gap.
fn drop_late(
    item: FrameItem,
    system: &mut SlamSystem,
    outputs: &mut RunOutputs,
    report: &mut RunReport,
) {
    system.process_imu(&item.imu_samples);
    if let Some(recorder) = outputs.session.as_mut() {
        recorder.record(&item.imu_samples);
    }
    if let Some(pacing) = report.pacing.as_mut() {
        pacing.frames_dropped_late += 1;
    }
}

/// One frame: track it, print its status line, and feed the outputs.
fn step(
    item: FrameItem,
    system: &mut SlamSystem,
    outputs: &mut RunOutputs,
    report: &mut RunReport,
) -> Result<Next, Error> {
    let FrameItem {
        idx,
        timestamp_sec,
        timestamp_ns,
        image,
        right_image,
        rig_images,
        imu_samples,
    } = item;
    #[cfg(feature = "viz")]
    if let Some(rec) = outputs.rerun.as_ref().map(|r| &r.stream) {
        rec.set_time_sequence("frame", idx as i64);
        rec.set_duration_secs("timestamp", timestamp_sec);
    }

    system.process_imu(&imu_samples);
    if let Some(recorder) = outputs.session.as_mut() {
        recorder.record(&imu_samples);
        recorder.note_frame(timestamp_sec, timestamp_ns);
    }
    let tracked = match right_image.as_ref() {
        Some(right) => system.process_stereo(timestamp_sec, &image, right),
        None if !rig_images.is_empty() => {
            let images: Vec<&kornia_image::Image<u8, 1>> =
                std::iter::once(&image).chain(&rig_images).collect();
            system.process_rig(timestamp_sec, &images)
        }
        None => system.process_image(timestamp_sec, &image),
    };
    let result = match skip_repeated_stamp(tracked, idx, &mut report.repeated_stamps) {
        Ok(Some(result)) => result,
        Ok(None) => return Ok(Next::Continue),
        Err(error) => {
            report.error = Some(error.into());
            return Ok(Next::Stop);
        }
    };
    let frame_ms = system.tracking_duration().as_secs_f64() * 1000.0;
    let frontend_ms = system.frontend_observation().duration.as_secs_f64() * 1000.0;
    #[cfg(feature = "viz")]
    if let Some(rec) = outputs.rerun.as_ref().map(|r| &r.stream) {
        log_frame_to_rerun(rec, &image, &system.frontend_observation().keypoints_xy);
    }
    let keyframe_idx = system.current_keyframe_idx().unwrap_or(idx);
    let map_point_count = system.num_active_map_points();
    let debug_msgs = system.drain_debug_messages();
    report.processed += 1;

    print_loop_closure_events(system.drain_loop_closure_events());

    if outputs.tui.is_none() {
        for line in &debug_msgs {
            eprintln!("{line}");
        }
        let status_line = format!(
            "[{idx:>5}] {:?}  kf={:<4} pts={:<5} {frame_ms:>6.1}ms fe={frontend_ms:.1}ms",
            result.status, keyframe_idx, map_point_count,
        );
        eprintln!("{status_line}");
    }

    let traj_pt = trajectory_point_from_pose(&result.pose_world_to_cam);
    outputs.trajectory.push(traj_pt);

    if let Next::Stop = score_frame(
        system,
        outputs,
        &result,
        timestamp_sec,
        timestamp_ns,
        report,
    ) {
        return Ok(Next::Stop);
    }
    #[cfg(feature = "viz")]
    if let Some(viewer) = outputs.rerun.as_ref() {
        let rec = &viewer.stream;
        log_trajectory_to_rerun(rec, &outputs.trajectory);
        log_camera_to_rerun(rec, &result.pose_world_to_cam, &viewer.camera, image.size());
        system.with_map_points(|map_points| log_map_points_to_rerun(rec, map_points));
    }

    let frame = TuiFrame {
        idx,
        frame_ms,
        keyframe_idx,
        map_point_count,
        debug_msgs,
    };
    update_tui(system, outputs, report.processed, &result, frame)
}

/// Feeds a scored frame to the outputs. A write error ends the loop into the
/// report, so the session is still written and the terminal restored.
fn score_frame(
    system: &SlamSystem,
    outputs: &mut RunOutputs,
    result: &TrackingResult,
    timestamp_sec: f64,
    timestamp_ns: Option<i64>,
    report: &mut RunReport,
) -> Next {
    if !writes_scored_pose(result.status, result.skip, outputs.scored.include_coasted) {
        return Next::Continue;
    }
    // Live sources have no integer stamp of their own.
    let timestamp_ns = timestamp_ns.unwrap_or_else(|| (timestamp_sec * 1e9).round() as i64);
    let scored = outputs.score(
        system,
        timestamp_sec,
        timestamp_ns,
        &result.pose_world_to_cam,
    );
    if let Err(error) = scored {
        report.error = Some(error.into());
        return Next::Stop;
    }
    Next::Continue
}

/// What the terminal UI shows of one frame.
struct TuiFrame {
    idx: usize,
    frame_ms: f64,
    keyframe_idx: usize,
    map_point_count: usize,
    debug_msgs: Vec<String>,
}

fn update_tui(
    system: &mut SlamSystem,
    outputs: &mut RunOutputs,
    processed: usize,
    result: &TrackingResult,
    frame: TuiFrame,
) -> Result<Next, Error> {
    let Some((term, app, _guard)) = outputs.tui.as_mut() else {
        return Ok(Next::Continue);
    };
    for line in frame.debug_msgs {
        app.push_debug_line(line);
    }
    app.frame_idx = frame.idx;
    app.n_frames = outputs.n_frames_hint.unwrap_or(processed);
    app.frame_ms = frame.frame_ms;
    app.status = match result.status {
        kornia_slam::TrackingStatus::Tracked => tui::TuiStatus::Tracked,
        kornia_slam::TrackingStatus::KeyframeAccepted => tui::TuiStatus::KeyframeAccepted,
        kornia_slam::TrackingStatus::Skipped => tui::TuiStatus::Skipped,
    };
    app.kf_idx = frame.keyframe_idx;
    app.n_active_mp = frame.map_point_count;
    let n_so_far = processed as f64;
    app.mean_ms = app.mean_ms + (frame.frame_ms - app.mean_ms) / n_so_far;
    app.update_pose(&result.pose_world_to_cam);
    app.draw(term)?;
    poll_tui(system, outputs)
}

/// Reads one terminal UI action; `Stop` on Quit. Nothing without a UI.
fn poll_tui(system: &mut SlamSystem, outputs: &mut RunOutputs) -> Result<Next, Error> {
    let Some((_, app, _)) = outputs.tui.as_mut() else {
        return Ok(Next::Continue);
    };
    match tui::poll_action()? {
        tui::TuiAction::Quit => return Ok(Next::Stop),
        tui::TuiAction::ToggleDebug => {
            app.debug_enabled = !app.debug_enabled;
            system.set_debug(app.debug_enabled);
        }
        tui::TuiAction::None => {}
    }
    Ok(Next::Continue)
}

/// After the loop: the run's error, or the final map, the summary lines, the
/// session write and the evaluation.
pub fn finish(
    report: RunReport,
    system: &mut SlamSystem,
    mut outputs: RunOutputs,
    klt_first: bool,
) -> Result<(), Error> {
    let session_path = outputs.session_path.as_str();
    if let Some(error) = report.error {
        // Without a recording the error returns as it always did.
        if let Some(recorder) = outputs.session {
            if let Some((mut term, _, _guard)) = outputs.tui.take() {
                restore_or_report(&mut term);
            }
            return Err(end_run_early(error, recorder, system, session_path));
        }
        return Err(error);
    }

    // Restore terminal before printing the final summary.
    if let Some((mut term, _, _guard)) = outputs.tui.take() {
        restore_or_report(&mut term);
    }
    system.finish();
    print_loop_closure_events(system.drain_loop_closure_events());
    // A failed write must not cost the run its summary and evaluation: it is
    // reported here and fails the run after them.
    let session_failed = outputs
        .session
        .and_then(|recorder| write_session(recorder, system, session_path));

    print_final_map(system);
    if report.repeated_stamps > 0 {
        eprintln!(
            "[summary] input frames_skipped_stamp_not_advancing={}",
            report.repeated_stamps
        );
    }
    summary::print_counters(system, klt_first);
    if let Some(pacing) = &report.pacing {
        eprintln!("{}", summary::pacing(pacing));
    }
    // Like the session write, a failed trajectory write must not cost the run
    // its evaluation: the first error returns after both.
    let trajectories = finish_trajectories(outputs.scored, system);
    let evaluated = outputs.evaluation.map_or(Ok(()), |evaluation| {
        evaluation::report(
            &evaluation.est_positions,
            &evaluation.gt_positions,
            &evaluation.out_dir,
        )
    });
    trajectories?;
    evaluated?;
    if let Some(error) = session_failed {
        return Err(error.into());
    }
    Ok(())
}

/// Flushes `--trajectory-out` and writes `--trajectory-smoothed` at the
/// keyframes' final poses, each with its `[summary]` line.
fn finish_trajectories(scored: ScoredOutputs, system: &SlamSystem) -> std::io::Result<()> {
    if let Some(writer) = scored.writer {
        eprintln!(
            "[summary] trajectory poses_written={} poses_non_finite={}",
            writer.written(),
            writer.non_finite()
        );
        writer.finish()?;
    }
    if let Some((smoothed, mut writer)) = scored.smoothed {
        // One snapshot, so every frame is read against the same map.
        let (poses, unanchored) = smoothed.final_poses(&system.keyframe_poses());
        for (timestamp_ns, pose_world_to_cam) in &poses {
            writer.write(*timestamp_ns, pose_world_to_cam)?;
        }
        eprintln!(
            "[summary] trajectory_smoothed smoothed_frames={} smoothed_unanchored={unanchored} \
             smoothed_unreferenced={} smoothed_non_finite={}",
            poses.len(),
            smoothed.unreferenced(),
            writer.non_finite()
        );
        writer.finish()?;
    }
    Ok(())
}

fn print_final_map(system: &SlamSystem) {
    let (total_pts, active_pts, obs_total, obs_max) = system.with_map_points(|map_points| {
        let mut active_pts: usize = 0;
        let mut obs_total: usize = 0;
        let mut obs_max: usize = 0;
        for mp in map_points.iter().filter(|mp| !mp.culled) {
            let n = mp.observations().len();
            active_pts += 1;
            obs_total += n;
            if n > obs_max {
                obs_max = n;
            }
        }
        (map_points.len(), active_pts, obs_total, obs_max)
    });
    let obs_mean = if active_pts > 0 {
        obs_total as f64 / active_pts as f64
    } else {
        0.0
    };
    eprintln!(
        "Done. Final map: total={total_pts}  active={active_pts}  obs_per_active_mp={obs_mean:.2}  max_obs={obs_max}"
    );
}

/// Restores the terminal; a failure is printed rather than returned, so the
/// summary, the session write and the run's own error still follow.
fn restore_or_report(term: &mut tui::Tui) {
    if let Err(error) = tui::restore_terminal(term) {
        eprintln!("[tui] terminal restore failed: {error}");
    }
}

/// Writes the recorded session, printing where it went; the error message
/// when the write failed.
fn write_session(
    recorder: session::SessionRecorder,
    system: &SlamSystem,
    path: &str,
) -> Option<String> {
    match recorder.write(system) {
        Ok(keyframes) => {
            eprintln!("[session] keyframes={keyframes} -> {path}");
            None
        }
        Err(error) => {
            eprintln!("[session] write failed: {error}");
            Some(format!("--session-out {path}: {error}"))
        }
    }
}

/// A run ended by `error` with a recording: the system is finished and the
/// session so far written, then `error` is returned as it was.
fn end_run_early(
    error: Box<dyn std::error::Error>,
    recorder: session::SessionRecorder,
    system: &mut SlamSystem,
    path: &str,
) -> Box<dyn std::error::Error> {
    system.finish();
    write_session(recorder, system, path);
    error
}

/// A frame whose stamp does not advance past the previous one is skipped and
/// counted rather than ending the run; the first one is reported.
fn skip_repeated_stamp<T>(
    tracked: Result<T, ProcessError>,
    idx: usize,
    skipped: &mut usize,
) -> Result<Option<T>, ProcessError> {
    match tracked {
        Ok(result) => Ok(Some(result)),
        Err(ProcessError::NonMonotonicTimestamp {
            timestamp_sec,
            previous_sec,
        }) => {
            if *skipped == 0 {
                eprintln!(
                    "[warn] frame {idx} at {timestamp_sec} s does not advance past {previous_sec} s: \
                     skipped, and so is every later such frame (counted in the summary)"
                );
            }
            *skipped += 1;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn print_loop_closure_events(events: Vec<LoopClosureEvent>) {
    for event in events {
        match event {
            LoopClosureEvent::Accepted { edge, applied } => eprintln!(
                "[loop-closure] accepted kf={} ~ kf={} inliers={} rmse={:.2}px applied={applied}",
                edge.query_kf_idx, edge.candidate_kf_idx, edge.inliers, edge.reprojection_rmse_px,
            ),
            LoopClosureEvent::PgoFailed {
                query_kf_idx,
                candidate_kf_idx,
                reason,
            } => eprintln!("[pgo] failed kf={query_kf_idx} ~ kf={candidate_kf_idx}: {reason}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only tracked frames, trusted inertial coasts and IMU-carried re-seed
    /// frames are scored, the last two only while coasts are included.
    #[test]
    fn only_tracked_frames_and_trusted_inertial_coasts_are_scored() {
        use TrackingStatus::{KeyframeAccepted, Skipped, Tracked};
        let coast = |inertial, trusted| Some(SkipKind::Coasting { inertial, trusted });
        for include in [true, false] {
            assert!(writes_scored_pose(Tracked, None, include));
            assert!(writes_scored_pose(KeyframeAccepted, None, include));
            assert_eq!(
                writes_scored_pose(Skipped, coast(true, true), include),
                include
            );
            assert_eq!(
                writes_scored_pose(Skipped, Some(SkipKind::Reseeding), include),
                include
            );
            assert!(!writes_scored_pose(Skipped, coast(true, false), include));
            assert!(!writes_scored_pose(Skipped, coast(false, true), include));
            assert!(!writes_scored_pose(
                Skipped,
                Some(SkipKind::Bootstrap),
                include
            ));
            assert!(!writes_scored_pose(Skipped, None, include));
        }
    }

    /// A refused frame feeds its IMU samples to the recording (and the
    /// system) and is counted, and the pacing line shows it.
    #[test]
    fn a_late_frame_keeps_its_imu_and_is_counted() {
        let rig = kornia_sensors::SensorRig::mono(test_camera(), test_size())
            .with_imu(kornia_3d::pose::Pose3d::IDENTITY);
        let mut config = kornia_slam::system::SystemConfig::default();
        config.sensors.imu = true;
        let mut system = SlamSystem::build(config, rig).unwrap();
        let path = std::env::temp_dir().join(format!("late-{}.cbor", std::process::id()));
        let recorder = session::SessionRecorder::create(&path).unwrap();
        let mut outputs = RunOutputs::new(
            None,
            Some(recorder),
            String::new(),
            None,
            None,
            Default::default(),
        );
        let mut report = RunReport {
            pacing: Some(PacingReport::default()),
            ..Default::default()
        };
        let imu_samples: Vec<_> = (0..10)
            .map(|k| kornia_sensors::imu::ImuMeasurement {
                timestamp: k as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect();
        let item = FrameItem {
            idx: 0,
            timestamp_sec: 0.05,
            timestamp_ns: None,
            image: kornia_image::Image::from_size_val(test_size(), 0u8).unwrap(),
            right_image: None,
            rig_images: Vec::new(),
            imu_samples,
        };

        drop_late(item, &mut system, &mut outputs, &mut report);

        assert_eq!(report.processed, 0);
        assert_eq!(outputs.session.as_ref().unwrap().imu_len(), 10);
        let pacing = report.pacing.unwrap();
        assert!(
            summary::pacing(&pacing).starts_with("[summary] pacing frames_dropped_late=1 "),
            "{}",
            summary::pacing(&pacing)
        );
        std::fs::remove_file(&path).unwrap();
    }

    fn test_camera() -> kornia_3d::camera::PinholeCamera {
        kornia_3d::camera::PinholeCamera {
            fx: 400.0,
            fy: 400.0,
            cx: 188.0,
            cy: 120.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn test_size() -> kornia_image::ImageSize {
        kornia_image::ImageSize {
            width: 376,
            height: 240,
        }
    }

    fn mono_imu_system() -> SlamSystem {
        let rig = kornia_sensors::SensorRig::mono(test_camera(), test_size())
            .with_imu(kornia_3d::pose::Pose3d::IDENTITY);
        let mut config = kornia_slam::system::SystemConfig::default();
        config.sensors.imu = true;
        SlamSystem::build(config, rig).unwrap()
    }

    fn full_disk_writer() -> TrajectoryWriter {
        TrajectoryWriter::unbuffered(std::path::Path::new("/dev/full"), None).unwrap()
    }

    fn tracked_at(x: f64) -> TrackingResult {
        TrackingResult {
            pose_world_to_cam: Pose3d::new(
                kornia_algebra::Mat3F64::IDENTITY,
                Vec3F64::new(x, 0.0, 0.0),
            ),
            status: TrackingStatus::Tracked,
            skip: None,
        }
    }

    /// A trajectory write that fails ends the loop into the report, as a
    /// source error does, rather than returning past `finish`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_trajectory_write_ends_the_loop_into_the_report() {
        let system = mono_imu_system();
        let scored = ScoredOutputs {
            include_coasted: true,
            writer: Some(full_disk_writer()),
            ..Default::default()
        };
        let mut outputs = RunOutputs::new(None, None, String::new(), None, None, scored);
        let mut report = RunReport::default();

        let next = score_frame(
            &system,
            &mut outputs,
            &tracked_at(1.0),
            0.0,
            Some(0),
            &mut report,
        );

        assert!(matches!(next, Next::Stop));
        assert!(report.error.is_some());
    }

    /// A smoothed file that cannot be written still lets the evaluation run;
    /// the run then fails with that error.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_smoothed_write_still_reports_the_evaluation() {
        let mut system = mono_imu_system();
        let mut smoothed = KeyframeAnchoredTrajectory::default();
        let causal = tracked_at(1.0).pose_world_to_cam;
        smoothed.record(0, &causal, None, &Default::default());
        let scored = ScoredOutputs {
            smoothed: Some((smoothed, full_disk_writer())),
            ..Default::default()
        };
        let out_dir = std::env::temp_dir().join(format!("smoothed-eval-{}", std::process::id()));
        let gt = |t: f64| GroundTruthPose {
            timestamp_sec: t,
            tx: t,
            ty: 0.0,
            tz: 0.0,
            qw: 1.0,
            qx: 0.0,
            qy: 0.0,
            qz: 0.0,
        };
        let mut evaluation = Evaluation::new(vec![gt(0.0), gt(1.0), gt(2.0)], out_dir.clone());
        for t in [0.0, 1.0, 2.0] {
            evaluation.push(t, &tracked_at(t).pose_world_to_cam);
        }
        let outputs = RunOutputs::new(None, None, String::new(), Some(evaluation), None, scored);

        let result = finish(RunReport::default(), &mut system, outputs, false);

        let evaluated = out_dir.join("kornia_slam_raw.csv").exists();
        let _ = std::fs::remove_dir_all(&out_dir);
        assert!(result.is_err());
        assert!(evaluated, "the evaluation ran before the error returned");
    }

    /// A non-finite pose never reaches the evaluation.
    #[test]
    fn a_non_finite_pose_is_not_evaluated() {
        let gt = GroundTruthPose {
            timestamp_sec: 0.0,
            tx: 0.0,
            ty: 0.0,
            tz: 0.0,
            qw: 1.0,
            qx: 0.0,
            qy: 0.0,
            qz: 0.0,
        };
        let mut evaluation = Evaluation::new(vec![gt], PathBuf::new());
        let finite = Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            Vec3F64::new(1.0, 0.0, 0.0),
        );
        let nan = Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            Vec3F64::new(f64::NAN, 0.0, 0.0),
        );
        evaluation.push(0.0, &finite);
        evaluation.push(0.0, &nan);
        assert_eq!(evaluation.est_positions, vec![finite.translation]);
        assert_eq!(evaluation.gt_positions.len(), 1);
    }

    /// A run ended by an input error still writes its session, then returns
    /// that error.
    #[test]
    fn an_early_error_still_writes_the_session() {
        let camera = kornia_3d::camera::PinholeCamera {
            fx: 400.0,
            fy: 400.0,
            cx: 188.0,
            cy: 120.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let size = kornia_image::ImageSize {
            width: 376,
            height: 240,
        };
        let rig = kornia_sensors::SensorRig::mono(camera, size)
            .with_imu(kornia_3d::pose::Pose3d::IDENTITY);
        let mut config = kornia_slam::system::SystemConfig::default();
        config.sensors.imu = true;
        let mut system = SlamSystem::build(config, rig).unwrap();
        system.set_session_recording(true);
        let path = std::env::temp_dir().join(format!("early-{}.cbor", std::process::id()));
        let recorder = session::SessionRecorder::create(&path).unwrap();

        let error = end_run_early("image 7 unreadable".into(), recorder, &mut system, "early");

        let dump = session::read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(error.to_string(), "image 7 unreadable");
        assert!(dump.unwrap().keyframes.is_empty());
    }

    #[test]
    fn a_repeated_stamp_is_skipped_and_counted_and_other_errors_end_the_run() {
        let mut skipped = 0;
        assert_eq!(
            skip_repeated_stamp(Ok(7), 0, &mut skipped).unwrap(),
            Some(7)
        );
        for idx in 1..=2 {
            let repeated = Err(ProcessError::NonMonotonicTimestamp {
                timestamp_sec: 1.0,
                previous_sec: 1.0,
            });
            assert_eq!(
                skip_repeated_stamp::<i32>(repeated, idx, &mut skipped).unwrap(),
                None
            );
        }
        assert_eq!(skipped, 2);
        let empty = skip_repeated_stamp::<i32>(Err(ProcessError::EmptyImage), 3, &mut skipped);
        assert!(matches!(empty, Err(ProcessError::EmptyImage)));
        assert_eq!(skipped, 2);
    }
}
