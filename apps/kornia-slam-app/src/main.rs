//! `kornia-slam` command-line application: runs the SLAM runtime over the
//! source a run file describes.
//!
//! ```text
//! cargo run --release -p kornia-slam-app -- --config configs/euroc.ron
//! ```
//!
//! A run file names the source (EuRoC, Hilti, MCAP, or a live OAK-D or UVC
//! camera) and the system to run on it; see `configs/` and [`config`].

mod config;
mod datasets;
mod evaluation;
mod session;
mod source;
mod trajectory;
mod tui;
mod utils;
use config::RunConfig;
use evaluation::associate_gt;
use kornia_algebra::Vec3F64;
use kornia_sensors::rig_calibration::RigCalibration;
use kornia_slam::system::{FrontendConfig, PipelineDefinition};
use kornia_slam::{LoopClosureEvent, ProcessError, SlamSystem};
use source::{FrameItem, OpenedSource};
use std::time::{Duration, Instant};
use utils::trajectory_point_from_pose;

#[cfg(feature = "viz")]
use utils::{
    log_camera_to_rerun, log_frame_to_rerun, log_map_points_to_rerun, log_trajectory_to_rerun,
};

#[derive(argh::FromArgs)]
#[argh(description = "Visual and visual-inertial ORB-SLAM over the source a run file describes")]
struct Args {
    /// run file (RON): the source to read and the system to run on it; see configs/
    #[argh(option)]
    config: String,

    /// after the run, align the trajectory to ground truth and report
    /// ATE/RPE/drift (writes kornia_slam_raw.csv and kornia_slam_aligned.csv);
    /// needs a source with ground truth (EuRoC, Hilti)
    #[argh(switch)]
    evaluate: bool,

    /// directory for the evaluation CSVs (created if missing; default: current dir)
    #[argh(option, default = "String::from(\".\")")]
    eval_out: String,

    /// spawn a Rerun viewer and stream to it (requires `--features viz`)
    #[argh(switch)]
    #[cfg(feature = "viz")]
    rerun_stream: bool,

    /// disable the terminal UI (status lines stream to stderr instead)
    #[argh(switch)]
    no_tui: bool,

    /// print per-frame diagnostics: bootstrap skip/reject reasons,
    /// map-projection reject reasons, keyframe growth and fuse counters
    #[argh(switch)]
    debug: bool,

    /// write the opened source's rig as a rig calibration file (RON) to this
    /// path, then exit
    #[argh(option)]
    write_rig_calibration: Option<String>,

    /// record the session (keyframes, landmarks, IMU samples) and write it at
    /// shutdown to this file (CBOR), for `offline-ba`
    #[argh(option)]
    session_out: Option<String>,

    #[argh(subcommand)]
    command: Option<Command>,
}

#[derive(argh::FromArgs)]
#[argh(subcommand)]
enum Command {
    OfflineBa(OfflineBaArgs),
}

/// Offline global visual-inertial BA over a recorded session, with the run
/// file's `offline_ba` settings; no online run happens.
#[derive(argh::FromArgs)]
#[argh(subcommand, name = "offline-ba")]
struct OfflineBaArgs {
    /// session file written by --session-out
    #[argh(option)]
    session: String,

    /// write each solved keyframe's body pose here, as
    /// `timestamp_ns tx ty tz qx qy qz qw` (world from body)
    #[argh(option)]
    trajectory_out: String,

    /// write the solve's counters to this JSON file
    #[argh(option)]
    report: Option<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = argh::from_env();

    #[cfg(feature = "viz")]
    let tui_active = !args.no_tui && !args.rerun_stream;
    #[cfg(not(feature = "viz"))]
    let tui_active = !args.no_tui;

    let run = RunConfig::from_ron_file(&args.config)?;
    if let Some(Command::OfflineBa(offline)) = &args.command {
        refuse_online_flags(&args)?;
        return run_offline_ba(&run, offline);
    }
    // Created now: a path that cannot be written fails before the run.
    let session_recorder = args
        .session_out
        .as_deref()
        .map(|path| {
            session::SessionRecorder::create(std::path::Path::new(path))
                .map_err(|error| format!("--session-out {path}: {error}"))
        })
        .transpose()?;
    if !tui_active {
        eprint!("{}", run.system);
    }

    let OpenedSource {
        mut source,
        ground_truth,
        summary,
    } = run.source.open(run.system.sensors, run.rectification)?;
    if args.evaluate && ground_truth.is_none() {
        return Err("--evaluate needs ground truth, and this source has none".into());
    }
    if let Some(path) = &args.write_rig_calibration {
        let calibration = RigCalibration::from_sensor_rig(&source.rig());
        let text = ron::ser::to_string_pretty(&calibration, ron::ser::PrettyConfig::default())?;
        std::fs::write(path, text)?;
        return Ok(());
    }
    let rig = run.apply_rig_calibration(source.rig())?;
    if !tui_active && let Some(summary) = summary {
        eprintln!("{summary}");
    }
    let target_dt = Duration::from_secs_f64(1.0 / 30.0);
    let mut last_frame_walltime = Instant::now();

    let n_frames_hint = source.n_frames_hint();
    let PipelineDefinition::OrbSlam(orb) = &run.system.pipeline;
    let vocabulary = orb
        .loop_closing
        .vocabulary()
        .map(std::path::Path::to_path_buf);
    let FrontendConfig::Orb(frontend) = orb.frontend;
    let klt_first = frontend.klt_first.min_tracks().is_some();
    let mut system = SlamSystem::build(run.system, rig).map_err(|e| e.to_string())?;
    system.set_debug(args.debug);
    let mut session_recorder = session_recorder.inspect(|_| system.set_session_recording(true));
    let camera = system.rig().primary().pinhole();
    if let Some(path) = vocabulary {
        eprintln!(
            "[place-recognition] loaded vocabulary from {}",
            path.display()
        );
    }
    if !tui_active && let Some(baseline) = system.rig().rectified_stereo_baseline_m() {
        // Printed only when non-default, so the golden headers stay valid.
        let tables = match run.rectification {
            source::Rectification::RemapF32 => "",
            source::Rectification::FixedPoint => " rectification=FixedPoint",
        };
        eprintln!(
            "Stereo: rectified fx={:.2} baseline={baseline:.4}m bf={:.2}{tables}",
            camera.fx,
            baseline * camera.fx,
        );
    }

    #[cfg(feature = "viz")]
    let rec = if args.rerun_stream {
        let r = rerun::RecordingStreamBuilder::new("kornia-slam").spawn()?;
        r.log("/", &rerun::ViewCoordinates::RIGHT_HAND_Y_DOWN())?;
        r.log("world/camera", &rerun::ViewCoordinates::RDF())?;
        Some(r)
    } else {
        None
    };

    let mut tui_state = if tui_active {
        let (term, guard) = tui::setup_terminal(std::path::Path::new("tui_stderr.log"))?;
        let mut app = tui::TuiApp::new(n_frames_hint.unwrap_or(0));
        app.debug_enabled = args.debug;
        Some((term, app, guard))
    } else {
        None
    };
    let (mut est_positions, mut gt_positions): (Vec<Vec3F64>, Vec<Vec3F64>) =
        (Vec::new(), Vec::new());
    let mut trajectory: Vec<[f32; 3]> = Vec::new();
    let mut processed: usize = 0;
    let mut repeated_stamps: usize = 0;

    // An error that ends the loop: with a recording, the session so far is
    // still written before it is returned.
    let mut loop_error: Option<Box<dyn std::error::Error>> = None;
    loop {
        let item = match source.next_frame() {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(error) => {
                loop_error = Some(error.into());
                break;
            }
        };
        let now = Instant::now();
        let elapsed = now.duration_since(last_frame_walltime);

        if elapsed < target_dt {
            std::thread::sleep(target_dt - elapsed);
        }

        last_frame_walltime = Instant::now();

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
        if let Some(ref rec) = rec {
            rec.set_time_sequence("frame", idx as i64);
            rec.set_duration_secs("timestamp", timestamp_sec);
        }

        system.process_imu(&imu_samples);
        if let Some(recorder) = session_recorder.as_mut() {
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
        let result = match skip_repeated_stamp(tracked, idx, &mut repeated_stamps) {
            Ok(Some(result)) => result,
            Ok(None) => continue,
            Err(error) => {
                loop_error = Some(error.into());
                break;
            }
        };
        let frame_ms = system.tracking_duration().as_secs_f64() * 1000.0;
        let frontend_ms = system.frontend_observation().duration.as_secs_f64() * 1000.0;
        #[cfg(feature = "viz")]
        if let Some(ref rec) = rec {
            log_frame_to_rerun(rec, &image, &system.frontend_observation().keypoints_xy);
        }
        let keyframe_idx = system.current_keyframe_idx().unwrap_or(idx);
        let map_point_count = system.num_active_map_points();
        let debug_msgs = system.drain_debug_messages();
        processed += 1;

        print_loop_closure_events(system.drain_loop_closure_events());

        if !tui_active {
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
        trajectory.push(traj_pt);

        // Evaluation pairs each estimate with the nearest ground-truth pose.
        if args.evaluate
            && let Some(gt) = ground_truth
                .as_deref()
                .and_then(|gt| associate_gt(timestamp_sec, gt))
        {
            est_positions.push(Vec3F64::new(
                traj_pt[0] as f64,
                traj_pt[1] as f64,
                traj_pt[2] as f64,
            ));
            gt_positions.push(Vec3F64::new(gt.tx, gt.ty, gt.tz));
        }
        #[cfg(feature = "viz")]
        if let Some(ref rec) = rec {
            log_trajectory_to_rerun(rec, &trajectory);
            log_camera_to_rerun(rec, &result.pose_world_to_cam, &camera, image.size());
            system.with_map_points(|map_points| log_map_points_to_rerun(rec, map_points));
        }

        if let Some((term, app, _guard)) = tui_state.as_mut() {
            for line in debug_msgs {
                app.push_debug_line(line);
            }
            app.frame_idx = idx;
            app.n_frames = n_frames_hint.unwrap_or(processed);
            app.frame_ms = frame_ms;
            app.status = match result.status {
                kornia_slam::TrackingStatus::Tracked => tui::TuiStatus::Tracked,
                kornia_slam::TrackingStatus::KeyframeAccepted => tui::TuiStatus::KeyframeAccepted,
                kornia_slam::TrackingStatus::Skipped => tui::TuiStatus::Skipped,
            };
            app.kf_idx = keyframe_idx;
            app.n_active_mp = map_point_count;
            let n_so_far = processed as f64;
            app.mean_ms = app.mean_ms + (frame_ms - app.mean_ms) / n_so_far;
            app.update_pose(&result.pose_world_to_cam);
            app.draw(term)?;
            match tui::poll_action()? {
                tui::TuiAction::Quit => break,
                tui::TuiAction::ToggleDebug => {
                    app.debug_enabled = !app.debug_enabled;
                    system.set_debug(app.debug_enabled);
                }
                tui::TuiAction::None => {}
            }
        }
    }

    let session_path = args.session_out.as_deref().unwrap_or_default();
    if let Some(error) = loop_error {
        // Without a recording the error returns as it always did.
        if let Some(recorder) = session_recorder {
            if let Some((mut term, _, _guard)) = tui_state.take() {
                restore_or_report(&mut term);
            }
            return Err(end_run_early(error, recorder, &mut system, session_path));
        }
        return Err(error);
    }

    // Restore terminal before printing the final summary.
    if let Some((mut term, _, _guard)) = tui_state.take() {
        restore_or_report(&mut term);
    }
    system.finish();
    print_loop_closure_events(system.drain_loop_closure_events());
    // A failed write must not cost the run its summary and evaluation: it is
    // reported here and fails the run after them.
    let session_failed =
        session_recorder.and_then(|recorder| write_session(recorder, &system, session_path));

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
    if repeated_stamps > 0 {
        eprintln!("[summary] input frames_skipped_stamp_not_advancing={repeated_stamps}");
    }
    let counters = system.run_counters();
    // Only when an estimator decided something, so default runs print what
    // they printed before. The still-device detector has its own line.
    let mut tracking = counters;
    tracking.stillness = Default::default();
    if tracking != kornia_slam::system::RunCounters::default() {
        eprintln!("{}", tracking_summary(&counters));
    }
    // Only with keyframes.stillness set.
    if counters.stillness != Default::default() {
        eprintln!("{}", stillness_summary(&counters.stillness));
    }
    // Only with klt_first, so default runs print what they printed before.
    if klt_first {
        eprintln!("{}", flow_summary(&system.flow_counters()));
    }
    if args.evaluate {
        evaluation::report(
            &est_positions,
            &gt_positions,
            std::path::Path::new(&args.eval_out),
        )?;
    }
    if let Some(error) = session_failed {
        return Err(error.into());
    }
    Ok(())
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

/// `offline-ba`: one global VI-BA over a recorded session, with the run
/// file's `offline_ba` settings and its local-BA visual error model.
fn run_offline_ba(run: &RunConfig, args: &OfflineBaArgs) -> Result<(), Box<dyn std::error::Error>> {
    use kornia_slam::mapping::global_vi_ba::offline_visual_inertial_ba;

    let dump = session::read(std::path::Path::new(&args.session))?;
    let PipelineDefinition::OrbSlam(orb) = &run.system.pipeline;
    let visual = orb.mapping.local_ba.visual_information;
    let result = offline_visual_inertial_ba(&dump, visual, &run.offline_ba)?;
    eprint!("{}", result.report);
    if result.report.keyframes == 0 {
        return Err("offline-ba: the session has no stamped keyframe to solve".into());
    }
    let rows = session::write_keyframe_trajectory(
        std::path::Path::new(&args.trajectory_out),
        &dump,
        &result.body_poses,
    )?;
    eprintln!(
        "[offline_ba] rows={rows} session_keyframes={}",
        dump.keyframes.len()
    );
    if let Some(path) = args.report.as_deref() {
        session::write_report(std::path::Path::new(path), &result.report)?;
    }
    Ok(())
}

/// `offline-ba` runs no online pass, so the flags that only shape one are
/// refused rather than ignored.
fn refuse_online_flags(args: &Args) -> Result<(), String> {
    let given = [
        ("--session-out", args.session_out.is_some()),
        ("--evaluate", args.evaluate),
        ("--eval-out", args.eval_out != "."),
        ("--debug", args.debug),
        (
            "--write-rig-calibration",
            args.write_rig_calibration.is_some(),
        ),
    ];
    match given.iter().find(|(_, set)| *set) {
        Some((flag, _)) => Err(format!("offline-ba does not take {flag}")),
        None => Ok(()),
    }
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

/// The `[summary] tracking` line: what the per-frame estimators decided.
/// `relocalizations_while_lost` and `relocalizations_after_give_up` only count
/// with their knobs, so each is printed only when set and a default run's line
/// is unchanged.
fn tracking_summary(c: &kornia_slam::system::RunCounters) -> String {
    let mut line = format!(
        "[summary] tracking pose_inertial_solves={} pose_inertial_keyframe_anchored={} \
         pose_inertial_prior_dropped={} pose_inertial_rejects={} imu_trust_lost={} \
         pose_innovation_judged={} pose_innovation_over={} pose_innovation_rejects={} \
         pose_innovation_unavailable={} pose_innovation_scale_milli_max={}",
        c.pose_inertial_solves,
        c.pose_inertial_keyframe_anchored,
        c.pose_inertial_prior_dropped,
        c.pose_inertial_rejects,
        c.imu_trust_lost,
        c.pose_innovation_judged,
        c.pose_innovation_over,
        c.pose_innovation_rejects,
        c.pose_innovation_unavailable,
        c.pose_innovation_scale_milli_max,
    );
    if c.relocalizations_while_lost > 0 {
        line += &format!(
            " relocalizations_while_lost={}",
            c.relocalizations_while_lost
        );
    }
    if c.relocalizations_after_give_up > 0 {
        line += &format!(
            " relocalizations_after_give_up={}",
            c.relocalizations_after_give_up
        );
    }
    line
}

/// The `[summary] stillness` line of a run with `keyframes.stillness` set.
fn stillness_summary(c: &kornia_slam::system::StillnessCounters) -> String {
    format!(
        "[summary] stillness still_frames={} still_runs={} keyframe_asks_withheld={} \
         heartbeat_keyframes={} still_quality_keyframes={} lost_keyframes_withheld={} \
         runs_closed_imu={} runs_closed_image={} vouched_image={} vouched_imu={} runs_carried={}",
        c.still_frames,
        c.still_runs,
        c.keyframe_asks_withheld,
        c.heartbeat_keyframes,
        c.still_quality_keyframes,
        c.lost_keyframes_withheld,
        c.runs_closed_imu,
        c.runs_closed_image,
        c.vouched_image,
        c.vouched_imu,
        c.runs_carried,
    )
}

/// The `[summary] flow` line of a `klt_first` run.
fn flow_summary(c: &kornia_slam::system::FlowCounters) -> String {
    format!(
        "[summary] flow flow_frames={} flow_keyframe_due={} flow_refused={} flow_unavailable={} \
         flow_due_orb_rejected={} flow_seeds={} flow_inliers={} klt_errors={} snap_errors={}",
        c.flow_frames,
        c.flow_keyframe_due,
        c.flow_refused,
        c.flow_unavailable,
        c.flow_due_orb_rejected,
        c.flow_seeds,
        c.flow_inliers,
        c.klt_errors,
        c.snap_errors,
    )
}

#[cfg(test)]
mod cli_tests {
    use argh::FromArgs;

    use super::*;

    fn parse(args: &[&str]) -> Result<Args, argh::EarlyExit> {
        Args::from_args(&["kornia-slam"], args)
    }

    #[test]
    fn parses_the_run_file_and_evaluation_options() {
        assert!(parse(&[]).is_err(), "a run file is required");

        let args = parse(&["--config", "configs/euroc.ron"]).unwrap();
        assert_eq!(args.config, "configs/euroc.ron");
        assert!(!args.evaluate);
        assert_eq!(args.eval_out, ".");

        let args = parse(&["--config", "r.ron", "--evaluate", "--eval-out", "out"]).unwrap();
        assert!(args.evaluate);
        assert_eq!(args.eval_out, "out");
    }

    #[test]
    fn session_out_and_offline_ba_are_optional() {
        let args = parse(&["--config", "r.ron"]).unwrap();
        assert!(args.session_out.is_none());
        assert!(args.command.is_none());

        let args = parse(&["--config", "r.ron", "--session-out", "s.cbor"]).unwrap();
        assert_eq!(args.session_out.as_deref(), Some("s.cbor"));

        let args = parse(&[
            "--config",
            "r.ron",
            "offline-ba",
            "--session",
            "s.cbor",
            "--trajectory-out",
            "t.txt",
        ])
        .unwrap();
        let Some(Command::OfflineBa(offline)) = args.command else {
            panic!("offline-ba did not parse");
        };
        assert_eq!(offline.session, "s.cbor");
        assert_eq!(offline.trajectory_out, "t.txt");
        assert!(offline.report.is_none());
        assert!(parse(&["--config", "r.ron", "offline-ba", "--session", "s.cbor"]).is_err());
    }

    #[test]
    fn offline_ba_refuses_the_online_flags() {
        let offline = [
            "offline-ba",
            "--session",
            "s.cbor",
            "--trajectory-out",
            "t.txt",
        ];
        let with = |flags: &[&str]| {
            let mut all = vec!["--config", "r.ron"];
            all.extend_from_slice(flags);
            all.extend_from_slice(&offline);
            refuse_online_flags(&parse(&all).unwrap())
        };
        assert!(with(&[]).is_ok());
        for flags in [
            &["--session-out", "x.cbor"][..],
            &["--evaluate"],
            &["--eval-out", "out"],
            &["--debug"],
        ] {
            let error = with(flags).unwrap_err();
            assert!(error.contains(flags[0]), "{error}");
        }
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
    fn relocalizations_while_lost_print_only_when_counted() {
        let mut counters = kornia_slam::system::RunCounters::default();
        counters.pose_innovation_judged = 4;
        let line = tracking_summary(&counters);
        assert!(
            line.ends_with("pose_innovation_scale_milli_max=0"),
            "{line}"
        );
        counters.relocalizations_while_lost = 3;
        assert_eq!(
            tracking_summary(&counters),
            format!("{line} relocalizations_while_lost=3")
        );
        counters.relocalizations_after_give_up = 2;
        assert_eq!(
            tracking_summary(&counters),
            format!("{line} relocalizations_while_lost=3 relocalizations_after_give_up=2")
        );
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
