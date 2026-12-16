//! `kornia-slam` command-line application: runs the SLAM runtime over the
//! source a run file describes.
//!
//! ```text
//! cargo run --release -p kornia-slam-app -- --config configs/euroc.ron
//! ```
//!
//! A run file names the source (EuRoC, Hilti, MCAP, or a live OAK-D or UVC
//! camera) and the system to run on it; see `configs/` and [`kornia_slam_app::config`].

use kornia_sensors::rig_calibration::RigCalibration;
use kornia_slam::SlamSystem;
use kornia_slam::odometry::VioFrontend;
use kornia_slam::system::PipelineDefinition;
use kornia_slam_app::config::RunConfig;
use kornia_slam_app::source::OpenedSource;
use kornia_slam_app::{
    densify, run, session, session_build, source, summary, trace, trajectory, tui, vio,
};

#[derive(argh::FromArgs)]
#[argh(description = "Visual and visual-inertial ORB-SLAM over the source a run file describes")]
struct Args {
    /// run file (RON): the source to read and the system to run on it; see
    /// configs/. Required except for session-slice
    #[argh(option)]
    config: Option<String>,

    /// write `timestamp_ns tx ty tz qx qy qz qw` per scored frame to this
    /// file: the body (IMU) pose in the world when the rig has an IMU, else
    /// the camera pose (the LaMAria/TUM estimate layout). Scored are the
    /// tracked frames, the trusted frames coasted on the IMU and the re-seed
    /// frames carried on it
    #[argh(option)]
    trajectory_out: Option<String>,

    /// score only the tracked frames: leave the inertial coasts and re-seed
    /// frames out of --trajectory-out and --trajectory-smoothed
    #[argh(switch)]
    trajectory_exclude_coasted: bool,

    /// like --trajectory-out, written at shutdown with each frame re-anchored
    /// to its reference keyframe's final pose (ORB-SLAM3's SaveTrajectoryEuRoC)
    #[argh(option)]
    trajectory_smoothed: Option<String>,

    /// like --trajectory-out, each line followed by the state and its
    /// counts: `vx vy vz bgx bgy bgz bax bay baz landmarks obs_left
    /// obs_right rows_left rows_right keyframe segment`; needs
    /// `pipeline: Vio(..)`
    #[argh(option)]
    vio_states: Option<String>,

    /// write each frame's window tracks to this file (`frame <ns>`, then
    /// `<camera> <track> <x_px> <y_px>` lines); needs `pipeline: Vio(..)`
    #[argh(option)]
    tracks_out: Option<String>,

    /// replay the tracks of a `--tracks-out` file; needs
    /// `pipeline: Vio((frontend: Inject))`
    #[argh(option)]
    tracks_in: Option<String>,

    /// spawn a Rerun viewer and stream to it (requires `--features viz`)
    #[argh(switch)]
    #[cfg(feature = "viz")]
    rerun_stream: bool,

    /// process each frame no earlier than its source timestamp after the
    /// first frame's, instead of at most 30 per second; a frame more than
    /// one frame period late is dropped (its IMU samples are kept)
    #[argh(switch)]
    pace_timestamps: bool,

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

    /// write one `key=value` line per processed frame to this file: status,
    /// skip reason, keyframe, map points, times, the position written by
    /// --trajectory-out, and the cumulative fields of the [summary] counter
    /// lines
    #[argh(option)]
    trace_out: Option<String>,

    /// trace only the source frames FROM..TO (TO excluded); FROM.., ..TO
    /// and a single N also work; needs --trace-out
    #[argh(option)]
    trace_frames: Option<trace::FrameRange>,

    #[argh(subcommand)]
    command: Option<Command>,
}

#[derive(argh::FromArgs)]
#[argh(subcommand)]
enum Command {
    OfflineBa(OfflineBaArgs),
    SessionSlice(SessionSliceArgs),
    SessionBuild(session_build::SessionBuildArgs),
    Densify(densify::DensifyArgs),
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

    /// write `landmark cost active_observations` per session landmark at the
    /// solution
    #[argh(option)]
    landmark_costs: Option<String>,
}
/// Cuts a time span out of a recorded session (break-case fixtures); the run
/// file is not read.
#[derive(argh::FromArgs)]
#[argh(subcommand, name = "session-slice")]
struct SessionSliceArgs {
    /// session file written by --session-out
    #[argh(option)]
    session: String,

    /// first keyframe stamp to keep, in the session's clock (s)
    #[argh(option)]
    from_sec: f64,

    /// last keyframe stamp to keep, in the session's clock (s)
    #[argh(option)]
    to_sec: f64,

    /// write the slice here (CBOR)
    #[argh(option)]
    out: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = argh::from_env();

    #[cfg(feature = "viz")]
    let tui_active = !args.no_tui && !args.rerun_stream;
    #[cfg(not(feature = "viz"))]
    let tui_active = !args.no_tui;

    if let Some(Command::SessionSlice(slice)) = &args.command {
        refuse_online_flags(&args)?;
        return run_session_slice(slice);
    }
    if let Some(Command::Densify(densify)) = &args.command {
        refuse_online_flags(&args)?;
        return densify::run(densify);
    }
    let run = RunConfig::from_ron_file(run_file(&args)?)?;
    if let Some(Command::OfflineBa(offline)) = &args.command {
        refuse_online_flags(&args)?;
        return run_offline_ba(&run, offline);
    }
    if let Some(Command::SessionBuild(build)) = &args.command {
        refuse_online_flags(&args)?;
        return session_build::run(&run, build);
    }
    let session_recorder = open_session(&args, &run)?;
    // Vio never starts the terminal UI, so its header always prints.
    let print_header = !tui_active || run.system.pipeline.orb().is_none();
    if print_header {
        eprint!("{}", run.system);
    }

    let OpenedSource {
        mut source,
        summary,
    } = run.source.open(run.system.sensors, run.rectification)?;
    if let Some(path) = &args.write_rig_calibration {
        let calibration = RigCalibration::from_sensor_rig(&source.rig());
        let text = ron::ser::to_string_pretty(&calibration, ron::ser::PrettyConfig::default())?;
        std::fs::write(path, text)?;
        return Ok(());
    }
    let rig = run.apply_rig_calibration(source.rig())?;
    if print_header && let Some(summary) = summary {
        eprintln!("{summary}");
    }
    if run.system.pipeline.orb().is_none() {
        let files = vio::VioFiles {
            trajectory_out: args.trajectory_out.as_deref(),
            vio_states: args.vio_states.as_deref(),
            tracks_out: args.tracks_out.as_deref(),
            tracks_in: args.tracks_in.as_deref(),
        };
        return vio::run(
            run.system,
            rig,
            source.as_mut(),
            &files,
            args.pace_timestamps,
        );
    }
    let n_frames_hint = source.n_frames_hint();
    let recording = session_recorder.is_some();
    let (mut system, groups) = build_system(run, rig, args.debug, recording, tui_active)?;
    #[cfg(feature = "viz")]
    let rerun = spawn_rerun(&args, &system)?;
    let scored = scored_outputs(&args, system.rig().camera_to_body())?;
    let trace = open_trace(&args, system.rig().camera_to_body(), groups)?;
    let mut outputs = open_outputs(&args, tui_active, n_frames_hint, session_recorder, scored)?;
    outputs.trace = trace;
    #[cfg(feature = "viz")]
    {
        outputs.rerun = rerun;
    }
    let report = run::run_loop(
        source.as_mut(),
        &mut system,
        &mut outputs,
        args.pace_timestamps,
    )?;
    run::finish(report, &mut system, outputs, groups)
}

/// The `--session-out` recorder, created now so a path that cannot be
/// written fails before the run; the flags the run file's pipeline does not
/// take are refused first, so a refused run truncates no file.
fn open_session(
    args: &Args,
    run: &RunConfig,
) -> Result<Option<session::SessionRecorder>, Box<dyn std::error::Error>> {
    refuse_pipeline_flags(args, &run.system.pipeline)?;
    Ok(args
        .session_out
        .as_deref()
        .map(|path| {
            session::SessionRecorder::create(std::path::Path::new(path))
                .map_err(|error| format!("--session-out {path}: {error}"))
        })
        .transpose()?)
}

/// The system the run file describes, with the startup lines it prints;
/// also the counter lines its run file turns on.
fn build_system(
    run: RunConfig,
    rig: kornia_sensors::SensorRig,
    debug: bool,
    recording: bool,
    tui_active: bool,
) -> Result<(SlamSystem, summary::SummaryGroups), Box<dyn std::error::Error>> {
    let Some(orb) = run.system.pipeline.orb() else {
        return Err(kornia_slam::ConfigError::PipelineNotOrbSlam.into());
    };
    let vocabulary = orb
        .loop_closing
        .vocabulary()
        .map(std::path::Path::to_path_buf);
    let groups = summary::SummaryGroups::of(orb);
    let mut system = SlamSystem::build(run.system, rig).map_err(|e| e.to_string())?;
    system.set_debug(debug);
    if recording {
        system.set_session_recording(true);
    }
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
    Ok((system, groups))
}

/// `--rerun-stream`: a spawned viewer, with the primary camera to draw.
#[cfg(feature = "viz")]
fn spawn_rerun(
    args: &Args,
    system: &SlamSystem,
) -> Result<Option<run::Rerun>, Box<dyn std::error::Error>> {
    if !args.rerun_stream {
        return Ok(None);
    }
    let r = rerun::RecordingStreamBuilder::new("kornia-slam").spawn()?;
    r.log("/", &rerun::ViewCoordinates::RIGHT_HAND_Y_DOWN())?;
    r.log("world/camera", &rerun::ViewCoordinates::RDF())?;
    Ok(Some(run::Rerun {
        stream: r,
        camera: system.rig().primary().pinhole(),
    }))
}

/// The terminal UI the flags ask for, with the session recorder.
fn open_outputs(
    args: &Args,
    tui_active: bool,
    n_frames_hint: Option<usize>,
    session: Option<session::SessionRecorder>,
    scored: run::ScoredOutputs,
) -> Result<run::RunOutputs, Box<dyn std::error::Error>> {
    let tui = if tui_active {
        let (term, guard) = tui::setup_terminal(std::path::Path::new("tui_stderr.log"))?;
        let mut app = tui::TuiApp::new(n_frames_hint.unwrap_or(0));
        app.debug_enabled = args.debug;
        Some((term, app, guard))
    } else {
        None
    };
    Ok(run::RunOutputs::new(
        tui,
        session,
        args.session_out.clone().unwrap_or_default(),
        n_frames_hint,
        scored,
    ))
}

/// The scored-frame writers the flags ask for, created before the run so a
/// path that cannot be written fails first; `camera_to_body` is `T_BC`.
fn scored_outputs(
    args: &Args,
    camera_to_body: Option<kornia_3d::pose::Pose3d>,
) -> Result<run::ScoredOutputs, Box<dyn std::error::Error>> {
    let open = |flag: &str, path: &str| {
        trajectory::TrajectoryWriter::create(std::path::Path::new(path), camera_to_body)
            .map_err(|error| format!("{flag} {path}: {error}"))
    };
    let writer = args
        .trajectory_out
        .as_deref()
        .map(|path| open("--trajectory-out", path))
        .transpose()?;
    let smoothed = args
        .trajectory_smoothed
        .as_deref()
        .map(|path| open("--trajectory-smoothed", path))
        .transpose()?
        .map(|writer| {
            (
                kornia_slam::trajectory::KeyframeAnchoredTrajectory::default(),
                writer,
            )
        });
    Ok(run::ScoredOutputs {
        include_coasted: !args.trajectory_exclude_coasted,
        writer,
        smoothed,
    })
}

/// `--trace-out`, created before the run so a path that cannot be written
/// fails first; `--trace-frames` alone is refused rather than ignored.
fn open_trace(
    args: &Args,
    camera_to_body: Option<kornia_3d::pose::Pose3d>,
    groups: summary::SummaryGroups,
) -> Result<Option<trace::TraceWriter>, String> {
    let Some(path) = args.trace_out.as_deref() else {
        return match args.trace_frames {
            Some(_) => Err("--trace-frames needs --trace-out".into()),
            None => Ok(None),
        };
    };
    let frames = args.trace_frames.unwrap_or_default();
    trace::TraceWriter::create(std::path::Path::new(path), frames, camera_to_body, groups)
        .map(Some)
        .map_err(|error| format!("--trace-out {path}: {error}"))
}

/// `offline-ba`: one global VI-BA over a recorded session, with the run
/// file's `offline_ba` settings and its local-BA visual error model.
fn run_offline_ba(run: &RunConfig, args: &OfflineBaArgs) -> Result<(), Box<dyn std::error::Error>> {
    use kornia_slam::mapping::global_vi_ba::offline_visual_inertial_ba;

    let Some(orb) = run.system.pipeline.orb() else {
        return Err("offline-ba solves an OrbSlam session: the run file's pipeline is Vio".into());
    };
    let dump = session::read(std::path::Path::new(&args.session))?;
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
    if let Some(path) = args.landmark_costs.as_deref() {
        session::write_landmark_costs(std::path::Path::new(path), &result.landmark_costs)?;
    }
    Ok(())
}

/// The run file; every command but `session-slice` reads one.
fn run_file(args: &Args) -> Result<&str, String> {
    args.config
        .as_deref()
        .ok_or_else(|| "--config is required: the run file to read".to_owned())
}

/// `session-slice`: the keyframes stamped in the span, written as a session.
fn run_session_slice(args: &SessionSliceArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.from_sec.is_nan() || args.to_sec.is_nan() || args.from_sec > args.to_sec {
        return Err("--from-sec must be a time at or before --to-sec".into());
    }
    let dump = session::read(std::path::Path::new(&args.session))?;
    let sliced = session::slice(&dump, args.from_sec, args.to_sec);
    if sliced.keyframes.is_empty() {
        return Err(format!(
            "no keyframe of {} lies in {}..={} s",
            args.session, args.from_sec, args.to_sec
        )
        .into());
    }
    session::write_dump(std::path::Path::new(&args.out), &sliced)?;
    eprintln!(
        "[session_slice] keyframes={} landmarks={} imu={} -> {}",
        sliced.keyframes.len(),
        sliced.landmarks.len(),
        sliced.imu.len(),
        args.out
    );
    Ok(())
}

fn command_name(args: &Args) -> &'static str {
    match args.command {
        Some(Command::SessionSlice(_)) => "session-slice",
        Some(Command::SessionBuild(_)) => "session-build",
        Some(Command::Densify(_)) => "densify",
        _ => "offline-ba",
    }
}

/// `offline-ba`, `session-slice`, `session-build` and `densify` run no online
/// pass, so the flags that only shape one are refused rather than ignored.
fn refuse_online_flags(args: &Args) -> Result<(), String> {
    let given = [
        ("--session-out", args.session_out.is_some()),
        ("--debug", args.debug),
        ("--trajectory-out", args.trajectory_out.is_some()),
        (
            "--trajectory-exclude-coasted",
            args.trajectory_exclude_coasted,
        ),
        ("--trajectory-smoothed", args.trajectory_smoothed.is_some()),
        ("--vio-states", args.vio_states.is_some()),
        ("--tracks-out", args.tracks_out.is_some()),
        ("--tracks-in", args.tracks_in.is_some()),
        ("--pace-timestamps", args.pace_timestamps),
        ("--trace-out", args.trace_out.is_some()),
        ("--trace-frames", args.trace_frames.is_some()),
        (
            "--write-rig-calibration",
            args.write_rig_calibration.is_some(),
        ),
    ];
    match given.iter().find(|(_, set)| *set) {
        Some((flag, _)) => Err(format!("{} does not take {flag}", command_name(args))),
        None => Ok(()),
    }
}

/// The flags `pipeline` does not read are refused rather than ignored:
/// `--vio-states` under OrbSlam, the flags that read OrbSlam state under Vio.
fn refuse_pipeline_flags(args: &Args, pipeline: &PipelineDefinition) -> Result<(), String> {
    let vio_flags = [
        ("--vio-states", args.vio_states.is_some()),
        ("--tracks-out", args.tracks_out.is_some()),
        ("--tracks-in", args.tracks_in.is_some()),
    ];
    let PipelineDefinition::Vio(vio) = pipeline else {
        return match vio_flags.iter().find(|(_, set)| *set) {
            Some((flag, _)) => Err(format!("{flag} needs pipeline: Vio(..)")),
            None => Ok(()),
        };
    };
    match (vio.frontend, args.tracks_in.is_some()) {
        (VioFrontend::Inject, false) => {
            return Err("frontend: Inject needs --tracks-in FILE".into());
        }
        (VioFrontend::Flow, true) => return Err("--tracks-in needs frontend: Inject".into()),
        _ => {}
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
        ("--trace-out", args.trace_out.is_some()),
        ("--trace-frames", args.trace_frames.is_some()),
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
mod cli_tests {
    use argh::FromArgs;

    use super::*;

    fn parse(args: &[&str]) -> Result<Args, argh::EarlyExit> {
        Args::from_args(&["kornia-slam"], args)
    }

    /// A Vio run file refuses `--session-out` before the file is created,
    /// so an existing session survives.
    #[test]
    fn a_refused_vio_run_keeps_an_existing_session_file() {
        let dir = std::env::temp_dir().join(format!("vio-session-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let run_file = dir.join("run.ron");
        let session = dir.join("old.cbor");
        std::fs::write(
            &run_file,
            r#"(
                source: Euroc((data: "d")),
                system: (version: 1, sensors: (cameras: Stereo, imu: true), pipeline: Vio(())),
            )"#,
        )
        .unwrap();
        std::fs::write(&session, b"keep").unwrap();
        let args = parse(&[
            "--config",
            run_file.to_str().unwrap(),
            "--session-out",
            session.to_str().unwrap(),
        ])
        .unwrap();
        let run = RunConfig::from_ron_file(&run_file).unwrap();
        let refused = open_session(&args, &run).is_err();
        let kept = std::fs::read(&session).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(refused);
        assert_eq!(kept, b"keep");
    }

    #[test]
    fn parses_the_run_file_and_refuses_the_removed_evaluation_flags() {
        let args = parse(&["--config", "configs/euroc.ron"]).unwrap();
        assert_eq!(run_file(&args).unwrap(), "configs/euroc.ron");

        // scripts/eval/evaluate.py scores --trajectory-out instead.
        assert!(parse(&["--config", "r.ron", "--evaluate"]).is_err());
        assert!(parse(&["--config", "r.ron", "--eval-out", "out"]).is_err());
    }

    /// A trusted inertial coast is scored without any flag, and
    /// `--trajectory-exclude-coasted` leaves it out.
    #[test]
    fn a_trusted_inertial_coast_is_scored_by_default() {
        let path = std::env::temp_dir().join(format!("coast-{}.txt", std::process::id()));
        let path = path.to_str().unwrap();
        let coast = Some(kornia_slam::system::SkipKind::Coasting {
            inertial: true,
            trusted: true,
        });
        let scores_coast = |flags: &[&str]| {
            let mut all = vec!["--config", "r.ron", "--trajectory-out", path];
            all.extend_from_slice(flags);
            let scored = scored_outputs(&parse(&all).unwrap(), None).unwrap();
            run::writes_scored_pose(
                kornia_slam::TrackingStatus::Skipped,
                coast,
                scored.include_coasted,
            )
        };
        assert!(scores_coast(&[]));
        assert!(!scores_coast(&["--trajectory-exclude-coasted"]));
        std::fs::remove_file(path).unwrap();
    }

    /// `session-slice` reads no run file, so it needs no --config;
    /// an online run still does.
    #[test]
    fn session_slice_needs_no_run_file() {
        let slice = [
            "session-slice",
            "--session",
            "s.cbor",
            "--from-sec",
            "1",
            "--to-sec",
            "2",
            "--out",
            "o.cbor",
        ];
        let args = parse(&slice).unwrap();
        let Some(Command::SessionSlice(slice)) = args.command else {
            panic!("session-slice did not parse");
        };
        assert_eq!((slice.from_sec, slice.to_sec), (1.0, 2.0));
        let online = parse(&[]).unwrap();
        assert!(run_file(&online).is_err());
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
    fn trace_frames_parse_from_the_command_line() {
        let args = parse(&[
            "--config",
            "r.ron",
            "--trace-out",
            "t.txt",
            "--trace-frames",
            "5..9",
        ]);
        let range = args.unwrap().trace_frames.unwrap();
        assert!(!range.contains(4) && range.contains(5) && range.contains(8) && !range.contains(9));
        assert!(parse(&["--config", "r.ron", "--trace-frames", "9..5"]).is_err());
    }

    #[test]
    fn trace_frames_without_trace_out_are_refused() {
        let args = parse(&["--config", "r.ron", "--trace-frames", "5..9"]).unwrap();
        let Err(error) = open_trace(&args, None, summary::SummaryGroups::default()) else {
            panic!("--trace-frames alone was accepted");
        };
        assert!(error.contains("--trace-out"), "{error}");
        let none = parse(&["--config", "r.ron"]).unwrap();
        assert!(
            open_trace(&none, None, summary::SummaryGroups::default())
                .unwrap()
                .is_none()
        );
    }

    /// Neither a Vio run nor a subcommand traces OrbSlam frames.
    #[test]
    fn trace_flags_are_refused_by_vio_and_the_subcommands() {
        let vio = kornia_slam::system::PipelineDefinition::Vio(Default::default());
        let offline = [
            "offline-ba",
            "--session",
            "s.cbor",
            "--trajectory-out",
            "t.txt",
        ];
        for flags in [&["--trace-out", "t.txt"][..], &["--trace-frames", "1..2"]] {
            let mut all = vec!["--config", "r.ron"];
            all.extend_from_slice(flags);
            let error = refuse_pipeline_flags(&parse(&all).unwrap(), &vio).unwrap_err();
            assert!(error.contains(flags[0]), "{error}");
            all.extend_from_slice(&offline);
            let error = refuse_online_flags(&parse(&all).unwrap()).unwrap_err();
            assert!(error.contains(flags[0]), "{error}");
        }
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
            &["--debug"],
            &["--trajectory-out", "t.txt"],
            &["--trajectory-exclude-coasted"],
            &["--trajectory-smoothed", "s.txt"],
            &["--pace-timestamps"],
            &["--tracks-out", "t.txt"],
            &["--tracks-in", "t.txt"],
        ] {
            let error = with(flags).unwrap_err();
            assert!(error.contains(flags[0]), "{error}");
        }
    }
}

#[cfg(test)]
mod track_flags_tests;
