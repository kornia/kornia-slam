use kornia_3d::pose::Pose3d;
use kornia_algebra::{SMatF64, Vec3F64};

use super::reprojection_noise::unit_medians;
use super::synthetic_walk::{Sampling, body_position, body_rotation, body_velocity, exact_reading};
use super::*;
use crate::mapping::session::{
    ImuSample, SESSION_DUMP_VERSION, SessionCamera, SessionDump, SessionKeyframe, SessionLandmark,
    SessionObservation, SessionPose, SessionRelativePose, SessionRig,
};

const FX: f64 = 400.0;
const CX: f64 = 320.0;
const CY: f64 = 240.0;
const GRAVITY: [f64; 3] = [0.0, 9.81, 0.0];
/// IMU sample period (s) of the synthetic stream.
const DT: f64 = 0.005;

/// A camera at the IMU accelerating past a wall of landmarks, with exact
/// pixels and an exact IMU stream (specific force `a - g`, no rotation).
/// `offset` moves the dumped landmarks and every keyframe but the first off
/// the truth.
fn synthetic_session(offset: f64) -> SessionDump {
    sampled_session(offset, Sampling::IntervalMean)
}

fn wall() -> Vec<Vec3F64> {
    (0..5)
        .flat_map(|i| (0..3).flat_map(move |j| (0..2).map(move |k| (i, j, k))))
        .map(|(i, j, k)| Vec3F64::new(i as f64 - 1.0, j as f64 - 1.0, 4.0 + 2.0 * k as f64))
        .collect()
}

fn observations(landmarks: &[Vec3F64], pose_cw: &Pose3d) -> Vec<SessionObservation> {
    landmarks
        .iter()
        .enumerate()
        .map(|(l, x)| {
            let c = pose_cw.transform_point(x);
            SessionObservation {
                landmark: l as u32,
                camera: 0,
                octave: 0,
                u: (FX * c.x / c.z + CX) as f32,
                v: (FX * c.y / c.z + CY) as f32,
                depth: None,
            }
        })
        .collect()
}

fn keyframe(k: usize, pose_cw: Pose3d, observations: Vec<SessionObservation>) -> SessionKeyframe {
    let t = 0.25 * k as f64;
    SessionKeyframe {
        kf_idx: 10 * k as u64,
        timestamp_sec: t,
        timestamp_ns: crate::mapping::session::nearest_ns(t),
        pose_cw: SessionPose::from_pose(&pose_cw),
        velocity_world: body_velocity(t),
        bias_gyro: [0.0; 3],
        bias_accel: [0.0; 3],
        segment: 0,
        imu_initialized: true,
        imu_chain_start: false,
        observations,
    }
}

fn rig() -> SessionRig {
    let identity = SessionPose::from_pose(&Pose3d::IDENTITY);
    SessionRig {
        cameras: vec![SessionCamera {
            fx: FX,
            fy: FX,
            cx: CX,
            cy: CY,
            width: 640,
            height: 480,
            primary_from_camera: identity,
        }],
        camera_to_body: Some(identity),
        imu_noise: [1.7e-4, 2.0e-3, 1.9e-5, 3.0e-3],
    }
}

fn sampled_session(offset: f64, sampling: Sampling) -> SessionDump {
    let landmarks = wall();
    let keyframes = (0..9)
        .map(|k| {
            let t = 0.25 * k as f64;
            let p = body_position(t);
            let r_bw = body_rotation(t, sampling).transpose();
            let truth = Pose3d::new(r_bw, r_bw * -p);
            let shift = if k == 0 {
                Vec3F64::ZERO
            } else {
                Vec3F64::new(offset, -offset, 0.5 * offset)
            };
            let start = Pose3d::new(r_bw, r_bw * -(p + shift));
            keyframe(k, start, observations(&landmarks, &truth))
        })
        .collect();
    let imu = (0..=400)
        .map(|i| {
            let t = i as f64 * DT;
            let (gyro, accel) = exact_reading(t, DT, sampling, Vec3F64::from_array(GRAVITY));
            ImuSample { t, gyro, accel }
        })
        .collect();
    SessionDump {
        version: SESSION_DUMP_VERSION,
        rig: rig(),
        scale_factor: 1.2,
        keyframes,
        landmarks: landmarks
            .iter()
            .enumerate()
            .map(|(l, x)| SessionLandmark {
                idx: l as u32,
                position_world: (*x + Vec3F64::new(offset, offset, -offset)).to_array(),
            })
            .collect(),
        imu,
        gravity_world: GRAVITY,
        revisit_edges: Vec::new(),
    }
}

fn try_solve(
    session: &SessionDump,
    config: &OfflineBaConfig,
) -> Result<OfflineBaResult, OfflineBaError> {
    offline_visual_inertial_ba(session, VisualInformation::Unit, config)
}

fn solve(session: &SessionDump, config: &OfflineBaConfig) -> OfflineBaResult {
    try_solve(session, config).unwrap()
}

fn uncapped() -> OfflineBaConfig {
    OfflineBaConfig {
        tighten_from_iteration: 100,
        ..OfflineBaConfig::default()
    }
}

/// With no iteration the dumped keyframes come back as `T_bc · T_cw`.
#[test]
fn zero_iterations_write_the_start_back_out() {
    let session = synthetic_session(0.0);
    let config = OfflineBaConfig {
        max_iterations: 0,
        ..OfflineBaConfig::default()
    };
    let result = solve(&session, &config);
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let start = kf.pose_cw.to_pose();
        assert!((pose.translation - start.translation).length() < 1e-12);
    }
    assert_eq!(result.report.iterations, 0);
    assert_eq!(result.report.keyframes, 9);
}

/// Exact measurements from a perturbed start: the solve returns to the
/// truth, which holds the first keyframe where the gauge prior keeps it.
#[test]
fn a_perturbed_start_converges_to_the_truth() {
    let session = synthetic_session(0.03);
    let result = solve(&session, &uncapped());
    let report = &result.report;
    assert!(report.iterations > 0);
    assert!(
        report.final_cost < 1e-6 * report.initial_cost,
        "cost {} -> {}",
        report.initial_cost,
        report.final_cost
    );
    assert_eq!(report.components, 1);
    assert_eq!(report.dropped_outlier, 0);
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let truth = -body_position(kf.timestamp_sec);
        let error = (pose.translation - truth).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// `fix_poses` returns every keyframe at its (perturbed) start while the
/// landmarks still move: the cost falls without a pose step.
#[test]
fn fixed_poses_stay_at_the_start_while_the_cost_falls() {
    let session = synthetic_session(0.03);
    let config = OfflineBaConfig {
        fix_poses: true,
        ..uncapped()
    };
    let result = solve(&session, &config);
    let report = &result.report;
    assert!(report.accepted_steps > 0);
    assert!(
        report.final_cost < 0.5 * report.initial_cost,
        "cost {} -> {}",
        report.initial_cost,
        report.final_cost
    );
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let start = kf.pose_cw.to_pose();
        let rotation = (pose.rotation - start.rotation).to_cols_array();
        assert!((pose.translation - start.translation).length() < 1e-12);
        assert!(rotation.iter().all(|v| v.abs() < 1e-12), "{rotation:?}");
    }
}

/// A gyro-intrinsics and a focal state on exact data stay near zero and the
/// solve still converges: the border Schur complement and the numeric columns.
#[test]
fn a_calibration_state_on_exact_data_stays_near_zero() {
    let session = synthetic_session(0.03);
    let config = OfflineBaConfig {
        calibration: OfflineCalibrationConfig {
            gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 0.005 }),
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 5e-4,
                value_sigma: 0.01,
            }),
            ..OfflineCalibrationConfig::default()
        },
        ..uncapped()
    };
    let report = solve(&session, &config).report;
    assert!(report.final_cost < 1e-3 * report.initial_cost);
    let (scale, shear) = (
        report.gyro_scale_pct.unwrap(),
        report.gyro_shear_mrad.unwrap(),
    );
    // 1e-4 as a percentage and in milliradians.
    assert!(scale.iter().all(|s| s.abs() < 1e-2), "{scale:?}");
    assert!(shear.iter().all(|s| s.abs() < 1e-1), "{shear:?}");
    assert_eq!(report.camera_focal_pct.len(), 1);
    assert!(
        report.camera_focal_pct[0].iter().all(|s| s.abs() < 1e-2),
        "{:?}",
        report.camera_focal_pct
    );
}

#[test]
fn an_older_dump_is_refused() {
    let mut session = synthetic_session(0.0);
    session.version = SESSION_DUMP_VERSION - 1;
    let error = try_solve(&session, &OfflineBaConfig::default());
    assert!(matches!(error, Err(OfflineBaError::VersionMismatch(_))));
}

/// An observation naming a landmark the dump does not hold, or a camera the
/// rig does not have, refuses the session instead of being skipped.
#[test]
fn a_session_with_an_index_out_of_range_is_refused() {
    let mut session = synthetic_session(0.0);
    session.keyframes[3].observations[2].landmark = 999;
    let error = try_solve(&session, &OfflineBaConfig::default());
    assert!(
        matches!(
            error,
            Err(OfflineBaError::IndexOutOfRange {
                keyframe: 30,
                what: "landmark",
                index: 999
            })
        ),
        "{error:?}"
    );
    let mut session = synthetic_session(0.0);
    session.keyframes[5].observations[0].camera = 1;
    let error = try_solve(&session, &OfflineBaConfig::default());
    assert!(
        matches!(
            error,
            Err(OfflineBaError::IndexOutOfRange { what: "camera", .. })
        ),
        "{error:?}"
    );
    let mut session = synthetic_session(0.0);
    session.landmarks[4].idx = session.landmarks[3].idx;
    assert!(matches!(
        try_solve(&session, &OfflineBaConfig::default()),
        Err(OfflineBaError::InvalidSession(_))
    ));
}

/// More keyframes than the cap, a single landmark every keyframe sees (a
/// quadratic reduced system), and a calibration border past the cap are
/// refused before the system is allocated.
#[test]
fn an_oversized_session_is_refused() {
    let mut session = synthetic_session(0.0);
    let template = session.keyframes[0].clone();
    session.keyframes = (0..=MAX_KEYFRAMES)
        .map(|k| SessionKeyframe {
            kf_idx: k as u64,
            observations: Vec::new(),
            ..template.clone()
        })
        .collect();
    let error = try_solve(&session, &OfflineBaConfig::default());
    assert!(
        matches!(
            error,
            Err(OfflineBaError::TooLarge {
                what: "keyframes",
                ..
            })
        ),
        "{error:?}"
    );

    // 2000 keyframes sharing one landmark: about 2e6 pose blocks, 7e7 nonzeros.
    let mut session = synthetic_session(0.0);
    let seen = session.keyframes[0].observations[0];
    session.keyframes = (0..2000)
        .map(|k| SessionKeyframe {
            kf_idx: k as u64,
            timestamp_sec: 1e-3 * k as f64,
            observations: vec![seen],
            ..template.clone()
        })
        .collect();
    let error = try_solve(&session, &OfflineBaConfig::default());
    assert!(
        matches!(
            error,
            Err(OfflineBaError::TooLarge {
                what: "reduced-system nonzeros",
                ..
            })
        ),
        "{error:?}"
    );

    // 64 slices of rotation and focal per camera on 9 999 keyframes: a
    // 149 985 × 256 border.
    let mut session = synthetic_session(0.0);
    session.keyframes = (0..MAX_KEYFRAMES - 1)
        .map(|k| SessionKeyframe {
            kf_idx: k as u64,
            observations: Vec::new(),
            ..template.clone()
        })
        .collect();
    let config = OfflineBaConfig {
        calibration: OfflineCalibrationConfig {
            time_slices: 64,
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 0.05,
                value_sigma_deg: 1.0,
            }),
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 5e-4,
                value_sigma: 0.01,
            }),
            ..OfflineCalibrationConfig::default()
        },
        ..OfflineBaConfig::default()
    };
    let error = try_solve(&session, &config);
    assert!(
        matches!(
            error,
            Err(OfflineBaError::TooLarge {
                what: "calibration border entries",
                ..
            })
        ),
        "{error:?}"
    );
}

/// The yaw gauge row is the derivative of `up · Log(R₀ᵀ R)` under the
/// solver's right perturbation, `J_r⁻ᵀ(φ) up`, also at a tilted keyframe
/// (roll and pitch are free).
#[test]
fn the_yaw_gauge_row_is_its_residual_derivative() {
    let session = synthetic_session(0.0);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let observers = problem.observers();
    let pairs: Vec<(usize, usize)> = super::imu_edges::build_edges(&problem)
        .iter()
        .map(|e| (e.from, e.to))
        .collect();
    let anchors = problem.gauge_anchors(&pairs, &observers, &start);
    let anchor = &anchors[0];
    assert!(!anchor.holds_full_rotation());
    let step = |d: usize, h: f64| {
        let mut dx = vec![0.0; 15 * start.keyframes.len()];
        dx[d] = h;
        dx
    };
    let landmarks = vec![Vec3F64::ZERO; start.landmarks.len()];
    let mut tilt = step(3, 0.4);
    tilt[4..6].copy_from_slice(&[0.1, -0.3]);
    let tilted = start.retracted(&tilt, &landmarks, &[]);
    let rows = problem.gauge_rows(anchor, &tilted).swap_remove(0).1;
    let h = 1e-6;
    for (d, &analytic) in rows[3].1.iter().enumerate().skip(3) {
        let at = |h: f64| {
            let state = tilted.retracted(&step(d, h), &landmarks, &[]);
            problem.gauge_rows(anchor, &state)[0].1[3].0
        };
        let numeric = (at(h) - at(-h)) / (2.0 * h);
        assert!(
            (numeric - analytic).abs() <= 1e-4 * numeric.abs().max(1.0),
            "ω{}: numeric {numeric:.6e}, row {analytic:.6e}",
            d - 3
        );
    }
}

/// A solve that converges before `tighten_from_iteration` still runs the
/// tight stage: a 5 px outlier goes there.
#[test]
fn the_tight_stage_runs_even_after_an_early_convergence() {
    let mut session = synthetic_session(0.03);
    session.keyframes[4].observations[7].u += 5.0;
    let config = OfflineBaConfig {
        relative_cost_tolerance: 1e-4,
        tighten_from_iteration: 50,
        ..OfflineBaConfig::default()
    };
    let report = solve(&session, &config).report;
    assert!(report.iterations < 50, "{} iterations", report.iterations);
    assert_eq!(report.dropped_outlier, 0);
    assert_eq!(report.dropped_tight_outlier, 1);
}

/// Good observations that a displaced landmark loses at the start stay out
/// of one round; a second brings them back at the solved poses, leaves a real
/// mismatch out and still reaches the truth.
#[test]
fn a_second_outlier_round_readmits_what_a_poor_start_dropped() {
    let mut session = synthetic_session(0.0);
    session.landmarks[3].position_world[0] += 1.0;
    session.keyframes[4].observations[7].u += 40.0;
    let views = session.keyframes.len();
    let once = solve(&session, &OfflineBaConfig::default());
    assert_eq!(once.report.dropped_outlier, views + 1);
    assert_eq!(once.landmark_costs[3].1, 0);
    assert!(once.report.later_rounds.is_empty());

    let config = OfflineBaConfig {
        outlier_rounds: 2,
        ..OfflineBaConfig::default()
    };
    let twice = solve(&session, &config);
    let round = twice.report.later_rounds[0];
    assert_eq!((round.readmitted, round.dropped_outlier), (views, 0));
    assert_eq!(twice.landmark_costs[3].1, views);
    assert_eq!(twice.landmark_costs[7].1, views - 1);
    assert_eq!(
        twice.report.dropped_per_iteration.len(),
        twice.report.iteration_ms.len()
    );
    assert!(twice.report.iterations >= once.report.iterations);
    for (pose, kf) in twice.body_poses.iter().zip(&session.keyframes) {
        let truth = kf.pose_cw.to_pose();
        assert!((pose.translation - truth.translation).length() < 1e-4);
    }
}

/// Adds Gaussian noise of `sigma` px, grown by its octave's scale, to every
/// pixel of `session` (xorshift and Box-Muller, so the test needs no crate
/// and repeats exactly).
fn add_pixel_noise(session: &mut SessionDump, sigma: f64, draw: u64) {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(2 * draw + 1);
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    let scale = session.scale_factor;
    for obs in session
        .keyframes
        .iter_mut()
        .flat_map(|kf| &mut kf.observations)
    {
        let sigma = sigma * scale.powi(obs.octave.into());
        let radius = sigma * (-2.0 * (1.0 - uniform()).ln()).sqrt();
        let angle = std::f64::consts::TAU * uniform();
        obs.u += (radius * angle.cos()) as f32;
        obs.v += (radius * angle.sin()) as f32;
    }
}

/// The measured kernel is the pixels' noise at any track length, and the
/// raw residuals' would not be: two views leave half of the noise, all of it
/// on one line, and more of the coarser view's. Tracks held by a stereo depth
/// do not change it. The mean of many draws, as one has only 30 tracks; the
/// poses are held, as two views would spend 5 of these 30 errors on theirs.
#[test]
fn the_measured_kernel_follows_the_noise_not_the_track_length() {
    // Views, octave of the last one, tracks with a depth, draws. The depth
    // holds the point where the views are close together.
    let cases: [(&[usize], u8, u32, u64); 4] = [
        (&[0, 8], 0, 0, 40),
        (&[0, 8], 6, 0, 40),
        (&[0, 1], 0, 15, 40),
        (&[0, 1, 2, 3, 4, 5, 6, 7, 8], 0, 0, 4),
    ];
    for (views, last_octave, with_depth, draws) in cases {
        let measure = |draw| {
            let mut session = session_with_depths();
            let last = views[views.len() - 1];
            for (k, kf) in session.keyframes.iter_mut().enumerate() {
                for obs in &mut kf.observations {
                    obs.depth = obs.depth.filter(|_| obs.landmark < with_depth);
                }
                if !views.contains(&k) {
                    kf.observations.clear();
                }
                if k == last {
                    (kf.observations.iter_mut()).for_each(|obs| obs.octave = last_octave);
                }
            }
            add_pixel_noise(&mut session, 0.3, draw);
            let config = OfflineBaConfig {
                outlier_rounds: 2,
                measured_noise_last_round: true,
                fix_poses: true,
                relative_cost_tolerance: 1e-4,
                ..OfflineBaConfig::default()
            };
            let visual = VisualInformation::OctaveScaled;
            let result = offline_visual_inertial_ba(&session, visual, &config).unwrap();
            result.report.later_rounds[0].noise_px.unwrap()
        };
        let sigma = (0..draws).map(measure).sum::<f64>() / draws as f64;
        assert!(
            (sigma / 0.3 - 1.0).abs() < 0.1,
            "views {views:?}, octave {last_octave}, {with_depth} with a depth: {sigma} px"
        );
    }
}

/// Observations 2 px off pull at full weight under the 1 px kernel; the
/// measured noise leaves the poses nearer to the truth. The other pixels are
/// exact: with noise on them the exact IMU stream would reward the 1 px
/// weights, which lean on it. Without the setting nothing is measured.
#[test]
fn the_measured_kernel_keeps_small_mismatches_from_bending_the_poses() {
    let mut session = synthetic_session(0.0);
    for kf in &mut session.keyframes[5..] {
        for obs in &mut kf.observations[..3] {
            obs.u += 2.0;
        }
    }
    let error = |measured: bool| {
        let config = OfflineBaConfig {
            outlier_rounds: 2,
            measured_noise_last_round: measured,
            ..OfflineBaConfig::default()
        };
        let result = solve(&session, &config);
        assert_eq!(result.report.later_rounds[0].noise_px.is_some(), measured);
        (result.body_poses.iter().zip(&session.keyframes))
            .map(|(pose, kf)| (pose.translation - kf.pose_cw.to_pose().translation).length())
            .fold(0.0, f64::max)
    };
    let (wide, measured) = (error(false), error(true));
    assert!(measured < 0.5 * wide, "{measured} against {wide}");
}

#[test]
fn the_measured_kernel_needs_a_second_round() {
    let config = OfflineBaConfig {
        measured_noise_last_round: true,
        ..OfflineBaConfig::default()
    };
    assert!(matches!(
        try_solve(&synthetic_session(0.0), &config),
        Err(OfflineBaError::InvalidConfig(_))
    ));
}

/// The reported system is the last round's: observations that come back can
/// tie keyframes together that the first round did not.
#[test]
fn a_later_round_reports_its_own_system() {
    let mut session = synthetic_session(0.0);
    session.landmarks[3].position_world[0] += 1.0;
    let last = session.keyframes.last_mut().unwrap();
    last.observations.retain(|o| o.landmark == 3);
    let once = solve(&session, &OfflineBaConfig::default()).report;
    let config = OfflineBaConfig {
        outlier_rounds: 2,
        ..OfflineBaConfig::default()
    };
    let twice = solve(&session, &config).report;
    assert!(twice.nnz_reduced > once.nnz_reduced);
    assert!(twice.nnz_factor > once.nnz_factor);
}

/// The solve of `session` when every factorisation from `iteration` on fails.
fn solve_failing_from(
    iteration: usize,
    session: &SessionDump,
    config: &OfflineBaConfig,
) -> Result<OfflineBaResult, OfflineBaError> {
    FAIL_FROM.set(iteration);
    let result = try_solve(session, config);
    FAIL_FROM.set(usize::MAX);
    result
}

fn assert_same_poses(a: &OfflineBaResult, b: &OfflineBaResult) {
    for (a, b) in a.body_poses.iter().zip(&b.body_poses) {
        assert_eq!(a.translation, b.translation);
        assert_eq!(a.rotation, b.rotation);
    }
}

/// A factorisation that fails in the first round ends the solve at the last
/// accepted poses, and no further round starts. In the first iteration it is
/// an error.
#[test]
fn a_failed_factorisation_keeps_the_poses_so_far() {
    let session = synthetic_session(0.03);
    let config = OfflineBaConfig {
        outlier_rounds: 3,
        ..OfflineBaConfig::default()
    };
    assert!(matches!(
        solve_failing_from(1, &session, &config),
        Err(OfflineBaError::CholeskyFailed(_))
    ));
    let failed = solve_failing_from(3, &session, &config).unwrap();
    assert_eq!(failed.report.stop, OfflineStop::FactorisationFailed);
    assert!(failed.report.later_rounds.is_empty());
    let two_iterations = OfflineBaConfig {
        max_iterations: 2,
        // The last iteration runs the tight stage, which the failed solve did not reach.
        tight_outlier_px: config.outlier_px,
        ..OfflineBaConfig::default()
    };
    assert_same_poses(&failed, &solve(&session, &two_iterations));
}

/// A later round that fails in its setup, in its first iteration or after an
/// accepted step leaves the result of the round before, although it had
/// already brought observations back.
#[test]
fn a_failed_later_round_is_undone() {
    for measured in [false, true] {
        failed_later_round_is_undone(measured);
    }
}

fn failed_later_round_is_undone(measured: bool) {
    let mut session = synthetic_session(0.03);
    session.landmarks[3].position_world[0] += 1.0;
    let config = OfflineBaConfig {
        outlier_rounds: 2,
        measured_noise_last_round: measured,
        ..OfflineBaConfig::default()
    };
    let twice = solve(&session, &config);
    assert!(twice.report.later_rounds[0].readmitted > 0);
    assert_eq!(twice.report.later_rounds[0].noise_px.is_some(), measured);
    let once = solve(&session, &OfflineBaConfig::default());
    let iterations = once.report.iteration_ms.len();
    assert!(twice.report.iteration_ms.len() >= iterations + 2);

    FAIL_SETUP.set(true);
    let setup = try_solve(&session, &config);
    FAIL_SETUP.set(false);
    for failed in [
        setup,
        solve_failing_from(iterations + 1, &session, &config),
        solve_failing_from(iterations + 2, &session, &config),
    ] {
        let failed = failed.unwrap();
        assert_eq!(failed.report.stop, OfflineStop::FactorisationFailed);
        assert_same_poses(&failed, &once);
        assert_eq!(failed.landmark_costs, once.landmark_costs);
        let expected = OfflineBaReport {
            stop: failed.report.stop,
            iteration_ms: failed.report.iteration_ms.clone(),
            phase_ms: failed.report.phase_ms,
            ..once.report.clone()
        };
        assert_eq!(failed.report, expected);
    }
}

/// The report's cost terms sum to the cost, a 20 px mismatch sits past the
/// Huber knee, and the per-iteration drops add up to the tight stage's.
#[test]
fn the_report_splits_the_cost_and_logs_drops_per_iteration() {
    let mut session = synthetic_session(0.03);
    session.keyframes[4].observations[7].u += 20.0;
    let config = OfflineBaConfig {
        outlier_px: 1e6,
        tighten_from_iteration: 3,
        ..OfflineBaConfig::default()
    };
    let report = solve(&session, &config).report;
    for (terms, cost) in [
        (report.initial_terms, report.initial_cost),
        (report.final_terms, report.final_cost),
    ] {
        let sum = terms.visual_inlier
            + terms.visual_outlier
            + terms.inertial
            + terms.priors
            + terms.gauge;
        assert!((sum - cost).abs() <= 1e-9 * cost, "{sum} against {cost}");
    }
    assert!(report.initial_terms.visual_outlier > 0.0);
    assert_eq!(report.final_terms.visual_outlier, 0.0);
    assert_eq!(
        report.dropped_per_iteration.len(),
        report.iteration_ms.len()
    );
    assert_eq!(report.dropped_per_iteration[2], 1);
    assert_eq!(
        report.dropped_per_iteration.iter().sum::<usize>(),
        report.dropped_tight_outlier
    );
    assert_eq!(report.accepted_lambdas.len(), report.accepted_steps);
    assert_eq!(report.trials_per_iteration.len(), report.iteration_ms.len());
    assert!(report.trials_per_iteration.iter().all(|&t| t >= 1));
}

/// The solve observes gravity: told the wrong sign, it cannot reach the cost
/// of the truth on a rotating walk.
#[test]
fn a_flipped_gravity_is_not_absorbed_by_the_accel_bias() {
    let truth = solve(&sampled_session(0.0, Sampling::Rotating), &uncapped()).report;
    let mut flipped = sampled_session(0.0, Sampling::Rotating);
    flipped.gravity_world = GRAVITY.map(|g| -g);
    let flipped = solve(&flipped, &uncapped()).report;
    assert!(
        flipped.final_cost > 1e3 * truth.final_cost.max(1e-6),
        "final cost {:.3e} with gravity flipped, {:.3e} at the truth",
        flipped.final_cost,
        truth.final_cost
    );
}

#[test]
fn a_perturbed_rotating_start_converges_to_the_truth() {
    let session = sampled_session(0.03, Sampling::Rotating);
    let result = solve(&session, &uncapped());
    assert!(result.report.final_cost < 1e-6 * result.report.initial_cost);
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let truth = body_position(kf.timestamp_sec);
        let error = (pose.inverse().translation - truth).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// Keyframes of two seeds get no IMU edge between them: each is its own
/// component with its own gauge.
#[test]
fn no_imu_edge_crosses_a_reseed() {
    let mut session = synthetic_session(0.0);
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        kf.segment = u32::from(k >= 5);
        kf.observations.clear();
    }
    let config = OfflineBaConfig {
        max_iterations: 0,
        ..OfflineBaConfig::default()
    };
    assert_eq!(solve(&session, &config).report.components, 2);
}

/// The report says why the LM loop ended and counts the accepted steps
/// apart from the iteration index.
#[test]
fn the_report_names_why_the_solve_stopped() {
    let session = synthetic_session(0.03);
    let observations: usize = session
        .keyframes
        .iter()
        .map(|kf| kf.observations.len())
        .sum();
    let with = |config: OfflineBaConfig| solve(&session, &config).report;
    let not_run = with(OfflineBaConfig {
        max_iterations: 0,
        ..OfflineBaConfig::default()
    });
    assert_eq!(not_run.stop, OfflineStop::NotRun);
    assert_eq!(not_run.accepted_steps, 0);
    assert_eq!(not_run.observations, observations);

    let capped = with(OfflineBaConfig {
        max_iterations: 1,
        ..OfflineBaConfig::default()
    });
    assert_eq!(capped.stop, OfflineStop::IterationCap);
    assert_eq!(capped.accepted_steps, 1);

    // Exact data: the cost reaches its floor and, with no tolerance to stop
    // on, no damping lowers it.
    let floor = with(OfflineBaConfig {
        relative_cost_tolerance: f64::MIN_POSITIVE,
        ..uncapped()
    });
    assert_eq!(floor.stop, OfflineStop::NoDescent);
    assert!(floor.accepted_steps > 0);

    // A tolerance of 1 ends each stage at its first accepted step.
    let converged = with(OfflineBaConfig {
        relative_cost_tolerance: 1.0,
        ..uncapped()
    });
    assert_eq!(converged.stop, OfflineStop::Converged);
    assert!(converged.accepted_steps > 0);
    assert!(converged.accepted_steps <= converged.iterations);
    let line = converged.to_string();
    assert!(
        line.contains(&format!(
            "observations={observations} accepted={} stop=converged",
            converged.accepted_steps
        )),
        "{line}"
    );
}

/// The solve depends on the dump alone: two runs give the same bits.
#[test]
fn two_solves_of_one_session_agree_bit_for_bit() {
    let session = synthetic_session(0.03);
    let (a, b) = (solve(&session, &uncapped()), solve(&session, &uncapped()));
    assert_eq!(a.report.final_cost.to_bits(), b.report.final_cost.to_bits());
    for (pa, pb) in a.body_poses.iter().zip(&b.body_poses) {
        assert_eq!(pa.translation, pb.translation);
    }
}

#[test]
fn offline_settings_are_checked_by_field() {
    assert!(OfflineBaConfig::default().validate().is_ok());
    let refused = |config: OfflineBaConfig, field: &str| {
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
    };
    refused(
        OfflineBaConfig {
            tight_outlier_px: 20.0,
            ..OfflineBaConfig::default()
        },
        "offline_ba.tight_outlier_px",
    );
    for sigma_px in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        refused(
            OfflineBaConfig {
                stereo_depth_sigma: StereoDepthSigma::Disparity { sigma_px },
                ..OfflineBaConfig::default()
            },
            "offline_ba.stereo_depth_sigma",
        );
    }
    assert!(
        OfflineBaConfig {
            stereo_depth_sigma: StereoDepthSigma::Disparity { sigma_px: 0.25 },
            ..OfflineBaConfig::default()
        }
        .validate()
        .is_ok()
    );
    refused(
        OfflineBaConfig {
            calibration: OfflineCalibrationConfig {
                time_slices: 65,
                ..OfflineCalibrationConfig::default()
            },
            ..OfflineBaConfig::default()
        },
        "offline_ba.calibration.time_slices",
    );
    refused(
        OfflineBaConfig {
            calibration: OfflineCalibrationConfig {
                gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 1e-200 }),
                ..OfflineCalibrationConfig::default()
            },
            ..OfflineBaConfig::default()
        },
        "offline_ba.calibration.gyro_intrinsics.sigma",
    );
    refused(
        OfflineBaConfig {
            calibration: OfflineCalibrationConfig {
                camera_lens: CameraLens::Equidistant,
                ..OfflineCalibrationConfig::default()
            },
            ..OfflineBaConfig::default()
        },
        "offline_ba.calibration.camera_lens",
    );
    refused(
        OfflineBaConfig {
            threads: 0,
            ..OfflineBaConfig::default()
        },
        "offline_ba.threads",
    );
    refused(
        OfflineBaConfig {
            min_parallax_deg: -1.0,
            ..OfflineBaConfig::default()
        },
        "offline_ba.min_parallax_deg",
    );
    refused(
        OfflineBaConfig {
            reprojection_cauchy_px: Some(0.0),
            ..OfflineBaConfig::default()
        },
        "offline_ba.reprojection_cauchy_px",
    );
}

/// A Cauchy reprojection loss bounds a 20 px mismatch's cost by `c² ln`
/// instead of the Huber's linear tail, the terms still sum to the cost, and
/// the per-landmark costs sum to the visual terms.
#[test]
fn a_cauchy_loss_caps_a_mismatch_and_landmark_costs_sum_to_the_visual_cost() {
    let mut session = synthetic_session(0.03);
    session.keyframes[4].observations[7].u += 20.0;
    let off = OfflineBaConfig {
        outlier_px: 1e6,
        tight_outlier_px: 1e6,
        ..OfflineBaConfig::default()
    };
    let huber = solve(&session, &off);
    let cauchy = solve(
        &session,
        &OfflineBaConfig {
            reprojection_cauchy_px: Some(1.0),
            ..off
        },
    );
    for result in [&huber, &cauchy] {
        let terms = result.report.final_terms;
        let visual = terms.visual_inlier + terms.visual_outlier;
        let sum = visual + terms.inertial + terms.priors + terms.gauge;
        let cost = result.report.final_cost;
        assert!((sum - cost).abs() <= 1e-9 * cost, "{sum} against {cost}");
        let by_landmark: f64 = result.landmark_costs.iter().map(|(c, _)| c).sum();
        assert!((by_landmark - visual).abs() <= 1e-9 * visual.max(1e-12));
        assert_eq!(result.landmark_costs.len(), session.landmarks.len());
    }
    let mismatch = |r: &OfflineBaResult| r.landmark_costs[7].0;
    assert!(
        mismatch(&cauchy) < mismatch(&huber),
        "{} {}",
        mismatch(&cauchy),
        mismatch(&huber)
    );
    assert!(cauchy.report.final_terms.visual_outlier > 0.0);
}

/// The scale against finite differences of the equidistant map `r = f θ` on
/// the pinhole plane `ρ = f tan θ`.
#[test]
fn the_fisheye_scale_is_the_equidistant_maps_area_scale() {
    let session = synthetic_session(0.0);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, _) = Problem::new(
        &session,
        VisualInformation::default(),
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let camera = &problem.cameras[0];
    let raw = |u: f64, v: f64| {
        let (x, y) = ((u - CX) / FX, (v - CY) / FX);
        let tan = x.hypot(y);
        let k = FX * tan.atan() / tan;
        (k * x, k * y)
    };
    assert_eq!(camera.fisheye_pixels_per_pinhole_pixel([CX, CY]), 1.0);
    for (u, v) in [(CX + 90.0, CY), (CX + 400.0, CY - 200.0), (CX, CY + 1500.0)] {
        let h = 1e-3;
        let (a, b) = (raw(u + h, v), raw(u - h, v));
        let (c, d) = (raw(u, v + h), raw(u, v - h));
        let det = ((a.0 - b.0) * (c.1 - d.1) - (a.1 - b.1) * (c.0 - d.0)) / (4.0 * h * h);
        let scale = camera.fisheye_pixels_per_pinhole_pixel([u, v]);
        assert!((scale - det.sqrt()).abs() < 1e-6, "{scale} {}", det.sqrt());
    }
}

/// A wide observation weighs less and passes a larger pinhole error; one on
/// the axis keeps its weight.
#[test]
fn raw_fisheye_noise_scales_the_weight_and_the_error_alike() {
    let session = synthetic_session(0.01);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let build = || {
        Problem::new(
            &session,
            VisualInformation::default(),
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap()
    };
    let (plain, state) = build();
    let (mut raw, _) = build();
    raw.use_raw_fisheye_noise();
    for (o, (a, b)) in plain.observations.iter().zip(&raw.observations).enumerate() {
        let scale = plain.cameras[a.camera].fisheye_pixels_per_pinhole_pixel(a.pixel);
        assert!(scale <= 1.0);
        assert_eq!(b.inv_sigma, a.inv_sigma * scale);
        assert_eq!(
            raw.pixel_error(o, &state, &layout),
            plain.pixel_error(o, &state, &layout) * scale
        );
    }
    assert!(raw.observations.iter().any(|obs| obs.image_scale < 0.95));

    let initial_cost = |raw_fisheye_noise| {
        let config = OfflineBaConfig {
            raw_fisheye_noise,
            max_iterations: 0,
            ..OfflineBaConfig::default()
        };
        solve(&session, &config).report.initial_cost
    };
    assert!(initial_cost(true) < initial_cost(false));
}

/// `imu_noise` replaces the session's: the session's own values give the
/// bits of `None`, and a much tighter accel walk keeps the biases closer
/// together on a stream whose accel bias steps half way.
#[test]
fn an_imu_noise_override_replaces_the_sessions() {
    let mut session = synthetic_session(0.03);
    for sample in &mut session.imu {
        if sample.t > 1.0 {
            sample.accel[0] += 0.05;
        }
    }
    let [gyro_noise, accel_noise, gyro_bias_noise, accel_bias_noise] = session.rig.imu_noise;
    let own = ImuNoise {
        gyro_noise,
        accel_noise,
        gyro_bias_noise,
        accel_bias_noise,
    };
    let with = |imu_noise| {
        solve(
            &session,
            &OfflineBaConfig {
                imu_noise,
                ..uncapped()
            },
        )
    };
    let (loose, same) = (with(None), with(Some(own)));
    assert_eq!(
        loose.report.final_cost.to_bits(),
        same.report.final_cost.to_bits()
    );
    for (pa, pb) in loose.body_poses.iter().zip(&same.body_poses) {
        assert_eq!(pa.translation, pb.translation);
    }
    let tight = with(Some(ImuNoise {
        accel_bias_noise: 1e-3 * accel_bias_noise,
        ..own
    }));
    let (loose, tight) = (&loose.report, &tight.report);
    assert!(
        tight.accel_bias_span < 0.2 * loose.accel_bias_span,
        "accel bias span {} -> {}",
        loose.accel_bias_span,
        tight.accel_bias_span
    );
    assert!(loose.to_string().contains("accel_bias_span="), "{loose}");

    let refused = OfflineBaConfig {
        imu_noise: Some(ImuNoise {
            gyro_bias_noise: 0.0,
            ..own
        }),
        ..OfflineBaConfig::default()
    };
    let error = refused.validate().unwrap_err().to_string();
    assert!(
        error.contains("offline_ba.imu_noise.gyro_bias_noise"),
        "{error}"
    );
}

/// An edge model with every part off, or the session's own gravity
/// magnitude, gives the bits of `None`; a chunk walk without a chunk length
/// is refused.
#[test]
fn an_empty_imu_edge_model_keeps_the_bits() {
    let session = synthetic_session(0.03);
    let with = |imu_edge| {
        solve(
            &session,
            &OfflineBaConfig {
                imu_edge,
                ..uncapped()
            },
        )
    };
    let none = with(None);
    for model in [
        ImuEdgeModel::default(),
        ImuEdgeModel {
            gravity_magnitude: Some(Vec3F64::from_array(GRAVITY).length()),
            ..ImuEdgeModel::default()
        },
    ] {
        let same = with(Some(model));
        assert_eq!(
            none.report.final_cost.to_bits(),
            same.report.final_cost.to_bits()
        );
        for (pa, pb) in none.body_poses.iter().zip(&same.body_poses) {
            assert_eq!(pa.translation, pb.translation);
        }
    }
    let refused = OfflineBaConfig {
        imu_edge: Some(ImuEdgeModel {
            chunk_walk: Some(ChunkWalk {
                gyro: 2e-5,
                accel: 5e-3,
            }),
            ..ImuEdgeModel::default()
        }),
        ..OfflineBaConfig::default()
    };
    let error = refused.validate().unwrap_err().to_string();
    assert!(error.contains("offline_ba.imu_edge.chunk_walk"), "{error}");
    // The default walk, bias noise over one chunk, is a tie too: one small
    // enough that its in-chunk information overflows is refused.
    let tiny = ImuNoise {
        gyro_noise: 1e-3,
        accel_noise: 1e-2,
        gyro_bias_noise: 1e-160,
        accel_bias_noise: 1e-3,
    };
    let refused = OfflineBaConfig {
        imu_noise: Some(tiny),
        imu_edge: Some(ImuEdgeModel {
            bias_chunk_sec: Some(1.0),
            ..ImuEdgeModel::default()
        }),
        ..OfflineBaConfig::default()
    };
    let error = refused.validate().unwrap_err().to_string();
    assert!(
        error.contains("offline_ba.imu_edge.bias_chunk_sec"),
        "{error}"
    );
}

/// Bias chunks of 1 s on keyframes 0.25 s apart: an edge inside a chunk ties
/// the biases at a hundredth of the session's walk over one chunk, an edge
/// across a boundary at that walk; the whitening replaces the navigation
/// block by its diagonal sigmas.
#[test]
fn bias_chunks_and_whitening_set_the_edge_information() {
    let session = synthetic_session(0.0);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let edges = build_edges(&problem);
    let model = ImuEdgeModel {
        bias_chunk_sec: Some(1.0),
        whitening: Some(EdgeWhitening {
            rotation: (5e-4, 1e-4),
            velocity: (3e-3, 0.0),
            position: (1.5e-3, 1e-3),
        }),
        ..ImuEdgeModel::default()
    };
    let imu = ImuModel::new(&problem, layout.reintegrates(), Some(model));
    let pims = imu.integrate_all(&edges, &start, &layout);
    let (gyro_walk, accel_walk) = (
        problem.noise.gyro_bias_noise,
        problem.noise.accel_bias_noise,
    );
    let mut boundaries = 0;
    for (edge, pim) in edges.iter().zip(&pims) {
        let omega = imu.information(edge, pim);
        let crosses = (edge.t0 / 1.0).floor() != (edge.t1 / 1.0).floor();
        boundaries += usize::from(crosses);
        let tie = if crosses { 1.0 } else { 0.01 };
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b;
        assert!(close(omega[(9, 9)], (tie * gyro_walk).powi(-2)));
        assert!(close(omega[(14, 14)], (tie * accel_walk).powi(-2)));
        let dt: f64 = edge.t1 - edge.t0;
        assert!(close(omega[(0, 0)], (5e-4 * dt.sqrt() + 1e-4).powi(-2)));
        assert!(close(omega[(4, 4)], (3e-3 * dt.sqrt()).powi(-2)));
        assert!(close(
            omega[(8, 8)],
            (1.5e-3 * dt.powf(1.5) + 1e-3).powi(-2)
        ));
        assert_eq!(omega[(0, 3)], 0.0);
    }
    assert_eq!(
        boundaries, 2,
        "keyframes span 0-2 s: boundaries at 1 s and 2 s"
    );
}

/// Non-finite or degenerate dump values are refused by field, before any solve.
#[test]
fn a_degenerate_session_is_refused_by_field() {
    let refused = |edit: &dyn Fn(&mut SessionDump), field: &str| {
        let mut session = synthetic_session(0.03);
        edit(&mut session);
        let error = try_solve(&session, &uncapped());
        assert!(
            matches!(&error, Err(OfflineBaError::InvalidSession(what)) if what.contains(field)),
            "{field}: {error:?}"
        );
    };
    refused(&|s| s.gravity_world = [0.0; 3], "gravity_world");
    refused(&|s| s.gravity_world[1] = f64::NAN, "gravity_world");
    refused(
        &|s| s.imu[17].accel[0] = f64::NAN,
        "imu (non-finite sample)",
    );
    refused(
        &|s| s.imu[17].t = s.imu[16].t,
        "imu (stamps not increasing)",
    );
    refused(&|s| s.rig.imu_noise[2] = 0.0, "imu_noise");
    refused(&|s| s.rig.cameras[0].fx = 0.0, "camera intrinsics");
    refused(&|s| s.rig.cameras[0].fy = f64::NAN, "camera intrinsics");
    refused(
        &|s| s.keyframes[3].pose_cw.translation[1] = f64::NAN,
        "keyframe pose",
    );
    refused(
        &|s| s.keyframes[3].pose_cw.rotation_xyzw = [0.0, 0.0, 0.0, 2.0],
        "keyframe pose",
    );
    refused(&|s| s.keyframes[2].velocity_world[0] = f64::NAN, "velocity");
    refused(&|s| s.keyframes[2].bias_accel[2] = f64::INFINITY, "bias");
    refused(&|s| s.landmarks[4].position_world[0] = f64::NAN, "landmark");

    // Within 1e-6 of unit norm the quaternion is normalized, not refused.
    let mut session = synthetic_session(0.03);
    for q in &mut session.keyframes[3].pose_cw.rotation_xyzw {
        *q *= 1.0 + 1e-9;
    }
    assert!(try_solve(&session, &uncapped()).is_ok());
}

fn focal_config(time_slices: usize, value_sigma: f64) -> OfflineBaConfig {
    OfflineBaConfig {
        calibration: OfflineCalibrationConfig {
            time_slices,
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 1.0,
                value_sigma,
            }),
            ..OfflineCalibrationConfig::default()
        },
        ..uncapped()
    }
}

/// Every slice's focal is checked, not slice 0's alone.
#[test]
fn a_mirrored_focal_in_any_slice_is_inadmissible() {
    let config = focal_config(2, 0.01).calibration;
    let layout = Layout::offline(&config, 1);
    let mut calibration = super::super::ba::calibration_states::Calibration::zero(&layout);
    assert!(calibration.is_admissible(&layout));
    calibration.values[layout.focal_at(0, 1).unwrap()] = -1.5;
    assert!(!calibration.is_admissible(&layout));
}

/// Pixels mirrored through the principal point (`1 + s = -0.5`) under a
/// loose prior: no accepted step crosses `1 + s = 0`.
#[test]
fn a_mirrored_focal_is_never_accepted() {
    let mut session = synthetic_session(0.0);
    for obs in session
        .keyframes
        .iter_mut()
        .flat_map(|kf| &mut kf.observations)
    {
        obs.u = (CX - 0.5 * (f64::from(obs.u) - CX)) as f32;
        obs.v = (CY - 0.5 * (f64::from(obs.v) - CY)) as f32;
    }
    let config = OfflineBaConfig {
        outlier_px: 1e6,
        tight_outlier_px: 1e6,
        ..focal_config(2, 10.0)
    };
    let report = solve(&session, &config).report;
    let focal = &report.camera_focal_pct[0];
    assert!(focal.iter().all(|pct| *pct > -100.0), "{focal:?} %");
}

/// The synthetic session with each observation's exact stereo depth.
fn session_with_depths() -> SessionDump {
    let mut session = synthetic_session(0.0);
    let landmarks = wall();
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        let t = 0.25 * k as f64;
        let truth = Pose3d::new(kornia_algebra::Mat3F64::IDENTITY, -body_position(t));
        for obs in &mut kf.observations {
            let z = truth.transform_point(&landmarks[obs.landmark as usize]).z;
            obs.depth = Some(z as f32);
        }
    }
    session
}

/// `Disparity` weights each depth row by `z²·σ_d/(f·b)`, with `f·b` from the
/// session's rectified pair; `Fixed` keeps `max(0.05·z, 0.02 m)`.
#[test]
fn the_depth_rows_follow_the_stereo_depth_sigma() {
    let mut session = session_with_depths();
    let mut second = session.rig.cameras[0].clone();
    second.primary_from_camera.translation = [0.1, 0.0, 0.0];
    session.rig.cameras.push(second);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 2);
    let bf = (FX * 0.1) as f32;
    for (model, sigma) in [
        (
            StereoDepthSigma::Fixed,
            (|z: f32, _bf: f32| (0.05 * z).max(0.02)) as fn(f32, f32) -> f32,
        ),
        (
            StereoDepthSigma::Disparity { sigma_px: 1.0 },
            |z: f32, bf: f32| (z * z / bf).max(0.02),
        ),
    ] {
        let (problem, _) = Problem::new(&session, VisualInformation::Unit, model, &layout).unwrap();
        let mut rows = 0;
        for (z, inv_sigma) in problem.observations.iter().filter_map(|o| o.depth) {
            let want = 1.0 / f64::from(sigma(z as f32, bf));
            assert!(
                (inv_sigma - want).abs() <= 1e-5 * want,
                "{model:?} z {z}: {inv_sigma} vs {want}"
            );
            rows += 1;
        }
        assert!(rows > 0, "{model:?}: no depth rows");
    }
}

/// `f·b` exists only for a rectified pair: on any other rig `Disparity`
/// keeps the `Fixed` weights, as the local path does.
#[test]
fn a_rig_that_is_not_a_rectified_pair_keeps_the_fixed_depth_sigma() {
    let base = session_with_depths();
    let pair = |edit: fn(&mut SessionCamera)| {
        let mut session = base.clone();
        let mut second = session.rig.cameras[0].clone();
        second.primary_from_camera.translation = [0.1, 0.0, 0.0];
        edit(&mut second);
        session.rig.cameras.push(second);
        session
    };
    let mut three = pair(|_| {});
    three.rig.cameras.push(three.rig.cameras[1].clone());
    let rigs = [
        ("one camera", base.clone()),
        (
            "vertical baseline",
            pair(|c| c.primary_from_camera.translation = [0.0, 0.1, 0.0]),
        ),
        (
            "baseline along -x",
            pair(|c| c.primary_from_camera.translation = [-0.1, 0.0, 0.0]),
        ),
        (
            "forward offset",
            pair(|c| c.primary_from_camera.translation[2] = 0.01),
        ),
        (
            "rotated",
            pair(|c| c.primary_from_camera.rotation_xyzw = [0.0, 0.01, 0.0, 1.0]),
        ),
        ("other focal", pair(|c| c.fx += 1.0)),
        ("three cameras", three),
    ];
    for (name, session) in rigs {
        assert_eq!(session.rig.stereo_bf(), None, "{name}");
        let layout = Layout::offline(
            &OfflineCalibrationConfig::default(),
            session.rig.cameras.len(),
        );
        let depth_rows = |model| {
            let (problem, _) =
                Problem::new(&session, VisualInformation::Unit, model, &layout).unwrap();
            let rows: Vec<f64> = problem
                .observations
                .iter()
                .filter_map(|o| o.depth)
                .map(|d| d.1)
                .collect();
            rows
        };
        let fixed = depth_rows(StereoDepthSigma::Fixed);
        assert!(!fixed.is_empty(), "{name}: no depth rows");
        assert_eq!(
            depth_rows(StereoDepthSigma::Disparity { sigma_px: 1.0 }),
            fixed,
            "{name}"
        );
    }
}

/// A rotation state keeps the depth rows (the depth along the turned axis is
/// what they measure); only a focal state, which biases `f·B/d`, drops them.
#[test]
fn only_a_focal_state_drops_the_depth_rows() {
    let session = session_with_depths();
    let depth_rows = |calibration: OfflineCalibrationConfig| {
        let layout = Layout::offline(&calibration, 1);
        let (problem, _) = Problem::new(
            &session,
            VisualInformation::Unit,
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap();
        let kept = problem.observations.iter().filter(|o| o.depth.is_some());
        (kept.count(), problem.observations.len())
    };
    let rotation = RotationSlicePrior {
        step_sigma_deg: 0.05,
        value_sigma_deg: 1.0,
    };
    let focal = FocalSlicePrior {
        step_sigma: 5e-4,
        value_sigma: 0.01,
    };
    let (kept, all) = depth_rows(OfflineCalibrationConfig {
        camera_rotation: Some(rotation),
        ..OfflineCalibrationConfig::default()
    });
    assert_eq!(kept, all, "rotation alone kept {kept} of {all} depth rows");
    let (kept, _) = depth_rows(OfflineCalibrationConfig {
        camera_rotation: Some(rotation),
        camera_focal: Some(focal),
        ..OfflineCalibrationConfig::default()
    });
    assert_eq!(kept, 0);
}

/// A segment that never initialised the IMU gets no IMU edge: 4 edges in
/// segment 0 (k 0..4), none in segment 1 (k 5..8).
#[test]
fn a_segment_without_imu_initialisation_gets_no_imu_edge() {
    let mut session = synthetic_session(0.0);
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        kf.segment = u32::from(k >= 5);
        kf.imu_initialized = k < 5;
    }
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, _) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let edges = super::imu_edges::build_edges(&problem);
    assert_eq!(edges.len(), 4);
    assert!(edges.iter().all(|e| e.to < 5));
}

/// An initialised keyframe held at rest by a re-seed starts from its own
/// zero velocity and estimated bias, not a difference across the re-seed.
#[test]
fn a_keyframe_at_rest_keeps_its_velocity_and_bias() {
    let mut session = synthetic_session(0.0);
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        kf.segment = u32::from(k >= 5);
    }
    session.keyframes[5].velocity_world = [0.0; 3];
    session.keyframes[5].bias_gyro = [0.01, -0.02, 0.005];
    session.keyframes[5].bias_accel = [0.1, 0.0, -0.05];
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (_, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let kf = &start.keyframes[5];
    assert_eq!(kf.velocity, Vec3F64::ZERO);
    assert_eq!(kf.bias.gyro.to_array(), [0.01, -0.02, 0.005]);
    assert_eq!(kf.bias.accel.to_array(), [0.1, 0.0, -0.05]);
}

/// Rows of one gauge, over every keyframe they read.
fn gauge_row_count(problem: &Problem, anchor: &super::gauge::GaugeAnchor, state: &State) -> usize {
    problem
        .gauge_rows(anchor, state)
        .iter()
        .map(|(_, rows)| rows.len())
        .sum()
}

/// A component with no IMU edge holds roll and pitch, and without a depth
/// row its scale; an inertial one keeps position and yaw.
#[test]
fn a_component_without_imu_holds_rotation_and_scale() {
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let rows = |session: &SessionDump, inertial: bool| {
        let (problem, start) = Problem::new(
            session,
            VisualInformation::Unit,
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap();
        let pairs: Vec<(usize, usize)> = super::imu_edges::build_edges(&problem)
            .iter()
            .map(|e| (e.from, e.to))
            .filter(|_| inertial)
            .collect();
        let anchors = problem.gauge_anchors(&pairs, &problem.observers(), &start);
        assert_eq!(anchors.len(), 1);
        gauge_row_count(&problem, &anchors[0], &start)
    };
    assert_eq!(rows(&synthetic_session(0.03), true), 4);
    assert_eq!(rows(&session_with_depths(), false), 6);
    assert_eq!(rows(&synthetic_session(0.03), false), 7);
}

/// The rotation and scale rows of a visual-only component are the
/// derivatives of their residuals under the solver's right perturbation.
#[test]
fn the_visual_gauge_rows_are_their_residual_derivatives() {
    let session = synthetic_session(0.03);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let anchors = problem.gauge_anchors(&[], &problem.observers(), &start);
    let anchor = &anchors[0];
    assert!(anchor.holds_full_rotation() && anchor.holds_scale());
    let landmarks = vec![Vec3F64::ZERO; start.landmarks.len()];
    let step = |k: usize, d: usize, h: f64| {
        let mut dx = vec![0.0; 15 * start.keyframes.len()];
        dx[15 * k + d] = h;
        dx
    };
    // Move every keyframe off its start so no residual sits at zero.
    let mut moved = vec![0.0; 15 * start.keyframes.len()];
    for (i, v) in moved.iter_mut().enumerate() {
        if i % 15 < 6 {
            *v = 0.05 * ((i * 7919) % 13) as f64 / 13.0 - 0.025;
        }
    }
    let moved = start.retracted(&moved, &landmarks, &[]);
    let h = 1e-6;
    for (group, (k, rows)) in problem.gauge_rows(anchor, &moved).into_iter().enumerate() {
        for (r, (_, analytic)) in rows.iter().enumerate() {
            for (d, &column) in analytic.iter().enumerate() {
                let at = |h: f64| {
                    let state = moved.retracted(&step(k, d, h), &landmarks, &[]);
                    problem.gauge_rows(anchor, &state)[group].1[r].0
                };
                let numeric = (at(h) - at(-h)) / (2.0 * h);
                assert!(
                    (numeric - column).abs() <= 1e-4 * numeric.abs().max(1.0),
                    "group {group} row {r} column {d}: numeric {numeric:.6e}, row {column:.6e}"
                );
            }
        }
    }
}

/// A mono visual-only session (no IMU edge, no depth) solves from a 3 cm
/// perturbed start with its anchor's attitude and its scale held.
#[test]
fn a_visual_only_component_keeps_its_attitude_and_scale() {
    let mut session = synthetic_session(0.03);
    for kf in &mut session.keyframes {
        kf.imu_initialized = false;
    }
    let result = solve(&session, &uncapped());
    let report = &result.report;
    assert!(report.final_cost < 1e-6 * report.initial_cost, "{report}");
    let start: Vec<Pose3d> = session
        .keyframes
        .iter()
        .map(|kf| kf.pose_cw.to_pose())
        .collect();
    let turn = rotation_angle(&(start[0].rotation.transpose() * result.body_poses[0].rotation));
    assert!(turn < 1e-9, "anchor turned {turn:e} rad");
    let distance = |poses: &[Pose3d]| {
        let origin = poses[0].inverse().translation;
        poses
            .iter()
            .map(|p| (p.inverse().translation - origin).length())
            .fold(0.0, f64::max)
    };
    let (before, after) = (distance(&start), distance(&result.body_poses));
    assert!((after - before).abs() < 1e-6, "scale {before} -> {after}");
}

fn rotation_angle(rotation: &kornia_algebra::Mat3F64) -> f64 {
    kornia_algebra::SO3F64::from_matrix(rotation).log().length()
}

/// Two seeds joined only by a 5 px observation: the tight stage drops it at
/// the first iteration, before a step could absorb it, and splits the
/// problem; each half then gets its own gauge.
#[test]
fn a_component_split_by_the_tight_stage_gets_its_own_gauge() {
    let mut session = synthetic_session(0.0);
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        let second = k >= 5;
        kf.segment = u32::from(second);
        let bridge = k == 5;
        kf.observations
            .retain(|o| (o.landmark >= 15) == second || (bridge && o.landmark == 0));
        if bridge {
            let joint = kf
                .observations
                .iter_mut()
                .find(|o| o.landmark == 0)
                .unwrap();
            joint.u += 5.0;
        }
    }
    let config = OfflineBaConfig {
        tighten_from_iteration: 1,
        ..OfflineBaConfig::default()
    };
    let report = solve(&session, &config).report;
    assert_eq!(report.dropped_tight_outlier, 1);
    assert_eq!(report.components, 2);
}

/// A budget below `tighten_from_iteration` still runs the tight stage, on
/// its last iteration.
#[test]
fn the_last_iteration_runs_the_tight_stage() {
    let mut session = synthetic_session(0.0);
    session.keyframes[4].observations[7].u += 5.0;
    let config = OfflineBaConfig {
        max_iterations: 1,
        ..OfflineBaConfig::default()
    };
    let report = solve(&session, &config).report;
    assert_eq!(report.stop, OfflineStop::IterationCap);
    assert_eq!(report.dropped_tight_outlier, 1);
}

/// Readings with a gyro bias of 0.05 rad/s and an accel bias of 0.1 m/s²,
/// solved from zero biases: the first-order correction leaves its range, so
/// the edges are re-integrated and the solve still reaches the truth.
#[test]
fn a_large_bias_change_is_reintegrated() {
    let mut session = sampled_session(0.03, Sampling::Rotating);
    for sample in &mut session.imu {
        for (g, b) in sample.gyro.iter_mut().zip([0.05, -0.03, 0.02]) {
            *g += b;
        }
        for (a, b) in sample.accel.iter_mut().zip([0.1, -0.05, 0.08]) {
            *a += b;
        }
    }
    let result = solve(&session, &uncapped());
    let report = &result.report;
    assert!(report.imu_reintegrated > 0, "{report}");
    assert!(report.final_cost < 1e-6 * report.initial_cost, "{report}");
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let truth = body_position(kf.timestamp_sec);
        let error = (pose.inverse().translation - truth).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// Checks observation `o`'s rows against central differences of its
/// whitened residual (no kernel): pose `[ρ ω]`, point and calibration.
fn check_observation_rows(problem: &Problem, state: &State, layout: &Layout, o: usize) {
    let rows = problem.linearize_observation(o, state, layout);
    let obs = &problem.observations[o];
    let n_kf = 15 * state.keyframes.len();
    let residual = |state: &State| problem.linearize_observation(o, state, layout).residual;
    let h = 1e-7;
    let numeric = |at: &dyn Fn(f64) -> State| (residual(&at(h)) - residual(&at(-h))) / (2.0 * h);
    let close = |numeric: f64, analytic: f64, what: &str| {
        assert!(
            (numeric - analytic).abs() <= 1e-5 * numeric.abs().max(analytic.abs()).max(1.0),
            "observation {o} {what}: numeric {numeric:.6e}, row {analytic:.6e}"
        );
    };
    let zero_landmarks = vec![Vec3F64::ZERO; state.landmarks.len()];
    let zero_calibration = vec![0.0; layout.len];
    for d in 0..6 {
        let at = |h: f64| {
            let mut dx = vec![0.0; n_kf];
            dx[15 * obs.keyframe + d] = h;
            state.retracted(&dx, &zero_landmarks, &zero_calibration)
        };
        let n = numeric(&at);
        for r in 0..3 {
            close(n[r], rows.j_pose[(r, d)], &format!("pose {d} row {r}"));
        }
    }
    for d in 0..3 {
        let at = |h: f64| {
            let mut dl = zero_landmarks.clone();
            let mut e = [0.0; 3];
            e[d] = h;
            dl[obs.landmark] = Vec3F64::from_array(e);
            state.retracted(&vec![0.0; n_kf], &dl, &zero_calibration)
        };
        let n = numeric(&at);
        for r in 0..3 {
            close(n[r], rows.j_point[(r, d)], &format!("point {d} row {r}"));
        }
    }
    // Every layout column, so one the rows leave out compares as zero.
    for column in 0..layout.len {
        let j = rows
            .calibration()
            .find(|&(at, _)| at == column)
            .map_or(kornia_algebra::SVecF64::<3>::zeros(), |(_, j)| *j);
        let at = |h: f64| {
            let mut dc = zero_calibration.clone();
            dc[column] = h;
            state.retracted(&vec![0.0; n_kf], &zero_landmarks, &dc)
        };
        let n = numeric(&at);
        for r in 0..3 {
            close(n[r], j[r], &format!("calibration column {column} row {r}"));
        }
    }
}

fn rotation_and_focal(time_slices: usize) -> OfflineCalibrationConfig {
    OfflineCalibrationConfig {
        time_slices,
        camera_rotation: Some(RotationSlicePrior {
            step_sigma_deg: 1.0,
            value_sigma_deg: 5.0,
        }),
        camera_focal: Some(FocalSlicePrior {
            step_sigma: 0.1,
            value_sigma: 0.1,
        }),
        ..OfflineCalibrationConfig::default()
    }
}

/// The visual rows match central differences at a turned, rescaled camera
/// off the truth: pose, point, rotation offset and focal of either lens.
#[test]
fn the_visual_rows_are_their_residual_derivatives() {
    for lens in [CameraLens::Pinhole, CameraLens::Equidistant] {
        for fy in [FX, 1.1 * FX] {
            check_visual_rows(lens, fy);
        }
    }
}

fn check_visual_rows(lens: CameraLens, fy: f64) {
    let mut session = session_with_depths();
    session.rig.cameras[0].fy = fy;
    let layout = Layout::offline(&rotation_and_focal(1), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let mut problem = problem.without_kernels();
    problem.use_lens(lens);
    let mut calibration = vec![0.0; layout.len];
    let theta = layout.rotation_at(0, 0).unwrap();
    calibration[theta..theta + 3].copy_from_slice(&[0.01, -0.02, 0.015]);
    calibration[layout.focal_at(0, 0).unwrap()] = 0.01;
    let mut dx = vec![0.0; 15 * start.keyframes.len()];
    for (i, v) in dx.iter_mut().enumerate() {
        if i % 15 < 6 {
            *v = 0.02 * ((i * 7919) % 11) as f64 / 11.0 - 0.01;
        }
    }
    let landmarks = vec![Vec3F64::new(0.01, -0.02, 0.03); start.landmarks.len()];
    let state = start.retracted(&dx, &landmarks, &calibration);
    for o in (0..problem.observations.len()).step_by(17) {
        check_observation_rows(&problem, &state, &layout, o);
    }
}

/// Two views keep the noise along the one direction their four rows do not
/// span, here from the rows' minors. A camera that moves towards the point
/// changes each view's part of it, and so do unequal sigmas.
#[test]
fn a_residuals_median_follows_the_views_of_its_track() {
    // Whitened rows of a camera at `(x, 0, z)` that sees the point (1, 0.5, 4).
    let view = |x: f64, z: f64, inv_sigma: f64| {
        let (p, s) = ([1.0 - x, 0.5, 4.0 - z], FX * inv_sigma / (4.0 - z));
        let mut j = SMatF64::<3, 3>::zeros();
        (j[(0, 0)], j[(0, 2)]) = (s, -s * p[0] / p[2]);
        (j[(1, 1)], j[(1, 2)]) = (s, -s * p[1] / p[2]);
        j
    };
    let octave_6 = 1.2_f64.powi(-6);
    let first = view(0.0, 0.0, 1.0);
    // Sideways, towards the point, and towards it with a coarser last view.
    for last in [
        view(1.0, 0.0, 1.0),
        view(0.0, 2.0, 1.0),
        view(0.0, 2.0, octave_6),
    ] {
        let row = |r: usize| {
            let j = if r < 2 { &first } else { &last };
            Vec3F64::new(j[(r % 2, 0)], j[(r % 2, 1)], j[(r % 2, 2)])
        };
        let minor = |a, b, c| row(a).dot(row(b).cross(row(c)));
        let free = [
            minor(1, 2, 3),
            minor(0, 2, 3),
            minor(0, 1, 3),
            minor(0, 1, 2),
        ];
        let length = free.iter().map(|n| n * n).sum::<f64>().sqrt();
        let medians = unit_medians(&[first, last]);
        for (i, median) in medians.into_iter().enumerate() {
            let expected = 0.674_49 * free[2 * i].hypot(free[2 * i + 1]) / length;
            assert!((median - expected).abs() < 1e-4, "{median} {expected}");
        }
    }
    // The point takes little from any one of many views.
    let many: Vec<_> = (0..200)
        .map(|i| view(0.01 * f64::from(i), 0.0, 1.0))
        .collect();
    assert!((unit_medians(&many)[100] - (2.0 * 2.0_f64.ln()).sqrt()).abs() < 0.01);
}

/// Counting in raw image pixels halves both the error and the sigmas of an
/// image at half the scale, and the noise measured in it is half as large.
#[test]
fn the_measured_noise_counts_the_image_scale_once() {
    let session = synthetic_session(0.01);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let build = || {
        Problem::new(
            &session,
            VisualInformation::default(),
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap()
    };
    let (plain, state) = build();
    let (mut raw, _) = build();
    for obs in &mut raw.observations {
        obs.image_scale = 0.5;
        obs.inv_sigma *= 0.5;
    }
    let sigma = plain.measured_noise_px(&state, &layout).unwrap();
    assert_eq!(raw.measured_noise_px(&state, &layout), Some(0.5 * sigma));
}

/// A stereo depth holds the point too, so its track says less of the noise:
/// the measurement is that of the other tracks, and none without them.
#[test]
fn the_measured_noise_leaves_tracks_with_a_depth_out() {
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let measured = |kept: &dyn Fn(&mut SessionObservation) -> bool| {
        let mut session = session_with_depths();
        add_pixel_noise(&mut session, 0.3, 0);
        for kf in &mut session.keyframes {
            kf.observations.retain_mut(kept);
        }
        let (problem, state) = Problem::new(
            &session,
            VisualInformation::default(),
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap();
        problem.measured_noise_px(&state, &layout)
    };
    let some_with = measured(&|obs| {
        obs.depth = obs.depth.filter(|_| obs.landmark < 10);
        true
    });
    let others_alone = measured(&|obs| {
        obs.depth = None;
        obs.landmark >= 10
    });
    assert!(others_alone.is_some());
    assert_eq!(some_with, others_alone);
    assert_eq!(measured(&|_| true), None);
}

/// Under the measured noise the rows are the gradient of the cost, and a small
/// residual counts `1 / σ²` times as much as at 1 px.
#[test]
fn the_measured_noise_weights_the_cost_and_the_rows_alike() {
    let session = synthetic_session(0.0);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let new = || {
        Problem::new(
            &session,
            VisualInformation::Unit,
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap()
    };
    let ((unit, start), (measured, _)) = (new(), new());
    measured.use_measured_noise(0.25);
    let still = vec![0.0; 15 * start.keyframes.len()];
    let moved = |by: Vec3F64| start.retracted(&still, &vec![by; start.landmarks.len()], &[]);
    let near = moved(Vec3F64::new(1e-5, 0.0, 0.0));
    let ratio = measured.observation_cost_split(0, &near, &layout).0
        / unit.observation_cost_split(0, &near, &layout).0;
    assert!((ratio - 16.0).abs() < 1e-3, "{ratio}");

    // About 1 px off: past the kernel's knee at 0.6 px.
    let at = Vec3F64::new(0.01, -0.004, 0.0);
    let rows = measured.linearize_observation(0, &moved(at), &layout);
    let gradient = rows.j_point.transpose() * rows.residual;
    for d in 0..3 {
        let mut step = [0.0; 3];
        step[d] = 1e-6;
        let step = Vec3F64::from_array(step);
        let cost = |by| measured.observation_cost_split(0, &moved(by), &layout).0;
        let numeric = (cost(at + step) - cost(at - step)) / 2e-6;
        assert!(
            (numeric - gradient[d]).abs() < 1e-5 * numeric.abs().max(1.0),
            "{d}: {numeric} against {}",
            gradient[d]
        );
    }
}

/// A point whose depth is clamped (`|z| < 1e-3`): the projection does not
/// move with its depth, and the rows say so.
#[test]
fn a_clamped_projection_has_no_depth_derivative() {
    let mut session = session_with_depths();
    session.landmarks[0].position_world = [0.0002, 0.0001, 0.0005];
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let problem = problem.without_kernels();
    let o = problem.by_landmark[0][0];
    assert_eq!(problem.observations[o].keyframe, 0);
    check_observation_rows(&problem, &start, &layout, o);
}

/// The rotating walk seen by a camera turned by `Exp(theta)` and with focal
/// scale `1 + s`: what a drifted calibration measures.
fn session_seen_through(theta: Vec3F64, s: f64, lens: CameraLens) -> SessionDump {
    let mut session = sampled_session(0.0, Sampling::Rotating);
    let landmarks = wall();
    let r_off = kornia_algebra::SO3F64::exp(theta).matrix();
    for kf in &mut session.keyframes {
        let t = kf.timestamp_sec;
        let r_bw = body_rotation(t, Sampling::Rotating).transpose();
        let truth = Pose3d::new(r_bw, r_bw * -body_position(t));
        for obs in &mut kf.observations {
            let c = r_off * truth.transform_point(&landmarks[obs.landmark as usize]);
            let (x, y) = (c.x / c.z, c.y / c.z);
            let r = x.hypot(y);
            let scale = match lens {
                CameraLens::Equidistant if r > 0.0 => ((1.0 + s) * r.atan()).tan() / r,
                _ => 1.0 + s,
            };
            obs.u = (scale * FX * x + CX) as f32;
            obs.v = (scale * FX * y + CY) as f32;
        }
    }
    session
}

/// A 0.5° rotation offset and a +1 % focal are recovered from a zero start,
/// for either lens, also when a second round triangulates lost landmarks.
#[test]
fn a_known_rotation_offset_and_focal_are_recovered() {
    for lens in [CameraLens::Pinhole, CameraLens::Equidistant] {
        for outlier_rounds in [1, 2] {
            check_rotation_and_focal_recovered(lens, outlier_rounds);
        }
    }
}

fn check_rotation_and_focal_recovered(lens: CameraLens, outlier_rounds: usize) {
    let theta = Vec3F64::new(1.0, 1.0, 0.0) * (0.5f64.to_radians() / 2f64.sqrt());
    let mut session = session_seen_through(theta, 0.01, lens);
    if outlier_rounds > 1 {
        // Far enough off that the first round drops every view of it.
        session.landmarks[0].position_world[0] += 5.0;
    }
    // Priors loose enough that the data, not the pull to zero, decide.
    let config = OfflineBaConfig {
        calibration: OfflineCalibrationConfig {
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 90.0,
                value_sigma_deg: 90.0,
            }),
            camera_focal: Some(FocalSlicePrior {
                step_sigma: 1.0,
                value_sigma: 1.0,
            }),
            camera_lens: lens,
            ..rotation_and_focal(1)
        },
        outlier_rounds,
        ..uncapped()
    };
    let result = solve(&session, &config);
    let report = &result.report;
    if outlier_rounds > 1 {
        let views = (session.keyframes.iter().flat_map(|kf| &kf.observations))
            .filter(|obs| obs.landmark == 0)
            .count();
        assert_eq!(result.landmark_costs[0].1, views, "{lens:?}: landmark 0");
    }
    assert!(
        report.final_cost < 1e-3,
        "{lens:?}: cost {}",
        report.final_cost
    );
    let (rotation, focal) = (
        report.camera_rotation_deg[0][0],
        report.camera_focal_pct[0][0],
    );
    assert!((rotation - 0.5).abs() < 0.02, "rotation offset {rotation}°");
    assert!((focal - 1.0).abs() < 0.05, "focal {focal} %");
}

/// With a 0.5° camera rotation offset and a camera mounted off the body
/// (rotated and translated), the `FactoryRig` export gives body poses whose
/// factory extrinsic yields the camera's true pose,
/// `T_cw = R(θ) · T_cb · T_bw`; the solved body poses miss it by the offset.
#[test]
fn the_factory_rig_export_carries_the_rotation_offset() {
    use kornia_algebra::SO3F64;
    let theta = Vec3F64::new(1.0, 1.0, 0.0) * (0.5f64.to_radians() / 2f64.sqrt());
    let camera_from_body = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.05, -0.08, 0.1)).matrix(),
        Vec3F64::new(0.05, -0.02, 0.01),
    );
    let r_off = Pose3d::new(SO3F64::exp(theta).matrix(), Vec3F64::ZERO);
    let body_bw = |t: f64| {
        let r_bw = body_rotation(t, Sampling::Rotating).transpose();
        Pose3d::new(r_bw, r_bw * -body_position(t))
    };
    let truth_cw = |t: f64| r_off.compose(&camera_from_body).compose(&body_bw(t));
    let mut session = sampled_session(0.0, Sampling::Rotating);
    session.rig.camera_to_body = Some(SessionPose::from_pose(&camera_from_body.inverse()));
    let landmarks = wall();
    for kf in &mut session.keyframes {
        let t = kf.timestamp_sec;
        kf.pose_cw = SessionPose::from_pose(&camera_from_body.compose(&body_bw(t)));
        kf.observations = observations(&landmarks, &truth_cw(t));
    }
    let config = |export| OfflineBaConfig {
        export,
        calibration: OfflineCalibrationConfig {
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 90.0,
                value_sigma_deg: 90.0,
            }),
            ..rotation_and_focal(1)
        },
        ..uncapped()
    };
    // Worst camera rotation (°) and position (m) error under the factory rig.
    let worst = |export| {
        let poses = solve(&session, &config(export)).body_poses;
        session
            .keyframes
            .iter()
            .zip(&poses)
            .fold((0.0f64, 0.0f64), |(rot, pos), (kf, pose)| {
                let truth = truth_cw(kf.timestamp_sec);
                let camera = camera_from_body.compose(pose);
                let d = camera.rotation * truth.rotation.transpose();
                let trace = d.col(0).x + d.col(1).y + d.col(2).z;
                let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
                let centre = |p: &Pose3d| p.rotation.transpose() * -p.translation;
                let gap = (centre(&camera) - centre(&truth)).length();
                (rot.max(angle), pos.max(gap))
            })
    };
    let factory = worst(OfflineExport::FactoryRig);
    let solved = worst(OfflineExport::Solved);
    assert!(factory.0 < 0.05, "factory-rig export off by {}°", factory.0);
    assert!(
        factory.1 < 1e-3,
        "factory-rig camera off by {} m",
        factory.1
    );
    assert!(solved.0 > 0.4, "solved export off by only {}°", solved.0);
}

/// Gyro readings 2 % short on x, under a prior loose enough that the data
/// decide: the gyro-intrinsics columns recover the scale and lower the
/// whitened rotation residual below a solve without them.
#[test]
fn a_gyro_scale_error_is_recovered() {
    let mut session = sampled_session(0.0, Sampling::Rotating);
    for sample in &mut session.imu {
        sample.gyro[0] /= 1.02;
    }
    let with_gyro = OfflineBaConfig {
        calibration: OfflineCalibrationConfig {
            gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 10.0 }),
            ..OfflineCalibrationConfig::default()
        },
        ..uncapped()
    };
    let calibrated = solve(&session, &with_gyro).report;
    let plain = solve(&session, &uncapped()).report;
    let (scale, shear) = (
        calibrated.gyro_scale_pct.unwrap(),
        calibrated.gyro_shear_mrad.unwrap(),
    );
    assert!((scale[0] - 2.0).abs() < 0.05, "gyro scale {scale:?} %");
    assert!(
        scale[1..].iter().all(|s| s.abs() < 0.05),
        "gyro scale {scale:?} %"
    );
    assert!(
        shear.iter().all(|s| s.abs() < 0.5),
        "gyro shear {shear:?} mrad"
    );
    assert!(
        calibrated.imu_rot_whitened < 0.1 * plain.imu_rot_whitened,
        "rotation residual {} with the gyro state, {} without",
        calibrated.imu_rot_whitened,
        plain.imu_rot_whitened
    );
}

/// The online IMU chain restarted at keyframe 6 (a relocalization jump): no
/// edge joins it to keyframe 5.
#[test]
fn no_imu_edge_joins_a_chain_restart() {
    let mut session = synthetic_session(0.0);
    session.keyframes[6].imu_chain_start = true;
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, _) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let edges = super::imu_edges::build_edges(&problem);
    assert_eq!(edges.len(), 7);
    assert!(edges.iter().all(|e| e.to != 6));
}

/// Every IMU edge reads the camera-to-IMU extrinsic: a dump without one is
/// refused by name, not solved through an identity.
#[test]
fn a_session_without_an_imu_extrinsic_is_refused() {
    let mut session = synthetic_session(0.03);
    session.rig.camera_to_body = None;
    let error = try_solve(&session, &uncapped());
    assert!(
        matches!(error, Err(OfflineBaError::NoImuExtrinsic)),
        "{error:?}"
    );
}

/// A non-finite stereo depth or pixel is refused, not weighted into a NaN
/// cost.
#[test]
fn a_non_finite_observation_is_refused() {
    for edit in [
        |o: &mut SessionObservation| o.depth = Some(f32::INFINITY),
        |o: &mut SessionObservation| o.u = f32::NAN,
    ] {
        let mut session = session_with_depths();
        edit(&mut session.keyframes[2].observations[3]);
        let error = try_solve(&session, &uncapped());
        assert!(
            matches!(&error, Err(OfflineBaError::InvalidSession(what)) if what.contains("observation")),
            "{error:?}"
        );
    }
}

/// 750 landmarks each seen by the same 300 keyframes: 3.4e7 observer pairs
/// whose blocks repeat (1.6e6 nonzeros, under the cap), so only the pair
/// count bounds the pattern loop.
#[test]
fn a_session_with_too_many_observer_pairs_is_refused() {
    let mut session = synthetic_session(0.0);
    let template = session.keyframes[0].clone();
    let seen: Vec<SessionObservation> = (0..750u32)
        .map(|landmark| SessionObservation {
            landmark,
            u: CX as f32,
            v: CY as f32,
            ..template.observations[0]
        })
        .collect();
    session.keyframes = (0..300)
        .map(|k| SessionKeyframe {
            kf_idx: k as u64,
            timestamp_sec: 1e-3 * k as f64,
            observations: seen.clone(),
            ..template.clone()
        })
        .collect();
    session.landmarks = (0..750u32)
        .map(|idx| SessionLandmark {
            idx,
            position_world: [0.0, 0.0, 4.0],
        })
        .collect();
    let config = OfflineBaConfig {
        max_iterations: 1,
        ..OfflineBaConfig::default()
    };
    let error = try_solve(&session, &config);
    assert!(
        matches!(
            error,
            Err(OfflineBaError::TooLarge {
                what: "landmark observer pairs",
                ..
            })
        ),
        "{error:?}"
    );
}

/// The factor's nonzeros are counted before faer's symbolic factorization,
/// which sizes its structure by them: the count is the simplicial factor's
/// length, at most the supernodal one's.
#[test]
fn the_factor_nonzeros_are_counted_before_the_symbolic_factorization() {
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    for session in [
        synthetic_session(0.03),
        sampled_session(0.03, Sampling::Rotating),
    ] {
        let (problem, _) = Problem::new(
            &session,
            VisualInformation::Unit,
            StereoDepthSigma::Fixed,
            &layout,
        )
        .unwrap();
        let pairs: Vec<(usize, usize)> = super::imu_edges::build_edges(&problem)
            .iter()
            .map(|e| (e.from, e.to))
            .collect();
        let pattern =
            Pattern::new(session.keyframes.len(), &pairs, &[], &problem.observers()).unwrap();
        let counted = pattern.counted_factor_nonzeros();
        assert!(counted > 0);
        assert!(
            counted <= pattern.nnz_factor(),
            "{counted} > {}",
            pattern.nnz_factor()
        );
    }
}

/// At a clamped depth the rotation-offset columns turn the actual point:
/// its x and y move the pixel, its held depth does not.
#[test]
fn a_clamped_projection_turns_the_actual_point() {
    let mut session = session_with_depths();
    session.landmarks[0].position_world = [0.0002, 0.0001, 0.0005];
    let layout = Layout::offline(&rotation_and_focal(1), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let problem = problem.without_kernels();
    let o = problem.by_landmark[0][0];
    check_observation_rows(&problem, &start, &layout, o);
}

/// The synthetic session with a second camera 0.1 m from the primary seeing
/// every landmark the primary sees.
fn two_camera_session() -> SessionDump {
    let mut session = synthetic_session(0.0);
    let mut second = session.rig.cameras[0].clone();
    second.primary_from_camera.translation = [0.1, 0.0, 0.0];
    session.rig.cameras.push(second);
    for kf in &mut session.keyframes {
        let seen: Vec<SessionObservation> = kf
            .observations
            .iter()
            .map(|o| SessionObservation {
                camera: 1,
                u: o.u - (FX * 0.1 / 4.0) as f32,
                ..*o
            })
            .collect();
        kf.observations.extend(seen);
    }
    session
}

/// The gauge of a single-component session's problem.
fn only_anchor(problem: &Problem, start: &State) -> super::gauge::GaugeAnchor {
    let mut anchors = problem.gauge_anchors(&[], &problem.observers(), start);
    assert_eq!(anchors.len(), 1);
    anchors.swap_remove(0)
}

/// Two cameras 0.1 m apart fix metric scale through their pixel rows, as a
/// depth row does: no scale row for that component.
#[test]
fn a_component_seen_across_a_baseline_holds_no_scale() {
    let session = two_camera_session();
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 2);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let anchor = only_anchor(&problem, &start);
    assert!(!anchor.holds_scale());
    assert_eq!(gauge_row_count(&problem, &anchor, &start), 6);
}

/// One camera alone observes no scale wherever it sits (a scale about its
/// centre moves none of its pixels): a component seen only by the secondary
/// camera, or left so by an outlier stage, keeps its scale row.
#[test]
fn a_component_seen_by_one_secondary_camera_holds_its_scale() {
    let mut session = two_camera_session();
    for kf in &mut session.keyframes {
        kf.observations.retain(|o| o.camera == 1);
    }
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 2);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let anchor = only_anchor(&problem, &start);
    assert!(anchor.holds_scale());
    assert_eq!(gauge_row_count(&problem, &anchor, &start), 7);

    // Both cameras, every primary observation an outlier.
    let mut session = two_camera_session();
    for o in session
        .keyframes
        .iter_mut()
        .flat_map(|kf| &mut kf.observations)
    {
        if o.camera == 0 {
            o.u += 50.0;
        }
    }
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    assert!(!only_anchor(&problem, &start).holds_scale());
    problem.drop_outliers(&start, &layout, 10.0);
    assert!(only_anchor(&problem, &start).holds_scale());
}

/// No accepted step raises the objective the solve tracks: the descent test
/// and the accepted state see the same (re-integrated) edges.
#[test]
fn no_accepted_step_raises_the_cost() {
    let mut biased = sampled_session(0.03, Sampling::Rotating);
    for sample in &mut biased.imu {
        for (g, b) in sample.gyro.iter_mut().zip([0.05, -0.03, 0.02]) {
            *g += b;
        }
        for (a, b) in sample.accel.iter_mut().zip([0.1, -0.05, 0.08]) {
            *a += b;
        }
    }
    for session in [biased, synthetic_session(0.03)] {
        let report = solve(&session, &uncapped()).report;
        assert!(report.imu_reintegrated > 0, "{report}");
        let costs = &report.accepted_costs;
        for (k, pair) in costs.windows(2).enumerate() {
            assert!(
                pair[1] <= pair[0],
                "step {} raised the cost: {costs:?}",
                k + 1
            );
        }
        assert!(costs.first().is_none_or(|&c| c <= report.initial_cost));
    }
}

/// Two camera centres seeing one component only at different keyframes fix
/// no scale: each keyframe can move so its one observing centre scales. The
/// primary sees at even keyframes, the secondary at odd ones.
#[test]
fn centres_apart_only_across_keyframes_keep_the_scale_row() {
    let mut session = two_camera_session();
    for (k, kf) in session.keyframes.iter_mut().enumerate() {
        let camera = (k % 2) as u8;
        kf.observations.retain(|o| o.camera == camera);
    }
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 2);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let anchor = only_anchor(&problem, &start);
    assert!(anchor.holds_scale());
    assert_eq!(gauge_row_count(&problem, &anchor, &start), 7);
}

/// The calibration border's solve is faer's `llt` + `solve`, bit for bit:
/// the identity a swap of the factor must keep. Two cameras, four slices
/// of rotation and focal and the gyro state give 38 columns.
#[test]
fn the_border_solve_is_faers_llt_bit_for_bit() {
    use faer::Mat;
    use faer::prelude::Solve;
    let config = OfflineCalibrationConfig {
        gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 0.005 }),
        ..rotation_and_focal(4)
    };
    let nc = Layout::offline(&config, 2).len;
    assert_eq!(nc, 38);
    let mut state = 13u64;
    let b = Mat::<f64>::from_fn(nc, nc, |_, _| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    });
    let mut s = b.transpose() * &b;
    for i in 0..nc {
        s[(i, i)] += 1.0 + 10f64.powi((i % 6) as i32);
    }
    let rhs = Mat::<f64>::from_fn(nc, 1, |i, _| (i as f64 * 0.7).sin());
    let expected = s.llt(faer::Side::Lower).unwrap().solve(&rhs);
    let got = super::reduced::dense_solve(s, rhs).unwrap();
    for (i, v) in got.iter().enumerate() {
        assert_eq!(v.to_bits(), expected[(i, 0)].to_bits(), "entry {i}");
    }
}

/// Adds a landmark at `x` (world) seen by `keyframes` at their dumped poses.
fn add_landmark(session: &mut SessionDump, x: Vec3F64, keyframes: std::ops::Range<usize>) {
    let idx = session.landmarks.len() as u32;
    session.landmarks.push(SessionLandmark {
        idx,
        position_world: x.to_array(),
    });
    for kf in &mut session.keyframes[keyframes] {
        let mut seen = observations(&[x], &kf.pose_cw.to_pose());
        seen[0].landmark = idx;
        kf.observations.extend(seen);
    }
}

/// The conditioning gate drops a landmark 500 m out (0.3° of parallax over
/// the walk) and one 5 cm in front of the first camera, every observation
/// of each, and keeps the wall.
#[test]
fn the_conditioning_gate_drops_a_far_and_a_near_landmark() {
    use super::conditioning::Dropped;
    let mut session = synthetic_session(0.0);
    let wall_observations: usize = session.keyframes.iter().map(|k| k.observations.len()).sum();
    add_landmark(&mut session, Vec3F64::new(0.0, 0.0, 500.0), 0..9);
    add_landmark(&mut session, Vec3F64::new(0.0, 0.0, 0.05), 0..2);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let far = problem.drop_ill_conditioned(&start, &layout, 1.0, 0.0);
    assert_eq!(
        far,
        Dropped {
            landmarks: 1,
            observations: 9
        }
    );
    let near = problem.drop_ill_conditioned(&start, &layout, 1.0, 0.1);
    assert_eq!(
        near,
        Dropped {
            landmarks: 1,
            observations: 2
        }
    );
    let active = (0..problem.observations.len())
        .filter(|&o| problem.is_active(o))
        .count();
    assert_eq!(active, wall_observations);
}

/// A landmark with a stereo depth observation is fixed along its rays, so
/// the parallax test keeps it however narrow they are.
#[test]
fn a_landmark_with_depth_is_not_dropped_for_parallax() {
    let mut session = synthetic_session(0.0);
    add_landmark(&mut session, Vec3F64::new(0.0, 0.0, 500.0), 0..9);
    let first = &mut session.keyframes[0];
    first.observations.last_mut().unwrap().depth = Some(500.0);
    let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
    let (problem, start) = Problem::new(
        &session,
        VisualInformation::Unit,
        StereoDepthSigma::Fixed,
        &layout,
    )
    .unwrap();
    let dropped = problem.drop_ill_conditioned(&start, &layout, 1.0, 0.0);
    assert_eq!(dropped, super::conditioning::Dropped::default());
}

/// Off by default; on, the solve reports the gated landmark and still
/// returns to the truth.
#[test]
fn a_gated_solve_reports_its_drops_and_converges() {
    let mut session = synthetic_session(0.03);
    add_landmark(&mut session, Vec3F64::new(0.0, 0.0, 500.0), 0..9);
    assert_eq!(
        solve(&session, &uncapped()).report.dropped_ill_conditioned,
        0
    );
    let gated = solve(
        &session,
        &OfflineBaConfig {
            min_parallax_deg: 1.0,
            min_landmark_depth_m: 0.1,
            ..uncapped()
        },
    );
    assert_eq!(gated.report.dropped_ill_conditioned, 1);
    for (pose, kf) in gated.body_poses.iter().zip(&session.keyframes) {
        let error = (pose.translation + body_position(kf.timestamp_sec)).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// The phase times are filled and fit inside the iterations' wall time.
#[test]
fn the_report_times_each_phase() {
    let report = solve(&synthetic_session(0.03), &uncapped()).report;
    let p = report.phase_ms;
    for (name, ms) in [
        ("assemble", p.assemble),
        ("factor", p.factor),
        ("back_substitution", p.back_substitution),
        ("cost", p.cost),
    ] {
        assert!(ms > 0.0, "{name} {ms}");
    }
    let phases = p.assemble + p.factor + p.back_substitution + p.integrate + p.cost;
    let total: f64 = report.iteration_ms.iter().sum();
    assert!(phases <= total, "{phases} > {total}");
}

/// The decade rule moves λ by 10 both ways; the gain-ratio rule lowers it
/// by at most 3 on a step the model predicted, keeps it on a step that
/// earned half the prediction, and doubles its factor on each refusal.
#[test]
fn the_damping_rules_move_lambda_as_documented() {
    let mut decade = Damping::start(LambdaUpdate::Decade, LAMBDA_MIN);
    decade.accept(1.0);
    assert_eq!(decade.lambda, LAMBDA_START / 10.0);
    decade.refuse();
    assert_eq!(decade.lambda, LAMBDA_START / 10.0 * 10.0);
    let mut gain = Damping::start(LambdaUpdate::GainRatio, LAMBDA_MIN);
    gain.accept(1.0);
    assert_eq!(gain.lambda, LAMBDA_START / 3.0);
    gain.accept(0.5);
    assert_eq!(gain.lambda, LAMBDA_START / 3.0);
    gain.refuse();
    gain.refuse();
    assert_eq!(gain.lambda, LAMBDA_START / 3.0 * 2.0 * 4.0);
    gain.accept(f64::NAN);
    assert_eq!(gain.nu, 2.0);
}

/// The gain ratio's edge cases: a step the model saw no decrease for but
/// that lowered the cost is the best case (λ / 3); a model rise or a NaN
/// is the worst accepted case (λ · 2); λ stays in its bounds.
#[test]
fn the_gain_ratio_edge_cases_keep_lambda_bounded() {
    assert_eq!(gain_ratio(1.0, 0.0), f64::INFINITY);
    assert_eq!(gain_ratio(1.0, -1.0), 0.0);
    assert_eq!(gain_ratio(1.0, f64::NAN), 0.0);
    assert_eq!(gain_ratio(1.0, 2.0), 0.5);
    let accepted = |gain| {
        let mut damping = Damping::start(LambdaUpdate::GainRatio, LAMBDA_MIN);
        damping.accept(gain);
        damping.lambda
    };
    assert_eq!(accepted(f64::INFINITY), LAMBDA_START / 3.0);
    assert_eq!(accepted(f64::NAN), LAMBDA_START * 2.0);
    assert_eq!(accepted(-1.0), LAMBDA_START * 2.0);
    let mut damping = Damping::start(LambdaUpdate::GainRatio, LAMBDA_MIN);
    damping.lambda = LAMBDA_MAX;
    damping.accept(0.0);
    assert_eq!(damping.lambda, LAMBDA_MAX);
    damping.lambda = LAMBDA_MIN;
    damping.accept(1.0);
    assert_eq!(damping.lambda, LAMBDA_MIN);
    // A lower floor lets the same accepted step keep lowering λ.
    let mut lower = Damping::start(LambdaUpdate::GainRatio, 1e-16);
    lower.lambda = LAMBDA_MIN;
    lower.accept(1.0);
    assert_eq!(lower.lambda, LAMBDA_MIN * (1.0 / 3.0));
    lower.lambda = 1e-16;
    lower.accept(1.0);
    assert_eq!(lower.lambda, 1e-16);
}

/// The floor is checked: finite, positive, at most the starting damping.
#[test]
fn lambda_min_is_validated() {
    for bad in [0.0, -1e-9, f64::NAN, 1.0] {
        let config = OfflineBaConfig {
            lambda_min: bad,
            ..OfflineBaConfig::default()
        };
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("offline_ba.lambda_min"), "{error}");
    }
    for good in [1e-16, LAMBDA_START] {
        let config = OfflineBaConfig {
            lambda_min: good,
            ..OfflineBaConfig::default()
        };
        assert!(config.validate().is_ok(), "{good}");
    }
}

/// Near the truth the problem is almost quadratic: the first step's gain
/// ratio is near 1, so the model decrease is the one the cost sees; the
/// gain-ratio solve also returns to the truth.
#[test]
fn the_gain_ratio_reads_the_model_decrease() {
    let session = synthetic_session(0.001);
    let decade = solve(&session, &uncapped());
    let first = decade.report.accepted_gains[0];
    assert!((first - 1.0).abs() < 0.05, "gain {first}");
    let config = OfflineBaConfig {
        lambda_update: LambdaUpdate::GainRatio,
        ..uncapped()
    };
    let result = solve(&synthetic_session(0.03), &config);
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let error = (pose.translation + body_position(kf.timestamp_sec)).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// With camera states only, `reintegrate_for_camera_states: false` keeps
/// the first-order bias correction; a gyro state still re-integrates.
#[test]
fn camera_states_alone_can_keep_the_first_order_integrations() {
    let session = synthetic_session(0.03);
    let camera_only = OfflineBaConfig {
        calibration: rotation_and_focal(2),
        reintegrate_for_camera_states: false,
        ..uncapped()
    };
    let layout = Layout::offline(&camera_only.calibration, 1);
    assert!(layout.reintegrates() && !layout.imu_reintegrates());
    let result = solve(&session, &camera_only);
    let reintegrated = solve(
        &session,
        &OfflineBaConfig {
            reintegrate_for_camera_states: true,
            ..camera_only
        },
    );
    assert_ne!(
        result.report.final_cost.to_bits(),
        reintegrated.report.final_cost.to_bits()
    );
    for (pose, kf) in result.body_poses.iter().zip(&session.keyframes) {
        let error = (pose.translation + body_position(kf.timestamp_sec)).length();
        assert!(
            error < 1e-3,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
    let gyro = OfflineCalibrationConfig {
        gyro_intrinsics: Some(GyroIntrinsicsPrior { sigma: 1e-3 }),
        ..OfflineCalibrationConfig::default()
    };
    assert!(Layout::offline(&gyro, 1).imu_reintegrates());
}

/// Two threads solve to the truth, and two 2-thread solves agree bit for
/// bit: the chunk sums are added in a fixed order.
#[test]
fn a_two_thread_solve_is_deterministic_and_converges() {
    let session = synthetic_session(0.03);
    let config = OfflineBaConfig {
        threads: 2,
        ..uncapped()
    };
    let (a, b) = (solve(&session, &config), solve(&session, &config));
    assert_eq!(a.report.final_cost.to_bits(), b.report.final_cost.to_bits());
    for ((pa, pb), kf) in a
        .body_poses
        .iter()
        .zip(&b.body_poses)
        .zip(&session.keyframes)
    {
        assert_eq!(pa.translation, pb.translation);
        let error = (pa.translation + body_position(kf.timestamp_sec)).length();
        assert!(
            error < 1e-4,
            "keyframe at {} s off by {error} m",
            kf.timestamp_sec
        );
    }
}

/// The trace and its damping probes read the solve and never change it.
/// The damping held at its start (`lambda_min` 1e-3) and a vanishing cost
/// tolerance keep the loop stepping past the first probe at iteration
/// [`trace::PROBE_EVERY`]; at the default floor it converges in 14.
#[test]
fn tracing_keeps_the_bits() {
    let session = synthetic_session(0.03);
    let long = OfflineBaConfig {
        relative_cost_tolerance: f64::MIN_POSITIVE,
        lambda_min: 1e-3,
        max_iterations: 2 * trace::PROBE_EVERY,
        ..uncapped()
    };
    let plain = solve(&session, &long);
    let traced = solve(
        &session,
        &OfflineBaConfig {
            trace: true,
            ..long
        },
    );
    assert_eq!(
        plain.report.final_cost.to_bits(),
        traced.report.final_cost.to_bits()
    );
    for (pa, pb) in plain.body_poses.iter().zip(&traced.body_poses) {
        assert_eq!(pa.translation, pb.translation);
    }
    let report = &traced.report;
    assert_eq!(report.trace.len(), report.accepted_steps);
    assert!(plain.report.trace.is_empty() && plain.report.probes.is_empty());
    let first = &report.trace[0];
    assert!(first.step.position_rms_m > 0.0 && first.model_decrease > 0.0);
    assert!(
        !report.probes.is_empty(),
        "no probe: the solve stopped after {} iterations ({:?})",
        report.iterations,
        report.stop
    );
    assert_eq!(report.probes.len() % 4, 0);
    assert!(report.probes.iter().all(|p| p.iteration % 25 == 0));
}

/// Later rounds continue the trace: a probe every [`trace::PROBE_EVERY`]
/// iterations of the whole solve, and a round's first step compared with the
/// last step before the round.
#[test]
fn the_trace_continues_across_outlier_rounds() {
    let config = OfflineBaConfig {
        trace: true,
        max_iterations: 1,
        outlier_rounds: trace::PROBE_EVERY,
        ..uncapped()
    };
    let report = solve(&synthetic_session(0.03), &config).report;
    let second = &report.trace[1];
    assert_eq!(second.iteration, 2);
    assert!(second.position_cos_previous.is_finite());
    assert!(!report.probes.is_empty());
    assert!(
        report
            .probes
            .iter()
            .all(|p| p.iteration == trace::PROBE_EVERY)
    );
}

/// `session` with one revisit edge from keyframe `j` to `i` at its dumped
/// start poses.
fn with_revisit_edge(mut session: SessionDump, i: usize, j: usize) -> SessionDump {
    let body = |k: usize| {
        session
            .rig
            .camera_to_body
            .unwrap()
            .to_pose()
            .compose(&session.keyframes[k].pose_cw.to_pose())
    };
    let i_from_j = body(i).compose(&body(j).inverse());
    session.revisit_edges.push(SessionRelativePose {
        kf_i: session.keyframes[i].kf_idx,
        kf_j: session.keyframes[j].kf_idx,
        i_from_j: SessionPose::from_pose(&i_from_j),
    });
    session
}

fn revisit_weights() -> RevisitEdgeConfig {
    RevisitEdgeConfig {
        sigma_rot_deg: 0.005_f64.to_degrees(),
        sigma_trans_m: 0.15,
        cauchy_scale: 1.0,
    }
}

/// Edges in the session with the knob off, or the knob on without edges,
/// leave the solve bit-identical.
#[test]
fn revisit_edges_off_keep_the_bits() {
    let plain = synthetic_session(0.03);
    let edged = with_revisit_edge(plain.clone(), 1, 7);
    let none = solve(&plain, &uncapped());
    let on = OfflineBaConfig {
        revisit_edges: Some(revisit_weights()),
        ..uncapped()
    };
    for same in [solve(&edged, &uncapped()), solve(&plain, &on)] {
        assert_eq!(
            none.report.final_cost.to_bits(),
            same.report.final_cost.to_bits()
        );
        for (pa, pb) in none.body_poses.iter().zip(&same.body_poses) {
            assert_eq!(pa.translation, pb.translation);
            assert_eq!(pa.rotation, pb.rotation);
        }
    }
    assert_eq!(solve(&plain, &on).report.revisit_edges, 0);
}

/// An edge that the start poses already satisfy (the start offset is one
/// world shift) stays satisfied while the solve pulls the poses to the
/// truth, and enters the cost and the report.
#[test]
fn a_consistent_revisit_edge_stays_satisfied() {
    let session = with_revisit_edge(synthetic_session(0.03), 1, 7);
    let config = OfflineBaConfig {
        revisit_edges: Some(revisit_weights()),
        ..uncapped()
    };
    let result = solve(&session, &config);
    let report = &result.report;
    assert_eq!(report.revisit_edges, 1);
    assert!(report.revisit0.trans_m_median < 1e-9);
    // Within the solve's convergence, far inside the edge's sigmas.
    assert!(report.revisit.trans_m_median < 1e-4, "{:?}", report.revisit);
    assert!(report.revisit.rot_deg_median < 1e-3, "{:?}", report.revisit);
    assert_eq!(report.revisit.downweighted, 0);
    assert!(report.final_terms.revisit < 1e-6);
}

/// An edge 5 cm off the truth pulls the two keyframes apart against the
/// exact pixels and IMU: the solved relative pose sits between the edge and
/// the truth.
#[test]
fn an_offset_revisit_edge_pulls_the_relative_pose() {
    let mut session = with_revisit_edge(synthetic_session(0.0), 0, 8);
    let edge = &mut session.revisit_edges[0];
    edge.i_from_j.translation[0] += 0.05;
    let truth_x = session.revisit_edges[0].i_from_j.translation[0] - 0.05;
    let config = OfflineBaConfig {
        // Quadratic at 5 σ, so the edge pulls rather than being discounted.
        revisit_edges: Some(RevisitEdgeConfig {
            sigma_trans_m: 0.01,
            cauchy_scale: 1e3,
            ..revisit_weights()
        }),
        ..uncapped()
    };
    let solved = solve(&session, &config).body_poses;
    let x = solved[0].compose(&solved[8].inverse()).translation.x;
    assert!(x > truth_x + 1e-4 && x < truth_x + 0.05, "{x} vs {truth_x}");
}

#[test]
fn revisit_edges_on_unknown_keyframes_or_bad_weights_are_refused() {
    let mut session = with_revisit_edge(synthetic_session(0.0), 0, 8);
    session.revisit_edges[0].kf_j = 12_345;
    let config = OfflineBaConfig {
        revisit_edges: Some(revisit_weights()),
        ..uncapped()
    };
    assert!(matches!(
        try_solve(&session, &config),
        Err(OfflineBaError::IndexOutOfRange { .. })
    ));
    for weights in [
        RevisitEdgeConfig {
            sigma_rot_deg: 0.0,
            ..revisit_weights()
        },
        RevisitEdgeConfig {
            sigma_trans_m: f64::NAN,
            ..revisit_weights()
        },
        RevisitEdgeConfig {
            sigma_trans_m: 1e-200,
            ..revisit_weights()
        },
        RevisitEdgeConfig {
            cauchy_scale: -1.0,
            ..revisit_weights()
        },
    ] {
        let config = OfflineBaConfig {
            revisit_edges: Some(weights),
            ..uncapped()
        };
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("offline_ba.revisit_edges."), "{error}");
    }
}
