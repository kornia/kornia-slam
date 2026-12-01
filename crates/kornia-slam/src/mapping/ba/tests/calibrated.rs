//! Online calibration in the local VI-BA, on windows from a varying-motion
//! generator: each state recovered from an injected offset, the gate, the
//! stereo rows, and the border against the cost it linearizes.

use std::f64::consts::PI;

use faer::prelude::Solve;

use super::*;
use crate::mapping::ba::calibration_states::GyroIntrinsics;
use crate::mapping::ba::online_calibration::{
    FocalSlicePrior, GyroIntrinsicsPrior, RotationSlicePrior,
};
use kornia_algebra::Mat3F64;
use kornia_sensors::imu::{ImuMeasurement, ImuNoise};

/// 5 keyframes, 4 edges of 0.5 s, all but the first keyframe free.
const KEYFRAMES: usize = 5;
const EDGE_SEC: f64 = 0.5;
const ACTIVE: usize = 4;
const SAMPLE_SEC: f64 = 1e-3;
/// `α(t) = (A / 2πf)(1 − cos 2πf t)`, A = 1 rad/s, f = 0.7 Hz.
const RATE: f64 = 1.0;
const FREQ: f64 = 0.7;
/// Forward speed (m/s) and sway amplitude (m): the speed stays above the gate.
const V0: f64 = 0.5;
const SWAY: f64 = 0.05;

/// LaMAria's IMU noise (`R_11_5cp.json`, `imu0`).
fn lamaria_calib() -> ImuNoise {
    ImuNoise {
        gyro_noise: 1.75e-4,
        accel_noise: 7.8e-4,
        gyro_bias_noise: 2e-6,
        accel_bias_noise: 4e-5,
    }
}

#[derive(Clone, Copy)]
struct Motion {
    /// Rotation about body x as well as about body y, the gravity axis.
    two_axis: bool,
    v0: f64,
    sway: f64,
}

impl Motion {
    const VARYING: Self = Self {
        two_axis: true,
        v0: V0,
        sway: SWAY,
    };
    const YAW_ONLY: Self = Self {
        two_axis: false,
        v0: V0,
        sway: SWAY,
    };
    const PURE_ROTATION: Self = Self {
        two_axis: false,
        v0: 0.0,
        sway: 0.0,
    };

    fn angle(t: f64) -> f64 {
        RATE / (2.0 * PI * FREQ) * (1.0 - (2.0 * PI * FREQ * t).cos())
    }

    /// `R_wb(t) = Exp(α e_x) · Exp(α e_y)`, or `Exp(α e_y)` on one axis.
    fn rotation_wb(&self, t: f64) -> Mat3F64 {
        let a = Self::angle(t);
        let yaw = SO3F64::exp(Vec3F64::new(0.0, a, 0.0)).matrix();
        if self.two_axis {
            SO3F64::exp(Vec3F64::new(a, 0.0, 0.0)).matrix() * yaw
        } else {
            yaw
        }
    }

    fn position(&self, t: f64) -> Vec3F64 {
        Vec3F64::new(self.v0 * t, self.sway * (2.0 * PI * FREQ * t).sin(), 0.0)
    }

    fn velocity(&self, t: f64) -> Vec3F64 {
        Vec3F64::new(
            self.v0,
            self.sway * 2.0 * PI * FREQ * (2.0 * PI * FREQ * t).cos(),
            0.0,
        )
    }

    /// `T_bw(t)`.
    fn body_pose(&self, t: f64) -> Pose3d {
        let r_bw = self.rotation_wb(t).transpose();
        Pose3d::new(r_bw, (r_bw * self.position(t)) * -1.0)
    }

    /// The noise-free sample covering `(τ − dt, τ]`: the rotation and the
    /// velocity change over its interval, so the integrator (each sample held
    /// over the interval ending at its stamp) reproduces the motion.
    fn sample(&self, tau: f64, gravity: Vec3F64, gyro: &GyroIntrinsics) -> ImuMeasurement {
        let start = tau - SAMPLE_SEC;
        let r_bw0 = self.rotation_wb(start).transpose();
        let step = SO3F64::from_matrix(&(r_bw0 * self.rotation_wb(tau))).log();
        let dv = self.velocity(tau) - self.velocity(start) - gravity * SAMPLE_SEC;
        ImuMeasurement {
            timestamp: tau,
            gyro: gyro.apply(step * (1.0 / SAMPLE_SEC)),
            accel: (r_bw0 * dv) * (1.0 / SAMPLE_SEC),
        }
    }
}

/// What a window injects; the solver gets the factory calibration.
#[derive(Clone, Copy)]
struct Truth {
    motion: Motion,
    /// The primary camera's rotation offset, camera frame (rad).
    theta0: Vec3F64,
    imu_t_bc: Option<Pose3d>,
    /// A secondary camera: its factory extrinsic to camera 0 and its
    /// rotation offset (rad).
    secondary: Option<(Pose3d, Vec3F64)>,
    /// Focal scale minus one of every camera.
    focal: f64,
}

impl Default for Truth {
    fn default() -> Self {
        Self {
            motion: Motion::VARYING,
            theta0: Vec3F64::ZERO,
            imu_t_bc: Some(extrinsic()),
            secondary: None,
            focal: 0.0,
        }
    }
}

fn extrinsic() -> Pose3d {
    Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.05)).matrix(),
        Vec3F64::new(0.02, -0.01, 0.03),
    )
}

fn secondary_extrinsic() -> Pose3d {
    Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.6, 0.0)).matrix(),
        Vec3F64::new(-0.1, 0.0, 0.0),
    )
}

fn rotation_pose(theta: Vec3F64) -> Pose3d {
    Pose3d::new(SO3F64::exp(theta).matrix(), Vec3F64::ZERO)
}

/// Narrow lens, stiff enough that the fixed landmarks pin the poses.
fn narrow_camera(scale: f64) -> PinholeCamera {
    PinholeCamera {
        fx: 4000.0 * scale,
        fy: 4000.0 * scale,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

struct Scene {
    keyframes: Vec<ViBaKeyframe>,
    points: Vec<Vec3F64>,
    observations: Vec<BaObservation>,
    imu_edges: Vec<ImuFactor>,
    map_edges: Vec<MapImuFactor>,
    camera: PinholeCamera,
    params: ViBaParams,
    /// True `T_bw` per keyframe.
    body: Vec<Pose3d>,
}

/// Fixed landmarks in front of the camera at `camera_from_primary · T_cw` of
/// every free keyframe, near and far together to separate rotation from
/// translation.
fn vision(
    keyframes: &[ViBaKeyframe],
    camera: &PinholeCamera,
    camera_from_primary: &Pose3d,
    near: f64,
    points: &mut Vec<Vec3F64>,
    observations: &mut Vec<BaObservation>,
) {
    for (pose_idx, kf) in keyframes.iter().enumerate().skip(1) {
        let t_wc = camera_from_primary.compose(&kf.pose).inverse();
        for ix in -3..=3 {
            for iy in -3..=3 {
                let z = if (ix + iy) % 2 == 0 { near } else { 15.0 };
                let p_cam = Vec3F64::new(ix as f64 * 0.2 * z, iy as f64 * 0.2 * z, z);
                observations.push(BaObservation {
                    pose_idx,
                    point_idx: points.len(),
                    pixel: [
                        (camera.fx * p_cam.x / z + camera.cx) as f32,
                        (camera.fy * p_cam.y / z + camera.cy) as f32,
                    ],
                    fixed_point: true,
                    ..Default::default()
                });
                points.push(t_wc.transform_point(&p_cam));
            }
        }
    }
}

/// The true camera poses are `T_cw = Exp(θ_0) · imu_t_bc⁻¹ · T_bw`, so
/// `imu_t_bc · Exp(−θ_0) · T_cw` is the true body; each map edge holds the
/// samples over `[t0, t1]`, read by a gyro with intrinsics `gyro`.
fn window_with_gyro(truth: &Truth, gyro: &GyroIntrinsics) -> Scene {
    let defaults = ViBaParams::default();
    let gravity = defaults.gravity;
    let camera = narrow_camera(1.0);
    let true_camera = narrow_camera(1.0 + truth.focal);
    let times: Vec<f64> = (0..KEYFRAMES).map(|k| k as f64 * EDGE_SEC).collect();
    let body: Vec<Pose3d> = times.iter().map(|&t| truth.motion.body_pose(t)).collect();
    let camera_from_body =
        rotation_pose(truth.theta0).compose(&truth.imu_t_bc.unwrap_or(Pose3d::IDENTITY).inverse());
    let keyframes: Vec<ViBaKeyframe> = times
        .iter()
        .zip(&body)
        .enumerate()
        .map(|(k, (&t, pose_bw))| ViBaKeyframe {
            pose: camera_from_body.compose(pose_bw),
            velocity: truth.motion.velocity(t),
            bias: ImuBias::default(),
            fixed: k == 0,
        })
        .collect();

    let (mut points, mut observations) = (Vec::new(), Vec::new());
    vision(
        &keyframes,
        &true_camera,
        &Pose3d::IDENTITY,
        1.5,
        &mut points,
        &mut observations,
    );
    let mut observation_views = vec![0u8; observations.len()];
    let mut rig_views = Vec::new();
    if let Some((camera_from_primary, phi)) = truth.secondary {
        let true_pose = rotation_pose(phi).compose(&camera_from_primary);
        vision(
            &keyframes,
            &true_camera,
            &true_pose,
            2.0,
            &mut points,
            &mut observations,
        );
        observation_views.resize(observations.len(), 1);
        rig_views.push(RigObservationCamera {
            camera: camera.clone(),
            camera_from_primary,
        });
    }

    let last = ((KEYFRAMES - 1) as f64 * EDGE_SEC / SAMPLE_SEC).round() as i64;
    let samples: Vec<ImuMeasurement> = (0..=last)
        .map(|k| truth.motion.sample(k as f64 * SAMPLE_SEC, gravity, gyro))
        .collect();
    let map_edges: Vec<MapImuFactor> = (0..KEYFRAMES - 1)
        .map(|e| {
            let (t0, t1) = (times[e], times[e + 1]);
            let raw_samples: Vec<ImuMeasurement> = samples
                .iter()
                .filter(|s| s.timestamp >= t0 && s.timestamp <= t1)
                .copied()
                .collect();
            MapImuFactor {
                prev_kf_idx: e,
                curr_kf_idx: e + 1,
                preintegrated: PreintegratedImu::from_measurements(
                    ImuBias::default(),
                    lamaria_calib(),
                    &raw_samples,
                    t0,
                    t1,
                ),
                raw_samples,
                t0,
                t1,
                bias_walk_extra_s: 0.0,
            }
        })
        .collect();
    let imu_edges = map_edges
        .iter()
        .map(|m| ImuFactor::new(m.prev_kf_idx, m.curr_kf_idx, m.preintegrated.clone()))
        .collect();
    Scene {
        keyframes,
        points,
        observations,
        imu_edges,
        map_edges,
        camera,
        params: ViBaParams {
            imu_t_bc: truth.imu_t_bc,
            rig_views,
            observation_views,
            max_iterations: 50,
            ..defaults
        },
        body,
    }
}

fn window(truth: &Truth) -> Scene {
    window_with_gyro(truth, &GyroIntrinsics::IDENTITY)
}

/// The priors for the states that are on.
fn config(rotation: bool, focal: bool, gyro: bool) -> OnlineCalibrationConfig {
    OnlineCalibrationConfig {
        camera_rotation: rotation.then_some(RotationSlicePrior {
            step_sigma_deg: 0.05,
            value_sigma_deg: 1.0,
        }),
        camera_focal: focal.then_some(FocalSlicePrior {
            step_sigma: 5e-4,
            value_sigma: 0.01,
        }),
        gyro_intrinsics: gyro.then_some(GyroIntrinsicsPrior { sigma: 0.005 }),
    }
}

fn input<'a>(
    window: &'a Scene,
    config: OnlineCalibrationConfig,
    start: &'a OnlineCalibrationState,
    active_keyframes: usize,
) -> OnlineCalibrationInput<'a> {
    OnlineCalibrationInput {
        config,
        start,
        map_edges: window.map_edges.iter().collect(),
        active_keyframes,
    }
}

/// One solve through the entry, from `start`.
fn calibrated(
    window: &Scene,
    config: OnlineCalibrationConfig,
    start: &OnlineCalibrationState,
    active_keyframes: usize,
) -> (ViBaResult, CalibratedOutcome) {
    let input = input(window, config, start, active_keyframes);
    visual_inertial_bundle_adjust_calibrated(
        &window.keyframes,
        &window.points,
        &window.observations,
        &window.imu_edges,
        &[],
        &[],
        &window.camera,
        &window.params,
        &input,
    )
    .unwrap()
}

fn kf_local(window: &Scene) -> Vec<i64> {
    free_keyframe_slots(
        &window.keyframes,
        &window.observations,
        &window.imu_edges,
        &[],
        &[],
    )
}

/// One solve from the factory calibration; `force_open` opens the gate
/// whatever the speed. Returns the solved values in the solve's layout.
fn solve_window(
    window: &Scene,
    config: OnlineCalibrationConfig,
    force_open: bool,
) -> (ViBaResult, Calibration, Layout) {
    let start = OnlineCalibrationState::default();
    let input = input(window, config, &start, ACTIVE);
    let mut solve =
        CalibratedSolve::new(&window.keyframes, &kf_local(window), &window.params, &input);
    solve.free |= force_open;
    let (result, outcome) = solve_calibrated(
        &window.keyframes,
        &window.points,
        &window.observations,
        (&window.imu_edges, &[], &[]),
        (&window.camera, &window.params),
        &input,
        (&solve, &kf_local(window)),
    )
    .unwrap();
    assert!(!outcome.gated);
    (result, outcome.next.start(&solve.layout), solve.layout)
}

fn rotation_deg(values: &Calibration, layout: &Layout, camera: usize) -> [f64; 3] {
    let at = layout.rotation(camera).unwrap();
    values.vec3(at).to_array().map(f64::to_degrees)
}

fn angle_deg(a: &Mat3F64, b: &Mat3F64) -> f64 {
    SO3F64::from_matrix(&(a.transpose() * *b))
        .log()
        .length()
        .to_degrees()
}

fn assert_same_preintegration(a: &PreintegratedImu, b: &PreintegratedImu, what: &str) {
    assert_eq!(a.delta_rotation, b.delta_rotation, "{what}: ΔR");
    assert_eq!(a.delta_velocity, b.delta_velocity, "{what}: Δv");
    assert_eq!(a.delta_position, b.delta_position, "{what}: Δp");
    assert_eq!(a.dt, b.dt, "{what}: dt");
    assert_eq!(a.covariance, b.covariance, "{what}: covariance");
    assert_eq!(a.bias_covariance, b.bias_covariance, "{what}: bias walk");
}

/// At the factory gyro the re-integration is `MapImuFactor::repreintegrate`.
#[test]
fn gyro_reintegration_at_the_factory_gyro_is_repreintegrate() {
    let window = window(&Truth::default());
    let start = OnlineCalibrationState::default();
    let input = input(&window, config(false, false, true), &start, ACTIVE);
    let solve = CalibratedSolve::new(
        &window.keyframes,
        &kf_local(&window),
        &window.params,
        &input,
    );
    let bias = ImuBias {
        gyro: Vec3F64::new(1e-3, -2e-3, 5e-4),
        accel: Vec3F64::new(0.02, -0.01, 0.03),
    };
    for e in [0, 1, KEYFRAMES - 2] {
        let edge = &window.map_edges[e];
        let reintegrated = solve.reintegrate(edge, bias, &solve.previous).unwrap();
        assert_same_preintegration(
            &reintegrated,
            &edge.repreintegrate(bias),
            &format!("edge {e}"),
        );
    }
}

/// The rotation offsets, each a single solve from 0. The secondary camera's
/// is observed by vision on every axis, the primary's by the IMU across two
/// rotation axes; about the only rotation axis of a yaw-only window the
/// value and step priors hold it.
#[test]
fn online_rotation_observability() {
    let injected = 0.3f64.to_radians();
    let rotation = config(true, false, false);

    let window_rig = window(&Truth {
        secondary: Some((secondary_extrinsic(), Vec3F64::new(injected, 0.0, 0.0))),
        ..Truth::default()
    });
    let (_, values, layout) = solve_window(&window_rig, rotation, false);
    let phi = rotation_deg(&values, &layout, 1);
    assert!((phi[0] - 0.3).abs() <= 0.03, "camera 1 offset {phi:?}°");
    assert!(
        phi[1].abs() <= 0.03 && phi[2].abs() <= 0.03,
        "camera 1 offset {phi:?}°"
    );

    let window_primary = window(&Truth {
        theta0: Vec3F64::new(injected, 0.0, 0.0),
        ..Truth::default()
    });
    let (_, values, layout) = solve_window(&window_primary, rotation, false);
    let theta = rotation_deg(&values, &layout, 0);
    assert!((theta[0] - 0.3).abs() <= 0.03, "camera 0 offset {theta:?}°");
    assert!(
        theta[1].abs() <= 0.03 && theta[2].abs() <= 0.03,
        "camera 0 offset {theta:?}°"
    );

    // Camera and body axes coincide, so the yaw axis is the camera's y.
    let window_yaw = window(&Truth {
        motion: Motion::YAW_ONLY,
        theta0: Vec3F64::new(0.0, injected, 0.0),
        imu_t_bc: None,
        ..Truth::default()
    });
    let (_, values, layout) = solve_window(&window_yaw, rotation, false);
    let theta = rotation_deg(&values, &layout, 0);
    assert!(theta[1].abs() < 0.03, "yaw offset {theta:?}°");
    assert!(
        theta[0].abs() <= 0.03 && theta[2].abs() <= 0.03,
        "tilt {theta:?}°"
    );
}

/// Pure rotation with the focal 0.5 % long, focal and gyro both on: the two
/// trade about the rotation axis, and their sum is what is observed.
#[test]
fn focal_and_gyro_scale_trade() {
    let window = window(&Truth {
        motion: Motion::PURE_ROTATION,
        imu_t_bc: None,
        focal: 0.005,
        ..Truth::default()
    });
    // No motion: the gate would hold the states.
    let (_, values, layout) = solve_window(&window, config(false, true, true), true);
    let focal = values.values[layout.focal(0).unwrap()];
    let gyro = values.gyro(&layout).scale.y;
    let sum = focal + gyro;
    assert!(
        (0.004..=0.006).contains(&sum),
        "focal {:.4} % + gyro y {:.4} % = {:.4} %",
        focal * 1e2,
        gyro * 1e2,
        sum * 1e2
    );
}

/// A gyro scale injected in the readings is undone by re-integration along
/// the window's rotation. The body rate of this motion is nearly
/// `(cos α, 1, sin α) α̇`, so the x and y scales and the xy shear trade with
/// each other: only the corrected rate is observed, not each entry.
#[test]
fn online_gyro_scale_corrects_the_window_rate() {
    let injected = GyroIntrinsics {
        scale: Vec3F64::new(0.0, 0.004, 0.0),
        shear: Vec3F64::ZERO,
    };
    let window = window_with_gyro(&Truth::default(), &injected);
    let (_, values, layout) = solve_window(&window, config(false, false, true), false);
    let solved = values.gyro(&layout);
    let gravity = window.params.gravity;
    let worst = |gyro: &GyroIntrinsics| {
        (1..(KEYFRAMES - 1) * 500)
            .map(|k| {
                let tau = k as f64 * SAMPLE_SEC;
                let truth = Motion::VARYING
                    .sample(tau, gravity, &GyroIntrinsics::IDENTITY)
                    .gyro;
                let read = Motion::VARYING.sample(tau, gravity, &injected).gyro;
                (gyro.apply(read) - truth).length() / truth.length().max(1e-3)
            })
            .fold(0.0f64, f64::max)
    };
    let (before, after) = (worst(&GyroIntrinsics::IDENTITY), worst(&solved));
    assert!(
        after <= 0.25 * before,
        "rate error {:.3} % uncorrected, {:.3} % corrected ({solved:?})",
        before * 1e2,
        after * 1e2
    );
}

/// Each observation gets the stereo depth `f·B/d` of a camera whose focal is
/// `1 + focal` times the factory one: `z / (1 + focal)`.
fn with_stereo_depths(window: &mut Scene, focal: f64) {
    for o in &mut window.observations {
        let z = window.keyframes[o.pose_idx]
            .pose
            .transform_point(&window.points[o.point_idx])
            .z;
        o.depth_meas = Some((z / (1.0 + focal)) as f32);
        // A quarter pixel of disparity on a 0.1 m baseline.
        o.depth_sigma = (0.25 * z * z / (window.camera.fx * 0.1)) as f32;
    }
}

/// A stereo depth is measured under the factory calibration: with the focal
/// `(1 + s) f`, `f·B/d` reads `z / (1 + s)`. With the focal state estimated,
/// those rows would pull it back to the factory value, so they stay out and
/// count as gated.
#[test]
fn stereo_depths_do_not_hold_the_focal_at_the_factory_value() {
    let focal = 0.005;
    let mut window = window(&Truth {
        focal,
        ..Truth::default()
    });
    with_stereo_depths(&mut window, focal);
    let (result, values, layout) = solve_window(&window, config(false, true, false), false);
    let estimate = values.values[layout.focal(0).unwrap()];
    assert!(
        (estimate - focal).abs() <= 1e-4,
        "focal {:.3} % estimated {:.4} %",
        focal * 1e2,
        estimate * 1e2
    );
    assert_eq!(result.depth_rows_gated, window.observations.len());
}

/// A free landmark observed from keyframes 1 and 2 with exact stereo depths,
/// placed 30 times its depth out along keyframe 1's ray, past the depth gate.
fn with_a_walked_landmark(window: &mut Scene) {
    let p_cam = Vec3F64::new(0.1, -0.05, 2.0);
    let truth = window.keyframes[1].pose.untransform_point(&p_cam);
    let j = window.points.len();
    window
        .points
        .push(window.keyframes[1].pose.untransform_point(&(p_cam * 30.0)));
    for pose_idx in [1, 2] {
        let p = window.keyframes[pose_idx].pose.transform_point(&truth);
        let camera = &window.camera;
        window.observations.push(BaObservation {
            pose_idx,
            point_idx: j,
            pixel: [
                (camera.fx * p.x / p.z + camera.cx) as f32,
                (camera.fy * p.y / p.z + camera.cy) as f32,
            ],
            depth_meas: Some(p.z as f32),
            depth_sigma: 0.01,
            ..Default::default()
        });
    }
    window
        .params
        .observation_views
        .resize(window.observations.len(), 0);
}

/// The re-seed moves a landmark onto its stereo depths; with those rows out
/// of the solve (the focal estimated) nothing would check that move, so
/// there is none. Gated, the rows stay and so does the re-seed.
#[test]
fn no_reseed_while_the_depth_rows_are_out() {
    let mut window = window(&Truth::default());
    with_a_walked_landmark(&mut window);
    let (result, _, _) = solve_window(&window, config(false, true, false), false);
    assert_eq!(result.points_reseeded, 0);
    let (gated, _) = calibrated(
        &window,
        config(false, true, false),
        &OnlineCalibrationState::default(),
        ACTIVE + 1,
    );
    assert_eq!(gated.points_reseeded, 1);
}

/// Camera 0's rotation offset is on the IMU side and the gyro state in the
/// preintegration: neither moves a camera-0 depth, so the depth rows stay.
#[test]
fn stereo_depths_stay_without_the_focal_state() {
    let mut window = window(&Truth::default());
    with_stereo_depths(&mut window, 0.0);
    window.params.report_residuals = true;
    for (rotation, gyro) in [(true, false), (false, true)] {
        let (result, _, _) = solve_window(&window, config(rotation, false, gyro), false);
        let rows = result
            .residuals
            .iter()
            .filter(|r| r.as_ref().is_some_and(|r| r.depth_chi2.is_some()))
            .count();
        assert_eq!(
            (rows, result.depth_rows_gated),
            (window.observations.len(), 0),
            "rotation {rotation}, gyro {gyro}"
        );
    }
}

/// The focal step is additive, so it can reach `1 + s <= 0`, a mirrored
/// image whose cost can still fall: with data mirrored through the
/// principal point and loose priors, the solve refuses those trials.
#[test]
fn the_focal_scale_stays_positive() {
    let window = window(&Truth {
        focal: -1.5,
        ..Truth::default()
    });
    let loose = OnlineCalibrationConfig {
        camera_focal: Some(FocalSlicePrior {
            step_sigma: 10.0,
            value_sigma: 10.0,
        }),
        ..OnlineCalibrationConfig::default()
    };
    let (_, values, layout) = solve_window(&window, loose, false);
    let scale = 1.0 + values.values[layout.focal(0).unwrap()];
    assert!(scale > 0.0, "focal scale {scale:.4}");
}

/// Below 0.2 m/s on the oldest free keyframe, or one free keyframe short of
/// `active_keyframes`, a solve adds no column and returns the carried
/// estimate unchanged.
#[test]
fn a_slow_or_short_window_holds_the_states() {
    let config = config(true, false, false);
    let mut window = window(&Truth {
        theta0: Vec3F64::new(0.1f64.to_radians(), 0.0, 0.0),
        ..Truth::default()
    });
    let (_, carried) = calibrated(&window, config, &OnlineCalibrationState::default(), ACTIVE);
    assert!(!carried.gated);
    let carried = carried.next;
    assert_eq!(carried.solves(), 1);
    let direction = window.keyframes[1].velocity.normalize();

    window.keyframes[1].velocity = direction * 0.19;
    let (_, outcome) = calibrated(&window, config, &carried, ACTIVE);
    assert!(outcome.gated);
    assert_eq!(outcome.columns, 0);
    assert_eq!(outcome.next, carried);

    window.keyframes[1].velocity = direction * 0.21;
    let (_, outcome) = calibrated(&window, config, &carried, ACTIVE);
    assert!(!outcome.gated);
    assert_eq!(outcome.columns, Layout::online(&config, 1).len);

    let (_, outcome) = calibrated(&window, config, &carried, ACTIVE + 1);
    assert_eq!(outcome.columns, 0);
    assert_eq!(outcome.next, carried);
}

/// The primary offset lives on the IMU side, so the solved keyframes stay in
/// the camera frame tracking estimates, and the body
/// `imu_t_bc · Exp(−θ_0) · T_cw` is the true one.
#[test]
fn online_imu_side_rotation_keeps_camera_frame() {
    let injected = 0.3f64.to_radians();
    let truth = Truth {
        theta0: Vec3F64::new(injected, 0.0, 0.0),
        ..Truth::default()
    };
    let window = window(&truth);
    let (result, values, layout) = solve_window(&window, config(true, false, false), false);
    let theta = values.vec3(layout.rotation(0).unwrap());
    let imu_t_bc = imu_t_bc_with_offset(truth.imu_t_bc.as_ref(), theta).unwrap();
    for k in 1..KEYFRAMES {
        let (solved, start) = (&result.keyframes[k].pose, &window.keyframes[k].pose);
        let rotation = angle_deg(&solved.rotation, &start.rotation);
        assert!(rotation < 0.005, "keyframe {k} turned {rotation:.5}°");
        let centre = (solved.inverse().translation - start.inverse().translation).length();
        assert!(centre < 1e-3, "keyframe {k} moved {centre:.2e} m");
        let body = imu_t_bc.compose(solved);
        let error = angle_deg(&body.rotation, &window.body[k].rotation);
        assert!(error < 0.03, "keyframe {k} body off by {error:.4}°");
    }
}

/// Only the gyro state re-integrates the IMU edges.
#[test]
fn only_the_gyro_reintegrates() {
    let window = window(&Truth::default());
    let start = OnlineCalibrationState::default();
    for (rotation, focal, gyro) in [
        (true, false, false),
        (false, true, false),
        (true, true, true),
    ] {
        let input = input(&window, config(rotation, focal, gyro), &start, ACTIVE);
        let solve = CalibratedSolve::new(
            &window.keyframes,
            &kf_local(&window),
            &window.params,
            &input,
        );
        let edges = solve.reintegrated_edges(&window.imu_edges, &window.keyframes, &solve.previous);
        assert_eq!(edges.map(|e| e.len()), gyro.then_some(KEYFRAMES - 1));
    }
}

/// An edge without raw samples cannot be re-integrated, so it would keep
/// `ω_m − b` beside its neighbours' `(I + S) ω_m − b`: the solve leaves the
/// gyro state out (no column, every edge as stored) and counts the edge;
/// the carried gyro estimate is kept for the next solve.
#[test]
fn an_edge_without_samples_holds_the_gyro_state() {
    let mut window = window(&Truth::default());
    let config = config(true, false, true);
    let layout = Layout::online(&config, 1);
    let carried = OnlineCalibrationState::default().advanced(
        &config,
        &layout,
        &Calibration {
            values: vec![0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        false,
    );
    window.map_edges[2].raw_samples.clear();
    let (_, outcome) = calibrated(&window, config, &carried, ACTIVE);
    assert!(!outcome.gated);
    assert_eq!((outcome.columns, outcome.edges_without_samples), (3, 1));
    let gyro = |state: &OnlineCalibrationState| state.start(&layout).gyro(&layout);
    assert_eq!(gyro(&outcome.next), gyro(&carried));
}

/// With fixed landmarks nothing is eliminated, so the calibration rows of
/// the system's right-hand side are minus the derivative of the solve's
/// cost (data at an offset from the truth, every residual a Huber inlier).
#[test]
fn the_border_is_the_derivative_of_the_cost() {
    let window = window(&Truth {
        theta0: Vec3F64::new(0.02f64.to_radians(), 0.0, 0.0),
        secondary: Some((secondary_extrinsic(), Vec3F64::new(0.0, 0.0, 2e-4))),
        focal: 5e-5,
        ..Truth::default()
    });
    let config = config(true, true, true);
    let start = OnlineCalibrationState::default();
    let input = input(&window, config, &start, ACTIVE);
    let kf_local = kf_local(&window);
    let solve = CalibratedSolve::new(&window.keyframes, &kf_local, &window.params, &input);
    assert!(solve.free);
    let point_local = free_point_slots(&window.observations, window.points.len());
    let n_free_kf = kf_local.iter().filter(|&&l| l >= 0).count();
    let depth_on = vec![false; window.observations.len()];
    let se3s: Vec<SE3F32> = window
        .keyframes
        .iter()
        .map(|kf| pose_to_se3(&kf.pose))
        .collect();
    let state = SystemState {
        kfs: &window.keyframes,
        se3s: &se3s,
        xyz: &window.points,
    };
    let frame = Window {
        observations: &window.observations,
        depth_on: &depth_on,
        kf_local: &kf_local,
        point_local: &point_local,
        n_free_kf,
        n_free_pts: 0,
        wheel_edges: &[],
        wheel_info: &[],
        stationary_edges: &[],
        stationary_info: &[],
        prior: None,
    };
    let at = |values: &Calibration| {
        let mut applied = Applied::new(&window.params, &window.camera);
        solve.apply(&window.params, &window.camera, values, &mut applied);
        let edges = solve
            .reintegrated_edges(&window.imu_edges, &window.keyframes, values)
            .unwrap();
        (applied, edges)
    };
    let cost = |values: &Calibration| {
        let (applied, edges) = at(values);
        system_cost(&frame.inputs(&applied, &edges), &state) + prior_cost(&solve, values)
    };
    let calib = Calibration {
        values: (0..solve.layout.len)
            .map(|c| 1e-4 * ((c % 3) as f64 - 1.0))
            .collect(),
    };
    let (applied, edges) = at(&calib);
    let mut inliers = vec![false; window.observations.len()];
    let (system, border) = solve.build(
        &frame.inputs(&applied, &edges),
        &state,
        (&window.params, &window.camera, &calib),
        0.0,
        (&mut inliers, false),
        &[],
    );
    let base = border.unwrap().base;
    for c in 0..solve.layout.len {
        // The visual columns go through the f32 projection, whose round-off
        // puts noise on a difference that grows as 1/h. In the inlier region
        // the cost is near-quadratic, so central differences at h and 2h
        // differ by that noise alone: three times it is the tolerance. A
        // visual step of 5e-4 moves a pixel by 2 px, inside the 5 px knee.
        let visual = solve.layout.rotation(1).is_some_and(|at| c >= at)
            && solve.layout.gyro().is_some_and(|at| c < at);
        let h = if visual { 2.5e-4 } else { 1e-5 };
        let shifted = |d: f64| {
            let mut values = calib.clone();
            values.values[c] += d;
            values
        };
        let central = |h: f64| (cost(&shifted(h)) - cost(&shifted(-h))) / (2.0 * h);
        let (derivative, wider) = (central(h), central(2.0 * h));
        let row = -system.m_vec[base + c];
        // A re-integrated edge's covariance moves with the gyro state, and
        // Gauss-Newton holds the information fixed: the cost's derivative
        // carries an extra `½ rᵀ (dΩ/dS) r` the system leaves out.
        let gyro = solve.layout.gyro().is_some_and(|at| c >= at);
        let relative = if gyro { 5e-3 } else { 1e-4 };
        let tolerance = relative * derivative.abs() + 3.0 * (derivative - wider).abs();
        assert!(
            (row - derivative).abs() <= tolerance,
            "column {c}: system {row:.6e}, cost derivative {derivative:.6e} ± {tolerance:.2e}"
        );
    }
}

/// With the gate closed and the carried calibration at the factory value,
/// the calibrated solve applies nothing: with a marginal prior on the
/// boundary keyframe and stereo depth rows it solves as the plain solve does
/// with them (the prior's own edge left out, its constant out of the cost).
#[test]
fn a_gated_factory_solve_with_a_prior_is_the_plain_solve() {
    use crate::mapping::ba::marginalization::{FrozenPoseSigma, marginalize_frozen};
    let mut window = window(&Truth::default());
    let sigma = FrozenPoseSigma::default();
    let mut prior = marginalize_frozen(
        None,
        &window.keyframes[0],
        &window.keyframes[1],
        &window.imu_edges[0],
        &window.params,
        sigma,
        window.params.boundary_imu_info_scale,
    )
    .unwrap();
    // A large constant would swamp the f32 cost if it entered it.
    prior.constant += 1e9;
    // Off the truth, so the solve has work to do.
    for (k, kf) in window.keyframes.iter_mut().enumerate().skip(2) {
        kf.pose.translation.x += 0.004 * k as f64;
        kf.velocity.y += 0.02;
    }
    // Exact stereo depths: the plain solve keeps their rows, so must a gated one.
    with_stereo_depths(&mut window, 0.0);
    window.params.boundary = BoundaryPrior::Marginal(sigma);
    window.params.prior = Some(prior);
    let plain = visual_inertial_bundle_adjust(
        &window.keyframes,
        &window.points,
        &window.observations,
        &window.imu_edges,
        &[],
        &[],
        &window.camera,
        &window.params,
    )
    .unwrap();
    // One free keyframe short of the window: the gate holds the state.
    let (gated, outcome) = calibrated(
        &window,
        config(true, false, false),
        &OnlineCalibrationState::default(),
        ACTIVE + 1,
    );
    assert!(outcome.gated);
    assert_eq!(
        (gated.iterations, gated.converged),
        (plain.iterations, plain.converged)
    );
    assert!(plain.iterations > 1);
    for (a, b) in gated.keyframes.iter().zip(&plain.keyframes) {
        assert!((a.pose.translation - b.pose.translation).length() < 1e-12);
        assert!(angle_deg(&a.pose.rotation, &b.pose.rotation) < 1e-9);
        assert!((a.velocity - b.velocity).length() < 1e-12);
    }
    assert!((gated.final_cost - plain.final_cost).abs() <= 1e-9 * plain.final_cost.max(1.0));
    assert_eq!(gated.depth_rows_gated, plain.depth_rows_gated);
}

/// At the factory value the rotation state hands the solve the extrinsic it
/// was given, `None` included, so a gated solve is the plain one bit for bit.
#[test]
fn a_gated_factory_rotation_solve_without_extrinsic_is_the_plain_solve() {
    let mut window = window(&Truth {
        imu_t_bc: None,
        ..Truth::default()
    });
    for (k, kf) in window.keyframes.iter_mut().enumerate().skip(2) {
        kf.pose.translation.x += 0.004 * k as f64;
        kf.velocity.y += 0.02;
    }
    let plain = visual_inertial_bundle_adjust(
        &window.keyframes,
        &window.points,
        &window.observations,
        &window.imu_edges,
        &[],
        &[],
        &window.camera,
        &window.params,
    )
    .unwrap();
    let (gated, outcome) = calibrated(
        &window,
        config(true, false, false),
        &OnlineCalibrationState::default(),
        ACTIVE + 1,
    );
    assert!(outcome.gated);
    assert_eq!(gated.iterations, plain.iterations);
    for (a, b) in gated.keyframes.iter().zip(&plain.keyframes) {
        assert_eq!(a.pose.rotation, b.pose.rotation);
        assert_eq!(a.pose.translation, b.pose.translation);
        assert_eq!(
            (a.velocity, a.bias.gyro, a.bias.accel),
            (b.velocity, b.bias.gyro, b.bias.accel)
        );
    }
    assert_eq!(gated.final_cost, plain.final_cost);
}

/// A trial's secondary camera is turned by the trial's offset: a free
/// landmark the offset step puts behind that camera is held, and the flip
/// that remains refuses the step, as a flip from keyframe motion does.
#[test]
fn the_trial_cheirality_reads_the_trial_offsets() {
    let window = window(&Truth {
        secondary: Some((secondary_extrinsic(), Vec3F64::ZERO)),
        ..Truth::default()
    });
    let layout = Layout::online(&config(true, false, false), 2);
    let start = OnlineCalibrationState::default();
    let input = input(&window, config(true, false, false), &start, ACTIVE);
    let solve = CalibratedSolve::new(
        &window.keyframes,
        &kf_local(&window),
        &window.params,
        &input,
    );
    let mut current = Applied::new(&window.params, &window.camera);
    solve.apply(
        &window.params,
        &window.camera,
        &Calibration::zero(&layout),
        &mut current,
    );
    let mut turned = Calibration::zero(&layout);
    turned.values[layout.rotation(1).unwrap() + 1] = 3.0;
    let mut trial = current.clone();
    solve.apply(&window.params, &window.camera, &turned, &mut trial);

    let kf = &window.keyframes[1];
    let in_secondary = Vec3F64::new(0.0, 0.0, 2.0);
    let point = secondary_extrinsic()
        .compose(&kf.pose)
        .untransform_point(&in_secondary);
    let observations = [BaObservation {
        pose_idx: 1,
        point_idx: 0,
        ..Default::default()
    }];
    current.params.observation_views = vec![1];
    trial.params.observation_views = vec![1];
    let before = [point];
    let mut after = [point + Vec3F64::new(1e-6, 0.0, 0.0)];
    let outcome = trial_cheirality(
        &observations,
        (&current, &trial),
        (&[true], &[0]),
        (&window.keyframes, &before),
        &window.keyframes,
        &mut after,
    );
    assert_eq!((outcome.points_held, outcome.refuse), (1, true));
    assert_eq!(after, before);
}

/// Free landmarks: the bordered step (keyframes and states from the reduced
/// system, points back-substituted with their border term) is the step of
/// the dense, unreduced joint system. The joint keyframe and state blocks
/// come from the same window with its points held, the point blocks and
/// their keyframe and state couplings from the free build.
/// `m⁻¹ v` by faer's `llt` + `solve`.
fn solve_dense(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    let rhs = Mat::<f64>::from_fn(v.len(), 1, |i, _| v[i]);
    let x = m.llt(faer::Side::Lower).unwrap().solve(&rhs);
    (0..v.len()).map(|i| x[(i, 0)]).collect()
}

/// `damped_step` is faer's `llt` + `solve` of the damped, symmetrized
/// matrix, bit for bit: the identity a swap of the factor must keep. Four
/// free keyframes and six calibration columns, slightly asymmetric as an
/// assembled system is.
#[test]
fn damped_step_is_faers_llt_bit_for_bit() {
    let dim = 4 * 15 + 6;
    let mut m_mat = super::super::reduced_system_tests::mixed_scale_spd(dim, 11);
    for i in 0..dim {
        for j in 0..i {
            m_mat[(i, j)] *= 1.0 + 1e-13 * ((i + j) % 5) as f64;
        }
    }
    let m_vec: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.7).sin()).collect();
    let lambda = 1e-3;
    let mut dense = DenseLlt::new(dim, faer::get_global_parallelism());
    let got = damped_step(&mut dense, m_mat.clone(), &m_vec, lambda).unwrap();
    let mut damped = m_mat;
    for d in 0..dim {
        damped[(d, d)] += lambda * damped[(d, d)].max(MIN_DAMPING_FLOOR);
    }
    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = 0.5 * (damped[(i, j)] + damped[(j, i)]);
            damped[(i, j)] = avg;
            damped[(j, i)] = avg;
        }
    }
    let expected = solve_dense(&damped, &m_vec);
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn the_bordered_step_is_the_joint_step_with_free_landmarks() {
    let mut window = window(&Truth {
        theta0: Vec3F64::new(0.02f64.to_radians(), 0.0, 0.0),
        secondary: Some((secondary_extrinsic(), Vec3F64::new(0.0, 0.0, 2e-4))),
        focal: 5e-5,
        ..Truth::default()
    });
    // Points seen by every free keyframe in both cameras, a little off.
    let secondary = secondary_extrinsic();
    for i in 0..12 {
        let p_cam = Vec3F64::new(
            -0.4 + 0.1 * i as f64,
            0.05 * (i % 3) as f64 - 0.05,
            4.0 + 0.2 * (i % 4) as f64,
        );
        let truth = window.keyframes[2].pose.untransform_point(&p_cam);
        let j = window.points.len();
        window
            .points
            .push(truth + Vec3F64::new(2e-3, -1e-3, 3e-3) * ((i % 2) as f64 - 0.5));
        for pose_idx in 1..KEYFRAMES {
            for (view, from_primary) in [(0u8, Pose3d::IDENTITY), (1, secondary)] {
                let p = from_primary
                    .compose(&window.keyframes[pose_idx].pose)
                    .transform_point(&truth);
                let camera = &window.camera;
                window.observations.push(BaObservation {
                    pose_idx,
                    point_idx: j,
                    pixel: [
                        (camera.fx * p.x / p.z + camera.cx) as f32,
                        (camera.fy * p.y / p.z + camera.cy) as f32,
                    ],
                    ..Default::default()
                });
                window.params.observation_views.push(view);
            }
        }
    }
    let config = config(true, true, true);
    let start = OnlineCalibrationState::default();
    let input = input(&window, config, &start, ACTIVE);
    let kf_local = kf_local(&window);
    let solve = CalibratedSolve::new(&window.keyframes, &kf_local, &window.params, &input);
    assert!(solve.free);
    let n_free_kf = kf_local.iter().filter(|&&l| l >= 0).count();
    let free_points = free_point_slots(&window.observations, window.points.len());
    let n_free_pts = free_points.iter().filter(|&&x| x >= 0).count();
    assert_eq!(n_free_pts, 12);
    let held_points = vec![-1i64; window.points.len()];
    let depth_on = vec![false; window.observations.len()];
    let se3s: Vec<SE3F32> = window
        .keyframes
        .iter()
        .map(|kf| pose_to_se3(&kf.pose))
        .collect();
    let state = SystemState {
        kfs: &window.keyframes,
        se3s: &se3s,
        xyz: &window.points,
    };
    fn frame<'a>(
        window: &'a Scene,
        (depth_on, kf_local): (&'a [bool], &'a [i64]),
        point_local: &'a [i64],
        (n_free_kf, n_free_pts): (usize, usize),
    ) -> Window<'a> {
        Window {
            observations: &window.observations,
            depth_on,
            kf_local,
            point_local,
            n_free_kf,
            n_free_pts,
            wheel_edges: &[],
            wheel_info: &[],
            stationary_edges: &[],
            stationary_info: &[],
            prior: None,
        }
    }
    let calib = solve.previous.clone();
    let mut applied = Applied::new(&window.params, &window.camera);
    solve.apply(&window.params, &window.camera, &calib, &mut applied);
    let edges = solve
        .reintegrated_edges(&window.imu_edges, &window.keyframes, &calib)
        .unwrap();
    let factory = (&window.params, &window.camera, &calib);
    let mut inliers = vec![false; window.observations.len()];
    let free = frame(
        &window,
        (&depth_on, &kf_local),
        &free_points,
        (n_free_kf, n_free_pts),
    );
    let (reduced, border) = solve.build(
        &free.inputs(&applied, &edges),
        &state,
        factory,
        0.0,
        (&mut inliers, false),
        &[],
    );
    let border = border.unwrap();
    let held = frame(
        &window,
        (&depth_on, &kf_local),
        &held_points,
        (n_free_kf, 0),
    );
    let (joint, _) = solve.build(
        &held.inputs(&applied, &edges),
        &state,
        factory,
        0.0,
        (&mut inliers, false),
        &[],
    );

    let dim = reduced.m_vec.len();
    let full = dim + 3 * n_free_pts;
    let mut h = Mat::<f64>::zeros(full, full);
    let mut g = vec![0.0; full];
    for r in 0..dim {
        g[r] = joint.m_vec[r];
        for c in 0..dim {
            h[(r, c)] = joint.m_mat[(r, c)];
        }
    }
    let vis = &reduced.vis;
    for x in 0..n_free_pts {
        let at = dim + 3 * x;
        for a in 0..3 {
            g[at + a] = vis.g_point[x][a];
            for b in 0..3 {
                h[(at + a, at + b)] = vis.c[x][(a, b)];
            }
        }
        for (slot, b) in &vis.b_by_point[x] {
            for r in 0..6 {
                for a in 0..3 {
                    h[(slot * KF_DOF + r, at + a)] += b[(r, a)];
                    h[(at + a, slot * KF_DOF + r)] += b[(r, a)];
                }
            }
        }
        for (c, b_c) in &border.by_point[x] {
            for a in 0..3 {
                h[(border.base + c, at + a)] += b_c[a];
                h[(at + a, border.base + c)] += b_c[a];
            }
        }
    }
    let dense = solve_dense(&h, &g);
    let d_full = solve_dense(&reduced.m_mat, &reduced.m_vec);
    let d_point = back_substitute(vis, &reduced.c_inv, Some(&border), &d_full, n_free_pts);
    let bordered: Vec<f64> = d_full
        .iter()
        .copied()
        .chain(d_point.iter().flat_map(|d| [d[0], d[1], d[2]]))
        .collect();
    let scale = dense.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(scale > 0.0);
    for (k, (a, b)) in bordered.iter().zip(&dense).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * scale,
            "entry {k}: bordered {a:.6e}, joint {b:.6e} (scale {scale:.2e})"
        );
    }
}

/// Gated at a zero carried gyro correction, the solve keeps each edge's
/// stored preintegration (first-order bias correction) as the plain solve
/// does, so with keyframe gyro biases off the edges' it is the plain solve
/// bit for bit; re-integrated edges would differ by the linearization.
#[test]
fn a_gated_zero_gyro_solve_is_the_plain_solve() {
    let mut window = window(&Truth::default());
    for kf in &mut window.keyframes {
        kf.bias.gyro = Vec3F64::new(1e-3, -1e-3, 5e-4);
    }
    let plain = visual_inertial_bundle_adjust(
        &window.keyframes,
        &window.points,
        &window.observations,
        &window.imu_edges,
        &[],
        &[],
        &window.camera,
        &window.params,
    )
    .unwrap();
    let (gated, outcome) = calibrated(
        &window,
        config(false, false, true),
        &OnlineCalibrationState::default(),
        ACTIVE + 1,
    );
    assert!(outcome.gated);
    assert_eq!(gated.iterations, plain.iterations);
    for (a, b) in gated.keyframes.iter().zip(&plain.keyframes) {
        assert_eq!(a.pose.rotation, b.pose.rotation);
        assert_eq!(a.pose.translation, b.pose.translation);
        assert_eq!(a.bias.gyro, b.bias.gyro);
    }
    assert_eq!(gated.final_cost, plain.final_cost);
}

/// Gated, a carried focal scale `s` is applied as a constant, so a stereo
/// depth measured under the factory focal reads `(1 + s) z` there, sigma
/// too. With the true focal 0.5 % long and that estimate carried, every
/// depth row agrees with the solution.
#[test]
fn a_gated_solve_reads_the_depths_at_the_carried_focal() {
    let focal = 0.005;
    let mut window = window(&Truth {
        focal,
        ..Truth::default()
    });
    with_stereo_depths(&mut window, focal);
    window.params.report_residuals = true;
    let config = config(false, true, false);
    let carried = OnlineCalibrationState::default().advanced(
        &config,
        &Layout::online(&config, 1),
        &Calibration {
            values: vec![focal],
        },
        false,
    );
    let (result, outcome) = calibrated(&window, config, &carried, ACTIVE + 1);
    assert!(outcome.gated);
    let worst = result
        .residuals
        .iter()
        .filter_map(|r| r.as_ref()?.depth_chi2)
        .fold(0.0f64, f64::max);
    assert!(worst < 0.1, "depth chi2 up to {worst:.3}");
}
