//! The linearization and the solve: the system's gradient is the cost's derivative,
//! a stereo pair triangulates its point, and the LM loop's rules.

use std::collections::BTreeMap;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SMatF64, SO3F64, SVecF64, Vec3F64};
use kornia_factors::inertial::preintegration::information;
use kornia_factors::reprojection::AnchoredLandmark;
use kornia_sensors::imu::{ImuBias, ImuMeasurement, ImuNoise, PreintegratedImu};

use crate::inertial::nav_state::FrameNavState;
use crate::odometry::config::{VioTuning, VisualJacobians};
use crate::odometry::keyframes::MargPlan;
use crate::odometry::landmarks::{Landmark, LandmarkStore};
use crate::odometry::linearize::{
    Cost, Linearization, Order, Rows, VarKind, cost, landmark_rows, linearize, trial_cost,
};
use crate::odometry::solve::{SolveScratch, apply_landmark_step, optimize};
use crate::odometry::state::{STATE_DOF, StateWithLin};
use crate::odometry::synthetic::IMAGE_SIZE;
use crate::odometry::window::{FrameReport, ImuEdge, StereoView, Window};
use crate::solver::landmark_schur::{LandmarkBlock, huber};
use crate::solver::lm::{lambda_after_accept, lambda_after_reject};
use crate::solver::triangulation::triangulate_from_host;

const BASELINE: f64 = 0.11;

fn camera() -> kornia_3d::camera::PinholeCamera {
    kornia_3d::camera::PinholeCamera {
        fx: 435.0,
        fy: 435.0,
        cx: 376.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

fn views() -> [StereoView; 2] {
    [
        StereoView {
            camera: camera(),
            size: IMAGE_SIZE,
            camera_from_primary: Pose3d::IDENTITY,
        },
        StereoView {
            camera: camera(),
            size: IMAGE_SIZE,
            camera_from_primary: Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-BASELINE, 0.0, 0.0)),
        },
    ]
}

fn project(view: &StereoView, pose_cw: &Pose3d, point: &Vec3F64) -> [f64; 2] {
    let p = view
        .camera_from_primary
        .compose(pose_cw)
        .transform_point(point);
    let c = &view.camera;
    [c.fx * p.x / p.z + c.cx, c.fy * p.y / p.z + c.cy]
}

/// Two states 0.1 s apart under a constant reading, both perturbed off the
/// truth, the second free; landmarks hosted in the first, seen by both
/// cameras of both frames with a little pixel error.
fn two_state_window() -> Window {
    let t_bc = crate::odometry::synthetic::camera_to_body();
    let gravity = Vec3F64::new(0.0, 0.0, -kornia_sensors::imu::GRAVITY_MAGNITUDE);
    let mut window = Window::new(&VioTuning::default(), views(), t_bc, gravity);
    // The camera looks along world +x, z up.
    let r_wc = Mat3F64::from_cols(
        Vec3F64::new(0.0, -1.0, 0.0),
        Vec3F64::new(0.0, 0.0, -1.0),
        Vec3F64::new(1.0, 0.0, 0.0),
    );
    let pose0 = Pose3d::new(r_wc, Vec3F64::ZERO).inverse();
    let pose1 = Pose3d::new(
        r_wc * SO3F64::exp(Vec3F64::new(0.0, 0.02, 0.0)).matrix(),
        Vec3F64::new(0.12, 0.01, 0.0),
    )
    .inverse();
    let state = |pose_cw: Pose3d| FrameNavState {
        pose_cw,
        velocity: Vec3F64::new(1.2, 0.1, 0.0),
        bias: ImuBias {
            gyro: Vec3F64::new(1e-3, -2e-3, 5e-4),
            accel: Vec3F64::new(0.02, -0.01, 0.03),
        },
    };
    window.initialize_at(0, state(pose0));
    let calib = ImuNoise {
        gyro_noise: 1.7e-4,
        accel_noise: 2e-3,
        gyro_bias_noise: 1.9e-5,
        accel_bias_noise: 3e-3,
    };
    let samples: Vec<ImuMeasurement> = (1..=20)
        .map(|k| ImuMeasurement {
            timestamp: k as f64 * 0.005,
            gyro: Vec3F64::new(0.01, 0.2, -0.02),
            accel: Vec3F64::new(0.3, 9.7, 0.4),
        })
        .collect();
    let pim = PreintegratedImu::from_measurements(ImuBias::default(), calib, &samples, 0.0, 0.1);
    let omega = information(&pim, 1.0).omega;
    let id1 = 100_000_000;
    window.states.insert(id1, StateWithLin::new(state(pose1)));
    window.imu.insert(
        0,
        ImuEdge {
            to: id1,
            pim,
            omega,
        },
    );
    let views = views();
    for k in 0..12u64 {
        let point = Vec3F64::new(
            3.0 + 0.3 * k as f64,
            -1.0 + 0.2 * k as f64,
            -0.6 + 0.1 * (k % 4) as f64,
        );
        let mut observations = BTreeMap::new();
        for (frame, pose) in [(0, pose0), (id1, pose1)] {
            for camera in 0..2u8 {
                let mut pixel = project(&views[usize::from(camera)], &pose, &point);
                pixel[0] += 0.3 * ((k + u64::from(camera)) % 3) as f64 - 0.3;
                pixel[1] -= 0.2 * (k % 2) as f64;
                observations.insert((frame, camera), pixel);
            }
        }
        let value = AnchoredLandmark::from_host_point(&pose0.transform_point(&point)).unwrap();
        window.landmarks.insert(
            k,
            Landmark {
                host: 0,
                value,
                observations,
            },
        );
    }
    window
}

/// The gradient `linearize` puts in the system is the derivative of `cost`
/// along every dimension of the free state: the Jacobians, their signs and
/// the Huber weights agree with the cost the solve accepts on.
#[test]
fn the_system_gradient_is_the_cost_derivative() {
    let window = two_state_window();
    let mut lin = Linearization::default();
    linearize(&window, &mut lin).unwrap();
    let entry = *lin
        .order
        .entries()
        .iter()
        .find(|e| e.id == 100_000_000 && e.kind == VarKind::State)
        .unwrap();
    // The IMU cost here is about 5e6, so a central difference carries
    // round-off near `ε · cost / h`: 1e-6 leaves 2e-3 on a 766 component,
    // 1e-5 leaves 4e-6 with truncation still far below the bound.
    let h = 1e-5;
    for d in 0..STATE_DOF {
        let at = |step: f64| {
            let mut moved = two_state_window();
            let mut inc = SVecF64::<STATE_DOF>::zeros();
            inc[d] = step;
            moved
                .states
                .get_mut(&100_000_000)
                .unwrap()
                .apply_increment(&inc);
            cost(&moved).total()
        };
        let numeric = (at(h) - at(-h)) / (2.0 * h);
        // The landmarks are eliminated: the reduced gradient differs from
        // the cost's by `H_pl H_ll⁻¹ b_l`.
        let analytic = gradient_without_landmark_elimination(&window, entry.offset + d);
        assert!(
            (analytic - numeric).abs() <= 1e-5 * numeric.abs().max(1.0),
            "dof {d}: system {analytic:.6e}, cost derivative {numeric:.6e}"
        );
    }
    assert!(lin.cost.rows[0] > 0 && lin.cost.rows[1] > 0);
}

/// The full gradient at index `i` with every landmark held: the reduced
/// system plus `H_pl H_ll⁻¹ b_l` back.
fn gradient_without_landmark_elimination(window: &Window, i: usize) -> f64 {
    let mut lin = Linearization::default();
    linearize(window, &mut lin).unwrap();
    lin.system.b[i]
        + lin.blocks[..lin.used_blocks]
            .iter()
            .map(|(_, b)| b.schur_gradient(i))
            .sum::<f64>()
}

/// A stereo pair triangulates its own point: the right camera's extrinsic
/// has the sign the rows use.
#[test]
fn a_stereo_pair_triangulates_its_point() {
    let views = views();
    let pose = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.1, 0.2, -0.1)).matrix(),
        Vec3F64::new(0.3, -0.2, 1.0),
    );
    let point = pose
        .inverse()
        .transform_point(&Vec3F64::new(0.4, -0.3, 4.0));
    let right = views[1].camera_from_primary.compose(&pose);
    let lm = triangulate_from_host(
        &pose,
        project(&views[0], &pose, &point),
        [(right, project(&views[1], &pose, &point))],
        &camera(),
        0.05,
        3.0,
    )
    .unwrap();
    let back = lm.bearing_vector() * (1.0 / lm.inverse_distance);
    assert!(
        (back - pose.transform_point(&point)).length() < 1e-6,
        "{back:?}"
    );
    // Too close a baseline is skipped.
    assert!(
        triangulate_from_host(
            &pose,
            [376.0, 240.0],
            [(pose, [380.0, 240.0])],
            &camera(),
            0.05,
            3.0
        )
        .is_none()
    );
}

/// The store drops the observations of removed frames, then landmarks left
/// with one; a landmark the frame does not see is lost.
#[test]
fn the_landmark_store_follows_removed_frames() {
    let mut store = LandmarkStore::default();
    let value = AnchoredLandmark {
        bearing: [0.0, 0.0],
        inverse_distance: 0.2,
    };
    for (id, frames) in [(1u64, vec![10, 20, 30]), (2, vec![10, 20])] {
        let observations = frames.iter().map(|&f| ((f, 0u8), [1.0, 2.0])).collect();
        store.insert(
            id,
            Landmark {
                host: 10,
                value,
                observations,
            },
        );
    }
    assert_eq!(store.lost_in(30), vec![2]);
    store.remove_frames(&[10]);
    assert_eq!(store.len(), 1);
    assert!(store.contains(1) && !store.contains(2));
    assert_eq!(store.get(1).map(|l| l.observations.len()), Some(2));
    store.remove(1);
    assert_eq!(store.len(), 0);
}

/// Huber weight at twice the knee is a half, and the damping updates.
#[test]
fn huber_weight_and_damping() {
    let t = VioTuning::default();
    let (w, _) = huber(&SVecF64::<2>::new(2.0, 0.0), t.pixel_sigma, t.huber_px);
    assert!((w * t.pixel_sigma * t.pixel_sigma - 0.5).abs() < 1e-15);
    let (w, c) = huber(&SVecF64::<2>::new(0.6, 0.0), t.pixel_sigma, t.huber_px);
    assert!((w * t.pixel_sigma * t.pixel_sigma - 1.0).abs() < 1e-15);
    assert!((c - 0.5 * 0.36 / 0.25).abs() < 1e-15);
    assert!((lambda_after_accept(3e-4, 1.0, 1e-6) - 1e-4).abs() < 1e-18);
    assert!((lambda_after_accept(3e-4, 0.5, 1e-6) - 3e-4).abs() < 1e-18);
    assert_eq!(lambda_after_accept(1e-6, 1.0, 1e-6), 1e-6);
    assert_eq!(lambda_after_reject(1e-4, 2.0), (2e-4, 4.0));
}

/// LM lowers the cost of the perturbed window within its 8 attempts.
#[test]
fn the_solve_lowers_the_cost_within_its_budget() {
    let mut window = two_state_window();
    let report = optimize(&mut window, &mut SolveScratch::default());
    assert!(!report.failed);
    assert!(report.attempts >= 1 && report.attempts <= 8, "{report:?}");
    assert!(report.final_cost < report.initial_cost, "{report:?}");
    assert!((cost(&window).total() - report.final_cost).abs() <= 1e-9 * report.final_cost.max(1.0));
}

/// A system that never factors leaves the states at the prediction.
#[test]
fn a_failed_factorization_keeps_the_prediction() {
    let mut window = two_state_window();
    for i in 0..window.prior.dim() {
        window.prior.h[(i, i)] -= 1e12;
    }
    let full = |w: &Window| -> Vec<_> {
        w.states
            .values()
            .map(|s| {
                let v = s.value();
                (v.pose_cw, v.velocity, v.bias.gyro, v.bias.accel)
            })
            .collect()
    };
    let before = full(&window);
    let report = optimize(&mut window, &mut SolveScratch::default());
    assert!(report.failed);
    assert_eq!(before, full(&window));
}

/// A marginalization reads only the rows of frames in its order; here
/// the host frame's two rows, which have no pose columns.
#[test]
fn rows_outside_the_order_are_left_out() {
    let window = two_state_window();
    let mut order = Order::default();
    order.push(0, VarKind::State);
    let lm = window.landmarks.get(3).unwrap();
    let (mut block, mut c) = (LandmarkBlock::default(), Cost::default());
    landmark_rows(&window, lm, &order, Rows::In(&order), &mut block, &mut c).unwrap();
    assert_eq!(block.rows(), 2);
    assert_eq!(c.rows, [1, 1]);
    let (mut all, mut c) = (LandmarkBlock::default(), Cost::default());
    let mut full = Order::default();
    window.order(&mut full);
    landmark_rows(&window, lm, &full, Rows::All, &mut all, &mut c).unwrap();
    assert_eq!(all.rows(), 4);
}

/// Under `VisualJacobians::Current` a pose in the prior moved by `δ` gives
/// the visual rows of the same pose linearized afresh at its value, its
/// columns mapped by `J_r(δ)`; under `FirstEstimate` it does not.
#[test]
fn current_visual_jacobians_read_the_current_pose() {
    let blocks = |window: &Window| {
        let mut order = Order::default();
        window.order(&mut order);
        let lm = window.landmarks.get(3).unwrap();
        let (mut block, mut c) = (LandmarkBlock::default(), Cost::default());
        landmark_rows(window, lm, &order, Rows::All, &mut block, &mut c).unwrap();
        block.recorded.clone()
    };
    let step = SVecF64::<STATE_DOF>::from_fn(|r, _| if r < 6 { 2e-2 } else { 0.0 });
    let j_r = kornia_algebra::SE3F64::right_jacobian(
        Vec3F64::new(2e-2, 2e-2, 2e-2),
        Vec3F64::new(2e-2, 2e-2, 2e-2),
    );
    for (jacobians, same) in [
        (VisualJacobians::Current, true),
        (VisualJacobians::FirstEstimate, false),
    ] {
        // The host state 0 is in the prior: moved, it keeps its first estimate.
        let mut moved = two_state_window();
        moved.tuning.visual_jacobians = jacobians;
        moved.states.get_mut(&0).unwrap().apply_increment(&step);
        // The same value linearized afresh.
        let mut fresh = two_state_window();
        fresh.tuning.visual_jacobians = jacobians;
        let value = moved.states[&0].value();
        fresh.states.insert(0, StateWithLin::new(value));
        fresh.states.get_mut(&0).unwrap().set_linearized();
        let (a, b) = (blocks(&moved), blocks(&fresh));
        assert_eq!((a.len(), b.len()), (4, 4));
        let pose = |p: Option<(usize, SMatF64<2, 6>)>| p.map_or(SMatF64::zeros(), |(_, j)| j);
        let max = a
            .iter()
            .zip(&b)
            .map(|(x, y)| {
                (pose(x.0) - pose(y.0))
                    .abs()
                    .max()
                    .max((pose(x.1) - pose(y.1) * j_r).abs().max())
                    .max((x.2 - y.2).abs().max())
            })
            .fold(0.0, f64::max);
        if same {
            assert!(max < 1e-9, "{jacobians:?}: {max}");
        } else {
            assert!(max > 1e-3, "{jacobians:?}: {max}");
        }
    }
}

/// A step that would take the inverse distance below zero stops at zero:
/// the landmark keeps its rows and is not held fixed.
#[test]
fn a_step_past_zero_inverse_distance_clamps_at_zero() {
    let mut window = two_state_window();
    let lm = window.landmarks.get_mut(0).unwrap();
    lm.value.inverse_distance = 0.01;
    apply_landmark_step(
        &mut window.landmarks,
        0,
        &SVecF64::<3>::new(0.0, 0.0, -0.05),
    );
    let rho = window.landmarks.get(0).unwrap().value.inverse_distance;
    let mut lin = Linearization::default();
    linearize(&window, &mut lin).unwrap();
    let block = lin.blocks[..lin.used_blocks]
        .iter()
        .find(|(id, _)| *id == 0)
        .map(|(_, block)| block)
        .unwrap();
    assert_eq!(lin.fixed_landmarks, 0, "rho {rho}");
    assert_eq!(rho, 0.0);
    assert!(block.rows() > 0);
}

/// A landmark none of whose rows can be formed (its point is behind every
/// camera) leaves the window after the solve instead of staying fixed.
#[test]
fn a_landmark_without_rows_leaves_after_the_solve() {
    let mut window = two_state_window();
    let mut observations = BTreeMap::new();
    for frame in [0, 100_000_000] {
        for camera in 0..2u8 {
            observations.insert((frame, camera), [300.0, 200.0]);
        }
    }
    let behind = Vec3F64::new(0.5, 0.2, -3.0);
    window.landmarks.insert(
        99,
        Landmark {
            host: 0,
            value: AnchoredLandmark::from_host_point(&behind).unwrap(),
            observations,
        },
    );
    let mut scratch = SolveScratch::default();
    let report = optimize(&mut window, &mut scratch);
    assert!(report.landmarks_fixed >= 1);
    assert!(window.landmarks.get(99).is_none());
    assert_eq!(window.landmarks.len(), 12);
}

/// Under `Current`, a linearized pose moved by `δ` (0.3 rad) has the system
/// gradient of its step `Δ`, added to `δ`: the vision cost's central
/// difference along `Δ`. IMU edges and the prior are removed so only the
/// visual rows count.
#[test]
fn current_jacobians_follow_the_first_estimate_tangent() {
    let mut window = two_state_window();
    window.tuning.visual_jacobians = VisualJacobians::Current;
    window.imu.clear();
    window.prior = crate::odometry::marginalize::MargPrior::zero(0, VarKind::State);
    let axis = Vec3F64::new(1.0, -2.0, 0.5) * (0.3 / Vec3F64::new(1.0, -2.0, 0.5).length());
    let delta = SVecF64::<STATE_DOF>::from_fn(|r, _| match r {
        0..3 => 0.05 * (r as f64 - 1.0),
        3..6 => axis.to_array()[r - 3],
        _ => 0.0,
    });
    window.states.get_mut(&0).unwrap().apply_increment(&delta);
    let mut lin = Linearization::default();
    linearize(&window, &mut lin).unwrap();
    let offset = lin.order.find(0).unwrap().offset;
    let h = 1e-6;
    let (mut analytic, mut numeric) = ([0.0; 6], [0.0; 6]);
    for d in 0..6 {
        let at = |step: f64| {
            let mut moved = two_state_window();
            moved.tuning.visual_jacobians = VisualJacobians::Current;
            moved.imu.clear();
            moved.prior = crate::odometry::marginalize::MargPrior::zero(0, VarKind::State);
            let state = moved.states.get_mut(&0).unwrap();
            state.apply_increment(&delta);
            let mut inc = SVecF64::<STATE_DOF>::zeros();
            inc[d] = step;
            state.apply_increment(&inc);
            cost(&moved).total()
        };
        numeric[d] = (at(h) - at(-h)) / (2.0 * h);
        analytic[d] = gradient_without_landmark_elimination(&window, offset + d);
    }
    let scale = numeric.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let error = analytic
        .iter()
        .zip(&numeric)
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()))
        / scale;
    assert!(
        error <= 1e-6,
        "relative {error:.3e}: system {analytic:?}, cost derivative {numeric:?}"
    );
}

/// A landmark 6 cm ahead of the host, seen from the second frame 12 cm
/// further along the view: that row's point is behind its camera, so it
/// is skipped and only the host row enters the block.
#[test]
fn a_point_behind_the_target_camera_has_no_row() {
    let mut window = two_state_window();
    let id1 = 100_000_000;
    let pose0 = window.frame_pose(0).unwrap();
    let pose1 = window.frame_pose(id1).unwrap();
    let point_h = Vec3F64::new(0.0, 0.0, 0.06);
    let point_w = pose0.inverse().transform_point(&point_h);
    assert!(pose1.transform_point(&point_w).z < 0.0);
    let mut observations = BTreeMap::new();
    observations.insert((0, 0u8), project(&views()[0], &pose0, &point_w));
    observations.insert((id1, 0u8), [376.0, 240.0]);
    window.landmarks.insert(
        50,
        Landmark {
            host: 0,
            value: AnchoredLandmark::from_host_point(&point_h).unwrap(),
            observations,
        },
    );
    let mut order = Order::default();
    window.order(&mut order);
    let lm = window.landmarks.get(50).unwrap();
    let (mut block, mut c) = (LandmarkBlock::default(), Cost::default());
    landmark_rows(&window, lm, &order, Rows::All, &mut block, &mut c).unwrap();
    assert_eq!(c.skipped, 1);
    assert_eq!(block.rows(), 1);
    assert_eq!(c.rows, [1, 0]);
}

/// The second frame passes 1 m beside a point that its first estimate, 1.5 m
/// further along the view, puts `first_estimate_depth` (m) in front of its
/// image plane.
fn window_past_a_point(jacobians: VisualJacobians, first_estimate_depth: f64) -> Window {
    let id1 = 100_000_000;
    let mut window = two_state_window();
    window.tuning.visual_jacobians = jacobians;
    let point_h = Vec3F64::new(1.0, 0.5, 8.0);
    let pose0 = window.frame_pose(0).unwrap();
    let point_w = pose0.inverse().transform_point(&point_h);

    let mut state = window.states[&id1].value();
    let depth = state.pose_cw.transform_point(&point_w).z;
    state.pose_cw.translation.z += first_estimate_depth - depth;
    let mut state = StateWithLin::new(state);
    state.set_linearized();
    let back = state.value().pose_cw.rotation.transpose() * Vec3F64::new(0.0, 0.0, 1.5);
    let mut step = SVecF64::<STATE_DOF>::zeros();
    for (i, value) in back.to_array().into_iter().enumerate() {
        step[i] = value;
    }
    state.apply_increment(&step);
    let pose1 = state.value().pose_cw;
    assert!((pose1.transform_point(&point_w).z - 1.5).abs() < 0.01);
    window.states.insert(id1, state);

    let mut observations = BTreeMap::new();
    for camera in [0u8, 1] {
        let view = &views()[usize::from(camera)];
        observations.insert((0, camera), project(view, &pose0, &point_w));
        observations.insert((id1, camera), project(view, &pose1, &point_w));
    }
    window.landmarks.insert(
        50,
        Landmark {
            host: 0,
            value: AnchoredLandmark::from_host_point(&point_h).unwrap(),
            observations,
        },
    );
    window
}

/// A row whose derivative is taken where the camera could not have seen the
/// point is skipped: near the image plane the projection's derivative has no
/// bound. Taken at the current pose, which sees the point, the row stays.
#[test]
fn a_point_its_first_estimate_cannot_see_has_no_row() {
    for (jacobians, skipped) in [
        (VisualJacobians::FirstEstimate, 2),
        (VisualJacobians::BasaltHybrid, 0),
        (VisualJacobians::Current, 0),
    ] {
        let window = window_past_a_point(jacobians, 3e-3);
        let mut order = Order::default();
        window.order(&mut order);
        let lm = window.landmarks.get(50).unwrap();
        let (mut block, mut c) = (LandmarkBlock::default(), Cost::default());
        landmark_rows(&window, lm, &order, Rows::All, &mut block, &mut c).unwrap();
        assert_eq!(
            (c.skipped, block.rows()),
            (skipped, 4 - skipped),
            "{jacobians:?}"
        );
    }
}

/// A leaving landmark whose rows make the marginalized block indefinite is
/// left out of the prior, and the window goes on.
#[test]
fn a_landmark_that_breaks_the_marginal_block_is_left_out() {
    let id1 = 100_000_000;
    let plan = MargPlan {
        last_state_to_marg: id1,
        states_vel_bias: Vec::new(),
        states_all: vec![0],
        keyframes_to_marg: vec![0],
    };
    let marginalized = |with_landmark: bool| {
        let mut window = window_past_a_point(VisualJacobians::FirstEstimate, 3e-3);
        // An image so large that the row stays, and pixels so exact that its
        // rounding error exceeds the prior and the IMU.
        window.tuning.pixel_sigma = 1e-6;
        for view in &mut window.cameras {
            view.size.width = 1 << 40;
        }
        if !with_landmark {
            window.landmarks.remove(50);
        }
        window
            .marginalize(&plan, &mut FrameReport::default())
            .unwrap();
        window
    };
    let (broken, clean) = (marginalized(true), marginalized(false));
    assert_eq!(broken.indefinite_marginals(), 1);
    assert_eq!(clean.indefinite_marginals(), 0);
    assert_eq!(broken.prior.h, clean.prior.h);
    assert_eq!(broken.prior.b, clean.prior.b);
    assert!(!broken.landmarks.contains(50));
    assert!(broken.states.contains_key(&id1));
}

/// One landmark whose Gauss-Newton step overshoots (a 10 m point seen
/// 40 px off in the target frame, IMU edges removed so vision decides) must
/// not freeze the solve. Undamped, its step stays the full Gauss-Newton
/// step however large λ grows, so every trial is rejected; damped, the step
/// shrinks with λ until one is accepted.
#[test]
fn an_overshooting_landmark_does_not_stall_the_solve() {
    let mut window = two_state_window();
    window.imu.clear();
    let id1 = 100_000_000;
    let pose0 = window.frame_pose(0).unwrap();
    let pose1 = window.frame_pose(id1).unwrap();
    let point_h = Vec3F64::new(0.4, -0.2, 10.0);
    let point_w = pose0.inverse().transform_point(&point_h);
    let mut observations = BTreeMap::new();
    observations.insert((0, 0u8), project(&views()[0], &pose0, &point_w));
    let mut off = project(&views()[0], &pose1, &point_w);
    off[0] += 40.0;
    observations.insert((id1, 0u8), off);
    window.landmarks.insert(
        77,
        Landmark {
            host: 0,
            value: AnchoredLandmark::from_host_point(&point_h).unwrap(),
            observations,
        },
    );
    let mut scratch = SolveScratch::default();
    let report = optimize(&mut window, &mut scratch);
    assert!(report.rejected < report.attempts, "{report:?}");
    assert!(report.final_cost < report.initial_cost, "{report:?}");
}

/// Past `λ_max` a rejected step stops the solve as not converged, even
/// when the step was tiny; below it a tiny step is convergence.
#[test]
fn a_lambda_max_exit_is_not_convergence() {
    use crate::odometry::solve::stop_after_reject;
    assert_eq!(stop_after_reject(1e3, 1e2, 0.0), Some(false));
    assert_eq!(stop_after_reject(1.0, 1e2, 0.0), Some(true));
    assert_eq!(stop_after_reject(1.0, 1e2, 1.0), None);
}

/// A row whose point is in front of the target camera at its current pose
/// but behind it at the first estimate has no Jacobian under
/// `FirstEstimate`. The LM baseline (the linearization's cost) and a trial
/// at the same values must then count the same rows.
#[test]
fn the_trial_cost_counts_the_linearized_rows_only() {
    let mut window = two_state_window();
    let id1 = 100_000_000;
    let state = window.states.get_mut(&id1).unwrap();
    state.set_linearized();
    let back = SVecF64::<STATE_DOF>::from_fn(|r, _| if r == 0 { 0.1 } else { 0.0 });
    state.apply_increment(&back);
    let pose0 = window.frame_pose(0).unwrap();
    let point_h = Vec3F64::new(0.0, 0.0, 0.07);
    let point_w = pose0.inverse().transform_point(&point_h);
    assert!(
        window
            .frame_jacobian_pose(id1)
            .unwrap()
            .transform_point(&point_w)
            .z
            < 0.0
    );
    let current = window.frame_pose(id1).unwrap();
    assert!(current.transform_point(&point_w).z > 0.0);
    let mut observations = BTreeMap::new();
    observations.insert((0, 0u8), project(&views()[0], &pose0, &point_w));
    let mut seen = project(&views()[0], &current, &point_w);
    seen[0] += 3.0;
    observations.insert((id1, 0u8), seen);
    window.landmarks.insert(
        60,
        Landmark {
            host: 0,
            value: AnchoredLandmark::from_host_point(&point_h).unwrap(),
            observations,
        },
    );
    let mut lin = Linearization::default();
    linearize(&window, &mut lin).unwrap();
    let trial = trial_cost(&window, &lin, &mut Vec::new());
    assert_eq!(trial.total(), lin.cost.total());
}

/// A trial that pushes a linearized row past the depth gate is not cheaper
/// for losing that row: its cost is infinite, so LM rejects the step.
#[test]
fn a_trial_that_drops_a_linearized_row_is_rejected() {
    let mut window = two_state_window();
    let mut lin = Linearization::default();
    linearize(&window, &mut lin).unwrap();
    let baseline = trial_cost(&window, &lin, &mut Vec::new());
    assert!(baseline.total().is_finite());
    // The target frame sits 12 cm ahead along the host's view: a large
    // inverse distance puts the point behind it.
    window.landmarks.get_mut(0).unwrap().value.inverse_distance = 20.0;
    let trial = trial_cost(&window, &lin, &mut Vec::new());
    assert!(trial.skipped > 0);
    assert!(trial.total().is_infinite(), "{trial:?}");
}
