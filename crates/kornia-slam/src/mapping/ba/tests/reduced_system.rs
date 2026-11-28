use super::*;
use kornia_algebra::Mat3F64;
use kornia_factors::inertial::stationary::StationaryFactor;
use kornia_factors::wheel_odometry::WheelOdomMeasurement;
use kornia_sensors::imu::{ImuCalib, ImuMeasurement};
use kornia_sensors::wheel::PlanarMotion;

const EDGE_S: f64 = 0.2;
const IMU_HZ: f64 = 200.0;

fn calib() -> ImuCalib {
    ImuCalib {
        gyro_noise: 1.2e-4,
        accel_noise: 1.9e-3,
        gyro_bias_noise: 2e-6,
        accel_bias_noise: 4e-5,
    }
}

pub(super) struct Window {
    pub keyframes: Vec<ViBaKeyframe>,
    pub points: Vec<Vec3F64>,
    pub observations: Vec<BaObservation>,
    pub imu_edges: Vec<ImuFactor>,
    pub camera: PinholeCamera,
}

/// `n_keyframes` level keyframes cruising along x at 1 m/s, `EDGE_S` apart,
/// the first fixed. Free landmarks every keyframe sees start a few cm off,
/// every third observation with a stereo depth; three more only the newest
/// keyframe sees (rank-2 point block, depth-free).
pub(super) fn cruise_window(n_keyframes: usize) -> Window {
    let camera = PinholeCamera {
        fx: 400.0,
        fy: 400.0,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let gravity = ViBaParams::default().gravity;
    let keyframes: Vec<ViBaKeyframe> = (0..n_keyframes)
        .map(|k| ViBaKeyframe {
            pose: Pose3d::new(
                kornia_algebra::Mat3F64::IDENTITY,
                Vec3F64::new(-(k as f64) * EDGE_S, 0.0, 0.0),
            ),
            velocity: Vec3F64::new(1.0, 0.0, 0.0),
            bias: ImuBias::default(),
            fixed: k == 0,
        })
        .collect();
    let imu_edges: Vec<ImuFactor> = (0..n_keyframes.saturating_sub(1))
        .map(|k| {
            let mut preintegrated = PreintegratedImu::new(ImuBias::default(), calib());
            let n = (EDGE_S * IMU_HZ).round() as usize;
            let sample = ImuMeasurement {
                timestamp: 0.0,
                gyro: Vec3F64::ZERO,
                accel: gravity * -1.0,
            };
            for _ in 0..n {
                preintegrated.integrate(&sample, EDGE_S / n as f64);
            }
            ImuFactor::new(k, k + 1, preintegrated)
        })
        .collect();
    let pixel = |kf: &ViBaKeyframe, p: &Vec3F64| {
        let pc = kf.pose.transform_point(p);
        [
            (camera.fx * pc.x / pc.z + camera.cx) as f32,
            (camera.fy * pc.y / pc.z + camera.cy) as f32,
        ]
    };
    let (mut points, mut observations) = (Vec::new(), Vec::new());
    for ix in -3i32..=3 {
        for iy in -2i32..=2 {
            let truth = Vec3F64::new(
                0.4 + ix as f64 * 0.6,
                iy as f64 * 0.5,
                4.0 + ((ix + iy).rem_euclid(3)) as f64 * 2.0,
            );
            for (pose_idx, kf) in keyframes.iter().enumerate() {
                let depth =
                    (observations.len() % 3 == 0).then(|| kf.pose.transform_point(&truth).z as f32);
                observations.push(BaObservation {
                    pose_idx,
                    point_idx: points.len(),
                    pixel: pixel(kf, &truth),
                    depth_meas: depth,
                    depth_sigma: 0.05,
                    ..Default::default()
                });
            }
            let off = if (ix + iy) % 2 == 0 { 0.03 } else { -0.02 };
            points.push(truth + Vec3F64::new(off, -off, 2.0 * off));
        }
    }
    let newest = keyframes.len() - 1;
    for k in 0..3 {
        let truth = Vec3F64::new(0.8 + k as f64 * 0.3, 0.2, 5.0);
        observations.push(BaObservation {
            pose_idx: newest,
            point_idx: points.len(),
            pixel: pixel(&keyframes[newest], &truth),
            ..Default::default()
        });
        points.push(truth);
    }
    Window {
        keyframes,
        points,
        observations,
        imu_edges,
        camera,
    }
}

pub(super) fn solve(window: &Window, params: &ViBaParams) -> ViBaResult {
    solve_with(window, &[], &[], params)
}

fn solve_with(
    window: &Window,
    wheel: &[WheelOdomFactor],
    stationary: &[StationaryFactor],
    params: &ViBaParams,
) -> ViBaResult {
    visual_inertial_bundle_adjust(
        &window.keyframes,
        &window.points,
        &window.observations,
        &window.imu_edges,
        wheel,
        stationary,
        &window.camera,
        params,
    )
    .unwrap()
}

/// FNV-1a over the bits of every pose, velocity, bias and point, and the
/// iteration count, convergence flag and final cost.
pub(super) fn solve_fingerprint(result: &ViBaResult) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |value: f64| {
        for byte in value.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for kf in &result.keyframes {
        for value in kf.pose.rotation.to_cols_array() {
            feed(value);
        }
        feed_vec(&kf.pose.translation, &mut feed);
        feed_vec(&kf.velocity, &mut feed);
        feed_vec(&kf.bias.gyro, &mut feed);
        feed_vec(&kf.bias.accel, &mut feed);
    }
    for point in &result.points {
        feed_vec(point, &mut feed);
    }
    feed(result.iterations as f64);
    feed(f64::from(u8::from(result.converged)));
    feed(result.final_cost);
    hash
}

fn feed_vec(v: &Vec3F64, feed: &mut impl FnMut(f64)) {
    feed(v.x);
    feed(v.y);
    feed(v.z);
}

/// The solve's output bits, pinned before the reduced-system build moved
/// into its own function: any change in its arithmetic order fails here.
#[test]
fn the_visual_inertial_solve_matches_its_golden_fingerprint() {
    let window = cruise_window(5);
    let params = ViBaParams::default();
    let plain = solve(&window, &params);
    let parked = solve_with(
        &window,
        &[],
        &[StationaryFactor::new(0, 1, 30.0, calib())],
        &params,
    );
    let wheel = WheelOdomMeasurement::new(PlanarMotion {
        delta: [0.0, 0.0, 0.0],
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-4, 1e-4, 1e-4)),
    });
    let wheeled = solve_with(
        &window,
        &[WheelOdomFactor::new(
            2,
            3,
            wheel,
            Pose3d::IDENTITY,
            Pose3d::IDENTITY,
            None,
        )],
        &[],
        &params,
    );
    assert_eq!(
        (plain.iterations, parked.iterations, wheeled.iterations),
        (20, 20, 13)
    );
    assert_eq!(solve_fingerprint(&plain), 0xea2c_1ef3_7e1f_863d);
    assert_eq!(solve_fingerprint(&parked), 0xfd48_c48c_1cb4_db92);
    assert_eq!(solve_fingerprint(&wheeled), 0x91cc_2254_fb3d_3345);
}

/// The newest marginal is the undamped system at the solution, so it does
/// not depend on where λ started or ended.
#[test]
fn newest_marginal_is_the_undamped_system_at_the_solution() {
    let window = cruise_window(5);
    let position_sigma = |initial_lambda: f64| {
        let params = ViBaParams {
            initial_lambda,
            newest_marginal: true,
            ..ViBaParams::default()
        };
        let covariance = solve(&window, &params)
            .newest_marginal
            .expect("newest marginal");
        (0..3).map(|d| covariance[(d, d)]).sum::<f64>().sqrt()
    };
    let (low, high) = (position_sigma(1e-2), position_sigma(1.0));
    assert!(
        (low / high - 1.0).abs() < 0.01,
        "sigma {low:.4e} m from λ 1e-2, {high:.4e} m from λ 1"
    );
}

#[test]
fn asking_for_the_marginal_leaves_the_solve_bits_alone() {
    let window = cruise_window(5);
    let without = solve(&window, &ViBaParams::default());
    let with = solve(
        &window,
        &ViBaParams {
            newest_marginal: true,
            ..ViBaParams::default()
        },
    );
    assert!(without.newest_marginal.is_none());
    assert!(with.newest_marginal.is_some());
    assert_eq!(solve_fingerprint(&with), solve_fingerprint(&without));
    assert_eq!(solve_fingerprint(&without), 0xea2c_1ef3_7e1f_863d);
}

#[test]
fn a_marginal_outside_the_system_is_none() {
    let information = Mat::<f64>::identity(30, 30);
    assert!(newest_marginal_covariance(&information, 15).is_some());
    assert!(newest_marginal_covariance(&information, 16).is_none());
    assert!(newest_marginal_covariance(&information, usize::MAX).is_none());
    assert!(newest_marginal_covariance(&Mat::<f64>::identity(30, 29), 0).is_none());
}

/// A tiny but well-conditioned block (det 1e-21) is one `invert_point_block`
/// refuses: left out with the depth-free one, not added without elimination.
#[test]
fn a_singular_or_depth_free_point_is_left_out_of_the_marginal() {
    let diagonal =
        |a: f64, b: f64, c: f64| SMatF64::<3, 3>::from_diagonal(&SVecF64::<3>::new(a, b, c));
    assert!(left_out_of_marginal(&diagonal(1e-7, 1e-7, 1e-7)));
    assert!(left_out_of_marginal(&diagonal(1.0, 1.0, 1e-10)));
    assert!(!left_out_of_marginal(&diagonal(1.0, 1.0, 1e-3)));
}
