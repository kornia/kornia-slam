use super::*;
use faer::prelude::Solve;
use kornia_algebra::Mat3F64;
use kornia_factors::inertial::stationary::StationaryFactor;
use kornia_factors::wheel_odometry::WheelOdomMeasurement;
use kornia_sensors::imu::{ImuMeasurement, ImuNoise};
use kornia_sensors::wheel::PlanarMotion;

const EDGE_S: f64 = 0.2;
const IMU_HZ: f64 = 200.0;

fn calib() -> ImuNoise {
    ImuNoise {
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
    assert_eq!(solve_fingerprint(&plain), 0x15f5_a98a_1344_54d7);
    assert_eq!(solve_fingerprint(&parked), 0xaeb8_9ad7_28ab_d4ce);
    assert_eq!(solve_fingerprint(&wheeled), 0x5ba2_95bc_09b1_403b);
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
    assert_eq!(solve_fingerprint(&without), 0x15f5_a98a_1344_54d7);
}

/// `D (BᵀB + I) D` with `B` from a fixed LCG and `D` spanning 1 to 1e7, as a
/// reduced system mixes pixel curvature with IMU bias information.
pub(super) fn mixed_scale_spd(n: usize, seed: u64) -> Mat<f64> {
    let mut state = seed;
    let b = Mat::<f64>::from_fn(n, n, |_, _| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    });
    let mut a = b.transpose() * &b;
    for i in 0..n {
        a[(i, i)] += 1.0;
    }
    let scale = |i: usize| 10f64.powi((i % 8) as i32).sqrt();
    Mat::<f64>::from_fn(n, n, |r, c| scale(r) * a[(r, c)] * scale(c))
}

/// The marginal covariance is faer's `llt` + `solve` of the unit block,
/// bit for bit: the identity a swap of the factor must keep. 75 columns
/// (five keyframes) reach faer's blocked factor.
#[test]
fn the_newest_marginal_is_faers_llt_bit_for_bit() {
    let information = mixed_scale_spd(75, 7);
    let base = 45;
    let got = newest_marginal_covariance(&information, base).unwrap();
    let unit = Mat::<f64>::from_fn(75, 15, |r, c| if r == base + c { 1.0 } else { 0.0 });
    let solved = information.llt(faer::Side::Lower).unwrap().solve(&unit);
    for r in 0..15 {
        for c in 0..15 {
            let expected = 0.5 * (solved[(base + r, c)] + solved[(base + c, r)]);
            assert_eq!(got[(r, c)].to_bits(), expected.to_bits(), "[{r},{c}]");
        }
    }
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

/// One free pose over fixed points, half of whose observations sit 3 px off
/// in x.
fn offset_rows_scene() -> (Vec<Vec3F64>, Vec<BaObservation>, Vec<bool>, PinholeCamera) {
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
    let (mut points, mut observations, mut coarse) = (Vec::new(), Vec::new(), Vec::new());
    for ix in -3i32..=3 {
        for iy in -3i32..=3 {
            let p = Vec3F64::new(
                ix as f64 * 0.3,
                iy as f64 * 0.3,
                2.0 + (ix + iy).abs() as f64 * 0.5,
            );
            let is_coarse = (ix + iy) % 2 != 0;
            let shift = if is_coarse { 3.0 } else { 0.0 };
            observations.push(BaObservation {
                pose_idx: 0,
                point_idx: points.len(),
                pixel: [
                    (camera.fx * p.x / p.z + camera.cx + shift) as f32,
                    (camera.fy * p.y / p.z + camera.cy) as f32,
                ],
                fixed_pose: false,
                fixed_point: true,
                depth_meas: None,
                depth_sigma: 1.0,
            });
            points.push(p);
            coarse.push(is_coarse);
        }
    }
    (points, observations, coarse, camera)
}

fn solve_one_pose(
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
    observation_sigma_px: Vec<f32>,
) -> Result<ViBaResult, ViBaError> {
    let keyframes = [ViBaKeyframe {
        pose: Pose3d::IDENTITY,
        velocity: Vec3F64::ZERO,
        bias: ImuBias::default(),
        fixed: false,
    }];
    let params = ViBaParams {
        observation_sigma_px,
        ..ViBaParams::default()
    };
    visual_inertial_bundle_adjust(
        &keyframes,
        points,
        observations,
        &[],
        &[],
        &[],
        camera,
        &params,
    )
}

/// At unit information the pose splits the 3 px between the two halves; at
/// sigma 4 px for the offset rows it follows the 1 px ones.
#[test]
fn observation_sigma_whitens_the_reprojection_rows() {
    let (points, observations, coarse, camera) = offset_rows_scene();
    let fine_error_px = |sigmas: Vec<f32>| {
        let out = solve_one_pose(&points, &observations, &camera, sigmas).unwrap();
        let pose = out.keyframes[0].pose;
        let errors: Vec<f64> = observations
            .iter()
            .zip(&coarse)
            .filter(|(_, c)| !**c)
            .map(|(o, _)| {
                let pc = pose.transform_point(&points[o.point_idx]);
                camera.fx * pc.x / pc.z + camera.cx - o.pixel[0] as f64
            })
            .collect();
        (errors.iter().sum::<f64>() / errors.len() as f64).abs()
    };
    let unit = fine_error_px(Vec::new());
    let weighted = fine_error_px(coarse.iter().map(|&c| if c { 4.0 } else { 1.0 }).collect());
    eprintln!("fine-row mean error: unit {unit:.4} px, weighted {weighted:.4} px");
    assert!(unit > 1.0, "unit information error {unit} px");
    assert!(
        weighted < 0.25 * unit,
        "weighted {weighted} px, unit {unit} px"
    );
    let ones = fine_error_px(vec![1.0; observations.len()]);
    assert_eq!(ones.to_bits(), unit.to_bits(), "1 px everywhere is unit");
}

#[test]
fn observation_sigmas_of_the_wrong_length_or_value_are_refused() {
    let (points, observations, _, camera) = offset_rows_scene();
    let n = observations.len();
    let mut bad: Vec<Vec<f32>> = vec![vec![1.0; n - 1], vec![1.0; n + 1]];
    for value in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-4, 1e-30] {
        let mut sigmas = vec![1.0; n];
        sigmas[n / 2] = value;
        bad.push(sigmas);
    }
    for sigmas in bad {
        let len = sigmas.len();
        assert!(matches!(
            solve_one_pose(&points, &observations, &camera, sigmas),
            Err(ViBaError::InvalidObservationSigma { len: l, observations: o }) if l == len && o == n
        ));
    }
    let mut smallest = vec![1.0; n];
    smallest[n / 2] = MIN_OBSERVATION_SIGMA_PX;
    assert!(solve_one_pose(&points, &observations, &camera, smallest).is_ok());
}

/// With one sigma `s` on every reprojection row and every other weight (IMU
/// information, the accel-bias prior, both Huber knees) divided by `s²`, the
/// whole cost is the unit cost over `s²`. Levenberg-Marquardt here is scale
/// invariant (Marquardt damping, relative stop), so the solution is the unit
/// one and the newest marginal is `s²` times the unit marginal. A row or
/// block left at unit weight (a free point's `jx`, its C block, the
/// residual) breaks one of the two.
#[test]
fn whitening_every_row_by_one_sigma_scales_the_marginal_by_its_square() {
    use crate::features::ScalePyramid;
    use crate::mapping::ba::visual_information::VisualInformation;
    let mut window = cruise_window(5);
    for observation in &mut window.observations {
        observation.depth_meas = None;
    }
    let sigma_f32 = VisualInformation::OctaveScaled.sigma_px(2, ScalePyramid::ORB);
    let s2 = f64::from(sigma_f32).powi(2);
    let unit_params = ViBaParams {
        newest_marginal: true,
        ..ViBaParams::default()
    };
    let whitened_params = ViBaParams {
        observation_sigma_px: vec![sigma_f32; window.observations.len()],
        imu_weight: unit_params.imu_weight / s2,
        accel_bias_prior_weight: unit_params.accel_bias_prior_weight / s2,
        huber_imu_chi2: unit_params.huber_imu_chi2 / s2,
        huber_reproj_px_sq: unit_params.huber_reproj_px_sq / s2,
        ..unit_params.clone()
    };
    let unit = solve(&window, &unit_params);
    let whitened = solve(&window, &whitened_params);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-12);
    assert_eq!(unit.iterations, whitened.iterations);
    assert!(
        window.observations.iter().all(|o| !o.fixed_point),
        "free points"
    );
    for (u, w) in unit.points.iter().zip(&whitened.points) {
        for (a, b) in [(u.x, w.x), (u.y, w.y), (u.z, w.z)] {
            assert!(close(a, b), "point {a} vs {b}");
        }
    }
    for (u, w) in unit.keyframes.iter().zip(&whitened.keyframes) {
        let (a, b) = (u.pose.translation, w.pose.translation);
        for (a, b) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
            assert!(close(a, b), "translation {a} vs {b}");
        }
    }
    let (u, w) = (
        unit.newest_marginal.expect("unit marginal"),
        whitened.newest_marginal.expect("whitened marginal"),
    );
    let worst = u
        .iter()
        .zip(w.iter())
        .map(|(u, w)| (w - s2 * u).abs() / (s2 * u).abs().max(1e-30))
        .filter(|r| r.is_finite())
        .fold(0.0f64, f64::max);
    let diagonal_worst = (0..15)
        .map(|d| (w[(d, d)] / (s2 * u[(d, d)]) - 1.0).abs())
        .fold(0.0f64, f64::max);
    eprintln!("marginal ratio error: diagonal {diagonal_worst:.3e}, any entry {worst:.3e}");
    assert!(diagonal_worst < 1e-9, "diagonal {diagonal_worst:e}");
}

/// The residual report reads the accepted state only: the solve's bits stay,
/// and each entry is that observation's whitened χ² at the solution.
#[test]
fn reported_residuals_are_of_the_solution_and_leave_the_solve_alone() {
    let window = cruise_window(5);
    let plain = solve(&window, &ViBaParams::default());
    assert!(plain.residuals.is_empty());
    let sigma = 1.44f32;
    let reporting = |observation_sigma_px: Vec<f32>| {
        solve(
            &window,
            &ViBaParams {
                report_residuals: true,
                observation_sigma_px,
                ..ViBaParams::default()
            },
        )
    };
    let with = reporting(Vec::new());
    assert_eq!(solve_fingerprint(&with), solve_fingerprint(&plain));
    assert_eq!(solve_fingerprint(&with), 0x15f5_a98a_1344_54d7);
    assert_eq!(with.residuals.len(), window.observations.len());

    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * b.abs() + 1e-6;
    let se3s: Vec<SE3F32> = with
        .keyframes
        .iter()
        .map(|kf| pose_to_se3(&kf.pose))
        .collect();
    for (obs, residual) in window.observations.iter().zip(&with.residuals) {
        let residual = residual.expect("every observation is in range");
        let (r, _, _) = residual_and_jacobians(
            &se3s[obs.pose_idx],
            &with.points[obs.point_idx],
            obs.pixel,
            &window.camera,
        );
        // The solver holds the SE3 it retracted; `pose` is its f64 round trip.
        let raw = f64::from(r[0] * r[0] + r[1] * r[1]);
        assert!(
            close(residual.reprojection_chi2, raw),
            "{residual:?} vs {raw}"
        );
        assert_eq!(residual.depth_chi2.is_some(), obs.depth_meas.is_some());
        assert!(residual.depth_m > 0.0 && residual.range_m >= residual.depth_m);
    }

    let whitened = reporting(vec![sigma; window.observations.len()]);
    for (obs, residual) in window.observations.iter().zip(&whitened.residuals) {
        let residual = residual.expect("in range");
        let (r, _, _) = residual_and_jacobians(
            &pose_to_se3(&whitened.keyframes[obs.pose_idx].pose),
            &whitened.points[obs.point_idx],
            obs.pixel,
            &window.camera,
        );
        let raw = f64::from(r[0] * r[0] + r[1] * r[1]);
        let expected = raw / f64::from(sigma).powi(2);
        assert!(
            close(residual.reprojection_chi2, expected),
            "{residual:?} vs {expected}"
        );
    }
}
