use std::f64::consts::PI;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Mat6F64, SO3F64, Vec3F64};
use kornia_sensors::wheel::{BodyTwist, PlanarMotion};

use super::CalibrationParameter::{LidarDelay, LidarYaw, TrackScale, WheelScale};
use super::*;
use crate::fusion::{Edge, EdgeKind, KeyframeId, SourceId};

const LIDAR: [f64; 2] = [0.33, 0.05];
const AXLE: [f64; 2] = [0.16, 0.0];
const TRUTH: WheelLidarCalibration = WheelLidarCalibration {
    lidar_yaw: -0.065,
    wheel_scale: 0.955,
    track_scale: 1.02,
    lidar_delay: 0.03,
};

/// `(x, y, yaw)` arithmetic of its own, so that a wrong convention of the
/// module does not hide in the data.
fn compose(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let (s, c) = a[2].sin_cos();
    [
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        a[2] + b[2],
    ]
}

fn inverse([x, y, yaw]: [f64; 3]) -> [f64; 3] {
    let (s, c) = yaw.sin_cos();
    [-c * x - s * y, s * x - c * y, -yaw]
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }

    fn motion(&mut self, sigmas: [f64; 3]) -> [f64; 3] {
        sigmas.map(|sigma| sigma * self.normal())
    }
}

/// True speed and turn rate of the axle over time.
type Speeds = fn(f64) -> [f64; 2];

fn winding(t: f64) -> [f64; 2] {
    [0.4 + 0.25 * (0.9 * t).sin(), 0.8 * (0.37 * t).sin()]
}

fn straight(t: f64) -> [f64; 2] {
    [0.4 + 0.25 * (0.9 * t).sin(), 0.0]
}

/// A drive in pairs of half a second.
#[derive(Clone)]
struct Drive {
    speeds: Speeds,
    pairs: usize,
    /// Standard deviations along, across and in yaw, in the frame at the end
    /// of a pair, of the scan match and of the wheels.
    lidar_sigmas: [f64; 3],
    wheel_sigmas: [f64; 3],
    /// Real over promised noise of a pair that turns by `radians`.
    excess: fn(f64) -> f64,
    /// Share of the pairs in which the wheels spin, and metres they add.
    slips: (f64, f64),
}

impl Drive {
    fn new(speeds: Speeds) -> Self {
        Self {
            speeds,
            pairs: 100,
            lidar_sigmas: [0.004, 0.004, 0.002],
            wheel_sigmas: [0.004, 0.001, 0.003],
            excess: |_| 1.0,
            slips: (0.0, 0.0),
        }
    }

    /// Motion of the base over a time on the wheels' clock, with the true
    /// twist of the axle multiplied by `scales`.
    fn base(&self, from: f64, to: f64, [distance, turn]: [f64; 2]) -> [f64; 3] {
        const STEPS: usize = 100;
        let dt = (to - from) / STEPS as f64;
        let axle = (0..STEPS).fold([0.0; 3], |pose, i| {
            let [v, w] = (self.speeds)(from + (i as f64 + 0.5) * dt);
            let (chord, angle) = (v * distance * dt, w * turn * dt);
            let half = angle / 2.0;
            compose(pose, [chord * half.cos(), chord * half.sin(), angle])
        });
        let mount = [AXLE[0], AXLE[1], 0.0];
        compose(compose(mount, axle), inverse(mount))
    }

    fn pairs(&self, seed: u64) -> Vec<MotionPair> {
        let mut random = Random(seed);
        let nominal = [
            1.0 / TRUTH.wheel_scale,
            TRUTH.track_scale / TRUTH.wheel_scale,
        ];
        let rate = |t: f64| {
            let [v, w] = (self.speeds)(t);
            let (vx, wz) = (v * nominal[0], w * nominal[1]);
            // The base turns about the axle.
            let (vx, vy) = (vx + wz * AXLE[1], -wz * AXLE[0]);
            BodyTwist { vx, vy, wz }
        };
        let mount = [LIDAR[0], LIDAR[1], TRUTH.lidar_yaw];
        let on_diagonal = |sigmas: [f64; 3], power: i32| {
            Mat3F64::from_diagonal(Vec3F64::from(sigmas.map(|s| s.powi(power))))
        };
        (0..self.pairs)
            .map(|i| {
                let [start, end] = [i, i + 1].map(|k| 0.5 * k as f64);
                let [from, to] = [start, end].map(|t| t + TRUTH.lidar_delay);
                let moved = self.base(from, to, [1.0; 2]);
                let excess = (self.excess)(moved[2]);
                let noise = |sigmas: [f64; 3], random: &mut Random| {
                    random.motion(sigmas.map(|s| s * excess))
                };
                let lidar = compose(compose(inverse(mount), moved), mount);
                let lidar = compose(lidar, noise(self.lidar_sigmas, &mut random));
                let mut wheels = self.base(start, end, nominal);
                wheels = compose(wheels, noise(self.wheel_sigmas, &mut random));
                if random.uniform() < self.slips.0 {
                    wheels = compose(wheels, [self.slips.1, 0.0, 0.0]);
                }
                // The covariance of the wheels is on the axes at the start.
                let turn = SO3F64::exp(Vec3F64::new(0.0, 0.0, wheels[2])).matrix();
                let covariance = turn * on_diagonal(self.wheel_sigmas, 2) * turn.transpose();
                let wheels = PlanarMotion {
                    delta: wheels,
                    covariance,
                };
                let information = on_diagonal(self.lidar_sigmas, -2);
                let rates = Some([rate(start), rate(end)]);
                MotionPair::new([start, end], lidar, &information, &wheels, rates).unwrap()
            })
            .collect()
    }
}

fn solver() -> WheelLidarSolver {
    WheelLidarSolver::new(WheelLidarSolverConfig::new(LIDAR, AXLE)).unwrap()
}

/// Takes every value, however uncertain.
fn eager_solver() -> WheelLidarSolver {
    let mut config = WheelLidarSolverConfig::new(LIDAR, AXLE);
    config.max_sigma = [1.0; 4];
    WheelLidarSolver::new(config).unwrap()
}

fn nominal() -> WheelLidarCalibration {
    WheelLidarCalibration::nominal(0.0)
}

fn solve(pairs: &[MotionPair]) -> CalibrationEstimate {
    solver().solve(pairs, &nominal()).unwrap()
}

/// Errors of the estimate in its own standard deviations.
fn normalized(estimate: &CalibrationEstimate) -> [f64; 4] {
    CalibrationParameter::ALL.map(|p| {
        let sigma = estimate.sigma(p).unwrap_or_else(|| panic!("{estimate:?}"));
        (estimate.calibration.get(p) - TRUTH.get(p)) / sigma
    })
}

/// Over many drives, the errors are as large as the reported sigmas, and lean
/// to no side. Gives the median noise scale.
fn check_sigmas(drive: &Drive) -> f64 {
    const SEEDS: usize = 200;
    let solver = eager_solver();
    let estimates: Vec<_> = (0..SEEDS)
        .map(|seed| solver.solve(&drive.pairs(seed as u64), &nominal()).unwrap())
        .collect();
    let errors: Vec<[f64; 4]> = estimates.iter().map(normalized).collect();
    for i in 0..4 {
        let mean = |f: fn(f64) -> f64| errors.iter().map(|e| f(e[i])).sum::<f64>() / SEEDS as f64;
        let (bias, scatter) = (mean(|e| e), mean(|e| e * e).sqrt());
        let inside = mean(|e| f64::from(e.abs() <= 2.0));
        println!("{i}: bias {bias:.2}, scatter {scatter:.2}, inside 2 sigma {inside:.2}");
        assert!(bias.abs() < 0.35, "{i}: leans by {bias} sigma");
        assert!((0.6..1.15).contains(&scatter), "{i}: {scatter} sigma");
        assert!(inside >= 0.92, "{i}: {inside} inside 2 sigma");
    }
    let mut noise: Vec<f64> = estimates.iter().map(|e| e.noise_scale).collect();
    noise.sort_by(f64::total_cmp);
    noise[SEEDS / 2]
}

fn assert_near(estimate: &CalibrationEstimate, tolerances: [f64; 4]) {
    for (parameter, tolerance) in CalibrationParameter::ALL.into_iter().zip(tolerances) {
        let error = estimate.calibration.get(parameter) - TRUTH.get(parameter);
        assert!(error.abs() < tolerance, "{parameter:?} off by {error}");
    }
}

#[test]
fn exact_motions_give_the_exact_calibration() {
    let mut drive = Drive::new(winding);
    (drive.lidar_sigmas, drive.wheel_sigmas) = ([1e-6; 3], [1e-6; 3]);
    // What is left is the arc in place of the true curve.
    assert_near(&solve(&drive.pairs(1)), [1e-4, 1e-4, 1e-4, 2e-4]);
}

#[test]
fn the_reported_sigma_is_the_real_error() {
    let noise = check_sigmas(&Drive::new(winding));
    assert!((0.9..1.1).contains(&noise), "{noise}");
}

#[test]
fn the_reported_covariance_says_which_errors_go_together() {
    let drive = Drive::new(winding);
    let estimates: Vec<_> = (0..200)
        .map(|seed| {
            eager_solver()
                .solve(&drive.pairs(seed), &nominal())
                .unwrap()
        })
        .collect();
    let errors: Vec<[f64; 4]> = estimates.iter().map(normalized).collect();
    let mean = |i: usize, j: usize| errors.iter().map(|e| e[i] * e[j]).sum::<f64>() / 200.0;
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        let real = mean(i, j) / (mean(i, i) * mean(j, j)).sqrt();
        let covariances = estimates.iter().map(|e| &e.covariance);
        let reported = covariances.map(|c| c[(i, j)] / (c[(i, i)] * c[(j, j)]).sqrt());
        let reported = reported.sum::<f64>() / 200.0;
        println!("{i} with {j}: {real:.2}, reported {reported:.2}");
        assert!(
            (real - reported).abs() < 0.25,
            "{i} with {j}: {real} {reported}"
        );
    }
}

#[test]
fn a_bias_that_stays_with_more_pairs_is_in_the_sigma() {
    // Turns no larger than their noise lean the track to one side.
    let mut drive = Drive::new(|t| [0.5 + 0.2 * (0.9 * t).sin(), 0.08 * (0.04 * t).sin()]);
    drive.pairs = 3000;
    let errors: Vec<f64> = (0..6)
        .map(|seed| eager_solver().solve(&drive.pairs(seed), &nominal()))
        .map(|estimate| normalized(&estimate.unwrap())[TrackScale as usize])
        .collect();
    let scatter = (errors.iter().map(|e| e * e).sum::<f64>() / 6.0).sqrt();
    assert!(scatter < 1.2, "{errors:?}");
}

#[test]
fn noise_that_differs_by_direction_is_read_in_its_own_frame() {
    // A pair turns by up to 0.7 rad.
    let mut drive = Drive::new(|t| [0.4, 1.4 * (0.37 * t).sin()]);
    for (lidar, wheels) in [
        // The lidar slides along and the wheels across.
        ([0.02, 0.002, 0.002], [0.002, 0.012, 0.002]),
        // A turn error of the base moves the lidar.
        ([0.001; 3], [0.001, 0.001, 0.02]),
    ] {
        (drive.lidar_sigmas, drive.wheel_sigmas) = (lidar, wheels);
        let noise = check_sigmas(&drive);
        assert!((0.9..1.1).contains(&noise), "{noise}");
    }
}

#[test]
fn a_wrong_promise_of_the_noise_shows_in_the_scatter() {
    let mut drive = Drive::new(winding);
    drive.excess = |_| 3.0;
    let noise = check_sigmas(&drive);
    assert!((8.0..10.0).contains(&noise), "{noise}");
}

#[test]
fn pairs_that_scatter_more_where_they_matter_widen_the_sigma() {
    // Only the rare turns show the track, and they are the noisy ones.
    let mut drive = Drive::new(|t| [0.4, if t % 5.0 < 1.0 { 0.9 } else { 0.0 }]);
    drive.excess = |turn| if turn.abs() > 0.1 { 4.0 } else { 1.0 };
    check_sigmas(&drive);
}

#[test]
fn a_direction_the_match_left_open_counts_for_nothing() {
    let mut drive = Drive::new(winding);
    drive.lidar_sigmas[1] = 0.3;
    let mut pairs = drive.pairs(2);
    for pair in &mut pairs {
        pair.information[(1, 1)] = 0.0;
        pair.rank = 2;
    }
    let estimate = eager_solver().solve(&pairs, &nominal()).unwrap();
    assert!(normalized(&estimate).iter().all(|e| e.abs() < 3.0));
    let noise = estimate.noise_scale;
    assert!((0.75..1.35).contains(&noise), "{noise}");
}

#[test]
fn slipping_wheels_do_not_move_the_result() {
    let mut drive = Drive::new(winding);
    drive.slips = (0.1, 0.1);
    let solver = eager_solver();
    let estimates: Vec<_> = (0..50)
        .map(|seed| solver.solve(&drive.pairs(seed), &nominal()).unwrap())
        .collect();
    let config = WheelLidarSolverConfig::new(LIDAR, AXLE);
    for parameter in CalibrationParameter::ALL {
        let sum: f64 = estimates.iter().map(|e| e.calibration.get(parameter)).sum();
        let bias = sum / 50.0 - TRUTH.get(parameter);
        println!("{parameter:?}: bias {bias:.5}");
        assert!(bias.abs() < config.max_sigma[parameter as usize]);
    }
}

#[test]
fn many_slips_do_not_trap_a_poor_start() {
    let mut drive = Drive::new(winding);
    drive.slips = (0.3, 0.2);
    let mut solved = 0;
    for seed in 0..30 {
        let pairs = drive.pairs(seed);
        let from = |start| eager_solver().solve(&pairs, &start);
        let (Ok(near), Ok(far)) = (from(TRUTH), from(WheelLidarCalibration::nominal(0.5))) else {
            continue;
        };
        solved += 1;
        let apart = far.calibration.wheel_scale - near.calibration.wheel_scale;
        assert!(apart.abs() < 0.002, "{seed}: {apart}");
    }
    assert!(solved >= 29, "{solved}");
}

#[test]
fn a_start_far_off_ends_at_the_same_calibration() {
    let pairs = Drive::new(winding).pairs(3);
    let near = solve(&pairs);
    let from = |lidar_yaw| WheelLidarCalibration {
        lidar_yaw,
        wheel_scale: 1.4,
        track_scale: 0.7,
        lidar_delay: 0.0,
    };
    let off = |estimate: &CalibrationEstimate, p| {
        let apart = estimate.calibration.get(p) - near.calibration.get(p);
        apart.abs() / near.sigma(p).unwrap()
    };
    for yaw in [1.0, -1.7, 2.5] {
        let far = solver().solve(&pairs, &from(yaw)).unwrap();
        // The last step of a fit is a thousandth of a sigma.
        assert!(off(&far, WheelScale) < 0.001, "{far:?}");
        assert!(
            CalibrationParameter::ALL
                .iter()
                .all(|&p| off(&far, p) < 0.05),
            "{far:?}"
        );
    }
    // Close to back to front, little pulls the yaw to either side. No value is
    // better than a wrong one. The yaw goes the short way round.
    let mut solved = 0;
    for i in -20..20 {
        let yaw = TRUTH.lidar_yaw + PI + 0.02 * f64::from(i);
        let Ok(mut far) = solver().solve(&pairs, &from(yaw)) else {
            continue;
        };
        if far.sigma(LidarYaw).is_none() {
            assert!(far.sigma(WheelScale).is_none(), "{far:?}");
            continue;
        }
        solved += 1;
        assert!((far.calibration.lidar_yaw - yaw).abs() <= PI);
        if far.calibration.lidar_yaw > PI {
            far.calibration.lidar_yaw -= 2.0 * PI;
        }
        assert!(
            CalibrationParameter::ALL
                .iter()
                .all(|&p| off(&far, p) < 0.05),
            "{far:?}"
        );
    }
    assert!(solved > 10, "{solved}");
}

#[test]
fn motions_that_agree_to_the_last_bit_leave_an_unseen_delay_alone() {
    let drive = Drive::new(|_| [0.4, 0.5]);
    let mount = [LIDAR[0], LIDAR[1], TRUTH.lidar_yaw];
    let mut pairs = drive.pairs(1);
    for pair in &mut pairs {
        let moved = TRUTH.correct_wheels(AXLE, planar_of(&pair.wheels));
        pair.lidar = planar_pose(compose(compose(inverse(mount), moved), mount));
        pair.rates = None;
    }
    let estimate = solve(&pairs);
    assert_near(&estimate, [1e-6, 1e-6, 1e-6, 0.1]);
}

#[test]
fn the_jacobian_is_the_slope_of_the_squared_error() {
    let solver = solver();
    let mut drive = Drive::new(winding);
    // The noise of the turn stays in on purpose.
    drive.wheel_sigmas = [0.01, 0.02, 1e-4];
    let terms: Vec<_> = drive.pairs(4).iter().map(|p| solver.term(p)).collect();
    let residuals = |i: usize, by: f64| -> Vec<_> {
        let mut values = TRUTH.to_array();
        values[i] += by;
        let at = WheelLidarCalibration::from_array(values);
        terms.iter().map(|t| solver.residual(t, &at)).collect()
    };
    let sum = |i, by| residuals(i, by).iter().map(|r| r.squared).sum::<f64>();
    for i in 0..4 {
        let (mut slope, mut curvature) = (0.0, 0.0);
        for residual in residuals(i, 0.0) {
            let column = residual.jacobian.column(i).into_owned();
            slope += 2.0 * column.dot(&(residual.information * residual.error));
            curvature += column.dot(&(residual.information * column));
        }
        let expected = (sum(i, 1e-5) - sum(i, -1e-5)) / 2e-5;
        // A step that is this far off, in standard deviations.
        let wrong = (slope - expected) / 2.0 / curvature.sqrt();
        println!(
            "{i}: {wrong:.3} sigma of {:.3}",
            slope / 2.0 / curvature.sqrt()
        );
        assert!(wrong.abs() < 0.1, "{i}: {wrong} sigma");
    }
}

#[test]
fn a_straight_drive_shows_no_yaw_and_no_track() {
    let from = WheelLidarCalibration {
        lidar_yaw: 0.02,
        track_scale: 1.01,
        ..nominal()
    };
    let pairs = Drive::new(straight).pairs(3);
    let estimate = solver().solve(&pairs, &from).unwrap();
    for parameter in [LidarYaw, TrackScale] {
        let held = Verdict::Held(HeldReason::TooLittleTurning);
        assert_eq!(estimate.verdict(parameter), held);
        assert_eq!(estimate.calibration.get(parameter), from.get(parameter));
        let i = parameter as usize;
        assert!(estimate.covariance.column(i).iter().all(|&c| c == 0.0));
        assert!(estimate.covariance.row(i).iter().all(|&c| c == 0.0));
    }
    // The held yaw is far off, which must not shorten the wheels.
    let error = estimate.calibration.wheel_scale - TRUTH.wheel_scale;
    assert!(error.abs() < 3.0 * estimate.sigma(WheelScale).unwrap());
}

#[test]
fn the_noise_of_a_straight_drive_is_no_track() {
    // Nor when the wheels are far better than they promise.
    for seed in 0..20 {
        let mut pairs = Drive::new(straight).pairs(seed);
        for pair in &mut pairs {
            pair.wheel_root *= 10f64.sqrt();
        }
        let estimate = solve(&pairs);
        let error = estimate.calibration.wheel_scale - TRUTH.wheel_scale;
        assert!(error.abs() < 4.0 * estimate.sigma(WheelScale).unwrap());
    }
}

#[test]
fn a_held_parameter_does_not_bend_the_others() {
    let mut config = WheelLidarSolverConfig::new(LIDAR, AXLE);
    config.max_sigma[LidarYaw as usize] = 1e-6;
    let solver = WheelLidarSolver::new(config).unwrap();
    let pairs = Drive::new(winding).pairs(5);
    let start = WheelLidarCalibration::nominal(0.4);
    let (all, held) = (solve(&pairs), solver.solve(&pairs, &start).unwrap());
    let Verdict::Held(HeldReason::TooUncertain { value, sigma }) = held.verdict(LidarYaw) else {
        panic!("{held:?}");
    };
    assert_eq!(held.calibration.lidar_yaw, 0.4);
    assert!((value - all.calibration.lidar_yaw).abs() < 0.05 * sigma);
    for p in [WheelScale, TrackScale, LidarDelay] {
        let apart = held.calibration.get(p) - all.calibration.get(p);
        assert!(apart.abs() < 0.05 * all.sigma(p).unwrap(), "{p:?} {apart}");
    }
}

#[test]
fn a_short_drive_shows_nothing() {
    let pairs = Drive::new(winding).pairs(6);
    let mut blind = pairs.clone();
    for pair in &mut blind[19..] {
        pair.information.fill(0.0);
        pair.rank = 0;
    }
    let spin = Drive::new(|_| [0.0, 0.9]).pairs(6);
    for (pairs, reason) in [
        (&pairs[..19], HeldReason::TooFewPairs),
        (&blind[..], HeldReason::TooFewPairs),
        (&spin[..], HeldReason::TooLittleDistance),
    ] {
        let estimate = solve(pairs);
        assert_eq!(estimate.verdicts, [Verdict::Held(reason); 4]);
        assert_eq!(estimate.calibration, nominal());
    }
}

/// `count` pairs after `last` in which the wheels stand and the matches agree
/// better than they promise.
fn standing(last: &MotionPair, count: usize) -> Vec<MotionPair> {
    let mut random = Random(999);
    let wheels = PlanarMotion {
        delta: [0.0; 3],
        covariance: Mat3F64::ZERO,
    };
    let still = BodyTwist {
        vx: 0.0,
        vy: 0.0,
        wz: 0.0,
    };
    (0..count)
        .map(|i| {
            let [start, end] = [i, i + 1].map(|k| last.end + 0.5 * k as f64);
            let lidar = random.motion([2e-4, 2e-4, 1e-4]);
            let information = last.information.into();
            MotionPair::new([start, end], lidar, &information, &wheels, Some([still; 2])).unwrap()
        })
        .collect()
}

#[test]
fn a_standing_robot_says_nothing() {
    let pairs = Drive::new(winding).pairs(6);
    let mut longer = pairs.clone();
    longer.extend(standing(&pairs[99], 150));
    let (drive, longer) = (solve(&pairs), solve(&longer));
    assert_eq!(drive.calibration, longer.calibration);
    assert_eq!(drive.covariance, longer.covariance);
}

#[test]
fn the_heading_spread_takes_in_every_turn() {
    let mut drive = Drive::new(|_| [0.4, 0.5]);
    (drive.pairs, drive.lidar_sigmas, drive.wheel_sigmas) = (40, [1e-4; 3], [1e-4; 3]);
    let mut pairs = drive.pairs(1);
    let turn = 0.25;
    let spread = solve(&pairs).heading_spread;
    assert!((spread - 40.0 * turn).abs() < 0.02, "{spread}");
    // A match that is blind, or sees no yaw, leaves the turn to the wheels.
    for (i, pair) in pairs[10..15].iter_mut().enumerate() {
        if i == 0 {
            pair.information[(2, 2)] = 0.0;
            pair.rank = 2;
        } else {
            pair.information.fill(0.0);
            pair.rank = 0;
        }
        let [x, y, _] = planar_of(&pair.lidar);
        pair.lidar = planar_pose([x, y, 0.0]);
    }
    let by_wheels = turn * TRUTH.track_scale / TRUTH.wheel_scale;
    let spread = solve(&pairs).heading_spread;
    let expected = 35.0 * turn + 5.0 * by_wheels;
    assert!((spread - expected).abs() < 0.02, "{spread} {expected}");
}

#[test]
fn unequal_wheels_on_a_straight_drive_show_no_yaw() {
    let mut drive = Drive::new(straight);
    drive.pairs = 600;
    for seed in 0..5 {
        let mut pairs = drive.pairs(seed);
        for pair in &mut pairs {
            // The right wheel is 1 % larger, on a track of 0.4 m, and each match
            // drifts to one side by 0.3 degrees.
            let turn = 0.01 * pair.wheels.t.x / 0.4;
            pair.wheels *= planar_pose([0.0, 0.0, turn]);
            pair.lidar.t.y += 0.005 * pair.lidar.t.x;
        }
        let held = Verdict::Held(HeldReason::TooLittleTurning);
        assert_eq!(solve(&pairs).verdict(LidarYaw), held);
    }
}

#[test]
fn wheels_that_do_not_know_a_direction_leave_it_to_the_others() {
    let drive = Drive::new(winding);
    for axis in [0, 2] {
        for variance in [1.0, 1e6, 1e12] {
            let mut pairs = drive.pairs(6);
            for pair in pairs.iter_mut().step_by(7) {
                let mut off = [0.0; 3];
                off[axis] = 0.05;
                let mut covariance = Mat3F64::from_diagonal(Vec3F64::new(1.6e-5, 1e-6, 9e-6));
                covariance.col_mut(axis)[axis] = variance;
                let wheels = PlanarMotion {
                    delta: compose(planar_of(&pair.wheels), off),
                    covariance,
                };
                let information = pair.information.into();
                let (times, lidar) = ([pair.start, pair.end], planar_of(&pair.lidar));
                *pair = MotionPair::new(times, lidar, &information, &wheels, pair.rates).unwrap();
            }
            let errors = normalized(&solve(&pairs));
            assert!(
                errors.iter().all(|e| e.abs() < 3.0),
                "{variance}: {errors:?}"
            );
        }
    }
}

#[test]
fn a_delay_needs_the_rates_of_every_pair() {
    let mut pairs = Drive::new(winding).pairs(7);
    pairs[40].rates = None;
    let estimate = solve(&pairs);
    let held = Verdict::Held(HeldReason::NoWheelRates);
    assert_eq!(estimate.verdict(LidarDelay), held);
    assert_eq!(estimate.calibration.lidar_delay, 0.0);
}

#[test]
fn a_delay_needs_a_changing_speed() {
    // A steady circle looks the same at any time.
    let mut pairs = Drive::new(|_| [0.4, 0.5]).pairs(8);
    let delay = |pairs: &[MotionPair]| {
        let estimate = solve(pairs);
        assert_eq!(estimate.calibration.lidar_delay, 0.0);
        match estimate.verdict(LidarDelay) {
            Verdict::Held(HeldReason::TooUncertain { value, sigma }) => (value, sigma),
            verdict => panic!("{verdict:?}"),
        }
    };
    let (value, sigma) = delay(&pairs);
    assert!(value.abs() < 1.0 && sigma > 0.1, "{value} sigma {sigma}");
    // Nothing at all tells the delay when the rates say that it stood still.
    for pair in &mut pairs {
        pair.rates = Some(
            [BodyTwist {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
            }; 2],
        );
    }
    assert_eq!(delay(&pairs), (0.0, f64::INFINITY));
}

#[test]
fn the_track_is_not_taken_without_the_radius() {
    let mut config = WheelLidarSolverConfig::new(LIDAR, AXLE);
    config.max_sigma[WheelScale as usize] = 1e-6;
    let solver = WheelLidarSolver::new(config).unwrap();
    let estimate = solver
        .solve(&Drive::new(winding).pairs(9), &nominal())
        .unwrap();
    let held = Verdict::Held(HeldReason::WheelScaleHeld);
    assert_eq!(estimate.verdict(TrackScale), held);
    assert_eq!(estimate.calibration.track_scale, 1.0);
}

fn online(change: fn(&mut OnlineCalibrationConfig)) -> OnlineCalibration {
    let mut config = OnlineCalibrationConfig::new(WheelLidarSolverConfig::new(LIDAR, AXLE));
    change(&mut config);
    OnlineCalibration::new(config, nominal()).unwrap()
}

#[test]
fn online_gets_there_by_bounded_reported_steps_and_stays() {
    let mut online = online(|config| config.window = 150);
    let bounds = online.config.max_step;
    let mut drive = Drive::new(winding);
    drive.pairs = 400;
    let mut last = *online.calibration();
    let mut late_changes = 0;
    for (i, pair) in drive.pairs(10).into_iter().enumerate() {
        let end = pair.end;
        let update = online.push(pair).unwrap();
        assert_eq!(update.time, end);
        assert_eq!(update.solve.is_some(), i % 5 == 4);
        for p in CalibrationParameter::ALL {
            let (from, to) = (last.get(p), online.calibration().get(p));
            assert!((to - from).abs() <= bounds[p as usize] * (1.0 + 1e-9));
            let reported = update.changes.iter().find(|c| c.parameter == p);
            let moved = (from != to).then_some((from, to));
            assert_eq!(reported.map(|c| (c.from, c.to)), moved);
        }
        last = *online.calibration();
        if i >= 150 {
            late_changes += usize::from(!update.changes.is_empty());
            assert!((last.lidar_yaw - TRUTH.lidar_yaw).abs() < 0.008);
            assert!((last.wheel_scale - TRUTH.wheel_scale).abs() < 0.01);
            assert!((last.track_scale - TRUTH.track_scale).abs() < 0.012);
            assert!((last.lidar_delay - TRUTH.lidar_delay).abs() < 0.015);
        }
    }
    assert_eq!(online.pairs.len(), 150);
    // Fifty solves, each a little different, are mostly noise.
    assert!(late_changes <= 15, "{late_changes}");
}

#[test]
fn online_changes_nothing_on_a_straight_drive() {
    let mut online = online(|_| ());
    let mut seen = 0;
    for pair in Drive::new(straight).pairs(11) {
        let update = online.push(pair).unwrap();
        if let Some(Ok(estimate)) = update.solve {
            seen += usize::from(estimate.sigma(WheelScale).is_some());
        }
        assert!(update.changes.is_empty());
        assert_eq!(*online.calibration(), nominal());
    }
    assert!(seen > 0);
}

#[test]
fn online_does_not_scale_the_turn_without_the_track() {
    let mut online = online(|config| config.solver.max_sigma[TrackScale as usize] = 1e-6);
    for pair in Drive::new(winding).pairs(12) {
        online.push(pair).unwrap();
    }
    assert_eq!(online.calibration().wheel_scale, 1.0);
    assert_eq!(online.calibration().track_scale, 1.0);
    assert!((online.calibration().lidar_yaw - TRUTH.lidar_yaw).abs() < 0.008);
}

#[test]
fn online_takes_the_values_of_one_solve_together() {
    let mut online = online(|config| config.solver.max_sigma = [1.0; 4]);
    let mut estimate = eager_solver()
        .solve(&Drive::new(winding).pairs(12), &nominal())
        .unwrap();
    let mut moved = nominal();
    for (value, sigmas) in [
        (&mut moved.wheel_scale, 0.5),
        (&mut moved.track_scale, -0.5),
    ] {
        *value += sigmas * estimate.sigma(WheelScale).unwrap();
    }
    estimate.calibration = moved;
    online.aim(&estimate);
    assert_eq!(online.target, nominal());
    let sigma = estimate.sigma(WheelScale).unwrap();
    estimate.calibration.wheel_scale = 1.0 + 1.5 * sigma;
    online.aim(&estimate);
    assert_eq!(online.target, estimate.calibration);
}

#[test]
fn online_moves_nothing_while_the_robot_stands() {
    // In the middle of the steps to a target, and longer than the window.
    let pairs = Drive::new(winding).pairs(12);
    let mut online = online(|config| config.window = 50);
    for pair in &pairs[..25] {
        online.push(pair.clone()).unwrap();
    }
    let before = *online.calibration();
    assert_ne!(before, online.target);
    let still = standing(&pairs[24], 100);
    let end = still[99].end;
    for pair in still {
        let update = online.push(pair).unwrap();
        assert!(update.changes.is_empty() && update.solve.is_none());
    }
    assert_eq!(*online.calibration(), before);
    let refused = online.push(pairs[25].clone()).unwrap_err();
    let (start, last) = (pairs[25].start(), end);
    assert_eq!(refused, CalibrationError::OutOfOrder { start, last });
}

#[test]
fn online_solves_from_the_values_in_use() {
    let mut online = online(|_| ());
    online.target.lidar_yaw = 0.1;
    let mut solved = 0;
    for pair in Drive::new(straight).pairs(11) {
        let used = online.calibration().lidar_yaw;
        if let Some(Ok(estimate)) = online.push(pair).unwrap().solve {
            solved += 1;
            // A straight drive holds the yaw where the solve started.
            assert_eq!(estimate.calibration.lidar_yaw, used);
        }
    }
    assert!(solved > 0);
}

#[test]
fn online_refuses_an_old_pair_and_goes_on() {
    let pairs = Drive::new(winding).pairs(13);
    let mut online = online(|_| ());
    online.push(pairs[1].clone()).unwrap();
    let refused = online.push(pairs[0].clone()).unwrap_err();
    let (start, last) = (pairs[0].start(), pairs[1].end);
    assert_eq!(refused, CalibrationError::OutOfOrder { start, last });
    assert_eq!(online.pairs.len(), 1);
    online.push(pairs[2].clone()).unwrap();
}

#[test]
fn corrected_wheels_move_as_the_base_does() {
    let drive = Drive::new(|_| [0.3, 0.4]);
    let turn = TRUTH.wheel_scale / TRUTH.track_scale;
    let nominal = drive.base(0.0, 2.0, [1.0; 2]);
    let corrected = TRUTH.correct_wheels(AXLE, nominal);
    let expected = drive.base(0.0, 2.0, [TRUTH.wheel_scale, turn]);
    for (a, b) in corrected.into_iter().zip(expected) {
        assert!((a - b).abs() < 1e-5, "{a} against {b}");
    }
}

fn wheels(delta: [f64; 3]) -> PlanarMotion {
    PlanarMotion {
        delta,
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-5, 1e-5, 1e-5)),
    }
}

/// An edge of a body that moves by `motion`, with planar `information`.
fn edge(motion: [f64; 3], information: [[f64; 3]; 3]) -> Edge {
    let rotation = SO3F64::exp(Vec3F64::new(0.0, 0.0, motion[2])).matrix();
    let relative = Pose3d::new(rotation, Vec3F64::new(motion[0], motion[1], 0.0));
    let axes = [0, 1, 5];
    let mut whole = Mat6F64::zeros();
    for (r, row) in information.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            whole[(axes[r], axes[c])] = *value;
        }
    }
    let id = |index| KeyframeId {
        source: SourceId(0),
        index,
    };
    Edge::new(id(0), id(1), relative, whole, EdgeKind::Odometry)
}

#[test]
fn an_edge_gives_the_motion_of_the_lidar_and_its_information() {
    let lidar = [0.2, 0.03, 0.4];
    let of_body = [[2e5, 3e4, 1e4], [3e4, 1e5, -2e4], [1e4, -2e4, 4e5]];
    let square = |by: [f64; 3], information: &dyn Fn(usize, usize) -> f64| -> f64 {
        let entry = |i: usize| by[i / 3] * by[i % 3] * information(i / 3, i % 3);
        (0..9).map(entry).sum()
    };
    for yaw in [0.0, -0.06, 2.0] {
        let mount = [LIDAR[0], LIDAR[1], yaw];
        let body = compose(compose(mount, lidar), inverse(mount));
        let edge = edge(body, of_body);
        let pair = MotionPair::from_edge(&edge, [0.0, 1.0], mount, &wheels(body), None).unwrap();
        for (a, b) in planar_of(&pair.lidar).into_iter().zip(lidar) {
            assert!((a - b).abs() < 1e-12);
        }
        // An error at the end costs the same on the body and on its lidar.
        for by in [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [1e-6, 2e-6, 3e-6]] {
            let on_lidar = compose(compose(inverse(mount), by), mount);
            let expected = square(by, &|r, c| of_body[r][c]);
            let cost = square(on_lidar, &|r, c| pair.information[(r, c)]);
            assert!((cost / expected - 1.0).abs() < 1e-4, "{cost} {expected}");
        }
    }
}

#[test]
fn edges_that_are_no_planar_motion_are_refused() {
    let good = edge([0.2, 0.0, 0.1], [[0.0; 3]; 3]);
    let make = |edge: &Edge, mount| {
        MotionPair::from_edge(edge, [0.0, 1.0], mount, &wheels([0.2, 0.0, 0.1]), None)
    };
    assert_eq!(make(&good, [0.0; 3]).unwrap().rank, 0);
    let refused = |pair| matches!(pair, Err(CalibrationError::InvalidPair(_)));
    assert_eq!(
        make(&good, [0.0, f64::NAN, 0.0]).unwrap_err(),
        CalibrationError::InvalidPair("the mount is not finite")
    );
    for rotation in [Mat3F64::ZERO, Mat3F64::IDENTITY * f64::NAN] {
        let mut bad = good;
        bad.relative.rotation = rotation;
        assert!(refused(make(&bad, [0.0; 3])));
    }
}

#[test]
fn hostile_pairs_are_refused() {
    const NAN: f64 = f64::NAN;
    let on_diagonal = |d: [f64; 3]| Mat3F64::from_diagonal(Vec3F64::from(d));
    let good = on_diagonal([1e5; 3]);
    let moved = wheels([0.2, 0.0, 0.1]);
    let twist = |wz| {
        let (vx, vy) = (0.2, 0.0);
        Some([BodyTwist { vx, vy, wz }; 2])
    };
    let make = |times, lidar, information: &Mat3F64, wheels: &PlanarMotion, rates| {
        MotionPair::new(times, lidar, information, wheels, rates)
    };
    let (times, still) = ([0.0, 1.0], [0.0; 3]);
    let accepted = make(times, still, &good, &moved, twist(0.1)).unwrap();
    assert_eq!(accepted.rank, 3);
    let open = on_diagonal([1e5, 0.0, 1e5]);
    let accepted = make(times, still, &open, &moved, None).unwrap();
    assert_eq!(accepted.rank, 2);

    for times in [[NAN, 1.0], [0.0, f64::INFINITY], [1.0, 1.0], [1.0, 0.0]] {
        let refused = make(times, still, &good, &moved, None);
        assert!(matches!(refused, Err(CalibrationError::InvalidPair(_))));
    }
    let matrices = [
        on_diagonal([NAN, 1.0, 1.0]),
        on_diagonal([f64::INFINITY, 1.0, 1.0]),
        on_diagonal([-1.0, 1.0, 1.0]),
        // Not symmetric; more shared than there is; beyond the range on a unit
        // diagonal.
        Mat3F64::from_cols_array(&[1.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Mat3F64::from_cols_array(&[1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Mat3F64::from_cols_array(&[1e-300, 1e200, 0.0, 1e200, 1e-300, 0.0, 0.0, 0.0, 1.0]),
        // Each two axes alone are sound, the three together are not.
        Mat3F64::from_cols_array(&[1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0]),
    ];
    for matrix in &matrices {
        let covariance = PlanarMotion {
            covariance: *matrix,
            ..moved
        };
        for refused in [
            make(times, still, matrix, &moved, None),
            make(times, still, &good, &covariance, None),
        ] {
            assert!(matches!(refused, Err(CalibrationError::InvalidPair(_))));
        }
    }
    for refused in [
        make(times, [NAN, 0.0, 0.0], &good, &moved, None),
        make(times, still, &good, &wheels([0.0, NAN, 0.0]), None),
        make(times, still, &good, &wheels([0.0, 0.0, 3.2]), None),
        make(times, still, &good, &moved, twist(f64::INFINITY)),
    ] {
        assert!(matches!(refused, Err(CalibrationError::InvalidPair(_))));
    }
}

#[test]
fn hostile_sets_and_starts_are_refused() {
    let solver = solver();
    let none = solver.solve(&[], &nominal()).unwrap_err();
    assert_eq!(none, CalibrationError::NoPairs);
    let mut pairs = Drive::new(winding).pairs(14);
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut start = nominal();
        start.track_scale = scale;
        let refused = solver.solve(&pairs, &start).unwrap_err();
        assert_eq!(refused, CalibrationError::InvalidStart);
        let config = OnlineCalibrationConfig::new(WheelLidarSolverConfig::new(LIDAR, AXLE));
        let refused = OnlineCalibration::new(config, start).unwrap_err();
        assert_eq!(refused, CalibrationError::InvalidStart);
    }
    // An overflow in one pair is an error, not a value.
    let mut huge = pairs.clone();
    huge[30].lidar.t.x = 1e200;
    let refused = solver.solve(&huge, &nominal()).unwrap_err();
    assert_eq!(refused, CalibrationError::NotConverged);
    pairs.swap(3, 9);
    let refused = solver.solve(&pairs, &nominal());
    assert!(matches!(refused, Err(CalibrationError::OutOfOrder { .. })));
}

#[test]
fn configurations_out_of_range_are_refused() {
    let good = WheelLidarSolverConfig::new(LIDAR, AXLE);
    type Change = fn(&mut OnlineCalibrationConfig);
    let breaks: [(&str, Change); 9] = [
        ("lidar_position", |c| c.solver.lidar_position[0] = f64::NAN),
        ("axle_position", |c| {
            c.solver.axle_position[1] = f64::INFINITY
        }),
        ("min_pairs", |c| c.solver.min_pairs = 2),
        ("min_distance", |c| c.solver.min_distance = -1.0),
        ("min_heading_spread", |c| {
            c.solver.min_heading_spread = f64::NAN
        }),
        ("max_sigma", |c| c.solver.max_sigma[2] = 0.0),
        ("window", |c| c.window = c.solver.min_pairs - 1),
        ("solve_every", |c| c.solve_every = 0),
        ("max_step", |c| c.max_step[1] = f64::INFINITY),
    ];
    for (name, change) in breaks {
        let mut config = OnlineCalibrationConfig::new(good);
        change(&mut config);
        let refused = OnlineCalibration::new(config, nominal()).unwrap_err();
        assert_eq!(refused, CalibrationError::InvalidConfig(name));
    }
}

#[test]
fn random_extremes_give_an_error_or_a_finite_calibration() {
    const VALUES: [f64; 11] = [
        0.0,
        0.1,
        -0.3,
        3.1,
        1e-300,
        1e-9,
        1e9,
        1e160,
        -1e300,
        f64::MAX,
        f64::NAN,
    ];
    let mut random = Random(99);
    let mut solved = [0, 0];
    for _ in 0..300 {
        // Without the last values in most rounds, so that pairs get in.
        let most = 4 + random.bits() as usize % 8;
        let mut any = || VALUES[random.bits() as usize % most];
        let mut online = online(|config| config.solver.max_sigma = [1e3; 4]);
        for i in 0..40 {
            let on_diagonal = |d: [f64; 3]| Mat3F64::from_diagonal(Vec3F64::from(d.map(f64::abs)));
            let motion = PlanarMotion {
                delta: [any(), any(), any()],
                covariance: on_diagonal([any(), any(), any()]),
            };
            let twist = BodyTwist {
                vx: any(),
                vy: any(),
                wz: any(),
            };
            let information = on_diagonal([any(), any(), any()]);
            let times = [f64::from(i), f64::from(i + 1)];
            let lidar = [any(), any(), any()];
            let Ok(pair) = MotionPair::new(times, lidar, &information, &motion, Some([twist; 2]))
            else {
                continue;
            };
            let update = online.push(pair).unwrap();
            assert!(online.calibration().is_usable());
            match update.solve {
                Some(Ok(estimate)) => {
                    solved[0] += 1;
                    assert!(estimate.calibration.is_usable());
                    assert!(estimate.covariance.iter().all(|v| v.is_finite()));
                }
                Some(Err(_)) => solved[1] += 1,
                None => {}
            }
        }
    }
    assert!(solved.iter().all(|&count| count > 100), "{solved:?}");
}
