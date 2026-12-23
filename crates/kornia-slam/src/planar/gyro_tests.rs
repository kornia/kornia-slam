use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuMeasurement, ImuNoise};
use kornia_sensors::wheel::PlanarMotion;

use super::*;

/// The wheels report this much more turn than there is.
const SLIP: f64 = 1.1;
const SPEED: f64 = 0.3;
const WHEEL_STEP: f64 = 0.02;
const IMU_STEP: f64 = 0.005;

fn config() -> GyroHeadingConfig {
    GyroHeadingConfig::new(ImuNoise {
        gyro_noise: 1e-4,
        accel_noise: 1e-3,
        gyro_bias_noise: 1e-6,
        accel_bias_noise: 1e-5,
    })
}

fn motion_of(delta: [f64; 3]) -> PlanarMotion {
    PlanarMotion {
        delta,
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-6, 1e-6, 1e-4)),
    }
}

/// Drives and stands of `(seconds, yaw rate)`; the base stands where the yaw
/// rate is zero.
struct Sim {
    phases: Vec<(f64, f64)>,
    /// Gyro bias about the vertical at a time.
    bias: fn(f64) -> f64,
    /// Rotation of the IMU on the base.
    mount: SO3F64,
    /// Whether the IMU has a sample at a time.
    alive: fn(f64) -> bool,
}

impl Sim {
    fn new(phases: &[(f64, f64)]) -> Self {
        Self {
            phases: phases.to_vec(),
            bias: |_| 0.0,
            mount: SO3F64::IDENTITY,
            alive: |_| true,
        }
    }

    fn yaw(&self, time: f64) -> f64 {
        let (mut start, mut yaw) = (0.0, 0.0);
        for (length, rate) in &self.phases {
            yaw += rate * (time - start).clamp(0.0, *length);
            start += length;
        }
        yaw
    }

    fn moves(&self, time: f64) -> bool {
        let mut start = 0.0;
        self.phases.iter().any(|(length, rate)| {
            start += length;
            *rate != 0.0 && time > start - length && time < start
        })
    }

    /// Every interval of the wheels and the pose after it, all of the IMU
    /// given before.
    fn run(&self, heading: &mut GyroHeading) -> Vec<(f64, FusedMotion, PlanarMotion)> {
        let end: f64 = self.phases.iter().map(|p| p.0).sum();
        let into_imu = self.mount.inverse();
        let steps = |step: f64| (0..=(end / step).round() as usize).map(move |i| i as f64 * step);
        let mut pose = PlanarMotion::IDENTITY;
        let mut imu = steps(IMU_STEP).peekable();
        let mut out = Vec::new();
        for time in steps(WHEEL_STEP).skip(1) {
            while let Some(t) = imu.next_if(|t| *t <= time + IMU_STEP) {
                let rate = (self.yaw(t + 1e-4) - self.yaw(t - 1e-4)) / 2e-4 + (self.bias)(t);
                if (self.alive)(t) {
                    heading.push(&ImuMeasurement {
                        timestamp: t,
                        gyro: into_imu * Vec3F64::new(0.0, 0.0, rate),
                        accel: into_imu * Vec3F64::new(0.0, 0.0, GRAVITY_MAGNITUDE),
                    });
                }
            }
            let start = time - WHEEL_STEP;
            let turn = (self.yaw(time) - self.yaw(start)) * SLIP;
            let step = if self.moves(0.5 * (start + time)) {
                SPEED * WHEEL_STEP
            } else {
                0.0
            };
            let (s, c) = (0.5 * turn).sin_cos();
            let wheels = motion_of([step * c, step * s, turn]);
            let fused = heading.fuse(start, time, &wheels);
            pose = pose.compose(&fused.motion);
            out.push((time, fused, pose));
        }
        out
    }

    /// Turn of the fused pose from `start` to `end` seconds, minus the true
    /// one, unwrapped.
    fn turn_error(&self, run: &[(f64, FusedMotion, PlanarMotion)], start: f64, end: f64) -> f64 {
        let fused: f64 = run
            .iter()
            .filter(|(t, ..)| *t > start + 1e-6 && *t <= end + 1e-6)
            .map(|(_, f, _)| f.motion.delta[2])
            .sum();
        fused - (self.yaw(end) - self.yaw(start))
    }
}

fn source_at(run: &[(f64, FusedMotion, PlanarMotion)], time: f64) -> HeadingSource {
    run.iter()
        .find(|(t, ..)| *t >= time - 1e-6)
        .unwrap()
        .1
        .source
}

const DRIVE: [(f64, f64); 3] = [(5.0, 0.0), (10.0, 0.5), (3.0, 0.0)];

#[test]
fn the_heading_is_the_gyros_and_the_distance_the_wheels() {
    let sim = Sim {
        bias: |_| 0.01,
        ..Sim::new(&DRIVE)
    };
    let mut heading = GyroHeading::new(config()).unwrap();
    let run = sim.run(&mut heading);
    assert_eq!(source_at(&run, 10.0), HeadingSource::Gyro);
    assert!(sim.turn_error(&run, 0.0, 18.0).abs() < 2e-3);
    // An arc of the true turn, not of the wheels'.
    let ([x, y, _], radius) = (run.last().unwrap().2.delta, SPEED / 0.5);
    let yaw = sim.yaw(18.0);
    let (dx, dy) = (x - radius * yaw.sin(), y - radius * (1.0 - yaw.cos()));
    assert!(dx.hypot(dy) < 5e-3, "{dx} {dy}");
}

#[test]
fn the_heading_does_not_depend_on_the_mount() {
    let turn_with = |mount| {
        let sim = Sim {
            mount,
            ..Sim::new(&DRIVE)
        };
        let run = sim.run(&mut GyroHeading::new(config()).unwrap());
        sim.turn_error(&run, 0.0, 18.0)
    };
    for mount in [
        SO3F64::IDENTITY,
        SO3F64::exp(Vec3F64::new(0.5 * std::f64::consts::PI, 0.0, 0.0)),
        SO3F64::exp(Vec3F64::new(0.7, -1.9, 0.4)),
    ] {
        assert!(turn_with(mount).abs() < 2e-3);
    }
}

#[test]
fn the_bias_is_learnt_only_at_a_standstill() {
    let sim = Sim {
        bias: |t| if t < 5.0 { 0.004 } else { 0.012 },
        ..Sim::new(&[(5.0, 0.0), (8.0, 0.3), (5.0, 0.0)])
    };
    let mut heading = GyroHeading::new(config()).unwrap();
    let run = sim.run(&mut heading);
    // Bias corrected with the first stand's value all through the drive.
    let left = sim.turn_error(&run, 5.0, 13.0);
    assert!((left - 0.008 * 8.0).abs() < 2e-3, "{left}");
    assert!((heading.bias().unwrap() - 0.012).abs() < 1e-4);
}

#[test]
fn a_changed_bias_is_learnt_again_at_the_next_standstill() {
    let sim = Sim {
        bias: |t| if t < 60.0 { 0.001 } else { -0.006 },
        ..Sim::new(&[(60.0, 0.0), (5.0, 0.5), (4.0, 0.0), (60.0, 0.4)])
    };
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    let error = sim.turn_error(&run, 69.0, 129.0);
    assert!(error.abs() < 0.3f64.to_radians(), "{error}");
}

#[test]
fn a_slow_turn_at_the_start_is_not_taken_for_bias() {
    let sim = Sim {
        bias: |_| 0.001,
        ..Sim::new(&[(4.0, 0.0), (4.0, 0.008), (2.0, 0.0), (20.0, 0.5)])
    };
    let mut heading = GyroHeading::new(config()).unwrap();
    let run = sim.run(&mut heading);
    assert!((heading.bias().unwrap() - 0.001).abs() < 1e-4);
    assert!(sim.turn_error(&run, 10.0, 30.0).abs() < 2e-3);
}

#[test]
fn a_shaken_or_carried_imu_teaches_no_bias() {
    for bias in [
        |t: f64| 0.05 * (6.0 * t).sin(),
        // More than a bias can be.
        |_: f64| 0.1,
    ] {
        let sim = Sim {
            bias,
            ..Sim::new(&[(20.0, 0.0)])
        };
        let mut heading = GyroHeading::new(config()).unwrap();
        let run = sim.run(&mut heading);
        assert_eq!(heading.bias(), None);
        assert!(run.iter().all(|(_, f, _)| f.motion.delta[2] == 0.0));
    }
}

#[test]
fn without_a_bias_the_wheels_give_the_heading() {
    let sim = Sim {
        bias: |_| 0.01,
        ..Sim::new(&[(10.0, 0.5)])
    };
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    let reason = WheelsReason::NoBias;
    assert_eq!(source_at(&run, 5.0), HeadingSource::Wheels(reason));
    let expected = sim.yaw(10.0) * (SLIP - 1.0);
    assert!((sim.turn_error(&run, 0.0, 10.0) - expected).abs() < 1e-9);
}

/// Largest difference of a fused turn to the true one in one interval.
fn worst_step(sim: &Sim, run: &[(f64, FusedMotion, PlanarMotion)]) -> f64 {
    run.iter()
        .map(|(t, ..)| sim.turn_error(run, t - WHEEL_STEP, *t).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_gap_or_a_dead_gyro_falls_back_to_the_wheels_without_a_jump() {
    let no_gyro = HeadingSource::Wheels(WheelsReason::NoGyro);
    let gap: fn(f64) -> bool = |t| !(8.0..9.0).contains(&t);
    let dead: fn(f64) -> bool = |t| t < 8.0;
    for (alive, after) in [(gap, HeadingSource::Gyro), (dead, no_gyro)] {
        let sim = Sim {
            alive,
            ..Sim::new(&DRIVE)
        };
        let run = sim.run(&mut GyroHeading::new(config()).unwrap());
        assert_eq!(source_at(&run, 7.5), HeadingSource::Gyro);
        assert_eq!(source_at(&run, 8.5), no_gyro);
        assert_eq!(source_at(&run, 10.0), after);
        // Never more than the wheels' own slip in one interval.
        let slip = 0.5 * WHEEL_STEP * (SLIP - 1.0);
        assert!(worst_step(&sim, &run) < slip + 1e-9);
    }
}

/// The caller may wait for the samples after a gap: what is between is still
/// unknown.
#[test]
fn a_gap_is_not_bridged_in_hindsight() {
    let mut heading = GyroHeading::new(config()).unwrap();
    for i in (0..=2000).filter(|i| !(1400..1500).contains(i)) {
        heading.push(&ImuMeasurement {
            timestamp: i as f64 * IMU_STEP,
            gyro: Vec3F64::ZERO,
            accel: Vec3F64::new(0.0, 0.0, GRAVITY_MAGNITUDE),
        });
    }
    let standing = PlanarMotion::IDENTITY;
    for i in 0..200 {
        heading.fuse(i as f64 * 0.02, (i + 1) as f64 * 0.02, &standing);
    }
    assert!(heading.bias().is_some());
    let turning = motion_of([0.0, 0.0, 0.1]);
    let no_gyro = HeadingSource::Wheels(WheelsReason::NoGyro);
    for (start, end, expected) in [
        (6.0, 6.5, HeadingSource::Gyro),
        (7.1, 7.2, no_gyro),
        (6.5, 8.0, no_gyro),
        (8.0, 8.5, HeadingSource::Gyro),
    ] {
        assert_eq!(heading.fuse(start, end, &turning).source, expected);
    }
}

#[test]
fn a_rate_out_of_range_falls_back_to_the_wheels() {
    let sim = Sim {
        bias: |t| if (8.0..9.0).contains(&t) { 30.0 } else { 0.0 },
        ..Sim::new(&DRIVE)
    };
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    let reason = WheelsReason::OutOfRange;
    assert_eq!(source_at(&run, 8.5), HeadingSource::Wheels(reason));
    assert_eq!(source_at(&run, 10.0), HeadingSource::Gyro);
}

#[test]
fn a_standing_base_keeps_its_heading() {
    // Drifts after it was learnt.
    let sim = Sim {
        bias: |t| 1e-5 * t,
        ..Sim::new(&[(60.0, 0.0)])
    };
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    assert_eq!(run.last().unwrap().2.delta, [0.0; 3]);
}

#[test]
fn the_covariance_has_the_gyros_heading_and_the_wheels_position() {
    let sim = Sim::new(&DRIVE);
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    let at = |time: f64| {
        let i = run.iter().position(|(t, ..)| *t >= time - 1e-6).unwrap();
        run[i].1.motion.covariance.to_cols_array()
    };
    let (gyro, wheels) = (at(6.0), at(17.9));
    assert!((gyro[0] - 1e-6).abs() < 1e-12 && (gyro[4] - 1e-6).abs() < 1e-12);
    assert!(gyro[8] > 0.0 && gyro[8] < 1e-5);
    assert_eq!(wheels[8], 1e-4);
}

/// The errors of bias and scale repeat in every interval. The sum over a chain
/// must cover them, and one interval must not grow without end: a prior that
/// uncertain could no longer place a scan.
#[test]
fn the_heading_variance_adds_up_over_a_turn_and_not_beyond() {
    const RATE: f64 = 0.5;
    let sim = Sim::new(&[(5.0, 0.0), (2000.0, RATE)]);
    let run = sim.run(&mut GyroHeading::new(config()).unwrap());
    let variance = |f: &FusedMotion| f.motion.covariance.z_axis.z;
    let scale = config().scale_error;
    let turned = |time: f64| RATE * (time - 5.0);
    let sum: f64 = run
        .iter()
        .filter(|(t, ..)| turned(*t) < 6.0)
        .map(|(_, f, _)| {
            if f.source == HeadingSource::Gyro {
                variance(f)
            } else {
                0.0
            }
        })
        .sum();
    assert!(
        (sum.sqrt() / (scale * 6.0) - 1.0).abs() < 0.02,
        "{}",
        sum.sqrt()
    );
    let at = |time: f64| variance(&run.iter().find(|(t, ..)| *t > time).unwrap().1);
    assert!(at(2000.0) < 1.1 * at(30.0));
}

/// One sample far in the future would hide every later one.
#[test]
fn a_clock_that_goes_back_starts_the_gyro_again() {
    let sample = |timestamp| ImuMeasurement {
        timestamp,
        gyro: Vec3F64::ZERO,
        accel: Vec3F64::new(0.0, 0.0, GRAVITY_MAGNITUDE),
    };
    let mut heading = GyroHeading::new(config()).unwrap();
    heading.push(&sample(1e12));
    // A little earlier is a late sample, not another clock.
    heading.push(&sample(1e12 - 1.0));
    assert_eq!(heading.latest(), Some(1e12));
    heading.push(&sample(5.0));
    heading.push(&sample(5.01));
    assert_eq!(heading.latest(), Some(5.01));
}

#[test]
fn an_unusable_configuration_is_rejected() {
    let mut bad = config();
    bad.noise.gyro_noise = 0.0;
    let error = GyroHeading::new(bad).err();
    assert_eq!(error, Some(PlanarError::InvalidConfig("noise.gyro_noise")));
}
