//! Lidar yaw, wheel radius, track width and clock offset from recorded drives.
//!
//! `cargo run --release -p kornia-slam --example calibrate_wheels -- PAIRS.txt...`
//!
//! Solves each drive as a whole, then runs it through the online calibration, both from the
//! nominal wheels and a lidar at yaw 0. Several drives of one robot then run through one online
//! calibration, in time order. Every value that moves online is logged.
//!
//! A file holds the header lines `axle X Y`, `laser X Y YAW` (base frame) and optionally
//! `closure x y yaw share` (the lidar at the end in the lidar at the start), then a row per pair:
//! `t0 t1  lx ly lyaw  i_xx i_xy i_xt i_yy i_yt i_tt  wx wy wyaw  vx0 vy0 w0  vx1 vy1 w1`
//! - `l`: lidar at `t1` in the lidar at `t0`, by scan matching; `i`: its information, over a small
//!   motion of the lidar at `t1`
//! - `w`: base at `t1` in the base at `t0`, by the nominal wheels
//! - `v`: base twist by the nominal wheels at `t0` and at `t1`

use std::error::Error;

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::{BodyTwist, PlanarMotion};
use kornia_slam::calibration::{
    CalibrationEstimate, CalibrationParameter, HeldReason, MotionPair, OnlineCalibration,
    OnlineCalibrationConfig, Verdict, WheelLidarCalibration, WheelLidarSolver,
    WheelLidarSolverConfig,
};

type Res<T> = Result<T, Box<dyn Error>>;

/// Wheel noise as a random walk: standard deviations over one metre, and over
/// one radian for the turn.
const WHEEL_DISTANCE: f64 = 0.022;
const WHEEL_TURN: f64 = 0.0125;
const WHEEL_TURN_PER_METRE: f64 = 0.009;

struct Drive {
    path: String,
    axle: [f64; 2],
    laser: [f64; 2],
    closure: Option<[f64; 3]>,
    pairs: Vec<MotionPair>,
    /// Base motion of each pair, by the nominal wheels.
    wheels: Vec<[f64; 3]>,
}

/// The first `N` numbers of a line.
fn numbers<const N: usize>(words: &str) -> Res<[f64; N]> {
    let words = words.split_whitespace().take(N);
    let values = words.map(str::parse).collect::<Result<Vec<f64>, _>>()?;
    Ok(values.try_into().map_err(|_| "a line is too short")?)
}

fn wheel_motion(delta: [f64; 3]) -> PlanarMotion {
    let distance = delta[0].hypot(delta[1]);
    let along = WHEEL_DISTANCE.powi(2) * distance;
    let turn = WHEEL_TURN.powi(2) * delta[2].abs() + WHEEL_TURN_PER_METRE.powi(2) * distance;
    PlanarMotion {
        delta,
        covariance: Mat3F64::from_diagonal(Vec3F64::new(along, along, turn)),
    }
}

fn read(path: String) -> Res<Drive> {
    let text = std::fs::read_to_string(&path)?;
    let header = |name| text.lines().find_map(|line| line.trim().strip_prefix(name));
    let mut drive = Drive {
        path,
        axle: numbers(header("axle ").ok_or("no `axle` line")?)?,
        laser: numbers(header("laser ").ok_or("no `laser` line")?)?,
        closure: header("closure ").map(numbers).transpose()?,
        pairs: Vec::new(),
        wheels: Vec::new(),
    };
    let is_row = |line: &&str| !line.is_empty() && !line.starts_with(char::is_alphabetic);
    for row in text.lines().map(str::trim).filter(is_row) {
        let [t0, t1, lx, ly, lyaw, rest @ ..] = numbers::<20>(row)?;
        let [xx, xy, xt, yy, yt, tt, wx, wy, wyaw, rest @ ..] = rest;
        let [vx0, vy0, w0, vx1, vy1, w1] = rest;
        let twist = |vx, vy, wz| BodyTwist { vx, vy, wz };
        drive.pairs.push(MotionPair::new(
            [t0, t1],
            [lx, ly, lyaw],
            &Mat3F64::from_cols_array(&[xx, xy, xt, xy, yy, yt, xt, yt, tt]),
            &wheel_motion([wx, wy, wyaw]),
            Some([twist(vx0, vy0, w0), twist(vx1, vy1, w1)]),
        )?);
        drive.wheels.push([wx, wy, wyaw]);
    }
    Ok(drive)
}

impl Drive {
    fn start(&self) -> f64 {
        self.pairs.first().map_or(0.0, MotionPair::start)
    }

    fn solver(&self) -> WheelLidarSolverConfig {
        WheelLidarSolverConfig::new(self.laser, self.axle)
    }

    fn online(&self, start: WheelLidarCalibration) -> Res<OnlineCalibration> {
        let config = OnlineCalibrationConfig::new(self.solver());
        Ok(OnlineCalibration::new(config, start)?)
    }

    /// Prints how far the end of the drive by the wheels alone, each pair
    /// corrected `by` its own calibration, is from the direct scan match with
    /// the start, for a lidar at `yaw`.
    fn print_return(&self, name: &str, by: &[WheelLidarCalibration], yaw: f64) {
        let Some(closure) = self.closure else {
            return;
        };
        let mount = [self.laser[0], self.laser[1], yaw];
        let motions = self.wheels.iter().zip(by.iter().cycle());
        let end = motions.fold([0.0; 3], |at, (&wheels, by)| {
            compose(at, by.correct_wheels(self.axle, wheels))
        });
        let matched = compose(compose(mount, closure), inverse(mount));
        let [x, y, turn] = compose(inverse(matched), end);
        let turn = turn.sin().atan2(turn.cos()).abs().to_degrees();
        let metres = x.hypot(y);
        println!("  return error of the wheels, {name}: {metres:.3} m {turn:.2} deg");
    }
}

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

/// In the units people read: degrees and milliseconds.
fn shown(parameter: CalibrationParameter, value: f64) -> String {
    match parameter {
        CalibrationParameter::LidarYaw => format!("{:.3} deg", value.to_degrees()),
        CalibrationParameter::LidarDelay => format!("{:.1} ms", value * 1e3),
        _ => format!("{value:.4}"),
    }
}

fn print_estimate(estimate: &CalibrationEstimate) {
    println!(
        "  {:.2} m, headings over {:.0} deg, noise x{:.2}",
        estimate.distance,
        estimate.heading_spread.to_degrees(),
        estimate.noise_scale
    );
    for parameter in CalibrationParameter::ALL {
        let shown = |value| shown(parameter, value);
        let verdict = match estimate.verdict(parameter) {
            Verdict::Observed { sigma } => format!("sigma {}", shown(sigma)),
            Verdict::Held(HeldReason::TooUncertain { value, sigma }) => format!(
                "held: solved {} is too uncertain, sigma {}",
                shown(value),
                shown(sigma)
            ),
            Verdict::Held(reason) => format!("held: {reason:?}"),
        };
        let value = shown(estimate.calibration.get(parameter));
        println!("  {parameter:?} {value} {verdict}");
    }
}

/// Takes `online` through a drive; gives what held while each pair was driven.
fn drive_online(online: &mut OnlineCalibration, drive: &Drive) -> Res<Vec<WheelLidarCalibration>> {
    let mut used = Vec::new();
    for (i, pair) in drive.pairs.iter().enumerate() {
        used.push(*online.calibration());
        let update = online.push(pair.clone())?;
        if let Some(Err(error)) = &update.solve {
            println!("  pair {i}: {error}");
        }
        for change in &update.changes {
            let shown = |value| shown(change.parameter, value);
            println!(
                "  pair {i} at {:.1} s: {:?} {} to {}, aims at {}",
                update.time - drive.start(),
                change.parameter,
                shown(change.from),
                shown(change.to),
                shown(change.target),
            );
        }
    }
    for parameter in CalibrationParameter::ALL {
        let last = online.calibration().get(parameter);
        println!("  ends at {parameter:?} {}", shown(parameter, last));
    }
    Ok(used)
}

fn main() -> Res<()> {
    let start = WheelLidarCalibration::nominal(0.0);
    let mut drives = Vec::new();
    for path in std::env::args().skip(1) {
        let drive = read(path)?;
        println!("{}: {} pairs\noffline", drive.path, drive.pairs.len());
        let offline = WheelLidarSolver::new(drive.solver())?.solve(&drive.pairs, &start)?;
        print_estimate(&offline);
        let best = offline.calibration;
        drive.print_return("nominal", &[start], best.lidar_yaw);
        drive.print_return("calibrated", &[best], best.lidar_yaw);

        println!("online");
        let used = drive_online(&mut drive.online(start)?, &drive)?;
        drive.print_return("as it went", &used, best.lidar_yaw);
        drives.push((drive, best.lidar_yaw));
    }
    drives.sort_by(|(a, _), (b, _)| a.start().total_cmp(&b.start()));
    let (first, _) = drives
        .first()
        .ok_or("usage: calibrate_wheels PAIRS.txt...")?;
    let mut online = first.online(start)?;
    if drives.len() > 1 {
        for (drive, yaw) in &drives {
            println!("online, drives in time order: {}", drive.path);
            let used = drive_online(&mut online, drive)?;
            drive.print_return("as it went", &used, *yaw);
        }
    }
    Ok(())
}
