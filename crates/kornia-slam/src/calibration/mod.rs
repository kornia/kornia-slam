//! Calibration of a planar lidar against the wheels it rides on.
//!
//! Over the same interval, the scans give the motion of the lidar and the
//! wheels that of the base. The two agree only for the right yaw of the lidar
//! on the base, wheel radius, track width and clock offset.
//! [`WheelLidarSolver`] finds them from a set of such [`MotionPair`]s, with
//! their covariance, and leaves alone what the drive did not show.
//! [`OnlineCalibration`] runs it on the latest pairs of a drive under way.
//!
//! These are constants of the robot, so they are not states of an estimator:
//! on a straight drive nothing tells them from drift.
//!
//! One radius scale stands for both wheels. A right wheel larger than the left
//! by a share `e` adds `e v / b` to the turn rate, at speed `v` on a track `b`.
//! Turns both ways cancel that. On turns in one direction only it reads as a
//! track off by `e` times the turning radius over `b`: 2 % for wheels 1 %
//! apart on a radius of two tracks.

mod online;
mod pair;
mod solver;
#[cfg(test)]
mod tests;

use kornia_algebra::{SE3F64, SMatF64, SVecF64, Vec3F64};

use crate::planar::information::se3 as planar_pose;

pub use online::{
    CalibrationChange, CalibrationUpdate, OnlineCalibration, OnlineCalibrationConfig,
};
pub use pair::{MotionPair, WheelRates};
pub use solver::{
    CalibrationEstimate, HeldReason, Verdict, WheelLidarSolver, WheelLidarSolverConfig,
};

/// Errors of the calibration.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CalibrationError {
    /// A configuration field is out of range.
    #[error("invalid calibration configuration: {0}")]
    InvalidConfig(&'static str),
    /// The calibration to start from is not finite, or a scale is not positive.
    #[error("the calibration to start from is not usable")]
    InvalidStart,
    /// A motion pair cannot be used.
    #[error("invalid motion pair: {0}")]
    InvalidPair(&'static str),
    /// A pair starts before the one before it ended.
    #[error("the pair from {start} s starts before the last one ended at {last} s")]
    OutOfOrder { start: f64, last: f64 },
    /// There is no pair to calibrate from.
    #[error("no motion pairs")]
    NoPairs,
    /// The pairs do not lead to one finite calibration.
    #[error("the calibration did not converge")]
    NotConverged,
}

/// What the lidar and the wheels disagree on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelLidarCalibration {
    /// Yaw of the lidar on the base, radians.
    pub lidar_yaw: f64,
    /// True over nominal wheel radius: scales the distance the wheels report.
    pub wheel_scale: f64,
    /// True over nominal track width: the turn the wheels report scales by
    /// `wheel_scale / track_scale`.
    pub track_scale: f64,
    /// Seconds to add to a lidar time to get the time on the wheels' clock.
    pub lidar_delay: f64,
}

impl WheelLidarCalibration {
    /// The nominal wheels, with the lidar at `lidar_yaw` radians on the base.
    pub fn nominal(lidar_yaw: f64) -> Self {
        Self {
            lidar_yaw,
            wheel_scale: 1.0,
            track_scale: 1.0,
            lidar_delay: 0.0,
        }
    }

    pub fn get(&self, parameter: CalibrationParameter) -> f64 {
        self.to_array()[parameter as usize]
    }

    /// The motion of the base `(x, y, yaw)` when the nominal wheels report
    /// `nominal`, taken as one arc of less than half a turn. `axle` is the
    /// middle of the drive axle in the base frame: the wheel scales act there.
    pub fn correct_wheels(&self, axle: [f64; 2], nominal: [f64; 3]) -> [f64; 3] {
        let axle = planar_pose([axle[0], axle[1], 0.0]);
        let moved = planar_log(&(axle.inverse() * planar_pose(nominal) * axle));
        planar_of(&(axle * planar_exp(&self.scale_twist(&moved)) * axle.inverse()))
    }

    /// The twist of the axle, or its increment, for the one the nominal wheels
    /// report.
    fn scale_twist(&self, nominal: &Vec3) -> Vec3 {
        let turn = self.wheel_scale / self.track_scale;
        nominal.component_mul(&Vec3::new(self.wheel_scale, self.wheel_scale, turn))
    }

    fn to_array(self) -> [f64; 4] {
        [
            self.lidar_yaw,
            self.wheel_scale,
            self.track_scale,
            self.lidar_delay,
        ]
    }

    fn from_array([lidar_yaw, wheel_scale, track_scale, lidar_delay]: [f64; 4]) -> Self {
        Self {
            lidar_yaw,
            wheel_scale,
            track_scale,
            lidar_delay,
        }
    }

    fn is_usable(&self) -> bool {
        self.to_array().iter().all(|v| v.is_finite())
            && self.wheel_scale > 0.0
            && self.track_scale > 0.0
    }
}

/// Names a field of [`WheelLidarCalibration`], and its index in the arrays of
/// this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationParameter {
    LidarYaw,
    WheelScale,
    TrackScale,
    LidarDelay,
}

impl CalibrationParameter {
    pub const ALL: [Self; 4] = [
        Self::LidarYaw,
        Self::WheelScale,
        Self::TrackScale,
        Self::LidarDelay,
    ];
}

type Vec3 = SVecF64<3>;
type Mat3 = SMatF64<3, 3>;

fn planar_of(pose: &SE3F64) -> [f64; 3] {
    [pose.t.x, pose.t.y, pose.r.log().z]
}

fn planar_exp(twist: &Vec3) -> SE3F64 {
    SE3F64::exp(
        Vec3F64::new(twist.x, twist.y, 0.0),
        Vec3F64::new(0.0, 0.0, twist.z),
    )
}

fn planar_log(pose: &SE3F64) -> Vec3 {
    let (rho, omega) = pose.log();
    Vec3::new(rho.x, rho.y, omega.z)
}

/// Takes a small motion `(x, y, yaw)` on the right of `pose` to the same one
/// on its left.
fn planar_adjoint(pose: &SE3F64) -> Mat3 {
    let forward = pose.r.matrix().x_axis;
    let (s, c) = (forward.y, forward.x);
    Mat3::new(c, -s, pose.t.y, s, c, -pose.t.x, 0.0, 0.0, 1.0)
}
