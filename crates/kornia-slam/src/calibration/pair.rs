use std::f64::consts::PI;

use kornia_algebra::{Mat3F64, SE3F64};
use kornia_sensors::wheel::{BodyTwist, PlanarMotion};

use super::{CalibrationError, Mat3, Vec3, planar_adjoint, planar_of, planar_pose};
use crate::fusion::Edge;
use crate::planar::information;

/// Asymmetry and eigenvalues up to this share, on a unit diagonal, are
/// rounding.
const ROUNDING: f64 = 1e-9;

/// Base twist by the nominal wheels at the start and at the end of a pair.
pub type WheelRates = [BodyTwist; 2];

/// The motion of the lidar and of the base over the same interval.
#[derive(Debug, Clone)]
pub struct MotionPair {
    pub(super) start: f64,
    pub(super) end: f64,
    /// Lidar at `end` in the lidar at `start`.
    pub(super) lidar: SE3F64,
    /// Of `lidar`, over a small motion on its right.
    pub(super) information: Mat3,
    /// Directions that `information` fixes.
    pub(super) rank: usize,
    /// Base at `end` in the base at `start`, by the nominal wheels.
    pub(super) wheels: SE3F64,
    /// `R` with the covariance `R Rᵀ` of `wheels`, over a small motion on its
    /// right.
    pub(super) wheel_root: Mat3,
    pub(super) rates: Option<WheelRates>,
}

impl MotionPair {
    /// `lidar` is the lidar at `end` in the lidar at `start` as `(x, y, yaw)`,
    /// from the scans alone: a match that a wheel prior pulls on hides the
    /// error looked for. `information` is its inverse covariance over
    /// `(x, y, yaw)` in the frame at `end`, zero in a direction the scans
    /// leave open.
    ///
    /// `wheels` is the motion of the base by the *nominal* wheels, never by
    /// wheels already corrected, and less than half a turn. `rates`, their
    /// twists at both ends, show a clock offset; without them it is not
    /// estimated. Their noise must stay far below the change of speed within a
    /// pair, or the offset reads too small.
    pub fn new(
        [start, end]: [f64; 2],
        lidar: [f64; 3],
        information: &Mat3F64,
        wheels: &PlanarMotion,
        rates: Option<WheelRates>,
    ) -> Result<Self, CalibrationError> {
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        let mut twists = rates.iter().flatten();
        let rates_finite = twists.all(|t| finite(&[t.vx, t.vy, t.wz]));
        let turn = wheels.delta[2];
        let checks = [
            (finite(&[start, end]), "a time is not finite"),
            (end > start, "it does not end after it starts"),
            (finite(&lidar), "the lidar motion is not finite"),
            (finite(&wheels.delta), "the wheel motion is not finite"),
            // The arc of a longer turn is not known.
            (turn.abs() < PI, "the wheels turn by half a circle or more"),
            (rates_finite, "a wheel rate is not finite"),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(CalibrationError::InvalidPair(what));
        }
        let (information, rank, _) = semidefinite(information).ok_or(
            CalibrationError::InvalidPair("the information is not positive semidefinite"),
        )?;
        let (_, _, wheel_root) = semidefinite(&wheels.covariance).ok_or(
            CalibrationError::InvalidPair("the wheel covariance is not positive semidefinite"),
        )?;
        // From the axes at `start`, those of `delta`, to the ones at `end`.
        let to_end = planar_adjoint(&planar_pose([0.0, 0.0, -turn]));
        Ok(Self {
            start,
            end,
            lidar: planar_pose(lidar),
            information,
            rank,
            wheels: planar_pose(wheels.delta),
            wheel_root: to_end * wheel_root,
            rates,
        })
    }

    /// Seconds, on the lidar's clock.
    pub fn start(&self) -> f64 {
        self.start
    }

    /// Whether the wheels moved no more than their own noise.
    pub(super) fn stood(&self) -> bool {
        let moved = Vec3::from(planar_of(&self.wheels));
        (0..3).all(|i| moved[i].abs() <= self.wheel_root.row(i).norm())
    }

    /// The pair of a scan edge between two keyframes at `times`. `lidar_mount`
    /// is the `(x, y, yaw)` the front end used when it made the edge; taking
    /// it out again keeps the pair valid after the yaw changes.
    pub fn from_edge(
        edge: &Edge,
        times: [f64; 2],
        lidar_mount: [f64; 3],
        wheels: &PlanarMotion,
        rates: Option<WheelRates>,
    ) -> Result<Self, CalibrationError> {
        if !lidar_mount.iter().all(|v| v.is_finite()) {
            return Err(CalibrationError::InvalidPair("the mount is not finite"));
        }
        let forward = edge.relative.rotation.x_axis;
        // A rotation about another axis, or none at all, has no yaw to read.
        if !(0.5..=1.5).contains(&forward.x.hypot(forward.y)) {
            return Err(CalibrationError::InvalidPair("the edge is not planar"));
        }
        let mount = planar_pose(lidar_mount);
        let body = planar_pose(information::planar_of(&edge.relative));
        let lidar = planar_of(&(mount.inverse() * body * mount));
        let to_body = planar_adjoint(&mount);
        let of_body: Mat3 = information::planar_part(&edge.information).into();
        let of_lidar = to_body.transpose() * of_body * to_body;
        Self::new(times, lidar, &of_lidar.into(), wheels, rates)
    }
}

/// `matrix` made exactly symmetric, its rank, and `R` with `matrix = R Rᵀ`.
/// `None` unless it is symmetric and positive semidefinite.
fn semidefinite(matrix: &Mat3F64) -> Option<(Mat3, usize, Mat3)> {
    let matrix = Mat3::from(*matrix);
    // Metres and radians compare on a unit diagonal only.
    let scales = matrix
        .diagonal()
        .map(|d| if d > 0.0 { d.sqrt().recip() } else { 1.0 });
    let unit = Mat3::from_fn(|r, c| matrix[(r, c)] * scales[r] * scales[c]);
    // Also keeps what is not finite out of the eigenvalue iteration.
    if !unit.iter().all(|v| v.abs() <= 1.0 + ROUNDING)
        || (unit - unit.transpose()).amax() > ROUNDING
    {
        return None;
    }
    let symmetric = |m: Mat3| m * 0.5 + m.transpose() * 0.5;
    let eigen = symmetric(unit).symmetric_eigen();
    let (values, vectors) = (eigen.eigenvalues, eigen.eigenvectors);
    let rank = values.iter().filter(|&&e| e > ROUNDING).count();
    let root = Mat3::from_fn(|r, c| vectors[(r, c)] * values[c].max(0.0).sqrt() / scales[r]);
    (values.min() >= -ROUNDING).then(|| (symmetric(matrix), rank, root))
}
