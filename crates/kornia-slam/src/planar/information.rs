//! What a scan match says about the pose, without the motion prior.

use kornia_3d::pose::Pose3d;
use kornia_3d::registration::{
    CorrelativeError, CorrelativeRefineParams, CorrelativeRefineScratch, LikelihoodGrid2d,
    correlative_refine,
};
use kornia_algebra::{Mat3F64, Mat6F64, SE3F64, SO3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use crate::fusion::{Edge, EdgeKind, KeyframeId};

/// Where `(x, y, yaw)` of a motion on the plane sit in the tangent `[ρ; ω]`.
const PLANAR_AXES: [usize; 3] = [0, 1, 5];

/// A match below the grid cell, on the scan alone.
#[derive(Debug, Clone, Copy)]
pub(super) struct Refined {
    /// Laser in the map.
    pub pose: SE3F64,
    /// Over `(x, y)` on the map axes and the yaw of the laser.
    pub information: Mat3F64,
    /// Directions the scan fixes.
    pub rank: usize,
}

/// Refines the pose `found` by a search from `start`. `None` when the
/// refinement does not settle.
///
/// Along a direction that the scan leaves open the pose is that of `start`. The
/// search does not keep it there: the map is separate returns, and a shift that
/// puts returns on returns, centimetres along a bare wall, matches best.
pub(super) fn refine(
    grid: &LikelihoodGrid2d,
    points: &[[f64; 2]],
    found: &SE3F64,
    start: &SE3F64,
    scratch: &mut CorrelativeRefineScratch,
) -> Result<Option<Refined>, CorrelativeError> {
    let fine = settle(grid, points, found, scratch)?;
    let from = match &fine {
        Some(fine) if fine.rank == 3 => return Ok(Some(*fine)),
        Some(fine) => held_where_open(fine, start),
        None => *start,
    };
    // What fixes the open direction may have been out of reach from `found`.
    let again = settle(grid, points, &from, scratch)?;
    Ok(again.or(fine.map(|fine| Refined { pose: from, ..fine })))
}

/// The pose of `fine`, moved to `start` along the directions without
/// information: a prior of 1 m and 1 rad, which is nothing in the others. The
/// rule of Zhang, Kaess and Singh (ICRA 2016) for degenerate directions.
fn held_where_open(fine: &Refined, start: &SE3F64) -> SE3F64 {
    let away = start.t - fine.pose.t;
    let turned = (fine.pose.r.inverse() * start.r).matrix().x_axis;
    let delta = Vec3F64::new(away.x, away.y, turned.y.atan2(turned.x));
    let back = (fine.information + Mat3F64::IDENTITY).inverse() * delta;
    SE3F64::new(
        fine.pose.r * SO3F64::exp(Vec3F64::new(0.0, 0.0, back.z)),
        fine.pose.t + Vec3F64::new(back.x, back.y, 0.0),
    )
}

fn settle(
    grid: &LikelihoodGrid2d,
    points: &[[f64; 2]],
    pose: &SE3F64,
    scratch: &mut CorrelativeRefineScratch,
) -> Result<Option<Refined>, CorrelativeError> {
    let fine = correlative_refine(
        grid,
        points,
        pose,
        &CorrelativeRefineParams::default(),
        scratch,
    )?;
    let information =
        Mat3F64::from_cols_array(&std::array::from_fn(|i| fine.information[i / 3][i % 3]));
    Ok(fine.converged.then(|| Refined {
        pose: fine.pose,
        information: with_cell_rounding(&information, grid.resolution()),
        rank: fine.rank,
    }))
}

/// The refinement takes the errors of the points as independent. The cells of
/// a wall along the grid are all rounded the same way, which moves every match
/// by the same part of a cell: a position anywhere in it. The variance of that
/// is added here.
pub(super) fn with_cell_rounding(information: &Mat3F64, cell: f64) -> Mat3F64 {
    let variance = cell.powi(2) / 12.0;
    with_shared_error(information, Vec3F64::new(variance, variance, 0.0))
}

/// `information` less an error with these variances that all the points share,
/// without inverting information that may be singular.
pub(super) fn with_shared_error(information: &Mat3F64, variances: Vec3F64) -> Mat3F64 {
    let shared = Mat3F64::from_diagonal(variances);
    let both = (Mat3F64::IDENTITY + *information * shared).inverse() * *information;
    symmetric(&both)
}

/// Whether a motion and its covariance are numbers.
pub(crate) fn is_finite(motion: &PlanarMotion) -> bool {
    motion.delta.iter().all(|v| v.is_finite()) && motion.covariance.is_finite()
}

/// `(x, y, yaw)` as a transform; the SE(2) of kornia-algebra is f32 only.
pub(crate) fn se3([x, y, yaw]: [f64; 3]) -> SE3F64 {
    SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)),
        Vec3F64::new(x, y, 0.0),
    )
}

/// `(x, y, yaw)` of a pose; its height and tilt are dropped.
pub(crate) fn planar_of(pose: &Pose3d) -> [f64; 3] {
    let forward = pose.rotation.x_axis;
    [
        pose.translation.x,
        pose.translation.y,
        forward.y.atan2(forward.x),
    ]
}

/// Information over a small motion of the base in its own frame, from that
/// over the laser's position on the map axes and its yaw. `base_yaw`: of the
/// base in the map.
pub(super) fn base_information(laser: &Mat3F64, laser_mount: [f64; 3], base_yaw: f64) -> Mat3F64 {
    let jacobian = yaw_matrix(base_yaw) * laser_motion(laser_mount);
    symmetric(&(jacobian.transpose() * *laser * jacobian))
}

/// Motion of the laser, on the base's axes, per small motion of the base.
pub(super) fn laser_motion([x, y, _]: [f64; 3]) -> Mat3F64 {
    Mat3F64::from_cols(
        Vec3F64::new(1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(-y, x, 1.0),
    )
}

pub(super) fn yaw_matrix(yaw: f64) -> Mat3F64 {
    let (s, c) = yaw.sin_cos();
    Mat3F64::from_cols(
        Vec3F64::new(c, s, 0.0),
        Vec3F64::new(-s, c, 0.0),
        Vec3F64::new(0.0, 0.0, 1.0),
    )
}

fn symmetric(m: &Mat3F64) -> Mat3F64 {
    (*m + m.transpose()) * 0.5
}

/// An edge from information over a small motion of the base at `to`, in its
/// own frame, `(x, y, yaw)`.
pub(super) fn edge_between(
    from: KeyframeId,
    to: KeyframeId,
    relative: Pose3d,
    information: &Mat3F64,
    kind: EdgeKind,
) -> Edge {
    let planar = information.to_cols_array();
    let mut lifted = Mat6F64::zeros();
    for (col, &c) in PLANAR_AXES.iter().enumerate() {
        for (row, &r) in PLANAR_AXES.iter().enumerate() {
            lifted[(r, c)] = planar[3 * col + row];
        }
    }
    Edge::new(from, to, relative, lifted, kind)
}

/// Squared error, in sigmas, of a measurement with `information` that is `error`
/// away from an expectation with `covariance`. The information may be singular:
/// a direction without any counts for nothing.
pub(crate) fn squared_error(error: Vec3F64, information: &Mat3F64, covariance: &Mat3F64) -> f64 {
    // `(I⁻¹ + C)⁻¹` without the inverse of `I`.
    let both = (Mat3F64::IDENTITY + *information * *covariance).inverse() * *information;
    error.dot(both * error)
}

/// The `(x, y, yaw)` part of a covariance or an information over `[ρ; ω]`.
pub(crate) fn planar_part(matrix: &Mat6F64) -> Mat3F64 {
    Mat3F64::from_cols_array(&std::array::from_fn(|i| {
        matrix[(PLANAR_AXES[i % 3], PLANAR_AXES[i / 3])]
    }))
}
