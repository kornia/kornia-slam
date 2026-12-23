//! The directions a graph solve may move a keyframe in.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Mat6F64, SO3F64, Vec3F64, Vec6F64};

use super::GraphError;

/// The directions a solve may move a keyframe in; everything else keeps the
/// value the keyframe was added with.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Manifold {
    /// All six.
    Se3,
    /// x, y, z and the turn about this world direction, for front ends whose
    /// roll and pitch an IMU fixes. Any non-zero length.
    Gravity(Vec3F64),
    /// x, y and the turn about world z, for a robot on a floor.
    Planar,
}

/// A [`Manifold`] as an orthonormal basis of world tangents `[dp; dθ]`, which
/// move a pose by `p ← p + dp`, `R ← Exp(dθ) R`. The first `dof` columns are
/// free, the others held.
#[derive(Debug, Clone, Copy)]
pub(super) struct Basis {
    pub(super) dof: usize,
    columns: Mat6F64,
}

impl Basis {
    pub(super) fn new(manifold: Manifold) -> Result<Self, GraphError> {
        // World directions in free-first order: (is it a turn, direction).
        let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .map(|[x, y, z]| Vec3F64::new(x, y, z));
        let (shift, turn) = (|to: Vec3F64| (false, to), |about: Vec3F64| (true, about));
        let (dof, directions) = match manifold {
            Manifold::Se3 => (6, [shift(x), shift(y), shift(z), turn(x), turn(y), turn(z)]),
            Manifold::Gravity(gravity) => {
                let length = gravity.length();
                if !(length.is_finite() && length > 0.0) {
                    return Err(GraphError::InvalidGravity);
                }
                let up = gravity / length;
                let helper = if up.x.abs() < 0.5 { x } else { y };
                let side = up.cross(helper).normalize();
                let tilts = [turn(side), turn(up.cross(side))];
                (
                    4,
                    [shift(x), shift(y), shift(z), turn(up), tilts[0], tilts[1]],
                )
            }
            Manifold::Planar => (3, [shift(x), shift(y), turn(z), shift(z), turn(x), turn(y)]),
        };
        let mut columns = Mat6F64::zeros();
        for (col, (turn, direction)) in directions.into_iter().enumerate() {
            let first = if turn { 3 } else { 0 };
            for (row, value) in direction.to_array().into_iter().enumerate() {
                columns[(first + row, col)] = value;
            }
        }
        Ok(Self { dof, columns })
    }

    /// Whether column `col` turns the pose, rather than moving it.
    pub(super) fn is_turn(&self, col: usize) -> bool {
        (3..6).any(|row| self.columns[(row, col)] != 0.0)
    }

    /// Every column, held ones included, as the right perturbation
    /// `T · Exp(ξ)` of a pose with this rotation, `arm` away (world axes) from
    /// the point the tangent moves and rigidly attached to it.
    pub(super) fn in_body(&self, rotation: &Mat3F64, arm: Vec3F64) -> Mat6F64 {
        let world_to_body = rotation.transpose();
        let mut body = Mat6F64::zeros();
        for col in 0..6 {
            let (dp, dtheta) = split(&self.columns.column(col).into_owned());
            let rho = world_to_body * (dp + dtheta.cross(arm));
            let omega = world_to_body * dtheta;
            body.set_column(
                col,
                &Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z),
            );
        }
        body
    }

    /// The world tangent of the coordinates `step`, one per free column.
    pub(super) fn tangent(&self, step: &[f64]) -> (Vec3F64, Vec3F64) {
        let mut tangent = Vec6F64::zeros();
        for (col, value) in step.iter().enumerate().take(self.dof) {
            tangent += self.columns.column(col) * *value;
        }
        split(&tangent)
    }

    pub(super) fn retract(&self, pose: &Pose3d, step: &[f64]) -> Pose3d {
        let (dp, dtheta) = self.tangent(step);
        Pose3d::new(
            SO3F64::exp(dtheta).matrix() * pose.rotation,
            pose.translation + dp,
        )
    }
}

fn split(tangent: &Vec6F64) -> (Vec3F64, Vec3F64) {
    (
        Vec3F64::new(tangent[0], tangent[1], tangent[2]),
        Vec3F64::new(tangent[3], tangent[4], tangent[5]),
    )
}
