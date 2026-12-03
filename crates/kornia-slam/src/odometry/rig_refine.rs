//! Camera 1's rotation about its own centre, refined once from the first
//! cross-camera link candidates (S7 L3). A calibration rotation error moves
//! every link off its epipolar plane alike (1_19: 0.53-0.58°, S2b), more
//! than the 0.29° gate; the gate then refuses the links that carry scale.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};

/// Candidates a refine waits for.
pub(crate) const MIN_CANDIDATES: usize = 300;

const ITERATIONS: usize = 10;

/// One tracked link candidate: the unit normal of camera 0's epipolar plane
/// and camera 1's bearing, both in camera 1.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub normal: Vec3F64,
    pub bearing: Vec3F64,
}

impl Candidate {
    /// The candidate of bearings `ray_0` (camera 0) and `ray_1` (camera 1)
    /// under `one_from_zero` = `T_10`; `None` along the baseline.
    pub(crate) fn new(one_from_zero: &Pose3d, ray_0: Vec3F64, ray_1: Vec3F64) -> Option<Self> {
        let normal = one_from_zero
            .translation
            .cross(one_from_zero.rotation * ray_0);
        let length = normal.length();
        (length > 0.0).then(|| Self {
            normal: normal / length,
            bearing: ray_1,
        })
    }

    /// Off-plane sine of the bearing seen from camera 1 turned by `turn`.
    fn residual(&self, turn: &Mat3F64) -> f64 {
        (turn.transpose() * self.bearing).dot(self.normal)
    }
}

/// The refined rotation and the median |residual| before and after, rad.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Refined {
    /// `R_δ`: camera 1 becomes `(R_δ, 0) · T_10`.
    pub turn: Mat3F64,
    pub median_before: f64,
    pub median_after: f64,
}

impl Refined {
    pub(crate) fn angle(&self) -> f64 {
        rotation_angle(&self.turn)
    }

    /// `T_10` turned by the refine.
    pub(crate) fn apply(&self, one_from_zero: &Pose3d) -> Pose3d {
        Pose3d::new(self.turn, Vec3F64::ZERO).compose(one_from_zero)
    }
}

/// Gauss-Newton with Huber weights (`huber` rad) on the off-plane sine of
/// each candidate under a turn of camera 1, `R_δ`, from identity. A left
/// perturbation `ε` changes a residual by `-ε · (b × R_δ n)`.
pub(crate) fn refine_rotation(candidates: &[Candidate], huber: f64) -> Option<Refined> {
    let median_before = median_abs(candidates, &Mat3F64::IDENTITY)?;
    let mut turn = Mat3F64::IDENTITY;
    for _ in 0..ITERATIONS {
        let (mut h, mut g) = (Mat3F64::ZERO, Vec3F64::ZERO);
        for c in candidates {
            let r = c.residual(&turn);
            let j = -c.bearing.cross(turn * c.normal);
            let w = if r.abs() <= huber {
                1.0
            } else {
                huber / r.abs()
            };
            h += outer(j, j * w);
            g += j * (w * r);
        }
        if h.determinant().abs() < f64::EPSILON {
            return None;
        }
        let step = -(h.inverse() * g);
        turn = SO3F64::exp(step).matrix() * turn;
        if step.length() < 1e-9 {
            break;
        }
    }
    Some(Refined {
        turn,
        median_before,
        median_after: median_abs(candidates, &turn)?,
    })
}

fn outer(a: Vec3F64, b: Vec3F64) -> Mat3F64 {
    Mat3F64::from_cols(a * b.x, a * b.y, a * b.z)
}

fn median_abs(candidates: &[Candidate], turn: &Mat3F64) -> Option<f64> {
    let mut r: Vec<f64> = candidates.iter().map(|c| c.residual(turn).abs()).collect();
    r.sort_by(f64::total_cmp);
    r.get(r.len() / 2).copied()
}

pub(crate) fn rotation_angle(rotation: &Mat3F64) -> f64 {
    let trace = rotation.x_axis.x + rotation.y_axis.y + rotation.z_axis.z;
    ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera 1 believed 0.55° off its true turn, 2 mrad noise and one
    /// candidate in ten a gross outlier: the median falls below a quarter of
    /// the 5 mrad gate. Exact without noise; with it the turn is off by
    /// 0.15-0.19°, along the direction a band of near-parallel epipolar
    /// lines barely sees (S7 L3 log).
    #[test]
    fn the_refine_recovers_a_constant_camera_1_turn() {
        let truth = Pose3d::new(
            SO3F64::exp(Vec3F64::new(-75.4f64.to_radians(), -0.01, -0.06)).matrix(),
            Vec3F64::new(0.003, 0.109, -0.083),
        );
        let offset =
            SO3F64::exp(Vec3F64::new(0.3, -0.7, 0.5).normalize() * 0.55f64.to_radians()).matrix();
        let believed = Pose3d::new(offset.transpose(), Vec3F64::ZERO).compose(&truth);
        let mut seed = 7u64;
        let mut uniform = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let candidates: Vec<Candidate> = (0..400)
            .filter_map(|k| {
                // Camera 0's top band, 1-10 m out.
                let ray_0 = Vec3F64::new(1.6 * uniform(), -0.9 + 0.5 * uniform(), 1.0).normalize();
                let x = ray_0 * (5.5 + 9.0 * uniform());
                let noise = Vec3F64::new(uniform(), uniform(), uniform()) * 0.004;
                let gross = Vec3F64::new(uniform(), uniform(), 0.0) * 0.2;
                let ray_1 = (truth.transform_point(&x).normalize()
                    + noise
                    + if k % 10 == 0 { gross } else { Vec3F64::ZERO })
                .normalize();
                Candidate::new(&believed, ray_0, ray_1)
            })
            .collect();
        let refined = refine_rotation(&candidates, 0.005).unwrap();
        let error = rotation_angle(&(refined.turn.transpose() * offset)).to_degrees();
        eprintln!(
            "turn {:.3}°, error {error:.4}°, median {:.2} -> {:.2} mrad",
            refined.angle().to_degrees(),
            refined.median_before * 1e3,
            refined.median_after * 1e3
        );
        assert!(error < 0.25, "{error}");
        assert!(refined.median_after < 0.00125);
        let applied = refined.apply(&believed);
        let applied_error = rotation_angle(&(applied.rotation.transpose() * truth.rotation));
        assert!((applied_error.to_degrees() - error).abs() < 1e-6);
    }
}
