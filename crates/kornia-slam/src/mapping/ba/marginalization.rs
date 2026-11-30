//! Marginal prior that carries the inertial chain past the local VI-BA window.
//!
//! When the oldest active keyframe `k` freezes, its 15-DOF state is
//! eliminated from the joint of the prior on `x_k`, the IMU edge `k → k+1`
//! and a pseudo-prior on the frozen pose, leaving a 15×15 information prior
//! on `x_{k+1}` (Schur complement, as in Leutenegger et al., OKVIS, 2015).
//! Visual factors never enter it, so the window's vision is not counted
//! twice. The prior keeps its first-estimate linearization point: its
//! Hessian is never rebuilt.
//!
//! It replaces the 1e-2-scaled boundary edge
//! ([`ViBaParams::boundary_imu_info_scale`]), which let the window's velocity
//! follow the finite difference of its visual positions and dropped all
//! inertial history older than the window.
//!
//! The elimination is a local 15×15 Cholesky, not
//! `kornia_3d::linalg::schur::schur_complement`: that one takes faer 0.24
//! matrices, and this crate builds on faer 0.22.

use faer::Mat;
use faer::prelude::Solve;
use kornia_algebra::{Mat15F64, SE3F64, SO3F64, Vec3F64, Vec15F64};
use kornia_factors::inertial::preintegration::{self, ImuFactor};
use thiserror::Error;

use super::online_calibration::CalibrationStamp;
use super::schur::{ViBaKeyframe, ViBaParams, accum_jt_omega_j, imu_information_matrix};

const DOF: usize = 15;

/// Row-major index of `(row, col)` in the prior's 15×15 information.
#[inline]
const fn idx15(row: usize, col: usize) -> usize {
    row * DOF + col
}

/// A prior moved further than this from its linearization point, in metres
/// or radians of the pose tangent, is dropped: its first-estimate Hessian no
/// longer describes the state.
const STALE_TRANSLATION_M: f64 = 0.5;
const STALE_ROTATION_RAD: f64 = 10.0 * std::f64::consts::PI / 180.0;
/// A gyro or accel bias moved further than this from the linearization
/// point is stale too: the local VI-BA's repropagation threshold, past which
/// the first-order bias correction the prior's Jacobians rest on fails.
/// Velocity is not checked: the IMU residual is linear in it.
const STALE_BIAS: f64 = 0.02;

/// What the VI-BA window puts between the frozen past and its oldest active
/// keyframe.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryPrior {
    /// The boundary IMU edge, its information scaled by
    /// [`ViBaParams::boundary_imu_info_scale`] (ORB-SLAM3).
    #[default]
    ScaledEdge,
    /// A [`MarginalPrior`] on the oldest active keyframe; the boundary edge
    /// enters only through it. Needs an IMU.
    Marginal(FrozenPoseSigma),
}

/// Standard deviation of the pose pseudo-prior a keyframe gets as it
/// freezes: how well the frozen pose is known.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct FrozenPoseSigma {
    /// Metres, on each translation axis.
    pub frozen_pose_sigma_m: f64,
    /// Radians, on each rotation axis.
    pub frozen_pose_sigma_rad: f64,
}

impl Default for FrozenPoseSigma {
    fn default() -> Self {
        Self {
            frozen_pose_sigma_m: 0.002,
            frozen_pose_sigma_rad: 0.001,
        }
    }
}

impl FrozenPoseSigma {
    /// Both sigmas finite and positive, and so their information `sigma^-2`:
    /// 1e-200 would overflow it, 1e200 make it 0.
    pub fn is_valid(&self) -> bool {
        [self.frozen_pose_sigma_m, self.frozen_pose_sigma_rad]
            .iter()
            .all(|&s| [s, s.powi(-2)].iter().all(|v| v.is_finite() && *v > 0.0))
    }
}

/// Why marginalizing a frozen keyframe produced no prior.
#[derive(Debug, Error, PartialEq)]
pub enum MarginalizationError {
    #[error("frozen pose sigma is not finite and positive")]
    InvalidSigma,
    #[error("frozen keyframe block is not positive definite")]
    NotPositiveDefinite,
    #[error("marginal prior is not finite")]
    NonFinite,
}

/// Quadratic prior `½ dᵀ H d + bᵀ d + c` on one keyframe's 15-DOF state, in
/// `d = x ⊖ lin_point`: pose `Log(T₀⁻¹ T)` of the world→camera pose (the
/// solver's right perturbation, `[ρ; ω]`), velocity (world, m/s) and biases
/// additive.
#[derive(Debug, Clone)]
pub struct MarginalPrior {
    /// `Frame::idx` of the keyframe it constrains.
    pub frame_idx: usize,
    /// Map world epoch the prior was built in.
    pub world_epoch: u64,
    pub lin_point: ViBaKeyframe,
    /// `H`, row-major 15×15.
    pub info: [f64; 225],
    /// `b`, the cost gradient at `lin_point`.
    pub rhs: [f64; 15],
    /// `c`: what the eliminated factors cost at their best, given `lin_point`,
    /// so the prior's least value is not negative and the solve's relative
    /// cost decrease is of the true total.
    pub constant: f64,
    /// The online calibration the eliminated factors were read under.
    pub calibration: CalibrationStamp,
}

impl MarginalPrior {
    /// `kf ⊖ lin_point`.
    pub fn tangent(&self, kf: &ViBaKeyframe) -> [f64; 15] {
        let delta = self.lin_point.pose.inverse().compose(&kf.pose);
        let (rho, omega) =
            SE3F64::new(SO3F64::from_matrix(&delta.rotation), delta.translation).log();
        let v = kf.velocity - self.lin_point.velocity;
        let bg = kf.bias.gyro - self.lin_point.bias.gyro;
        let ba = kf.bias.accel - self.lin_point.bias.accel;
        let mut d = [0.0; DOF];
        d[..6].copy_from_slice(&[rho.x, rho.y, rho.z, omega.x, omega.y, omega.z]);
        for (k, x) in [v, bg, ba].into_iter().enumerate() {
            d[6 + 3 * k..9 + 3 * k].copy_from_slice(&[x.x, x.y, x.z]);
        }
        d
    }

    /// `b + H d`.
    pub fn gradient(&self, d: &[f64; 15]) -> [f64; 15] {
        std::array::from_fn(|r| {
            self.rhs[r] + (0..DOF).map(|c| self.info[idx15(r, c)] * d[c]).sum::<f64>()
        })
    }

    /// `½ dᵀ H d + bᵀ d + c` at `kf`.
    pub fn cost(&self, kf: &ViBaKeyframe) -> f64 {
        self.constant + self.quadratic_cost(kf)
    }

    /// `½ dᵀ H d + bᵀ d` at `kf`: the part a solve minimizes. The constant
    /// sums every factor ever eliminated and has no gradient; in a solve's
    /// f32 cost it would swamp the step's decrease and its convergence test.
    pub fn quadratic_cost(&self, kf: &ViBaKeyframe) -> f64 {
        let d = self.tangent(kf);
        let g = self.gradient(&d);
        // ½ dᵀHd + bᵀd = ½ dᵀ(b + Hd) + ½ bᵀd.
        (0..DOF)
            .map(|r| 0.5 * d[r] * (g[r] + self.rhs[r]))
            .sum::<f64>()
    }

    /// Whether `kf` moved too far from the linearization point for the
    /// first-estimate Hessian to hold; a state that is not finite is stale.
    pub fn is_stale(&self, kf: &ViBaKeyframe) -> bool {
        let d = self.tangent(kf);
        let within = |s: &[f64], limit: f64| s.iter().map(|x| x * x).sum::<f64>().sqrt() <= limit;
        !(within(&d[0..3], STALE_TRANSLATION_M)
            && within(&d[3..6], STALE_ROTATION_RAD)
            && within(&d[9..12], STALE_BIAS)
            && within(&d[12..15], STALE_BIAS))
    }

    /// Whether every value of the prior, its linearization point included,
    /// is finite.
    pub fn is_finite(&self) -> bool {
        let lin = &self.lin_point;
        let vec3 = |v: &Vec3F64| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        self.info
            .iter()
            .chain(&self.rhs)
            .chain([&self.constant])
            .all(|v| v.is_finite())
            && vec3(&lin.pose.translation)
            && lin.pose.rotation.is_finite()
            && [lin.velocity, lin.bias.gyro, lin.bias.accel]
                .iter()
                .all(vec3)
    }
}

/// Adds `prior` on the free keyframe at system offset `base` to the reduced
/// system (`m_mat += JᵀHJ`, `m_vec −= Jᵀ(b + H d)`) and returns its
/// [`MarginalPrior::quadratic_cost`] at `kf`. Never robustified. Under the
/// solver's step `T · Exp(δ)` the pose tangent moves by `J_r⁻¹(d) δ`, so
/// `J = blkdiag(J_r⁻¹(d), I₉)`: a unit Jacobian was 9 % off at the stale
/// limit.
pub(super) fn accumulate_prior(
    m_mat: &mut Mat<f64>,
    m_vec: &mut [f64],
    base: usize,
    prior: &MarginalPrior,
    kf: &ViBaKeyframe,
) -> f64 {
    let d = prior.tangent(kf);
    let g = prior.gradient(&d);
    let jr_inv = SE3F64::right_jacobian_inverse(
        Vec3F64::new(d[0], d[1], d[2]),
        Vec3F64::new(d[3], d[4], d[5]),
    );
    let j = |r: usize, c: usize| match (r < 6, c < 6) {
        (true, true) => jr_inv[(r, c)],
        _ => f64::from(u8::from(r == c)),
    };
    // H J, then Jᵀ (H J) and Jᵀ g.
    let hj: [f64; DOF * DOF] = std::array::from_fn(|rc| {
        let (r, c) = (rc / DOF, rc % DOF);
        (0..DOF).map(|k| prior.info[idx15(r, k)] * j(k, c)).sum()
    });
    for r in 0..DOF {
        m_vec[base + r] -= (0..DOF).map(|k| j(k, r) * g[k]).sum::<f64>();
        for c in 0..DOF {
            m_mat[(base + r, base + c)] += (0..DOF).map(|k| j(k, r) * hj[k * DOF + c]).sum::<f64>();
        }
    }
    prior.quadratic_cost(kf)
}

/// The IMU edge `frozen → next` linearized at their states, with the
/// information and cost it enters the joint with.
struct EdgeLinearization {
    res: Vec15F64,
    j_frozen: Mat15F64,
    j_next: Mat15F64,
    omega: Mat15F64,
    cost: f64,
}

/// The prior on `next` left when `frozen` is eliminated from `prior` (on
/// `frozen`, `None` to start a chain), the IMU `edge` from `frozen` to `next`
/// and a pseudo-prior of `pseudo` on the frozen pose.
///
/// The edge enters at full information with the Huber weight the solve gave
/// it ([`ViBaParams::huber_imu_chi2`]). `solve_info_scale` is the scale of
/// the information that solve weighed it with: 1.0 for an edge between two
/// active keyframes, [`ViBaParams::boundary_imu_info_scale`] for the scaled
/// boundary edge. Everything is
/// linearized at the given states; the result's `lin_point` is `next`.
/// `frame_idx` and `world_epoch` are the caller's to stamp.
pub(super) fn marginalize_frozen(
    prior: Option<&MarginalPrior>,
    frozen: &ViBaKeyframe,
    next: &ViBaKeyframe,
    edge: &ImuFactor,
    params: &ViBaParams,
    pseudo: FrozenPoseSigma,
    solve_info_scale: f64,
) -> Result<MarginalPrior, MarginalizationError> {
    if !pseudo.is_valid() {
        return Err(MarginalizationError::InvalidSigma);
    }
    let (res, j_frozen, j_next) = preintegration::residual_and_jacobians(
        frozen.nav_state(),
        next.nav_state(),
        &edge.preintegrated,
        &params.gravity,
        params.imu_t_bc.as_ref(),
    );
    // The solve weights the edge's navigation block by its Huber weight, so
    // the prior does too: at full information an outlier edge would count
    // 1/hw times what the solve gave it. Huber is scale-covariant,
    // weight(s·chi2, c) = weight(chi2, c / s), so the knee `c / s` on full
    // information gives the weight the solve gave the edge on `s·Ω`. The
    // information stays full: the prior represents the frozen keyframe's
    // uncertainty itself, which the scale stood in for (ORB-SLAM3 also
    // marginalizes with the raw JᵀΩJ).
    let mut omega = imu_information_matrix(&edge.preintegrated, params.imu_weight);
    let knee = params.huber_imu_chi2 / solve_info_scale;
    let (hw, cost) = preintegration::weight_and_cost(&res, &omega, knee);
    let mut nav = omega.fixed_view_mut::<9, 9>(0, 0);
    nav *= hw;
    let edge = EdgeLinearization {
        res,
        j_frozen,
        j_next,
        omega,
        cost,
    };
    eliminate_frozen(prior, frozen, next, &edge, pseudo)
}

/// [`marginalize_frozen`] for an edge already linearized.
fn eliminate_frozen(
    prior: Option<&MarginalPrior>,
    frozen: &ViBaKeyframe,
    next: &ViBaKeyframe,
    edge: &EdgeLinearization,
    pseudo: FrozenPoseSigma,
) -> Result<MarginalPrior, MarginalizationError> {
    // The pose pseudo-prior is centred at the linearization point and adds
    // nothing to the joint's cost there.
    let mut joint_cost = edge.cost;

    // Joint over [frozen | next]; `m` is the negative gradient, as in the solver.
    let mut h = Mat::<f64>::zeros(2 * DOF, 2 * DOF);
    let mut m = vec![0.0; 2 * DOF];
    let blocks = [(0, &edge.j_frozen), (DOF, &edge.j_next)];
    for &(row, j_row) in &blocks {
        for &(col, j_col) in &blocks {
            accum_jt_omega_j(
                &mut h,
                &mut m,
                row,
                col,
                j_row,
                j_col,
                &edge.omega,
                &edge.res,
                row == col,
            );
        }
    }
    if let Some(prior) = prior {
        joint_cost += prior.constant + accumulate_prior(&mut h, &mut m, 0, prior, frozen);
    }
    for d in 0..3 {
        h[(d, d)] += pseudo.frozen_pose_sigma_m.powi(-2);
        h[(3 + d, 3 + d)] += pseudo.frozen_pose_sigma_rad.powi(-2);
    }

    // H' = H₂₂ − H₂₁ H₁₁⁻¹ H₁₂,  m' = m₂ − H₂₁ H₁₁⁻¹ m₁.
    let h11 = Mat::<f64>::from_fn(DOF, DOF, |r, c| h[(r, c)]);
    let chol = h11
        .llt(faer::Side::Lower)
        .map_err(|_| MarginalizationError::NotPositiveDefinite)?;
    let rhs = Mat::<f64>::from_fn(DOF, DOF + 1, |r, c| match c {
        DOF => m[r],
        _ => h[(r, DOF + c)],
    });
    let x = chol.solve(&rhs);
    let schur = |r: usize, c: usize| (0..DOF).map(|k| h[(DOF + r, k)] * x[(k, c)]).sum::<f64>();
    let mut info = [0.0; 225];
    for r in 0..DOF {
        for c in 0..DOF {
            info[idx15(r, c)] = h[(DOF + r, DOF + c)] - schur(r, c);
        }
    }
    for r in 0..DOF {
        for c in (r + 1)..DOF {
            let avg = 0.5 * (info[idx15(r, c)] + info[idx15(c, r)]);
            info[idx15(r, c)] = avg;
            info[idx15(c, r)] = avg;
        }
    }
    let rhs: [f64; 15] = std::array::from_fn(|r| -(m[DOF + r] - schur(r, DOF)));
    // Eliminating x₁ from `½ xᵀHx − mᵀx + c` leaves `c − ½ m₁ᵀ H₁₁⁻¹ m₁` at x₂ = 0.
    let constant = joint_cost - 0.5 * (0..DOF).map(|k| m[k] * x[(k, DOF)]).sum::<f64>();
    if !info
        .iter()
        .chain(&rhs)
        .chain([&constant])
        .all(|x| x.is_finite())
    {
        return Err(MarginalizationError::NonFinite);
    }
    Ok(MarginalPrior {
        frame_idx: 0,
        world_epoch: 0,
        lin_point: ViBaKeyframe {
            fixed: false,
            ..next.clone()
        },
        info,
        rhs,
        constant,
        calibration: CalibrationStamp::default(),
    })
}

#[cfg(test)]
#[path = "tests/marginalization.rs"]
mod tests;
