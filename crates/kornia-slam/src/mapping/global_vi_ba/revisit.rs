//! Revisit edges: relative-pose factors between keyframes far apart in time
//! that saw the same place, in the form of COLMAP's `RelativePosePriorCost`
//! (a diagonal covariance and a Cauchy loss) on body (IMU) poses `T_bw`.
//! They tie the yaw across a revisit, which the inertial and visual terms
//! leave free.

use std::collections::HashMap;

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::{CauchyKernel, RobustKernel};
use kornia_algebra::{Mat3F64, SMatF64, SO3F64, SVecF64, Vec3F64};

use super::problem::{Problem, State};
use super::{OfflineBaError, RevisitEdgeConfig, RevisitStats};
use crate::mapping::session::SessionDump;

/// A measured `T_ij = T_bw,i · T_bw,j⁻¹` between solve keyframes `i` and `j`.
#[derive(Debug, Clone, Copy)]
pub(super) struct RevisitEdge {
    pub(super) i: usize,
    pub(super) j: usize,
    i_from_j: Pose3d,
}

/// Whitened, kernel-weighted rows of one edge, `[rotation; translation]`,
/// and the Jacobians on the `[ρ ω]` columns of keyframes `i` and `j`.
pub(super) struct RevisitRows {
    pub(super) i: usize,
    pub(super) j: usize,
    pub(super) residual: SVecF64<6>,
    pub(super) j_i: SMatF64<6, 6>,
    pub(super) j_j: SMatF64<6, 6>,
}

/// The session's edges on solve keyframes: each names two distinct
/// keyframes of the solve by `kf_idx`.
pub(super) fn revisit_edges(
    problem: &Problem,
    session: &SessionDump,
) -> Result<Vec<RevisitEdge>, OfflineBaError> {
    let solve_index: HashMap<u64, usize> = problem
        .dump_index
        .iter()
        .enumerate()
        .map(|(k, &d)| (session.keyframes[d].kf_idx, k))
        .collect();
    let index = |kf_idx: u64| {
        solve_index
            .get(&kf_idx)
            .copied()
            .ok_or(OfflineBaError::IndexOutOfRange {
                keyframe: kf_idx,
                what: "revisit keyframe",
                index: kf_idx,
            })
    };
    session
        .revisit_edges
        .iter()
        .map(|edge| {
            let (i, j) = (index(edge.kf_i)?, index(edge.kf_j)?);
            if i == j {
                return Err(OfflineBaError::InvalidSession(
                    "revisit edge (one keyframe)",
                ));
            }
            Ok(RevisitEdge {
                i,
                j,
                i_from_j: edge.i_from_j.to_pose(),
            })
        })
        .collect()
}

/// The factor's weights: `1 / σ` per row and the Cauchy `c²`.
#[derive(Debug, Clone, Copy)]
pub(super) struct RevisitModel {
    inv_sigma: [f64; 6],
    c_sq: f64,
}

impl RevisitModel {
    pub(super) fn new(config: &RevisitEdgeConfig) -> Self {
        let r = 1.0 / config.sigma_rot_deg.to_radians();
        let t = 1.0 / config.sigma_trans_m;
        Self {
            inv_sigma: [r, r, r, t, t, t],
            c_sq: config.cauchy_scale * config.cauchy_scale,
        }
    }

    /// The unwhitened residual `[Log(R_E); t_E]` of `E = T_i T_j⁻¹ T_ij⁻¹`
    /// (COLMAP `RelativePosePriorCostFunctor`: rotation vector and plain
    /// translation of the composite, not the SE(3) log).
    fn residual(edge: &RevisitEdge, state: &State) -> (Vec3F64, Vec3F64) {
        let e = state.keyframes[edge.i]
            .pose_bw
            .compose(&state.keyframes[edge.j].pose_bw.inverse())
            .compose(&edge.i_from_j.inverse());
        (SO3F64::from_matrix(&e.rotation).log(), e.translation)
    }

    /// `s = |W r|²` of the edge.
    fn whitened_sq(&self, phi: Vec3F64, t: Vec3F64) -> f64 {
        let r = [phi.x, phi.y, phi.z, t.x, t.y, t.z];
        r.iter()
            .zip(&self.inv_sigma)
            .map(|(v, w)| (v * w) * (v * w))
            .sum()
    }

    /// `½ ρ(s)`, as Ceres' `CauchyLoss` on the whitened squared norm.
    pub(super) fn cost(&self, edges: &[RevisitEdge], state: &State) -> f64 {
        edges
            .iter()
            .map(|edge| {
                let (phi, t) = Self::residual(edge, state);
                0.5 * CauchyKernel.rho(self.whitened_sq(phi, t), self.c_sq)
            })
            .sum()
    }

    /// The edge's rows at `state`, scaled by `√w` of the Cauchy (Ceres'
    /// corrector for a kernel with `ρ'' < 0`). Right perturbation
    /// `T_bw · Exp([ρ; ω])`: `δR = R [ω]×`, `δt = R ρ` to first order;
    /// with `A = R_ij R_j`, `w = R_jᵀ (t_ji − t_j)` and `J = J_r⁻¹(φ)`:
    /// `∂φ/∂ω_i = J A`, `∂φ/∂ω_j = −J A`, `∂t/∂ρ_i = R_i`,
    /// `∂t/∂ρ_j = −R_i`, `∂t/∂ω_i = −R_i [w]×`, `∂t/∂ω_j = R_i [w]×`.
    pub(super) fn rows(&self, edge: &RevisitEdge, state: &State) -> RevisitRows {
        let (pose_i, pose_j) = (
            &state.keyframes[edge.i].pose_bw,
            &state.keyframes[edge.j].pose_bw,
        );
        let (phi, t) = Self::residual(edge, state);
        let r_i = pose_i.rotation;
        let a = edge.i_from_j.rotation * pose_j.rotation;
        let j_rot = SO3F64::right_jacobian(phi).inverse() * a;
        let t_ji = edge.i_from_j.inverse().translation;
        let w_hat = SO3F64::hat(pose_j.rotation.transpose() * (t_ji - pose_j.translation));
        let r_w = r_i * w_hat;
        let mut j_i = SMatF64::<6, 6>::zeros();
        let mut j_j = SMatF64::<6, 6>::zeros();
        put(&mut j_i, 0, 3, &j_rot, 1.0);
        put(&mut j_i, 3, 0, &r_i, 1.0);
        put(&mut j_i, 3, 3, &r_w, -1.0);
        put(&mut j_j, 0, 3, &j_rot, -1.0);
        put(&mut j_j, 3, 0, &r_i, -1.0);
        put(&mut j_j, 3, 3, &r_w, 1.0);
        let s = self.whitened_sq(phi, t);
        let sw = CauchyKernel.weight(s, self.c_sq).sqrt();
        let r = [phi.x, phi.y, phi.z, t.x, t.y, t.z];
        let mut residual = SVecF64::<6>::zeros();
        for row in 0..6 {
            let scale = sw * self.inv_sigma[row];
            residual[row] = scale * r[row];
            for col in 0..6 {
                j_i[(row, col)] *= scale;
                j_j[(row, col)] *= scale;
            }
        }
        RevisitRows {
            i: edge.i,
            j: edge.j,
            residual,
            j_i,
            j_j,
        }
    }

    /// Residual sizes over the edges at `state`, and how many the Cauchy
    /// weights below 1/2 (`s > c²`).
    pub(super) fn stats(&self, edges: &[RevisitEdge], state: &State) -> RevisitStats {
        let mut rot_deg = Vec::with_capacity(edges.len());
        let mut trans_m = Vec::with_capacity(edges.len());
        let mut downweighted = 0;
        for edge in edges {
            let (phi, t) = Self::residual(edge, state);
            rot_deg.push(phi.length().to_degrees());
            trans_m.push(t.length());
            if CauchyKernel.weight(self.whitened_sq(phi, t), self.c_sq) < 0.5 {
                downweighted += 1;
            }
        }
        RevisitStats {
            rot_deg_median: quantile(&mut rot_deg, 0.5),
            rot_deg_p90: quantile(&mut rot_deg, 0.9),
            trans_m_median: quantile(&mut trans_m, 0.5),
            trans_m_p90: quantile(&mut trans_m, 0.9),
            downweighted,
        }
    }
}

/// `sign · m` into the 3×3 block of `j` at `(row, col)`.
fn put(j: &mut SMatF64<6, 6>, row: usize, col: usize, m: &Mat3F64, sign: f64) {
    for c in 0..3 {
        let column = m.col(c).to_array();
        for (r, value) in column.into_iter().enumerate() {
            j[(row + r, col + c)] = sign * value;
        }
    }
}

/// The nearest-rank `q` quantile; NaN without values.
fn quantile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let rank = ((q * values.len() as f64).ceil() as usize).clamp(1, values.len());
    values[rank - 1]
}

#[cfg(test)]
mod tests {
    use kornia_sensors::imu::ImuBias;

    use super::*;
    use crate::mapping::ba::calibration_states::{Calibration, Layout};
    use crate::mapping::global_vi_ba::OfflineCalibrationConfig;
    use crate::mapping::global_vi_ba::problem::KeyframeState;

    fn pose(rv: [f64; 3], t: [f64; 3]) -> Pose3d {
        Pose3d::new(
            SO3F64::exp(Vec3F64::from_array(rv)).matrix(),
            Vec3F64::from_array(t),
        )
    }

    fn state(poses: &[Pose3d]) -> State {
        let layout = Layout::offline(&OfflineCalibrationConfig::default(), 1);
        State {
            keyframes: poses
                .iter()
                .map(|&pose_bw| KeyframeState {
                    pose_bw,
                    velocity: Vec3F64::ZERO,
                    bias: ImuBias::default(),
                })
                .collect(),
            landmarks: Vec::new(),
            calibration: Calibration::zero(&layout),
        }
    }

    /// Sigmas of 0.005 rad and 0.15 m and the given Cauchy scale.
    fn weighted(cauchy_scale: f64) -> RevisitModel {
        RevisitModel::new(&RevisitEdgeConfig {
            sigma_rot_deg: 0.005_f64.to_degrees(),
            sigma_trans_m: 0.15,
            cauchy_scale,
        })
    }

    fn case() -> (State, RevisitEdge) {
        let state = state(&[
            pose([0.1, -0.2, 0.3], [1.0, 2.0, 3.0]),
            pose([-0.3, 0.1, 0.2], [-1.0, 0.5, 2.0]),
        ]);
        let edge = RevisitEdge {
            i: 0,
            j: 1,
            i_from_j: pose([0.05, 0.1, -0.1], [0.3, -0.2, 0.1]),
        };
        (state, edge)
    }

    /// pycolmap 3.13 `RelativePosePriorCost(diag(σ²), T_ij)` evaluated at the
    /// same poses (`T_bw` as its `i_from_world`, `j_from_world`).
    #[test]
    fn residual_and_cost_match_pycolmap() {
        let (state, edge) = case();
        let golden = [
            74.96012214361967,
            -72.74051763239308,
            38.80750860944375,
            14.428776928672615,
            17.703607414176766,
            7.731769515350576,
        ];
        let rows = weighted(1e9).rows(&edge, &state);
        for (r, g) in rows.residual.iter().zip(golden) {
            assert!((r - g).abs() < 1e-9 * g.abs().max(1.0), "{r} vs {g}");
        }
        // Ceres' `CauchyLoss(1)` cost `½ ln(1 + s)` of the whitened norm.
        let cost = weighted(1.0).cost(&[edge], &state);
        assert!((cost - 4.736298973863168).abs() < 1e-12, "{cost}");
    }

    /// The analytic rows against central differences through the solve's
    /// own retraction, on both keyframes.
    #[test]
    fn jacobians_match_finite_differences() {
        let (state, edge) = case();
        let model = weighted(1e9);
        let rows = model.rows(&edge, &state);
        let eps = 1e-6;
        for (k, jac) in [(0, &rows.j_i), (1, &rows.j_j)] {
            for col in 0..6 {
                let at = |h: f64| {
                    let mut dx = vec![0.0; 2 * 15];
                    dx[k * 15 + col] = h;
                    model.rows(&edge, &state.retracted(&dx, &[], &[])).residual
                };
                let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
                for row in 0..6 {
                    let (a, n) = (jac[(row, col)], numeric[row]);
                    assert!(
                        (a - n).abs() < 1e-5 * n.abs().max(1.0),
                        "kf {k} ({row}, {col}): {a} vs {n}"
                    );
                }
            }
        }
    }

    /// The rows carry `√w` of the Cauchy: their squared norm is `w · s`, and
    /// an edge past the scale counts as downweighted.
    #[test]
    fn cauchy_scales_the_rows() {
        let (state, edge) = case();
        let full = weighted(1e9).rows(&edge, &state).residual.norm_squared();
        let model = weighted(1.0);
        let weighted = model.rows(&edge, &state).residual.norm_squared();
        let w = 1.0 / (1.0 + full);
        assert!((weighted - w * full).abs() < 1e-9 * weighted);
        assert_eq!(model.stats(&[edge], &state).downweighted, 1);
        let exact = RevisitEdge {
            i_from_j: state.keyframes[0]
                .pose_bw
                .compose(&state.keyframes[1].pose_bw.inverse()),
            ..edge
        };
        let stats = model.stats(&[exact], &state);
        assert_eq!(stats.downweighted, 0);
        assert!(stats.rot_deg_median < 1e-9 && stats.trans_m_median < 1e-9);
    }
}
