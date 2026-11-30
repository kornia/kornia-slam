use super::*;
use faer::prelude::Solve;
use kornia_3d::pose::Pose3d;
use kornia_sensors::imu::{ImuBias, ImuCalib, ImuMeasurement, PreintegratedImu};

const EDGE_S: f64 = 0.2;
const IMU_HZ: f64 = 200.0;

/// Deterministic uniform samples in [-1, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn vec3(&mut self, scale: f64) -> Vec3F64 {
        Vec3F64::new(self.next(), self.next(), self.next()) * scale
    }
}

fn se3_exp(xi: &[f64]) -> Pose3d {
    let rho = Vec3F64::new(xi[0], xi[1], xi[2]);
    let omega = Vec3F64::new(xi[3], xi[4], xi[5]);
    Pose3d::new(
        SO3F64::exp(omega).matrix(),
        SO3F64::left_jacobian(omega) * rho,
    )
}

/// The solver's step in f64: pose right-perturbed, the rest additive.
fn retract(kf: &ViBaKeyframe, d: &[f64]) -> ViBaKeyframe {
    let mut out = kf.clone();
    out.pose = kf.pose.compose(&se3_exp(&d[0..6]));
    out.velocity += Vec3F64::new(d[6], d[7], d[8]);
    out.bias.gyro += Vec3F64::new(d[9], d[10], d[11]);
    out.bias.accel += Vec3F64::new(d[12], d[13], d[14]);
    out
}

/// Noise densities large enough that the 90-DOF batch stays well
/// conditioned for a 1e-9 comparison.
fn calib() -> ImuCalib {
    ImuCalib {
        gyro_noise: 1e-2,
        accel_noise: 2e-2,
        gyro_bias_noise: 1e-3,
        accel_bias_noise: 1e-2,
    }
}

/// Camera at world position `p` with a small yaw, as `T_cw`.
fn pose_at(p: Vec3F64, yaw: f64) -> Pose3d {
    let r_wc = SO3F64::exp(Vec3F64::new(0.0, yaw, 0.0)).matrix();
    Pose3d::new(r_wc, p).inverse()
}

/// An edge of constant world acceleration `a` and yaw rate `w`,
/// starting at yaw `yaw0`, under `gravity`.
fn edge(k: usize, a: Vec3F64, yaw0: f64, w: f64, gravity: Vec3F64) -> ImuFactor {
    let mut pim = PreintegratedImu::new(ImuBias::default(), calib());
    let n = (EDGE_S * IMU_HZ).round() as usize;
    let dt = EDGE_S / n as f64;
    for s in 0..n {
        let r_bw = SO3F64::exp(Vec3F64::new(0.0, yaw0 + w * s as f64 * dt, 0.0)).inverse();
        let sample = ImuMeasurement {
            timestamp: 0.0,
            gyro: Vec3F64::new(0.0, w, 0.0),
            accel: r_bw * (a - gravity),
        };
        pim.integrate(&sample, dt);
    }
    ImuFactor::new(k, k + 1, pim)
}

/// Six keyframes of constant acceleration with a slow yaw, states
/// perturbed off truth, and the five IMU edges between them.
fn chain() -> (Vec<ViBaKeyframe>, Vec<ImuFactor>, ViBaParams) {
    let params = ViBaParams::default();
    let (a, v0, w) = (
        Vec3F64::new(0.3, 0.0, -0.2),
        Vec3F64::new(0.5, 0.0, 0.2),
        0.1,
    );
    let mut rng = Lcg(7);
    let keyframes = (0..6)
        .map(|k| {
            let t = k as f64 * EDGE_S;
            let truth = ViBaKeyframe {
                pose: pose_at(v0 * t + a * (0.5 * t * t), w * t),
                velocity: v0 + a * t,
                bias: ImuBias::default(),
                fixed: false,
            };
            let d: [f64; 15] =
                std::array::from_fn(|i| rng.next() * if i < 6 { 5e-3 } else { 2e-2 });
            retract(&truth, &d)
        })
        .collect();
    let edges = (0..5)
        .map(|k| edge(k, a, w * k as f64 * EDGE_S, w, params.gravity))
        .collect();
    (keyframes, edges, params)
}

/// Gauss-Newton step of the Huber-weighted edges `edges` and pose pseudo-priors on
/// every keyframe of `keyframes`, plus `prior` on the first; all at the
/// given states.
fn gn_step(
    keyframes: &[ViBaKeyframe],
    edges: &[ImuFactor],
    params: &ViBaParams,
    pseudo: FrozenPoseSigma,
    prior: Option<&MarginalPrior>,
) -> Vec<f64> {
    let n = keyframes.len() * DOF;
    let mut h = Mat::<f64>::zeros(n, n);
    let mut m = vec![0.0; n];
    for e in edges {
        let (res, ji, jj) = preintegration::residual_and_jacobians(
            keyframes[e.from_idx].nav_state(),
            keyframes[e.to_idx].nav_state(),
            &e.preintegrated,
            &params.gravity,
            None,
        );
        // Each edge weighted as the solve weights it.
        let mut omega = imu_information_matrix(&e.preintegrated, params.imu_weight);
        let (hw, _) = preintegration::weight_and_cost(&res, &omega, params.huber_imu_chi2);
        let mut nav = omega.fixed_view_mut::<9, 9>(0, 0);
        nav *= hw;
        let blocks = [(e.from_idx * DOF, &ji), (e.to_idx * DOF, &jj)];
        for &(row, j_row) in &blocks {
            for &(col, j_col) in &blocks {
                accum_jt_omega_j(
                    &mut h,
                    &mut m,
                    row,
                    col,
                    j_row,
                    j_col,
                    &omega,
                    &res,
                    row == col,
                );
            }
        }
    }
    for k in 0..keyframes.len() {
        for d in 0..3 {
            h[(k * DOF + d, k * DOF + d)] += pseudo.frozen_pose_sigma_m.powi(-2);
            h[(k * DOF + 3 + d, k * DOF + 3 + d)] += pseudo.frozen_pose_sigma_rad.powi(-2);
        }
    }
    if let Some(prior) = prior {
        accumulate_prior(&mut h, &mut m, 0, prior, &keyframes[0]);
    }
    let chol = h.llt(faer::Side::Lower).unwrap();
    let x = chol.solve(&Mat::<f64>::from_fn(n, 1, |r, _| m[r]));
    (0..n).map(|r| x[(r, 0)]).collect()
}

/// Eliminating keyframes 0-2 one at a time and solving the window 3-5
/// against the prior is the batch solve of all six, in the linear
/// (one Gauss-Newton step) sense: the window's velocity and bias steps
/// agree to 1e-9. The pose pseudo-priors stand in for vision; the
/// frozen ones are the same in both, so nothing is counted twice.
#[test]
fn sliding_prior_matches_the_batch_solve() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let batch = gn_step(&keyframes, &edges, &params, pseudo, None);

    let mut prior = None;
    for k in 0..3 {
        prior = Some(
            marginalize_frozen(
                prior.as_ref(),
                &keyframes[k],
                &keyframes[k + 1],
                &edges[k],
                &params,
                pseudo,
                1.0,
            )
            .unwrap(),
        );
    }
    let window_edges: Vec<ImuFactor> = edges[3..]
        .iter()
        .map(|e| ImuFactor::new(e.from_idx - 3, e.to_idx - 3, e.preintegrated.clone()))
        .collect();
    let sliding = gn_step(
        &keyframes[3..],
        &window_edges,
        &params,
        pseudo,
        prior.as_ref(),
    );

    for k in 0..3 {
        for d in 0..DOF {
            let (b, s) = (batch[(3 + k) * DOF + d], sliding[k * DOF + d]);
            assert!(
                (b - s).abs() < 1e-9,
                "kf {} dof {d}: batch {b} sliding {s}",
                3 + k
            );
        }
    }
    let last_v = batch[5 * DOF + 6];
    assert!(last_v.abs() > 1e-3, "step too small to test: {last_v}");
}

/// The prior's cost at `lin_point ⊕ d` is `½ dᵀHd + bᵀd`, and `⊖` undoes
/// `⊕`, so the solver's retraction and the prior agree on the tangent.
#[test]
fn prior_cost_is_the_quadratic_in_the_retracted_tangent() {
    let mut rng = Lcg(3);
    let a: Vec<f64> = (0..225).map(|_| rng.next()).collect();
    let mut info = [0.0; 225];
    for r in 0..DOF {
        for c in 0..DOF {
            info[idx15(r, c)] = (0..DOF).map(|k| a[k * DOF + r] * a[k * DOF + c]).sum();
        }
        info[idx15(r, r)] += 1.0;
    }
    let lin_point = ViBaKeyframe {
        pose: pose_at(rng.vec3(2.0), 0.7),
        velocity: rng.vec3(1.0),
        bias: ImuBias {
            gyro: rng.vec3(1e-2),
            accel: rng.vec3(1e-1),
        },
        fixed: false,
    };
    let prior = MarginalPrior {
        frame_idx: 4,
        world_epoch: 1,
        lin_point: lin_point.clone(),
        info,
        rhs: std::array::from_fn(|_| rng.next()),
        constant: 0.0,
        calibration: Default::default(),
    };
    for scale in [1e-3, 0.1, 0.4] {
        let d: [f64; 15] = std::array::from_fn(|_| rng.next() * scale);
        let kf = retract(&lin_point, &d);
        let back = prior.tangent(&kf);
        for i in 0..DOF {
            assert!((back[i] - d[i]).abs() < 1e-12, "{scale}: tangent {i}");
        }
        let quadratic: f64 = (0..DOF)
            .map(|r| {
                let hd: f64 = (0..DOF).map(|c| info[idx15(r, c)] * d[c]).sum();
                0.5 * d[r] * hd + prior.rhs[r] * d[r]
            })
            .sum();
        let cost = prior.cost(&kf);
        assert!(
            (cost - quadratic).abs() < 1e-12,
            "{scale}: {cost} vs {quadratic}"
        );
    }
    assert!(!prior.is_stale(&lin_point));
}

/// The prior is what is left of a sum of squares after eliminating the
/// frozen keyframe, so its least value is not negative. Dropping the
/// constant made its minimum `−½ bᵀH⁻¹b`, −15.6 here.
#[test]
fn a_marginal_prior_is_never_negative() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let mut prior = None;
    for k in 0..3 {
        prior = Some(
            marginalize_frozen(
                prior.as_ref(),
                &keyframes[k],
                &keyframes[k + 1],
                &edges[k],
                &params,
                pseudo,
                1.0,
            )
            .unwrap(),
        );
    }
    let prior = prior.unwrap();
    let h = Mat::<f64>::from_fn(DOF, DOF, |r, c| prior.info[idx15(r, c)]);
    let b = Mat::<f64>::from_fn(DOF, 1, |r, _| -prior.rhs[r]);
    let step = h.llt(faer::Side::Lower).unwrap().solve(&b);
    let d: Vec<f64> = (0..DOF).map(|r| step[(r, 0)]).collect();
    let least = prior.cost(&retract(&prior.lin_point, &d));
    assert!(least >= -1e-9, "least prior cost {least:.3e}");
}

/// The gradient `accumulate_prior` puts in the system is the derivative of
/// the prior's cost under the solver's step `T · Exp(δ)`, also 10° from the
/// linearization point, so it agrees with the cost the step is accepted
/// on. A unit Jacobian left it off by 0.8 % on ρ_x here (2.644 against
/// 2.665).
#[test]
fn the_prior_gradient_is_its_cost_derivative() {
    let mut rng = Lcg(5);
    let a: Vec<f64> = (0..225).map(|_| rng.next()).collect();
    let mut info = [0.0; 225];
    for r in 0..DOF {
        for c in 0..DOF {
            info[idx15(r, c)] = (0..DOF).map(|k| a[k * DOF + r] * a[k * DOF + c]).sum();
        }
        info[idx15(r, r)] += 1.0;
    }
    let lin_point = ViBaKeyframe {
        pose: pose_at(rng.vec3(2.0), 0.3),
        velocity: rng.vec3(1.0),
        bias: ImuBias::default(),
        fixed: false,
    };
    let prior = MarginalPrior {
        frame_idx: 0,
        world_epoch: 0,
        lin_point: lin_point.clone(),
        info,
        rhs: std::array::from_fn(|_| rng.next()),
        constant: 0.0,
        calibration: Default::default(),
    };
    let mut d = [0.0; DOF];
    d[..6].copy_from_slice(&[0.3, -0.2, 0.1, 0.1, -0.12, 0.06]);
    let kf = retract(&lin_point, &d);
    let mut m_mat = Mat::<f64>::zeros(DOF, DOF);
    let mut m_vec = vec![0.0; DOF];
    accumulate_prior(&mut m_mat, &mut m_vec, 0, &prior, &kf);
    let h = 1e-6;
    for i in 0..DOF {
        let at = |h: f64| {
            let mut step = [0.0; DOF];
            step[i] = h;
            prior.cost(&retract(&kf, &step))
        };
        let numeric = (at(h) - at(-h)) / (2.0 * h);
        assert!(
            (-m_vec[i] - numeric).abs() <= 1e-5 * numeric.abs().max(1.0),
            "dof {i}: system {:.6e}, cost derivative {numeric:.6e}",
            -m_vec[i]
        );
    }
}

/// A pseudo-prior sigma that is not finite and positive, or whose
/// information `sigma^-2` is not (1e-200 overflows it, 1e200 makes it 0), is
/// refused before anything is built.
#[test]
fn an_invalid_frozen_pose_sigma_is_refused() {
    let (keyframes, edges, params) = chain();
    assert!(FrozenPoseSigma::default().is_valid());
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-200, 1e200] {
        let pseudo = FrozenPoseSigma {
            frozen_pose_sigma_m: sigma,
            ..FrozenPoseSigma::default()
        };
        assert!(!pseudo.is_valid(), "{sigma}");
        assert_eq!(
            marginalize_frozen(
                None,
                &keyframes[0],
                &keyframes[1],
                &edges[0],
                &params,
                pseudo,
                1.0,
            )
            .unwrap_err(),
            MarginalizationError::InvalidSigma
        );
    }
}

/// `edge` from `frozen` to `next` linearized at full information, its cost
/// quadratic: the joint before any Huber weight.
fn full_information(
    frozen: &ViBaKeyframe,
    next: &ViBaKeyframe,
    edge: &ImuFactor,
    params: &ViBaParams,
) -> EdgeLinearization {
    let (res, j_frozen, j_next) = preintegration::residual_and_jacobians(
        frozen.nav_state(),
        next.nav_state(),
        &edge.preintegrated,
        &params.gravity,
        params.imu_t_bc.as_ref(),
    );
    let omega = imu_information_matrix(&edge.preintegrated, params.imu_weight);
    let cost = 0.5 * res.dot(&(omega * res));
    EdgeLinearization {
        res,
        j_frozen,
        j_next,
        omega,
        cost,
    }
}

/// The navigation chi² the solve's Huber weight reads.
fn nav_chi2(edge: &EdgeLinearization) -> f64 {
    let nav = edge.res.fixed_rows::<9>(0);
    nav.dot(&(edge.omega.fixed_view::<9, 9>(0, 0) * nav))
}

/// The solve scales an outlier edge's navigation information by its Huber
/// weight, so the prior it leaves must too: at chi²_nav = 4 · threshold
/// (`hw = 0.5`) the prior is the elimination of the joint whose navigation
/// block is halved. At full information it counted the edge twice as much.
#[test]
fn an_outlier_boundary_edge_enters_the_prior_downweighted() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let (frozen, next) = (&keyframes[0], &keyframes[1]);
    let mut halved = full_information(frozen, next, &edges[0], &params);
    let chi2 = nav_chi2(&halved);
    assert!(chi2 > 1.0, "edge too clean to test: chi2 {chi2}");
    let params = ViBaParams {
        huber_imu_chi2: chi2 / 4.0,
        ..params
    };
    let got = marginalize_frozen(None, frozen, next, &edges[0], &params, pseudo, 1.0).unwrap();
    let mut nav = halved.omega.fixed_view_mut::<9, 9>(0, 0);
    nav *= 0.5;
    let expected = eliminate_frozen(None, frozen, next, &halved, pseudo).unwrap();
    let scale = expected.info.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for r in 0..DOF {
        for c in 0..DOF {
            let (g, e) = (got.info[idx15(r, c)], expected.info[idx15(r, c)]);
            assert!((g - e).abs() <= 1e-9 * scale, "H[{r},{c}]: {g} vs {e}");
        }
        let (g, e) = (got.rhs[r], expected.rhs[r]);
        assert!((g - e).abs() <= 1e-9 * scale, "b[{r}]: {g} vs {e}");
    }
}

/// An inlier edge (`hw = 1`) gives the full-information prior bit for bit.
#[test]
fn an_inlier_boundary_edge_gives_the_same_prior_bits() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let (frozen, next) = (&keyframes[0], &keyframes[1]);
    let full = full_information(frozen, next, &edges[0], &params);
    let params = ViBaParams {
        huber_imu_chi2: 4.0 * nav_chi2(&full),
        ..params
    };
    let got = marginalize_frozen(None, frozen, next, &edges[0], &params, pseudo, 1.0).unwrap();
    let expected = eliminate_frozen(None, frozen, next, &full, pseudo).unwrap();
    assert_eq!(
        format!("{:?}", (got.info, got.rhs)),
        format!("{:?}", (expected.info, expected.rhs))
    );
    let tolerance = 1e-12 * expected.constant.abs().max(1.0);
    assert!((got.constant - expected.constant).abs() <= tolerance);
}

/// A prior at `lin_point` with unit information.
fn unit_prior(lin_point: ViBaKeyframe) -> MarginalPrior {
    let mut info = [0.0; 225];
    for r in 0..DOF {
        info[idx15(r, r)] = 1.0;
    }
    MarginalPrior {
        frame_idx: 0,
        world_epoch: 0,
        lin_point,
        info,
        rhs: [0.0; 15],
        constant: 0.0,
        calibration: Default::default(),
    }
}

/// A pose that is not finite is stale: every comparison with NaN is false,
/// so `norm > limit` alone kept it.
#[test]
fn a_non_finite_pose_is_stale() {
    let (keyframes, _, _) = chain();
    let prior = unit_prior(keyframes[0].clone());
    let mut kf = keyframes[0].clone();
    kf.pose.translation.x = f64::NAN;
    assert!(prior.is_stale(&kf));
    assert!(!prior.is_stale(&keyframes[0]));
}

/// A bias moved past the repropagation threshold (0.02) leaves the prior's
/// first-order bias Jacobians behind, as it does a preintegration's.
#[test]
fn a_bias_moved_past_the_repropagation_threshold_is_stale() {
    let (keyframes, _, _) = chain();
    let prior = unit_prior(keyframes[0].clone());
    for (gyro, accel, stale) in [(0.01, 0.0, false), (0.03, 0.0, true), (0.0, 0.03, true)] {
        let mut kf = keyframes[0].clone();
        kf.bias.gyro.x += gyro;
        kf.bias.accel.z += accel;
        assert_eq!(prior.is_stale(&kf), stale, "gyro {gyro} accel {accel}");
    }
}

/// The fallback's boundary edge was weighed by the solve on its scaled
/// information (`boundary_imu_info_scale` s), so its knee sat at
/// `chi2 / s`. At a chi² between the two knees the solve gave weight 1.0,
/// and the prior must too: the full-information, unweighted elimination.
#[test]
fn the_fallback_prior_weighs_the_boundary_edge_as_the_solve_did() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let (frozen, next) = (&keyframes[0], &keyframes[1]);
    let full = full_information(frozen, next, &edges[0], &params);
    let chi2 = nav_chi2(&full);
    let params = ViBaParams {
        huber_imu_chi2: chi2 / 4.0,
        ..params
    };
    let s = params.boundary_imu_info_scale;
    assert!(s * chi2 < params.huber_imu_chi2 && chi2 > params.huber_imu_chi2);
    // The weight the solve gives the scaled boundary edge at this state.
    let (solve_weight, _) =
        preintegration::weight_and_cost(&full.res, &(full.omega * s), params.huber_imu_chi2);
    assert_eq!(solve_weight, 1.0);
    let got = marginalize_frozen(None, frozen, next, &edges[0], &params, pseudo, s).unwrap();
    let expected = eliminate_frozen(None, frozen, next, &full, pseudo).unwrap();
    let scale = expected.info.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for r in 0..DOF {
        for c in 0..DOF {
            let (g, e) = (got.info[idx15(r, c)], expected.info[idx15(r, c)]);
            assert!((g - e).abs() <= 1e-9 * scale, "H[{r},{c}]: {g} vs {e}");
        }
        let (g, e) = (got.rhs[r], expected.rhs[r]);
        assert!((g - e).abs() <= 1e-9 * scale, "b[{r}]: {g} vs {e}");
    }
}

/// Without its constant a prior's cost is negative below its linearization
/// point. With H = I, b_v = 10 and nothing else, the first step (λ = 1)
/// takes the velocity 5 of the 10 m/s to the minimizer and the cost from 0
/// to -37.5: a relative test that reads a non-positive cost as converged
/// stopped there.
#[test]
fn a_prior_solve_converges_through_a_negative_cost() {
    use crate::mapping::ba::schur::visual_inertial_bundle_adjust;
    use kornia_3d::camera::PinholeCamera;
    let (mut keyframes, edges, params) = chain();
    keyframes.truncate(2);
    keyframes[0].fixed = true;
    let mut prior = unit_prior(keyframes[1].clone());
    prior.rhs[6] = 10.0;
    prior.constant = 50.0;
    let v0 = keyframes[1].velocity.x;
    let params = ViBaParams {
        boundary: BoundaryPrior::Marginal(FrozenPoseSigma::default()),
        prior: Some(prior),
        ..params
    };
    let camera = PinholeCamera {
        fx: 200.0,
        fy: 200.0,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
    let result = visual_inertial_bundle_adjust(
        &keyframes,
        &[],
        &[],
        &edges[..1],
        &[],
        &[],
        &camera,
        &params,
    )
    .unwrap();
    let v = result.keyframes[1].velocity.x;
    assert!(result.converged, "iterations {}", result.iterations);
    assert!((v - (v0 - 10.0)).abs() < 1e-2, "v - v0 = {}", v - v0);
}

/// The elimination `eliminate_frozen` ran inline before it called
/// `kornia_3d::linalg::schur::schur_complement`, kept as the reference
/// that call must reproduce bit for bit.
fn inline_elimination(
    prior: Option<&MarginalPrior>,
    frozen: &ViBaKeyframe,
    edge: &EdgeLinearization,
    pseudo: FrozenPoseSigma,
) -> ([f64; 225], [f64; 15], f64) {
    let mut joint_cost = edge.cost;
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
    let h11 = Mat::<f64>::from_fn(DOF, DOF, |r, c| h[(r, c)]);
    let chol = h11.llt(faer::Side::Lower).unwrap();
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
    let constant = joint_cost - 0.5 * (0..DOF).map(|k| m[k] * x[(k, DOF)]).sum::<f64>();
    (info, rhs, constant)
}

/// The prior is the inline elimination bit for bit, with and without an
/// incoming prior on the frozen keyframe.
#[test]
fn the_prior_is_the_inline_elimination_bit_for_bit() {
    let (keyframes, edges, params) = chain();
    let pseudo = FrozenPoseSigma::default();
    let first = full_information(&keyframes[0], &keyframes[1], &edges[0], &params);
    let incoming = eliminate_frozen(None, &keyframes[0], &keyframes[1], &first, pseudo).unwrap();
    let second = full_information(&keyframes[1], &keyframes[2], &edges[1], &params);
    for (prior, frozen, next, edge) in [
        (None, &keyframes[0], &keyframes[1], &first),
        (Some(&incoming), &keyframes[1], &keyframes[2], &second),
    ] {
        let got = eliminate_frozen(prior, frozen, next, edge, pseudo).unwrap();
        let (info, rhs, constant) = inline_elimination(prior, frozen, edge, pseudo);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.info), bits(&info));
        assert_eq!(bits(&got.rhs), bits(&rhs));
        assert_eq!(got.constant.to_bits(), constant.to_bits());
    }
}

/// An indefinite frozen block (a sign error upstream) is refused, not
/// eliminated through a pseudo-inverse.
#[test]
fn an_indefinite_frozen_block_is_refused() {
    let (keyframes, edges, params) = chain();
    let mut edge = full_information(&keyframes[0], &keyframes[1], &edges[0], &params);
    edge.omega = -edge.omega;
    let prior = eliminate_frozen(
        None,
        &keyframes[0],
        &keyframes[1],
        &edge,
        FrozenPoseSigma::default(),
    );
    assert!(matches!(
        prior,
        Err(MarginalizationError::NotPositiveDefinite)
    ));
}

/// A non-finite frozen block leaves no prior; it reports `NonFinite`.
#[test]
fn a_non_finite_frozen_block_is_non_finite() {
    let (keyframes, edges, params) = chain();
    let mut edge = full_information(&keyframes[0], &keyframes[1], &edges[0], &params);
    edge.omega[(6, 6)] = f64::NAN;
    let prior = eliminate_frozen(
        None,
        &keyframes[0],
        &keyframes[1],
        &edge,
        FrozenPoseSigma::default(),
    );
    assert!(matches!(prior, Err(MarginalizationError::NonFinite)));
}
