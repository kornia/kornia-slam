use super::*;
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

/// Gauss-Newton step of the edges `edges` and pose pseudo-priors on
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
        let omega = imu_information_matrix(&e.preintegrated, params.imu_weight);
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

/// A pseudo-prior sigma that is not finite and positive is refused before
/// anything is built.
#[test]
fn an_invalid_frozen_pose_sigma_is_refused() {
    let (keyframes, edges, params) = chain();
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let pseudo = FrozenPoseSigma {
            frozen_pose_sigma_m: sigma,
            ..FrozenPoseSigma::default()
        };
        assert_eq!(
            marginalize_frozen(
                None,
                &keyframes[0],
                &keyframes[1],
                &edges[0],
                &params,
                pseudo
            )
            .unwrap_err(),
            MarginalizationError::InvalidSigma
        );
    }
}
