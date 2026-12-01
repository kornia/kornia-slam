//! Levenberg-Marquardt damping and step on a dense reduced system, after
//! Basalt (`sqrt_keypoint_vio.cpp:1207-1227, 1350-1396`).

use faer::Mat;
use kornia_3d::linalg::dense_llt::DenseLlt;

use super::dense_system::DenseSystem;

/// `λ · max(1/3, 1 − (2q − 1)³)`, at least `lambda_min`, after a step of
/// quality `q` is accepted (`:1350-1355`).
pub(crate) fn lambda_after_accept(lambda: f64, quality: f64, lambda_min: f64) -> f64 {
    (lambda * (1.0f64 / 3.0).max(1.0 - (2.0 * quality - 1.0).powi(3))).max(lambda_min)
}

/// `(λ · ν, 2ν)` after a reject (`:1382-1396`).
pub(crate) fn lambda_after_reject(lambda: f64, vee: f64) -> (f64, f64) {
    (lambda * vee, 2.0 * vee)
}

/// Damping `max(λ · diag(H), λ_min)` on the reduced system, undamped
/// landmarks (`:1212-1214`).
pub(crate) fn damp(h: &Mat<f64>, lambda: f64, lambda_min: f64, out: &mut Mat<f64>) {
    out.copy_from(h);
    for i in 0..h.nrows() {
        out[(i, i)] += (lambda * h[(i, i)]).max(lambda_min);
    }
}

/// Buffers of [`damped_step`], reused while the system keeps its size.
#[derive(Default)]
pub(crate) struct DampedScratch {
    damped: Option<Mat<f64>>,
    llt: Option<DenseLlt>,
}

/// The damped step `−H_d⁻¹ b` of `system` into `increment`, raising λ as on
/// a reject up to 3 times when the factor fails or the step is not finite
/// (`:1207-1227`); `false` when it never succeeds.
pub(crate) fn damped_step(
    system: &DenseSystem,
    scratch: &mut DampedScratch,
    increment: &mut Vec<f64>,
    lambda: &mut f64,
    vee: &mut f64,
    lambda_min: f64,
) -> bool {
    let n = system.dim();
    let damped = scratch.damped.get_or_insert_with(|| Mat::zeros(n, n));
    if damped.nrows() != n {
        *damped = Mat::zeros(n, n);
    }
    if scratch.llt.as_ref().is_none_or(|llt| llt.dim() != n) {
        scratch.llt = Some(DenseLlt::new(n, faer::Par::Seq));
    }
    let Some(llt) = scratch.llt.as_mut() else {
        return false;
    };
    for _ in 0..=3 {
        damp(&system.h, *lambda, lambda_min, damped);
        if llt.factor(damped).is_ok()
            && let Ok(x) = llt.solve_column(&system.b)
            && x.iter().all(|v| v.is_finite())
        {
            increment.clear();
            increment.extend(x.iter().map(|v| -v));
            return true;
        }
        (*lambda, *vee) = lambda_after_reject(*lambda, *vee);
    }
    false
}
