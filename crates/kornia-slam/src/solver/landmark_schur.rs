//! The rows of one landmark gathered by pose block and eliminated into the
//! pose system by its 3×3 Schur complement (Basalt
//! `landmark_block_abs_dynamic.hpp`), and the Huber row weight.

use kornia_3d::ransac::{HuberKernel, RobustKernel};
use kornia_algebra::{SMatF64, SVecF64};

use super::dense_system::DenseSystem;

/// The rows of one landmark, gathered by pose block, and its elimination
/// into the pose system.
#[derive(Debug, Clone, Default)]
pub(crate) struct LandmarkBlock {
    /// Offsets of the pose blocks the rows touch.
    frames: Vec<usize>,
    /// `H_pp` blocks, `frames.len()²`, row-major.
    h_pp: Vec<SMatF64<6, 6>>,
    h_pl: Vec<SMatF64<6, 3>>,
    b_p: Vec<SVecF64<6>>,
    h_ll: SMatF64<3, 3>,
    b_l: SVecF64<3>,
    /// `H_ll⁻¹` once eliminated; `None` when the landmark is held fixed.
    h_ll_inv: Option<SMatF64<3, 3>>,
    rows: usize,
    /// Every row as added: target and host offsets, Jacobians, residual and
    /// weight, for the tests' factor ledger.
    #[cfg(test)]
    pub recorded: Vec<RecordedRow>,
}

#[cfg(test)]
pub(crate) type RecordedRow = (
    Option<usize>,
    Option<usize>,
    SMatF64<2, 6>,
    SMatF64<2, 3>,
    SVecF64<2>,
    f64,
);

impl LandmarkBlock {
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
        self.h_pp.clear();
        self.h_pl.clear();
        self.b_p.clear();
        self.h_ll = SMatF64::zeros();
        self.b_l = SVecF64::zeros();
        self.h_ll_inv = None;
        self.rows = 0;
        #[cfg(test)]
        self.recorded.clear();
    }

    #[cfg(test)]
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Starts the landmark's rows over the pose blocks at `offsets`
    /// (duplicates ignored); every row's poses must be among them.
    pub(crate) fn begin(&mut self, offsets: impl IntoIterator<Item = usize>) {
        self.clear();
        for offset in offsets {
            if !self.frames.contains(&offset) {
                self.frames.push(offset);
            }
        }
        let m = self.frames.len();
        self.h_pp.resize(m * m, SMatF64::zeros());
        self.h_pl.resize(m, SMatF64::zeros());
        self.b_p.resize(m, SVecF64::zeros());
    }

    fn slot(&self, offset: usize) -> Option<usize> {
        self.frames.iter().position(|&o| o == offset)
    }

    /// One 2-dof row `r + J_t δ_t − J_t δ_h + J_l δ_l` under weight `w`:
    /// `target` and `host` are the pose offsets, absent for a frame outside
    /// the order or for a row whose two poses are one variable.
    pub(crate) fn add_row(
        &mut self,
        target: Option<usize>,
        host: Option<usize>,
        d_pose: &SMatF64<2, 6>,
        d_landmark: &SMatF64<2, 3>,
        residual: &SVecF64<2>,
        weight: f64,
    ) {
        self.rows += 1;
        #[cfg(test)]
        self.recorded
            .push((target, host, *d_pose, *d_landmark, *residual, weight));
        let mut slots: [(usize, f64); 2] = [(0, 0.0); 2];
        let mut n = 0;
        for (offset, sign) in [(target, 1.0), (host, -1.0)] {
            if let Some(slot) = offset.and_then(|o| self.slot(o)) {
                slots[n] = (slot, sign);
                n += 1;
            }
        }
        let m = self.frames.len();
        let jtw = d_pose.transpose() * weight;
        let jtj = jtw * d_pose;
        let jtl = jtw * d_landmark;
        let jtr = jtw * residual;
        for &(a, sa) in &slots[..n] {
            for &(b, sb) in &slots[..n] {
                self.h_pp[a * m + b] += jtj * (sa * sb);
            }
            self.h_pl[a] += jtl * sa;
            self.b_p[a] += jtr * sa;
        }
        let ltw = d_landmark.transpose() * weight;
        self.h_ll += ltw * d_landmark;
        self.b_l += ltw * residual;
    }

    /// `H_ll⁻¹`, after a relative ridge of 1e-9 when `H_ll` is not
    /// positive definite; `None` when it still is not.
    fn landmark_inverse(&self) -> Option<SMatF64<3, 3>> {
        let ridge = 1e-9 * self.h_ll.diagonal().max();
        self.h_ll.cholesky().map(|c| c.inverse()).or_else(|| {
            (self.h_ll + SMatF64::<3, 3>::identity() * ridge)
                .cholesky()
                .map(|c| c.inverse())
        })
    }

    /// Eliminates the landmark into `system`; returns `½ b_lᵀ H_ll⁻¹ b_l`,
    /// its share of the model decrease, or `None` when the landmark is held
    /// fixed because [`Self::landmark_inverse`] fails: its pose rows then
    /// enter unreduced.
    pub(crate) fn eliminate_into(&mut self, system: &mut DenseSystem) -> Option<f64> {
        self.h_ll_inv = self.landmark_inverse();
        self.apply(system);
        self.h_ll_inv
            .map(|inv| 0.5 * self.b_l.dot(&(inv * self.b_l)))
    }

    /// As [`Self::eliminate_into`] for a marginalization, where a landmark
    /// that cannot be eliminated is dropped without contributing; returns
    /// whether it entered.
    pub(crate) fn eliminate_reduced_into(&mut self, system: &mut DenseSystem) -> bool {
        self.h_ll_inv = self.landmark_inverse();
        if self.h_ll_inv.is_some() {
            self.apply(system);
        }
        self.h_ll_inv.is_some()
    }

    fn apply(&self, system: &mut DenseSystem) {
        let m = self.frames.len();
        for a in 0..m {
            let g_a = self.h_ll_inv.map(|inv| self.h_pl[a] * inv);
            let mut b_a = self.b_p[a];
            if let Some(g_a) = g_a {
                b_a -= g_a * self.b_l;
            }
            system.add_gradient(self.frames[a], &b_a);
            for b in 0..m {
                let mut block = self.h_pp[a * m + b];
                if let Some(g_a) = g_a {
                    block -= g_a * self.h_pl[b].transpose();
                }
                system.add_block(self.frames[a], self.frames[b], &block);
            }
        }
    }

    /// `(H_pl H_ll⁻¹ b_l)[i]` at system index `i`: what elimination took
    /// from the gradient there.
    #[cfg(test)]
    pub(crate) fn schur_gradient(&self, i: usize) -> f64 {
        let Some(inv) = self.h_ll_inv else {
            return 0.0;
        };
        self.frames
            .iter()
            .enumerate()
            .filter(|(_, o)| (**o..**o + 6).contains(&i))
            .map(|(a, o)| (self.h_pl[a] * inv * self.b_l)[i - o])
            .sum()
    }

    /// `δ_l = −H_ll⁻¹ (b_l + H_lp δ_p)` for the pose step `inc`; zero when
    /// the landmark is fixed.
    pub(crate) fn back_substitute(&self, inc: &[f64]) -> SVecF64<3> {
        let Some(inv) = self.h_ll_inv else {
            return SVecF64::zeros();
        };
        let mut rhs = self.b_l;
        for (a, &offset) in self.frames.iter().enumerate() {
            let step = SVecF64::<6>::from_fn(|r, _| inc[offset + r]);
            rhs += self.h_pl[a].transpose() * step;
        }
        -(inv * rhs)
    }
}

/// `w = ρ'(s) / σ²` and `½ ρ(s)` of a pixel residual under Huber, `s` the
/// squared residual in units of `σ` and the knee `(huber_px / σ)²`.
pub(crate) fn huber(residual: &SVecF64<2>, sigma: f64, huber_px: f64) -> (f64, f64) {
    let s = residual.norm_squared() / (sigma * sigma);
    let knee = (huber_px / sigma).powi(2);
    (
        HuberKernel.weight(s, knee) / (sigma * sigma),
        0.5 * HuberKernel.rho(s, knee),
    )
}
