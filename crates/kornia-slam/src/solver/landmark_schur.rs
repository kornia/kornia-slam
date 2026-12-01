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
    /// `H_ll⁻¹` once prepared; `None` when the landmark is held fixed.
    h_ll_inv: Option<SMatF64<3, 3>>,
    /// The (damped) inverse of the last elimination, which the step uses.
    h_ll_step: Option<SMatF64<3, 3>>,
    rows: usize,
    /// Every row as added: target and host offsets, Jacobians, residual and
    /// weight, for the tests' factor ledger.
    #[cfg(test)]
    pub recorded: Vec<RecordedRow>,
}

#[cfg(test)]
pub(crate) type RecordedRow = (
    Option<(usize, SMatF64<2, 6>)>,
    Option<(usize, SMatF64<2, 6>)>,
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
        self.h_ll_step = None;
        self.rows = 0;
        #[cfg(test)]
        self.recorded.clear();
    }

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

    /// One 2-dof row `r + J_t δ_t + J_h δ_h + J_l δ_l` under weight `w`:
    /// `target` and `host` are each pose's offset and Jacobian, absent for a
    /// frame outside the order or for a row whose two poses are one
    /// variable.
    pub(crate) fn add_row(
        &mut self,
        target: Option<(usize, &SMatF64<2, 6>)>,
        host: Option<(usize, &SMatF64<2, 6>)>,
        d_landmark: &SMatF64<2, 3>,
        residual: &SVecF64<2>,
        weight: f64,
    ) {
        self.rows += 1;
        #[cfg(test)]
        self.recorded.push((
            target.map(|(o, j)| (o, *j)),
            host.map(|(o, j)| (o, *j)),
            *d_landmark,
            *residual,
            weight,
        ));
        let mut slots = [(0, SMatF64::<2, 6>::zeros(), SMatF64::<6, 2>::zeros()); 2];
        let mut n = 0;
        for (offset, jacobian) in [target, host].into_iter().flatten() {
            if let Some(slot) = self.slot(offset) {
                slots[n] = (slot, *jacobian, jacobian.transpose() * weight);
                n += 1;
            }
        }
        let m = self.frames.len();
        for &(a, _, jtw) in &slots[..n] {
            for &(b, j_b, _) in &slots[..n] {
                self.h_pp[a * m + b] += jtw * j_b;
            }
            self.h_pl[a] += jtw * d_landmark;
            self.b_p[a] += jtw * residual;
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

    /// Inverts `H_ll` once its rows are in; returns `false` when the
    /// landmark is held fixed because [`Self::landmark_inverse`] fails: its
    /// pose rows then enter unreduced and it takes no step.
    pub(crate) fn prepare(&mut self) -> bool {
        self.h_ll_inv = self.landmark_inverse();
        self.h_ll_step = self.h_ll_inv;
        self.h_ll_inv.is_some()
    }

    /// Eliminates the landmark into `system` with `H_ll` damped as the
    /// poses are, `max(λ · diag, λ_min)` on its diagonal, so a landmark's
    /// step shrinks with λ like the poses' (at λ = λ_min = 0, undamped).
    /// Call [`Self::prepare`] first.
    pub(crate) fn eliminate_into(
        &mut self,
        system: &mut DenseSystem,
        lambda: f64,
        lambda_min: f64,
    ) {
        self.h_ll_step = self.h_ll_inv.map(|undamped| {
            if lambda == 0.0 && lambda_min == 0.0 {
                return undamped;
            }
            let mut damped = self.h_ll;
            for i in 0..3 {
                damped[(i, i)] += (lambda * self.h_ll[(i, i)]).max(lambda_min);
            }
            damped.cholesky().map_or(undamped, |c| c.inverse())
        });
        self.apply(system);
    }

    /// The undamped elimination for a marginalization, where a landmark
    /// that cannot be eliminated is dropped without contributing; returns
    /// whether it entered.
    pub(crate) fn eliminate_reduced_into(&mut self, system: &mut DenseSystem) -> bool {
        if self.prepare() {
            self.apply(system);
        }
        self.h_ll_inv.is_some()
    }

    fn apply(&self, system: &mut DenseSystem) {
        let m = self.frames.len();
        for a in 0..m {
            let g_a = self.h_ll_step.map(|inv| self.h_pl[a] * inv);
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

    /// The decrease `−gᵀδ − ½ δᵀHδ` this landmark's rows predict for the
    /// pose step `inc` and its own step `step`, with the undamped `H`.
    pub(crate) fn model_decrease(&self, inc: &[f64], step: &SVecF64<3>) -> f64 {
        let pose = |a: usize| SVecF64::<6>::from_fn(|r, _| inc[self.frames[a] + r]);
        let m = self.frames.len();
        let mut linear = self.b_l.dot(step);
        let mut quadratic = step.dot(&(self.h_ll * step));
        for a in 0..m {
            let pa = pose(a);
            linear += self.b_p[a].dot(&pa);
            quadratic += 2.0 * pa.dot(&(self.h_pl[a] * step));
            for b in 0..m {
                quadratic += pa.dot(&(self.h_pp[a * m + b] * pose(b)));
            }
        }
        -linear - 0.5 * quadratic
    }

    /// `(H_pl H_ll⁻¹ b_l)[i]` at system index `i`: what elimination took
    /// from the gradient there.
    #[cfg(test)]
    pub(crate) fn schur_gradient(&self, i: usize) -> f64 {
        let Some(inv) = self.h_ll_step else {
            return 0.0;
        };
        self.frames
            .iter()
            .enumerate()
            .filter(|(_, o)| (**o..**o + 6).contains(&i))
            .map(|(a, o)| (self.h_pl[a] * inv * self.b_l)[i - o])
            .sum()
    }

    /// `δ_l = −H_ll⁻¹ (b_l + H_lp δ_p)` for the pose step `inc`, with the
    /// last elimination's (damped) `H_ll`; zero when the landmark is fixed.
    pub(crate) fn back_substitute(&self, inc: &[f64]) -> SVecF64<3> {
        let Some(inv) = self.h_ll_step else {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A row whose host Jacobian is the target's negated sums bit for bit
    /// as the signed form `r + J δ_t − J δ_h`, which the visual rows used
    /// before host and target Jacobians could differ.
    #[test]
    fn a_negated_host_jacobian_sums_as_the_signed_form() {
        let d_pose = SMatF64::<2, 6>::from_fn(|r, c| ((r * 6 + c) as f64 * 0.37).sin() * 3.1);
        let d_landmark = SMatF64::<2, 3>::from_fn(|r, c| ((r * 3 + c) as f64 * 0.71).cos());
        let residual = SVecF64::<2>::new(0.43, -1.27);
        let weight = 0.83;
        let mut block = LandmarkBlock::default();
        block.begin([0, 6]);
        block.add_row(
            Some((6, &d_pose)),
            Some((0, &(-d_pose))),
            &d_landmark,
            &residual,
            weight,
        );

        let jtw = d_pose.transpose() * weight;
        let jtj = jtw * d_pose;
        let (target, host) = (1, 0);
        for (a, sa) in [(target, 1.0), (host, -1.0)] {
            for (b, sb) in [(target, 1.0), (host, -1.0)] {
                assert_eq!(block.h_pp[a * 2 + b], jtj * (sa * sb));
            }
            assert_eq!(block.h_pl[a], (jtw * d_landmark) * sa);
            assert_eq!(block.b_p[a], (jtw * residual) * sa);
        }
    }
}
