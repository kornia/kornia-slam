//! A dense information-form system `½ xᵀHx + bᵀx` assembled block by block.

use faer::Mat;
use kornia_algebra::{SMatF64, SVecF64};

/// A dense information-form system `½ xᵀHx + bᵀx`, `b` the cost gradient.
#[derive(Debug, Clone)]
pub(crate) struct DenseSystem {
    pub h: Mat<f64>,
    pub b: Vec<f64>,
}

impl Default for DenseSystem {
    fn default() -> Self {
        Self {
            h: Mat::zeros(0, 0),
            b: Vec::new(),
        }
    }
}

impl DenseSystem {
    /// Zeroes the system and sizes it to `dim`, reusing its buffers when
    /// they fit.
    pub(crate) fn reset(&mut self, dim: usize) {
        if self.h.nrows() != dim {
            self.h = Mat::zeros(dim, dim);
        } else {
            self.h.fill(0.0);
        }
        self.b.clear();
        self.b.resize(dim, 0.0);
    }

    /// Makes `self` a copy of `other`, reusing its buffers when they fit.
    pub(crate) fn copy_from(&mut self, other: &DenseSystem) {
        if self.h.nrows() == other.h.nrows() {
            self.h.copy_from(&other.h);
        } else {
            self.h = other.h.clone();
        }
        self.b.clone_from(&other.b);
    }

    pub(crate) fn dim(&self) -> usize {
        self.b.len()
    }

    /// `H[r.., c..] += block`.
    pub(crate) fn add_block<const R: usize, const C: usize>(
        &mut self,
        row: usize,
        col: usize,
        block: &SMatF64<R, C>,
    ) {
        for c in 0..C {
            for r in 0..R {
                self.h[(row + r, col + c)] += block[(r, c)];
            }
        }
    }

    pub(crate) fn add_gradient<const R: usize>(&mut self, row: usize, g: &SVecF64<R>) {
        for r in 0..R {
            self.b[row + r] += g[r];
        }
    }

    /// One factor `r + J_a δ_a + J_b δ_b` on the two variables at offsets
    /// `a` and `b` (either may be absent), under the information `omega`.
    pub(crate) fn add_pair<const N: usize, const DA: usize, const DB: usize>(
        &mut self,
        a: Option<(usize, &SMatF64<N, DA>)>,
        b: Option<(usize, &SMatF64<N, DB>)>,
        omega: &SMatF64<N, N>,
        residual: &SVecF64<N>,
    ) {
        let omega_r = omega * residual;
        if let Some((oa, ja)) = a {
            let ja_omega = ja.transpose() * omega;
            self.add_block(oa, oa, &(ja_omega * ja));
            self.add_gradient(oa, &(ja.transpose() * omega_r));
            if let Some((ob, jb)) = b {
                let cross = ja_omega * jb;
                self.add_block(oa, ob, &cross);
                self.add_block(ob, oa, &cross.transpose());
            }
        }
        if let Some((ob, jb)) = b {
            self.add_block(ob, ob, &(jb.transpose() * omega * jb));
            self.add_gradient(ob, &(jb.transpose() * omega_r));
        }
    }
}
