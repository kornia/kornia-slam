//! A sparse symmetric system of `dof × dof` blocks, one block row per free
//! pose, factored in f64 on one thread so that its result does not depend on
//! the caller's thread pool.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use faer::{Conj, Mat, Par, Side};
use kornia_algebra::Mat6F64;

use super::GraphError;

const PAR: Par = Par::Seq;

/// The block pattern of the lower triangle and its symbolic factorisation.
pub(super) struct Pattern {
    dof: usize,
    blocks: usize,
    /// Row blocks of each column block, ascending, the diagonal first.
    rows: Vec<Vec<usize>>,
    col_ptr: Vec<usize>,
    symbolic: SymbolicSparseColMat<usize>,
    cholesky: SymbolicCholesky<usize>,
}

impl Pattern {
    /// `pairs` are the coupled blocks, in any order, repeats allowed; each
    /// index is below `blocks`.
    pub(super) fn new(
        dof: usize,
        blocks: usize,
        pairs: impl Iterator<Item = (usize, usize)>,
    ) -> Result<Self, GraphError> {
        let mut rows: Vec<Vec<usize>> = (0..blocks).map(|block| vec![block]).collect();
        for (a, b) in pairs {
            rows[a.min(b)].push(a.max(b));
        }
        for column in &mut rows {
            column.sort_unstable();
            column.dedup();
        }
        let dim = blocks * dof;
        let mut col_ptr = Vec::with_capacity(dim + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for column in &rows {
            for local in 0..dof {
                for (position, &row) in column.iter().enumerate() {
                    let first = if position == 0 { local } else { 0 };
                    row_idx.extend((first..dof).map(|i| row * dof + i));
                }
                col_ptr.push(row_idx.len());
            }
        }
        let symbolic = SymbolicSparseColMat::new_checked(dim, dim, col_ptr.clone(), None, row_idx);
        let cholesky = factorize_symbolic_cholesky(
            symbolic.as_ref(),
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .map_err(|error| GraphError::LinearSolver(format!("{error:?}")))?;
        Ok(Self {
            dof,
            blocks,
            rows,
            col_ptr,
            symbolic,
            cholesky,
        })
    }

    pub(super) fn dim(&self) -> usize {
        self.blocks * self.dof
    }

    /// `(slot, row, column)` of every stored entry.
    fn entries(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let rows = self.symbolic.row_idx();
        (0..self.dim()).flat_map(move |col| {
            (self.col_ptr[col]..self.col_ptr[col + 1]).map(move |slot| (slot, rows[slot], col))
        })
    }

    fn matrix<'a>(&'a self, values: &'a [f64]) -> SparseColMatRef<'a, usize, f64> {
        SparseColMatRef::new(self.symbolic.as_ref(), values)
    }

    /// `None` when the matrix is not positive definite or not finite.
    pub(super) fn factor<'a>(
        &'a self,
        values: &[f64],
        factor: &'a mut Vec<f64>,
    ) -> Result<Option<LltRef<'a, usize, f64>>, GraphError> {
        if !values.iter().all(|value| value.is_finite()) {
            return Ok(None);
        }
        factor.clear();
        factor.resize(self.cholesky.len_val(), 0.0);
        let mut memory = buffer(
            self.cholesky
                .factorize_numeric_llt_scratch::<f64>(PAR, Default::default()),
        )?;
        Ok(self
            .cholesky
            .factorize_numeric_llt(
                factor,
                self.matrix(values),
                Side::Lower,
                Default::default(),
                PAR,
                MemStack::new(&mut memory),
                Default::default(),
            )
            .ok())
    }

    /// Solves in place; `false` when the result is not finite.
    pub(super) fn solve(
        &self,
        factor: &LltRef<'_, usize, f64>,
        rhs: &mut [f64],
    ) -> Result<bool, GraphError> {
        let mut memory = buffer(self.cholesky.solve_in_place_scratch::<f64>(1, PAR))?;
        let mut x = Mat::from_fn(rhs.len(), 1, |row, _| rhs[row]);
        factor.solve_in_place_with_conj(Conj::No, x.as_mut(), PAR, MemStack::new(&mut memory));
        for (row, value) in rhs.iter_mut().enumerate() {
            *value = x[(row, 0)];
        }
        Ok(rhs.iter().all(|value| value.is_finite()))
    }
}

fn buffer(size: StackReq) -> Result<MemBuffer, GraphError> {
    MemBuffer::try_new(size).map_err(|error| GraphError::LinearSolver(format!("{error:?}")))
}

/// The values of a symmetric matrix on a [`Pattern`], lower triangle.
pub(super) struct BlockMatrix<'a> {
    pattern: &'a Pattern,
    pub(super) values: Vec<f64>,
}

impl<'a> BlockMatrix<'a> {
    pub(super) fn zeros(pattern: &'a Pattern) -> Self {
        let nonzeros = pattern.col_ptr.last().copied().unwrap_or(0);
        Self {
            pattern,
            values: vec![0.0; nonzeros],
        }
    }

    /// Adds the leading `dof × dof` part of `block` at `(row, col)`, and by
    /// symmetry its transpose at `(col, row)`. A diagonal block is symmetric.
    /// The pair must be in the pattern.
    pub(super) fn add(&mut self, row: usize, col: usize, block: &Mat6F64) {
        let dof = self.pattern.dof;
        let (low, high) = (row.min(col), row.max(col));
        let Ok(position) = self.pattern.rows[low].binary_search(&high) else {
            debug_assert!(false, "block ({row}, {col}) is not in the pattern");
            return;
        };
        for j in 0..dof {
            let column = self.pattern.col_ptr[low * dof + j];
            for i in (if position == 0 { j } else { 0 })..dof {
                let slot = match position {
                    0 => column + i - j,
                    _ => column + (dof - j) + (position - 1) * dof + i,
                };
                self.values[slot] += if row >= col {
                    block[(i, j)]
                } else {
                    block[(j, i)]
                };
            }
        }
    }

    pub(super) fn diagonal(&self) -> Vec<f64> {
        (0..self.pattern.dim())
            .map(|col| self.values[self.pattern.col_ptr[col]])
            .collect()
    }

    /// The values with `extra` added on the diagonal.
    pub(super) fn damped(&self, extra: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut values = self.values.clone();
        for col in 0..self.pattern.dim() {
            values[self.pattern.col_ptr[col]] += extra(col);
        }
        values
    }

    /// Row and column `i` multiplied by `scale[i]`.
    pub(super) fn scale(&mut self, scale: &[f64]) {
        for (slot, row, col) in self.pattern.entries() {
            self.values[slot] *= scale[row] * scale[col];
        }
    }

    /// `xᵀ A x`.
    pub(super) fn quadratic(&self, x: &[f64]) -> f64 {
        self.pattern
            .entries()
            .map(|(slot, row, col)| {
                let term = self.values[slot] * x[row] * x[col];
                if row == col { term } else { 2.0 * term }
            })
            .sum()
    }
}
