//! An edge's information on a manifold: what of it the solve can use, and how
//! many directions it fixes.

use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64};

use super::manifold::Basis;

/// Information below this share of the largest, metres and radians compared
/// apart, is rounding left by the sensor's own arithmetic: it fixes nothing.
pub(super) const RANK_TOLERANCE: f64 = 1e-12;

/// Asymmetry and negative eigenvalues up to this share are rounding.
const ROUNDING: f64 = 1e-9;

/// Why `information` is not a usable information matrix, `None` when it is.
pub(super) fn defect(information: &Mat6F64) -> Option<&'static str> {
    if !information.iter().all(|value| value.is_finite()) {
        return Some("it is not finite");
    }
    if (0..6).any(|i| information[(i, i)] < 0.0) {
        return Some("it has a negative diagonal entry");
    }
    let scaled = scaled(information, &unit_scales(information, |index| index >= 3));
    // Positive semidefinite bounds every scaled entry by 1.
    if scaled.iter().any(|value| value.abs() > 1.0 + ROUNDING) {
        return Some("it is not positive semidefinite");
    }
    if (scaled - scaled.transpose()).abs().max() > ROUNDING {
        return Some("it is not symmetric");
    }
    if symmetric(&scaled).symmetric_eigenvalues().min() < -ROUNDING {
        return Some("it is not positive semidefinite");
    }
    None
}

/// Rows `W` with `|W r|² = rᵀ I r` for a residual `r` the manifold can change.
#[derive(Debug, Clone, Copy)]
pub(super) struct Whitening {
    /// `rank` rows; the others are zero.
    pub(super) rows: Mat6F64,
    /// Directions of the manifold the edge fixes.
    pub(super) rank: usize,
}

impl Whitening {
    /// `information` on the directions of `basis`, at a pose with `rotation`.
    ///
    /// No solve can change an error in a held direction. As far as the edge
    /// tells it apart from a move in the free ones, it is marginalised out: it
    /// must neither pull on the pose nor count against the edge in its robust
    /// kernel. Where the edge cannot tell the two apart, as a 2D lidar on a
    /// slope its height from the way ahead, the pose is taken to be right.
    /// This holds to first order in the held errors. A held shift `h` and a held
    /// tilt `θ` in one edge still act as a shift of `h tan(θ/2)` in a free
    /// direction: 0.5 mm for 3 cm and 2 degrees.
    /// A pose keeps its tilt on the manifold, so the result holds for the whole
    /// solve.
    pub(super) fn new(information: &Mat6F64, basis: &Basis, rotation: &Mat3F64) -> Self {
        let body = basis.in_body(rotation, Vec3F64::ZERO);
        let on_basis = symmetric(&(body.transpose() * information * body));
        let scales = unit_scales(&on_basis, |col| basis.is_turn(col));
        let whole = scaled(&on_basis, &scales);
        let is_free = |index: usize| index < basis.dof;
        let part = |free_row: bool, free_col: bool| {
            Mat6F64::from_fn(|i, j| {
                if is_free(i) == free_row && is_free(j) == free_col {
                    whole[(i, j)]
                } else {
                    0.0
                }
            })
        };
        let (free, coupling, held) = (part(true, true), part(true, false), part(false, false));
        // Of the held directions, what is left once the free ones give way.
        let apart = held - coupling.transpose() * on_range(&free, f64::recip) * coupling;
        let apart = on_range(&symmetric(&apart), |_| 1.0);
        let seen = whole * apart;
        let marginal =
            whole - seen * on_range(&symmetric(&(apart * seen)), f64::recip) * seen.transpose();
        let eigen = symmetric(&marginal).symmetric_eigen();
        let mut rows = Mat6F64::zeros();
        let mut rank = 0;
        for (index, &value) in eigen.eigenvalues.iter().enumerate() {
            if value <= RANK_TOLERANCE {
                continue;
            }
            let mut row = eigen.eigenvectors.column(index).transpose() * value.sqrt();
            for (entry, scale) in row.iter_mut().zip(scales) {
                *entry *= scale;
            }
            rows.set_row(rank, &(row * body.transpose()));
            rank += 1;
        }
        Self { rows, rank }
    }
}

/// Whether information over the free directions of `basis` fixes all of them.
pub(super) fn is_full_rank(information: &Mat6F64, basis: &Basis) -> bool {
    let free = leading(information, basis.dof);
    let scales = unit_scales(&free, |col| basis.is_turn(col));
    let eigenvalues = scaled(&free, &scales).symmetric_eigenvalues();
    let fixed = eigenvalues.iter().filter(|&&value| value > RANK_TOLERANCE);
    fixed.count() == basis.dof
}

/// `m` with every row and column from `dof` on set to zero.
pub(super) fn leading(m: &Mat6F64, dof: usize) -> Mat6F64 {
    Mat6F64::from_fn(|i, j| if i < dof && j < dof { m[(i, j)] } else { 0.0 })
}

/// Square roots of the largest translation and rotation information, each at
/// its own indices, so that scaled entries compare across units. Neither falls
/// below `RANK_TOLERANCE` of the other (per metre and radian): a unit holding
/// only rounding stays small.
pub(super) fn unit_scales(information: &Mat6F64, is_turn: impl Fn(usize) -> bool) -> [f64; 6] {
    let largest = |turn: bool| {
        (0..6)
            .filter(|&index| is_turn(index) == turn)
            .map(|index| information[(index, index)])
            .fold(0.0, f64::max)
            .sqrt()
    };
    let (metres, radians) = (largest(false), largest(true));
    let floor = RANK_TOLERANCE.sqrt() * metres.max(radians);
    std::array::from_fn(|index| {
        let scale = if is_turn(index) { radians } else { metres }.max(floor);
        if scale > 0.0 { scale } else { 1.0 }
    })
}

pub(super) fn scaled(m: &Mat6F64, scales: &[f64; 6]) -> Mat6F64 {
    Mat6F64::from_fn(|i, j| m[(i, j)] / scales[i] / scales[j])
}

pub(super) fn symmetric(m: &Mat6F64) -> Mat6F64 {
    (m + m.transpose()) * 0.5
}

/// Semidefinite `m` with `value` of each eigenvalue in its place, and zero for
/// those that are rounding.
pub(super) fn on_range(m: &Mat6F64, value: impl Fn(f64) -> f64) -> Mat6F64 {
    let eigen = m.symmetric_eigen();
    let mut out = Mat6F64::zeros();
    for (index, &eigenvalue) in eigen.eigenvalues.iter().enumerate() {
        if eigenvalue > RANK_TOLERANCE {
            let vector = eigen.eigenvectors.column(index);
            out += vector * vector.transpose() * value(eigenvalue);
        }
    }
    out
}
