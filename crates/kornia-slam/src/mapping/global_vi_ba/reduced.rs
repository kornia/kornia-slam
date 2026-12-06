//! The reduced system of the offline solve. Landmarks are eliminated by the
//! Schur complement (ORB-SLAM3 marginalises them, `Optimizer.cc:606`); the
//! keyframe states form `M = A - B C⁻¹ Bᵀ`, a faer sparse lower triangle
//! whose block pattern and symbolic Cholesky are built once and whose values
//! are refilled in place each iteration. The dense calibration border is
//! solved by a second Schur complement on that factor, so the factor never
//! sees a dense row. Every factorisation and solve runs on `Par::Seq`.

// Fixed-size block loops read as the math they implement.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::ops::Range;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::matmul::matmul;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky,
    simplicial,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat, SymbolicSparseColMatRef};
use faer::{Accum, Conj, Mat, Par, Side};
use kornia_3d::linalg::dense_llt::DenseLlt;
use kornia_algebra::{Mat15F64, SMatF64, SVecF64, Vec3F64};

use super::gauge::{GaugeAnchor, GaugeRow};
use super::imu_edges::{ImuEdge, ImuLinearization};
use super::problem::{ObservationRows, Problem, State, too_large};
use super::revisit::RevisitRows;
use super::{MAX_SYSTEM_ENTRIES, OfflineBaError};
use crate::mapping::ba::calibration_states::{Layout, PriorRow};

/// DoF of a keyframe state `[ρ ω v b_g b_a]`, and of its pose part.
const STATE_DOF: usize = 15;
const POSE_DOF: usize = 6;
/// Absolute floor of a damped diagonal entry, as the online VI-BA's.
const MIN_DAMPING_FLOOR: f64 = 1e-6;
/// The offline solve never reads faer's global parallelism.
const PAR: Par = Par::Seq;

/// An off-diagonal block of one block column: a full 15×15 IMU block, or a
/// 6×6 pose block of two keyframes that share only landmarks. `prefix_*`
/// are the rows of the earlier blocks of the column in a pose column
/// (`< 6`), and in a column past the pose.
#[derive(Debug, Clone, Copy)]
struct OffBlock {
    row: usize,
    full: bool,
    prefix_pose: usize,
    prefix_rest: usize,
}

/// The fixed sparsity of `M`: per block column, the diagonal block's lower
/// triangle, then the blocks below it by block row.
pub(super) struct Pattern {
    col_ptr: Vec<usize>,
    columns: Vec<Vec<OffBlock>>,
    symbolic: SymbolicSparseColMat<usize>,
    cholesky: SymbolicCholesky<usize>,
    #[cfg(test)]
    counted_factor_nonzeros: usize,
}

/// Nonzeros of the lower triangle of a diagonal block.
const DIAGONAL_NNZ: usize = STATE_DOF * (STATE_DOF + 1) / 2;

/// Off-diagonal block positions, counted as they are inserted so that a
/// landmark every keyframe sees (quadratic in the keyframes) is refused
/// before its blocks are allocated.
struct Blocks {
    columns: Vec<BTreeMap<usize, bool>>,
    nnz: usize,
}

impl Blocks {
    fn new(keyframes: usize) -> Result<Self, OfflineBaError> {
        let nnz = keyframes.saturating_mul(DIAGONAL_NNZ);
        too_large("reduced-system nonzeros", nnz, MAX_SYSTEM_ENTRIES)?;
        Ok(Self {
            columns: vec![BTreeMap::new(); keyframes],
            nnz,
        })
    }

    /// Marks the block of keyframes `lo < hi`, full (IMU) or pose-only.
    fn insert(&mut self, lo: usize, hi: usize, full: bool) -> Result<(), OfflineBaError> {
        let Some(column) = self.columns.get_mut(lo) else {
            return Ok(());
        };
        let before = column.get(&hi).copied();
        let entries = |full: bool| {
            if full {
                STATE_DOF * STATE_DOF
            } else {
                POSE_DOF * POSE_DOF
            }
        };
        let added = match before {
            None => entries(full),
            Some(false) if full => entries(true) - entries(false),
            Some(_) => return Ok(()),
        };
        self.nnz = self.nnz.saturating_add(added);
        too_large("reduced-system nonzeros", self.nnz, MAX_SYSTEM_ENTRIES)?;
        column.insert(hi, full || before == Some(true));
        Ok(())
    }
}

impl Pattern {
    /// The pattern of `keyframes` states joined by `imu_pairs`, by the
    /// pose-only factors of `pose_pairs` and by the landmarks that
    /// `observers` lists (each one's keyframes, ascending).
    pub(super) fn new(
        keyframes: usize,
        imu_pairs: &[(usize, usize)],
        pose_pairs: &[(usize, usize)],
        observers: &[Vec<usize>],
    ) -> Result<Self, OfflineBaError> {
        // Every pair of a landmark's observers is visited below, even when its
        // block exists already: the nonzero cap bounds memory, this the time.
        let pairs = observers
            .iter()
            .map(|kfs| kfs.len() * kfs.len().saturating_sub(1) / 2)
            .fold(0usize, usize::saturating_add);
        too_large("landmark observer pairs", pairs, MAX_SYSTEM_ENTRIES)?;
        let mut blocks = Blocks::new(keyframes)?;
        for &(a, b) in imu_pairs {
            if a != b {
                blocks.insert(a.min(b), a.max(b), true)?;
            }
        }
        for &(a, b) in pose_pairs {
            if a != b {
                blocks.insert(a.min(b), a.max(b), false)?;
            }
        }
        for kfs in observers {
            for (i, &hi) in kfs.iter().enumerate() {
                for &lo in &kfs[..i] {
                    blocks.insert(lo, hi, false)?;
                }
            }
        }
        let columns = column_blocks(&blocks.columns);
        let (col_ptr, row_idx) = sparsity(&columns);
        let n = keyframes * STATE_DOF;
        // faer sizes the factor's symbolic structure by its nonzeros before
        // returning, so they are counted and capped first.
        let counted_factor_nonzeros = factor_nonzeros(&col_ptr, &row_idx, n)?;
        too_large(
            "factor nonzeros",
            counted_factor_nonzeros,
            MAX_SYSTEM_ENTRIES,
        )?;
        let symbolic = SymbolicSparseColMat::new_checked(n, n, col_ptr.clone(), None, row_idx);
        let cholesky = factorize_symbolic_cholesky(
            symbolic.as_ref(),
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .map_err(|e| OfflineBaError::CholeskyFailed(format!("{e:?}")))?;
        too_large("factor nonzeros", cholesky.len_val(), MAX_SYSTEM_ENTRIES)?;
        Ok(Self {
            col_ptr,
            columns,
            symbolic,
            cholesky,
            #[cfg(test)]
            counted_factor_nonzeros,
        })
    }

    pub(super) fn nnz(&self) -> usize {
        self.col_ptr.last().copied().unwrap_or(0)
    }

    pub(super) fn nnz_factor(&self) -> usize {
        self.cholesky.len_val()
    }

    #[cfg(test)]
    pub(super) fn counted_factor_nonzeros(&self) -> usize {
        self.counted_factor_nonzeros
    }

    /// Median count of later keyframes each keyframe shares a block with.
    pub(super) fn covisible_median(&self) -> usize {
        let mut counts: Vec<usize> = self.columns.iter().map(Vec::len).collect();
        counts.sort_unstable();
        counts.get(counts.len() / 2).copied().unwrap_or(0)
    }

    fn block(&self, row: usize, col: usize) -> Option<&OffBlock> {
        let column = self.columns.get(col)?;
        column
            .binary_search_by_key(&row, |b| b.row)
            .ok()
            .and_then(|at| column.get(at))
    }

    fn diagonal_slot(&self, k: usize, lr: usize, lc: usize) -> usize {
        self.col_ptr[k * STATE_DOF + lc] + (lr - lc)
    }

    fn off_slot(&self, col: usize, block: &OffBlock, lr: usize, lc: usize) -> usize {
        let prefix = if lc < POSE_DOF {
            block.prefix_pose
        } else {
            block.prefix_rest
        };
        self.col_ptr[col * STATE_DOF + lc] + (STATE_DOF - lc) + prefix + lr
    }

    /// Adds the symmetric `h` to keyframe `k`'s diagonal block, its leading
    /// `D×D` part when `D` is 6.
    fn add_diagonal<const D: usize>(&self, values: &mut [f64], k: usize, h: &SMatF64<D, D>) {
        for lc in 0..D {
            for lr in lc..D {
                values[self.diagonal_slot(k, lr, lc)] += h[(lr, lc)];
            }
        }
    }

    /// Adds `h = ∂²/∂x_row ∂x_col` (leading `D×D` part for `D` = 6) to the
    /// block of keyframes `row` and `col`.
    fn add_block<const D: usize>(
        &self,
        values: &mut [f64],
        row: usize,
        col: usize,
        h: &SMatF64<D, D>,
    ) {
        if row == col {
            self.add_diagonal(values, row, h);
            return;
        }
        if row < col {
            self.add_block(values, col, row, &h.transpose());
            return;
        }
        let Some(block) = self.block(row, col).copied() else {
            return;
        };
        if D > POSE_DOF && !block.full {
            return;
        }
        for lc in 0..D {
            for lr in 0..D {
                values[self.off_slot(col, &block, lr, lc)] += h[(lr, lc)];
            }
        }
    }
}

/// Nonzeros of the Cholesky factor of the lower-triangle pattern
/// `(col_ptr, row_idx)` under faer's AMD ordering, which
/// `factorize_symbolic_cholesky` also takes: the elimination tree's column
/// counts, in memory linear in the pattern.
fn factor_nonzeros(
    col_ptr: &[usize],
    row_idx: &[usize],
    n: usize,
) -> Result<usize, OfflineBaError> {
    let lower = SymbolicSparseColMatRef::new_checked(n, n, col_ptr, None, row_idx);
    let (mut perm, mut perm_inv) = (vec![0usize; n], vec![0usize; n]);
    let mut mem = buffer(amd::order_scratch::<usize>(n, row_idx.len()))?;
    amd::order(
        &mut perm,
        &mut perm_inv,
        lower,
        CholeskySymbolicParams::default().amd_params,
        MemStack::new(&mut mem),
    )
    .map_err(|e| failed(&format!("ordering: {e:?}")))?;
    let (upper_ptr, upper_idx) = permuted_upper(col_ptr, row_idx, &perm_inv);
    let upper = SymbolicSparseColMatRef::new_unsorted_checked(n, n, &upper_ptr, None, &upper_idx);
    let (mut etree, mut counts) = (vec![0isize; n], vec![0usize; n]);
    let mut mem = buffer(simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(
        n,
        upper_idx.len(),
    ))?;
    simplicial::prefactorize_symbolic_cholesky(
        &mut etree,
        &mut counts,
        upper,
        MemStack::new(&mut mem),
    );
    Ok(counts.iter().fold(0, |sum, &c| sum.saturating_add(c)))
}

/// The upper triangle of the symmetric pattern whose lower triangle is
/// `(col_ptr, row_idx)`, with entry `i` moved to `new_of[i]`.
fn permuted_upper(
    col_ptr: &[usize],
    row_idx: &[usize],
    new_of: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let entries = || {
        col_ptr
            .windows(2)
            .enumerate()
            .flat_map(move |(col, range)| {
                row_idx[range[0]..range[1]].iter().map(move |&row| {
                    let (a, b) = (new_of[row], new_of[col]);
                    (a.min(b), a.max(b))
                })
            })
    };
    let mut ptr = vec![0usize; new_of.len() + 1];
    for (_, col) in entries() {
        ptr[col + 1] += 1;
    }
    for c in 0..new_of.len() {
        ptr[c + 1] += ptr[c];
    }
    let mut next = ptr.clone();
    let mut idx = vec![0usize; row_idx.len()];
    for (row, col) in entries() {
        idx[next[col]] = row;
        next[col] += 1;
    }
    (ptr, idx)
}

/// Each block column's off-diagonal blocks with their row prefixes.
fn column_blocks(blocks: &[BTreeMap<usize, bool>]) -> Vec<Vec<OffBlock>> {
    blocks
        .iter()
        .map(|column| {
            let (mut prefix_pose, mut prefix_rest) = (0, 0);
            column
                .iter()
                .map(|(&row, &full)| {
                    let block = OffBlock {
                        row,
                        full,
                        prefix_pose,
                        prefix_rest,
                    };
                    prefix_pose += if full { STATE_DOF } else { POSE_DOF };
                    prefix_rest += if full { STATE_DOF } else { 0 };
                    block
                })
                .collect()
        })
        .collect()
}

/// Column pointers and row indices of the lower triangle `columns` describes.
fn sparsity(columns: &[Vec<OffBlock>]) -> (Vec<usize>, Vec<usize>) {
    let mut col_ptr = Vec::with_capacity(columns.len() * STATE_DOF + 1);
    let mut row_idx = Vec::new();
    col_ptr.push(0);
    for (b, column) in columns.iter().enumerate() {
        for lc in 0..STATE_DOF {
            row_idx.extend((lc..STATE_DOF).map(|lr| b * STATE_DOF + lr));
            for block in column {
                row_idx.extend((0..block_rows(block, lc)).map(|lr| block.row * STATE_DOF + lr));
            }
            col_ptr.push(row_idx.len());
        }
    }
    (col_ptr, row_idx)
}

/// Rows of `block` in local column `lc` of its block column.
fn block_rows(block: &OffBlock, lc: usize) -> usize {
    match (block.full, lc < POSE_DOF) {
        (true, _) => STATE_DOF,
        (false, true) => POSE_DOF,
        (false, false) => 0,
    }
}

/// Everything one landmark contributes, eliminated: its damped `C⁻¹`, its
/// gradient part `b_l = -J_lᵀ r`, and its couplings `W = Jᵀ J_l` to the
/// observing keyframes' poses and to calibration columns.
struct LandmarkBlock<'l> {
    c_inv: SMatF64<3, 3>,
    rhs: SVecF64<3>,
    /// The diagonal `λ` scales: `max(C_dd, floor)`.
    damping: [f64; 3],
    keyframes: &'l [(usize, SMatF64<6, 3>)],
    calibration: &'l [(usize, SVecF64<3>)],
}

/// One landmark linearized at an iteration's state, before damping: its
/// active observations' rows, in order, and the undamped `C`, `b_l` and
/// `W` they sum to. Every damping trial of the iteration reuses it.
pub(super) struct LinearizedLandmark {
    rows: Vec<(usize, ObservationRows)>,
    c: SMatF64<3, 3>,
    rhs: SVecF64<3>,
    keyframes: Vec<(usize, SMatF64<6, 3>)>,
    calibration: Vec<(usize, SVecF64<3>)>,
}

/// Every landmark of `problem` linearized at `state`; `None` for one
/// without an active observation.
pub(super) fn linearize_landmarks(
    problem: &Problem,
    state: &State,
    layout: &Layout,
    threads: usize,
) -> Vec<Option<LinearizedLandmark>> {
    let range = |landmarks: Range<usize>| -> Vec<Option<LinearizedLandmark>> {
        problem.by_landmark[landmarks]
            .iter()
            .map(|list| linearize_landmark(problem, state, layout, list))
            .collect()
    };
    in_chunks(problem.by_landmark.len(), threads, range)
        .into_iter()
        .flatten()
        .collect()
}

/// `f` over `len` items cut into `threads` contiguous ranges, one scoped
/// thread each, results in range order; on the calling thread when
/// `threads <= 1`. A panic in a thread is re-raised here.
fn in_chunks<T: Send>(len: usize, threads: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
    if threads <= 1 {
        return vec![f(0..len)];
    }
    let per = len.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let range = (t * per).min(len)..((t + 1) * per).min(len);
                scope.spawn(move || f(range))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

fn linearize_landmark(
    problem: &Problem,
    state: &State,
    layout: &Layout,
    list: &[usize],
) -> Option<LinearizedLandmark> {
    let mut c = SMatF64::<3, 3>::zeros();
    let mut rhs = SVecF64::<3>::zeros();
    let mut keyframes: Vec<(usize, SMatF64<6, 3>)> = Vec::new();
    let mut calibration: Vec<(usize, SVecF64<3>)> = Vec::new();
    let mut all_rows = Vec::new();
    for &o in list {
        if !problem.is_active(o) {
            continue;
        }
        let keyframe = problem.observations[o].keyframe;
        let rows = problem.linearize_observation(o, state, layout);
        let w = rows.j_pose.transpose() * rows.j_point;
        match keyframes.iter_mut().find(|(k, _)| *k == keyframe) {
            Some((_, acc)) => *acc += w,
            None => keyframes.push((keyframe, w)),
        }
        c += rows.j_point.transpose() * rows.j_point;
        rhs -= rows.j_point.transpose() * rows.residual;
        for (column, jc) in rows.calibration() {
            let wc = rows.j_point.transpose() * jc;
            match calibration.iter_mut().find(|(at, _)| *at == column) {
                Some((_, acc)) => *acc += wc,
                None => calibration.push((column, wc)),
            }
        }
        all_rows.push((keyframe, rows));
    }
    if keyframes.is_empty() {
        return None;
    }
    Some(LinearizedLandmark {
        rows: all_rows,
        c,
        rhs,
        keyframes,
        calibration,
    })
}

/// Inputs of one assembly that stay fixed over an iteration's damping trials.
pub(super) struct Linearization<'s> {
    pub(super) problem: &'s Problem<'s>,
    pub(super) state: &'s State,
    pub(super) layout: &'s Layout,
    pub(super) edges: &'s [ImuEdge],
    pub(super) imu: &'s [ImuLinearization],
    pub(super) gauge: &'s [GaugeAnchor],
    pub(super) priors: &'s [PriorRow],
    pub(super) revisit: &'s [RevisitRows],
    pub(super) landmarks: &'s [Option<LinearizedLandmark>],
    pub(super) landmark_damping_floor: f64,
    pub(super) fix_poses: bool,
    /// Threads for the landmark elimination and back-substitution.
    pub(super) threads: usize,
}

impl Linearization<'_> {
    /// The landmark's block at damping `lambda`; `on_rows` sees each active
    /// observation's rows. `None` when no active observation remains or its
    /// damped `C` does not invert, which holds the landmark fixed.
    fn landmark(
        &self,
        landmark: usize,
        lambda: f64,
        mut on_rows: impl FnMut(usize, &ObservationRows),
    ) -> Option<LandmarkBlock<'_>> {
        let linearized = self.landmarks.get(landmark)?.as_ref()?;
        for (keyframe, rows) in &linearized.rows {
            on_rows(*keyframe, rows);
        }
        let mut c = linearized.c;
        // visloc's landmark damping floor: a fraction of the largest diagonal entry.
        let largest = (0..3).map(|d| c[(d, d)]).fold(0.0, f64::max);
        let floor = (self.landmark_damping_floor * largest).max(MIN_DAMPING_FLOOR);
        let damping = [0, 1, 2].map(|d| c[(d, d)].max(floor));
        for (d, scale) in damping.iter().enumerate() {
            c[(d, d)] += lambda * scale;
        }
        let c_inv = c
            .try_inverse()
            .filter(|m| m.iter().all(|v| v.is_finite()))?;
        Some(LandmarkBlock {
            c_inv,
            rhs: linearized.rhs,
            damping,
            keyframes: &linearized.keyframes,
            calibration: &linearized.calibration,
        })
    }

    /// The reduced system at damping `lambda`.
    pub(super) fn assemble(&self, pattern: &Pattern, lambda: f64) -> System {
        let n = self.state.keyframes.len() * STATE_DOF;
        let nc = self.layout.len;
        let mut sys = System::zeros(pattern.nnz(), n, nc);
        // Diagonal of the Hessian before elimination: the damping scale.
        let mut direct = vec![0.0; n];
        let mut direct_border = vec![0.0; nc];

        for (edge, lin) in self.edges.iter().zip(self.imu) {
            sys.add_imu_edge(pattern, edge, lin, &mut direct, &mut direct_border);
        }
        for anchor in self.gauge {
            for (k, rows) in self.problem.gauge_rows(anchor, self.state) {
                sys.add_gauge(pattern, k, &rows, &mut direct);
            }
        }
        for row in self.priors {
            sys.add_prior(row, &mut direct_border);
        }
        for rows in self.revisit {
            sys.add_relative_pose(pattern, rows, &mut direct);
        }
        let landmarks = self.problem.by_landmark.len();
        if self.threads <= 1 {
            self.add_landmarks(
                pattern,
                lambda,
                0..landmarks,
                &mut sys,
                &mut direct,
                &mut direct_border,
            );
        } else {
            // Each thread eliminates its chunk into its own system; adding
            // them in chunk order keeps the result independent of timing.
            let partials = in_chunks(landmarks, self.threads, |range| {
                let mut part = System::zeros(pattern.nnz(), n, nc);
                let mut part_direct = vec![0.0; n];
                let mut part_border = vec![0.0; nc];
                self.add_landmarks(
                    pattern,
                    lambda,
                    range,
                    &mut part,
                    &mut part_direct,
                    &mut part_border,
                );
                (part, part_direct, part_border)
            });
            for (part, part_direct, part_border) in partials {
                sys.add(&part);
                add_into(&mut direct, &part_direct);
                add_into(&mut direct_border, &part_border);
            }
        }

        for (col, d) in direct.iter().enumerate() {
            sys.damping[col] = d.max(MIN_DAMPING_FLOOR);
            sys.values[pattern.col_ptr[col]] += lambda * sys.damping[col];
        }
        for (col, d) in direct_border.iter().enumerate() {
            sys.border_damping[col] = d.max(MIN_DAMPING_FLOOR);
            sys.border_diag[(col, col)] += lambda * sys.border_damping[col];
        }
        if self.fix_poses {
            sys.hold_poses(pattern);
        }
        sys
    }

    /// The direct terms and the elimination of `landmarks` into `sys`.
    fn add_landmarks(
        &self,
        pattern: &Pattern,
        lambda: f64,
        landmarks: Range<usize>,
        sys: &mut System,
        direct: &mut [f64],
        direct_border: &mut [f64],
    ) {
        for landmark in landmarks {
            let block = self.landmark(landmark, lambda, |k, rows| {
                sys.add_observation(pattern, k, rows, direct, direct_border);
            });
            if let Some(block) = block {
                sys.eliminate(pattern, &block);
            }
        }
    }

    /// Landmark steps from the keyframe and calibration steps, at the
    /// damping the system was assembled with, and the landmarks' part of
    /// [`System::model_decrease`]: `Σ δlᵀ (b_l + λ D_l δl)`.
    pub(super) fn landmark_steps(
        &self,
        lambda: f64,
        dx: &[f64],
        dc: &[f64],
    ) -> (Vec<Vec3F64>, f64) {
        let chunks = in_chunks(self.problem.by_landmark.len(), self.threads, |range| {
            self.landmark_steps_in(range, lambda, dx, dc)
        });
        let mut steps = Vec::with_capacity(self.problem.by_landmark.len());
        let mut model = 0.0;
        for (part, part_model) in chunks {
            steps.extend(part);
            model += part_model;
        }
        (steps, model)
    }

    fn landmark_steps_in(
        &self,
        landmarks: Range<usize>,
        lambda: f64,
        dx: &[f64],
        dc: &[f64],
    ) -> (Vec<Vec3F64>, f64) {
        let mut model = 0.0;
        let steps = landmarks
            .map(|landmark| {
                let Some(block) = self.landmark(landmark, lambda, |_, _| {}) else {
                    return Vec3F64::ZERO;
                };
                let mut rhs = block.rhs;
                for (k, w) in block.keyframes {
                    let start = k * STATE_DOF;
                    let d_pose = SVecF64::<6>::from_column_slice(&dx[start..start + POSE_DOF]);
                    rhs -= w.transpose() * d_pose;
                }
                for (column, wc) in block.calibration {
                    rhs -= wc * dc[*column];
                }
                let step = block.c_inv * rhs;
                for d in 0..3 {
                    model += step[d] * (block.rhs[d] + lambda * block.damping[d] * step[d]);
                }
                Vec3F64::new(step[0], step[1], step[2])
            })
            .collect();
        (steps, model)
    }
}

/// `[M E; Eᵀ D] [δx; δc] = [b; b_c]`, `b` the negative gradient.
pub(super) struct System {
    values: Vec<f64>,
    rhs: Vec<f64>,
    border: Mat<f64>,
    border_diag: Mat<f64>,
    border_rhs: Vec<f64>,
    /// `b` and the `λ` scales before elimination, for the model decrease.
    gradient: Vec<f64>,
    damping: Vec<f64>,
    border_gradient: Vec<f64>,
    border_damping: Vec<f64>,
}

fn add_into(acc: &mut [f64], part: &[f64]) {
    for (a, p) in acc.iter_mut().zip(part) {
        *a += p;
    }
}

impl System {
    fn zeros(nnz: usize, n: usize, nc: usize) -> Self {
        Self {
            values: vec![0.0; nnz],
            rhs: vec![0.0; n],
            gradient: vec![0.0; n],
            damping: vec![0.0; n],
            border: Mat::zeros(n, nc),
            border_diag: Mat::zeros(nc, nc),
            border_rhs: vec![0.0; nc],
            border_gradient: vec![0.0; nc],
            border_damping: vec![0.0; nc],
        }
    }

    /// Adds a partial system's sums (not its damping, set after).
    fn add(&mut self, part: &System) {
        add_into(&mut self.values, &part.values);
        add_into(&mut self.rhs, &part.rhs);
        add_into(&mut self.gradient, &part.gradient);
        add_into(&mut self.border_rhs, &part.border_rhs);
        add_into(&mut self.border_gradient, &part.border_gradient);
        self.border += &part.border;
        self.border_diag += &part.border_diag;
    }

    fn add_imu_edge(
        &mut self,
        pattern: &Pattern,
        edge: &ImuEdge,
        lin: &ImuLinearization,
        direct: &mut [f64],
        direct_border: &mut [f64],
    ) {
        let jt_o_from = lin.j_from.transpose() * lin.omega;
        let jt_o_to = lin.j_to.transpose() * lin.omega;
        let h_from: Mat15F64 = jt_o_from * lin.j_from;
        let h_to: Mat15F64 = jt_o_to * lin.j_to;
        pattern.add_diagonal(&mut self.values, edge.from, &h_from);
        pattern.add_diagonal(&mut self.values, edge.to, &h_to);
        pattern.add_block(
            &mut self.values,
            edge.to,
            edge.from,
            &(jt_o_to * lin.j_from),
        );
        let g_from = jt_o_from * lin.residual;
        let g_to = jt_o_to * lin.residual;
        for d in 0..STATE_DOF {
            self.add_gradient(edge.from * STATE_DOF + d, g_from[d]);
            self.add_gradient(edge.to * STATE_DOF + d, g_to[d]);
            direct[edge.from * STATE_DOF + d] += h_from[(d, d)];
            direct[edge.to * STATE_DOF + d] += h_to[(d, d)];
        }
        for (a, ja) in &lin.j_calibration {
            let o_ja = lin.omega * ja;
            let e_from = lin.j_from.transpose() * o_ja;
            let e_to = lin.j_to.transpose() * o_ja;
            for d in 0..STATE_DOF {
                self.border[(edge.from * STATE_DOF + d, *a)] += e_from[d];
                self.border[(edge.to * STATE_DOF + d, *a)] += e_to[d];
            }
            self.add_border_gradient(*a, o_ja.dot(&lin.residual));
            for (b, jb) in &lin.j_calibration {
                self.border_diag[(*a, *b)] += o_ja.dot(jb);
            }
            direct_border[*a] += o_ja.dot(ja);
        }
    }

    /// Adds `g` to the gradient at `index`: `rhs` and `gradient` hold its
    /// negative.
    fn add_gradient(&mut self, index: usize, g: f64) {
        self.rhs[index] -= g;
        self.gradient[index] -= g;
    }

    /// [`Self::add_gradient`] for calibration column `column`.
    fn add_border_gradient(&mut self, column: usize, g: f64) {
        self.border_rhs[column] -= g;
        self.border_gradient[column] -= g;
    }

    /// The gauge prior `rows` on keyframe `k`'s pose.
    fn add_gauge(&mut self, pattern: &Pattern, k: usize, rows: &[GaugeRow], direct: &mut [f64]) {
        let mut h = SMatF64::<6, 6>::zeros();
        for &(r, j) in rows {
            let j = SVecF64::<6>::from_column_slice(&j);
            h += j * j.transpose();
            for d in 0..POSE_DOF {
                self.add_gradient(k * STATE_DOF + d, j[d] * r);
                direct[k * STATE_DOF + d] += j[d] * j[d];
            }
        }
        pattern.add_diagonal(&mut self.values, k, &h);
    }

    /// A pose-only factor between keyframes `rows.i` and `rows.j`.
    fn add_relative_pose(&mut self, pattern: &Pattern, rows: &RevisitRows, direct: &mut [f64]) {
        let h_ii = rows.j_i.transpose() * rows.j_i;
        let h_jj = rows.j_j.transpose() * rows.j_j;
        pattern.add_diagonal(&mut self.values, rows.i, &h_ii);
        pattern.add_diagonal(&mut self.values, rows.j, &h_jj);
        pattern.add_block(
            &mut self.values,
            rows.i,
            rows.j,
            &(rows.j_i.transpose() * rows.j_j),
        );
        let g_i = rows.j_i.transpose() * rows.residual;
        let g_j = rows.j_j.transpose() * rows.residual;
        for d in 0..POSE_DOF {
            self.add_gradient(rows.i * STATE_DOF + d, g_i[d]);
            self.add_gradient(rows.j * STATE_DOF + d, g_j[d]);
            direct[rows.i * STATE_DOF + d] += h_ii[(d, d)];
            direct[rows.j * STATE_DOF + d] += h_jj[(d, d)];
        }
    }

    fn add_prior(&mut self, row: &PriorRow, direct_border: &mut [f64]) {
        for &(a, wa) in &row.terms {
            self.add_border_gradient(a, wa * row.residual);
            for &(b, wb) in &row.terms {
                self.border_diag[(a, b)] += wa * wb;
            }
            direct_border[a] += wa * wa;
        }
    }

    /// The direct (pre-elimination) terms of one observation of keyframe `k`.
    fn add_observation(
        &mut self,
        pattern: &Pattern,
        k: usize,
        rows: &ObservationRows,
        direct: &mut [f64],
        direct_border: &mut [f64],
    ) {
        let h = rows.j_pose.transpose() * rows.j_pose;
        pattern.add_diagonal(&mut self.values, k, &h);
        let g = rows.j_pose.transpose() * rows.residual;
        for d in 0..POSE_DOF {
            self.add_gradient(k * STATE_DOF + d, g[d]);
            direct[k * STATE_DOF + d] += h[(d, d)];
        }
        for (a, ja) in rows.calibration() {
            let e = rows.j_pose.transpose() * ja;
            for d in 0..POSE_DOF {
                self.border[(k * STATE_DOF + d, a)] += e[d];
            }
            self.add_border_gradient(a, ja.dot(&rows.residual));
            for (b, jb) in rows.calibration() {
                self.border_diag[(a, b)] += ja.dot(jb);
            }
            direct_border[a] += ja.dot(ja);
        }
    }

    /// Subtracts `W C⁻¹ Wᵀ` and `W C⁻¹ b_l` of an eliminated landmark.
    fn eliminate(&mut self, pattern: &Pattern, block: &LandmarkBlock) {
        for (a, (ka, wa)) in block.keyframes.iter().enumerate() {
            let wa_c = wa * block.c_inv;
            let g = wa_c * block.rhs;
            for d in 0..POSE_DOF {
                self.rhs[ka * STATE_DOF + d] -= g[d];
            }
            for (kb, wb) in &block.keyframes[..=a] {
                pattern.add_block(&mut self.values, *ka, *kb, &(-(wa_c * wb.transpose())));
            }
            for (column, wc) in block.calibration {
                let e = wa_c * wc;
                for d in 0..POSE_DOF {
                    self.border[(ka * STATE_DOF + d, *column)] -= e[d];
                }
            }
        }
        for (a, wa) in block.calibration {
            let v = block.c_inv * wa;
            self.border_rhs[*a] -= v.dot(&block.rhs);
            for (b, wb) in block.calibration {
                self.border_diag[(*a, *b)] -= v.dot(wb);
            }
        }
    }

    /// Every keyframe's `[ρ ω]` becomes an identity row and column of `M`,
    /// with no border coupling and a zero right-hand side: its step is
    /// exactly zero, and the landmark back-substitution then reads a zero
    /// pose step, which is the structure-only solve.
    fn hold_poses(&mut self, pattern: &Pattern) {
        let held = |index: usize| index % STATE_DOF < POSE_DOF;
        let rows = pattern.symbolic.row_idx();
        for col in 0..self.rhs.len() {
            for slot in pattern.col_ptr[col]..pattern.col_ptr[col + 1] {
                let row = rows[slot];
                if held(row) || held(col) {
                    self.values[slot] = if row == col { 1.0 } else { 0.0 };
                }
            }
            if held(col) {
                self.rhs[col] = 0.0;
                self.gradient[col] = 0.0;
                for c in 0..self.border.ncols() {
                    self.border[(col, c)] = 0.0;
                }
            }
        }
    }

    /// The keyframe and calibration part of the Gauss-Newton model's
    /// decrease `½ hᵀ(b + λ D h)` for the step `h` solved at `lambda`
    /// (Madsen, Nielsen and Tingleff, *Methods for Non-Linear Least
    /// Squares Problems*, eq. 3.14); the landmarks add theirs, then halve.
    pub(super) fn model_decrease(&self, lambda: f64, dx: &[f64], dc: &[f64]) -> f64 {
        let part = |h: &[f64], b: &[f64], d: &[f64]| -> f64 {
            (h.iter().zip(b).zip(d))
                .map(|((h, b), d)| h * (b + lambda * d * h))
                .sum()
        };
        part(dx, &self.gradient, &self.damping)
            + part(dc, &self.border_gradient, &self.border_damping)
    }

    /// The keyframe and calibration steps.
    pub(super) fn solve(&self, pattern: &Pattern) -> Result<(Vec<f64>, Vec<f64>), OfflineBaError> {
        if !self.values.iter().all(|v| v.is_finite()) {
            return Err(failed("non-finite reduced system"));
        }
        let n = self.rhs.len();
        let nc = self.border_rhs.len();
        let mut l_values = vec![0.0; pattern.cholesky.len_val()];
        let matrix = SparseColMatRef::new(pattern.symbolic.as_ref(), self.values.as_slice());
        let mut factor_mem = buffer(
            pattern
                .cholesky
                .factorize_numeric_llt_scratch::<f64>(PAR, Default::default()),
        )?;
        let factor = pattern
            .cholesky
            .factorize_numeric_llt(
                &mut l_values,
                matrix,
                Side::Lower,
                Default::default(),
                PAR,
                MemStack::new(&mut factor_mem),
                Default::default(),
            )
            .map_err(|e| failed(&format!("{e:?}")))?;
        let mut solve_mem = buffer(
            pattern
                .cholesky
                .solve_in_place_scratch::<f64>(nc.max(1), PAR),
        )?;
        let mut z = Mat::from_fn(n, 1, |r, _| self.rhs[r]);
        factor.solve_in_place_with_conj(Conj::No, z.as_mut(), PAR, MemStack::new(&mut solve_mem));
        if nc == 0 {
            return finite((0..n).map(|r| z[(r, 0)]).collect(), Vec::new());
        }
        // `S = D - Eᵀ M⁻¹ E` on the border, then `δx = M⁻¹ b - M⁻¹ E δc`.
        let mut y = self.border.clone();
        factor.solve_in_place_with_conj(Conj::No, y.as_mut(), PAR, MemStack::new(&mut solve_mem));
        let mut s = self.border_diag.clone();
        matmul(
            s.as_mut(),
            Accum::Add,
            self.border.transpose(),
            y.as_ref(),
            -1.0,
            PAR,
        );
        let mut rc = Mat::from_fn(nc, 1, |i, _| self.border_rhs[i]);
        matmul(
            rc.as_mut(),
            Accum::Add,
            self.border.transpose(),
            z.as_ref(),
            -1.0,
            PAR,
        );
        let dc = dense_solve(s, rc)?;
        let dx = (0..n)
            .map(|r| z[(r, 0)] - (0..nc).map(|j| y[(r, j)] * dc[j]).sum::<f64>())
            .collect();
        finite(dx, dc)
    }
}

/// `s⁻¹ rhs` by a dense Cholesky of the calibration block.
pub(super) fn dense_solve(s: Mat<f64>, rhs: Mat<f64>) -> Result<Vec<f64>, OfflineBaError> {
    let mut dense = DenseLlt::new(s.nrows(), PAR);
    dense
        .factor(&s)
        .and_then(|()| dense.solve_column(rhs.col_as_slice(0)))
        .map(<[f64]>::to_vec)
        .map_err(|e| failed(&format!("calibration border: {e:?}")))
}

fn buffer(req: StackReq) -> Result<MemBuffer, OfflineBaError> {
    MemBuffer::try_new(req).map_err(|_| failed("workspace allocation"))
}

fn failed(what: &str) -> OfflineBaError {
    OfflineBaError::CholeskyFailed(what.to_string())
}

fn finite(dx: Vec<f64>, dc: Vec<f64>) -> Result<(Vec<f64>, Vec<f64>), OfflineBaError> {
    if dx.iter().chain(&dc).all(|v| v.is_finite()) {
        Ok((dx, dc))
    } else {
        Err(failed("non-finite step"))
    }
}

#[cfg(test)]
mod tests {
    use super::in_chunks;

    #[test]
    fn chunks_cover_the_range_in_order() {
        assert_eq!(in_chunks(5, 3, |r| r), vec![0..2, 2..4, 4..5]);
        assert_eq!(in_chunks(1, 3, |r| r.len()), vec![1, 0, 0]);
        assert_eq!(in_chunks(4, 1, |r| r), vec![0..4]);
    }
}
