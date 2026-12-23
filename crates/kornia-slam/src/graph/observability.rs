//! Whether the edges fix every pose of a graph relative to its first.
//!
//! The information of a long chain is as badly conditioned as that of a free
//! one, but its length must not count. So poses that edges hold rigidly together
//! are merged into bodies first, which needs only the rank of each edge, or of
//! the edges between two bodies. What is left are bodies that only several edges
//! together can fix, tested by the smallest eigenvalue of their joint
//! information. That test does depend on the length: a graph of thousands of
//! keyframes, no two of them rigid, can be refused although it is fixed.

use std::collections::{BTreeMap, BTreeSet};

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64};

use super::information::{RANK_TOLERANCE, is_full_rank};
use super::manifold::Basis;
use super::solve::Constraint;
use super::system::{BlockMatrix, Pattern};
use super::{FreeMotion, GraphError};

const INVERSE_ITERATIONS: usize = 4;

/// Why the poses are not all fixed. Nodes are indices into the pose list.
#[derive(Debug)]
pub(super) enum Freedom {
    /// No chain of edges joins this node to the first.
    Disconnected(usize),
    /// The body of this node can move without changing any edge's error.
    Free(usize, FreeMotion),
}

/// `None` when the constraints fix every pose relative to the first.
pub(super) fn freedom<'a>(
    basis: &Basis,
    poses: &[Pose3d],
    constraints: impl Iterator<Item = &'a Constraint> + Clone,
) -> Result<Option<Freedom>, GraphError> {
    let constraints = constraints.filter(|constraint| constraint.whitening.rank > 0);
    let mut connected = Bodies::new(poses.len());
    let mut rigid = Bodies::new(poses.len());
    for constraint in constraints.clone() {
        connected.join(constraint.from, constraint.to);
        if constraint.whitening.rank == basis.dof {
            rigid.join(constraint.from, constraint.to);
        }
    }
    if let Some(node) = (0..poses.len()).find(|&node| connected.of(node) != 0) {
        return Ok(Some(Freedom::Disconnected(node)));
    }
    // The information between two bodies, over a world tangent at a pivot.
    let mut between: BTreeMap<(usize, usize), (Vec3F64, Mat6F64)> = BTreeMap::new();
    let mut near = vec![BTreeSet::new(); poses.len()];
    for constraint in constraints.clone() {
        let (a, b) = (rigid.of(constraint.from), rigid.of(constraint.to));
        if a == b {
            continue;
        }
        let (pivot, sum) = between
            .entry((a.min(b), a.max(b)))
            .or_insert((poses[constraint.to].translation, Mat6F64::zeros()));
        let rows = rows_about(basis, constraint, poses, *pivot);
        *sum += rows.transpose() * rows;
        near[a].insert(b);
        near[b].insert(a);
    }
    let mut open: Vec<(usize, usize)> = between.keys().copied().collect();
    while let Some((a, b)) = open.pop() {
        // `None` if one of the two has gone into another body since.
        let Some((_, information)) = between.get(&(a, b)) else {
            continue;
        };
        if !is_full_rank(information, basis) {
            continue;
        }
        between.remove(&(a, b));
        rigid.join(a, b);
        near[a].remove(&b);
        // `a` is the lower one, so it names the body: what `b` was tied to is
        // tied to `a` now, and may be rigid with what `a` had there.
        for other in std::mem::take(&mut near[b]) {
            near[other].remove(&b);
            let Some((pivot, information)) = between.remove(&(b.min(other), b.max(other))) else {
                continue;
            };
            let ends = (a.min(other), a.max(other));
            between
                .entry(ends)
                .and_modify(|(at, sum)| *sum += carried(basis, &information, pivot - *at))
                .or_insert((pivot, information));
            near[a].insert(other);
            near[other].insert(a);
            open.push(ends);
        }
    }
    if between.is_empty() {
        return Ok(None);
    }
    free_body(basis, poses, constraints, &mut rigid)
}

/// `information` over a world tangent at one point, as that over the tangent at
/// a point from which the first is `arm` away.
fn carried(basis: &Basis, information: &Mat6F64, arm: Vec3F64) -> Mat6F64 {
    let world = basis.in_body(&Mat3F64::IDENTITY, Vec3F64::ZERO);
    let there = world.transpose() * basis.in_body(&Mat3F64::IDENTITY, arm);
    there.transpose() * information * there
}

/// The whitened change of the error per world tangent at `pivot`, of the body
/// that carries the edge's `to`; the body of `from` changes it by the negative.
fn rows_about(basis: &Basis, constraint: &Constraint, poses: &[Pose3d], pivot: Vec3F64) -> Mat6F64 {
    let to = &poses[constraint.to];
    constraint.whitening.rows * basis.in_body(&to.rotation, to.translation - pivot)
}

fn free_body<'a>(
    basis: &Basis,
    poses: &[Pose3d],
    constraints: impl Iterator<Item = &'a Constraint> + Clone,
    rigid: &mut Bodies,
) -> Result<Option<Freedom>, GraphError> {
    let bodies: Vec<usize> = (1..poses.len())
        .filter(|&node| rigid.of(node) == node)
        .collect();
    let block_of = |body: usize| bodies.binary_search(&body).ok();
    let edges: Vec<_> = constraints
        .map(|constraint| {
            let ends = [constraint.from, constraint.to].map(|node| rigid.of(node));
            (constraint, ends)
        })
        .filter(|(_, [from, to])| from != to)
        .collect();
    let pairs = edges
        .iter()
        .filter_map(|(_, [from, to])| Some((block_of(*from)?, block_of(*to)?)));
    let pattern = Pattern::new(basis.dof, bodies.len(), pairs)?;
    let mut information = BlockMatrix::zeros(&pattern);
    for (constraint, ends) in &edges {
        let rows = ends.map(|body| rows_about(basis, constraint, poses, poses[body].translation));
        let blocks = ends.map(block_of);
        for (block, rows) in blocks.iter().zip(&rows) {
            if let Some(block) = *block {
                information.add(block, block, &(rows.transpose() * rows));
            }
        }
        if let [Some(from), Some(to)] = blocks {
            information.add(from, to, &-(rows[0].transpose() * rows[1]));
        }
    }
    let scales = body_scales(basis, &information.diagonal());
    information.scale(&scales);
    let mode = weakest_mode(&pattern, &information)?;
    let length_squared: f64 = mode.iter().map(|value| value * value).sum();
    if information.quadratic(&mode) > RANK_TOLERANCE * length_squared {
        return Ok(None);
    }
    let strongest = (0..mode.len()).fold(0, |best, index| {
        if mode[index].abs() > mode[best].abs() {
            index
        } else {
            best
        }
    });
    let block = strongest / basis.dof;
    let range = block * basis.dof..(block + 1) * basis.dof;
    let step: Vec<f64> = range.map(|index| mode[index] * scales[index]).collect();
    let (dp, dtheta) = basis.tangent(&step);
    let motion = if basis.is_turn(strongest % basis.dof) {
        FreeMotion::Turn(dtheta.normalize())
    } else {
        FreeMotion::Shift(dp.normalize())
    };
    Ok(Some(Freedom::Free(bodies[block], motion)))
}

/// One factor per coordinate that brings each body's largest translation and
/// rotation information to 1. A body's own largest may be rounding, so none is
/// taken below `RANK_TOLERANCE` of the graph's.
fn body_scales(basis: &Basis, diagonal: &[f64]) -> Vec<f64> {
    let largest = |values: &[f64], turn: bool| {
        values
            .iter()
            .enumerate()
            .filter(|(index, _)| basis.is_turn(index % basis.dof) == turn)
            .map(|(_, &value)| value)
            .fold(0.0, f64::max)
    };
    let graph = [false, true].map(|turn| largest(diagonal, turn));
    let mut scales = Vec::with_capacity(diagonal.len());
    for body in diagonal.chunks(basis.dof) {
        for col in 0..basis.dof {
            let turn = basis.is_turn(col);
            let floor = RANK_TOLERANCE * graph[usize::from(turn)];
            let information = largest(body, turn).max(floor);
            scales.push(if information > 0.0 {
                information.sqrt().recip()
            } else {
                1.0
            });
        }
    }
    scales
}

/// An approximate eigenvector of the smallest eigenvalue, by inverse
/// iteration. Its Rayleigh quotient is never below that eigenvalue.
fn weakest_mode(pattern: &Pattern, information: &BlockMatrix<'_>) -> Result<Vec<f64>, GraphError> {
    // Fixed and irregular, so that no symmetry of the graph hides a mode.
    let mut mode: Vec<f64> = (1..=pattern.dim())
        .map(|index| 0.5 + (index as f64 * 0.618_033_988_749_894_9).fract())
        .collect();
    let mut factor = Vec::new();
    // The shift keeps a singular matrix factorable.
    let shifted = information.damped(|_| 0.1 * RANK_TOLERANCE);
    let factor = pattern
        .factor(&shifted, &mut factor)?
        .ok_or_else(|| GraphError::LinearSolver("the shifted information is indefinite".into()))?;
    for _ in 0..INVERSE_ITERATIONS {
        if !pattern.solve(&factor, &mut mode)? {
            return Err(GraphError::NonFinite);
        }
        let largest = mode
            .iter()
            .fold(0.0, |max: f64, value| max.max(value.abs()));
        mode.iter_mut().for_each(|value| *value /= largest);
    }
    Ok(mode)
}

/// Union-find in which every set is named by its lowest member.
struct Bodies(Vec<usize>);

impl Bodies {
    fn new(nodes: usize) -> Self {
        Self((0..nodes).collect())
    }

    fn of(&mut self, mut node: usize) -> usize {
        while self.0[node] != node {
            self.0[node] = self.0[self.0[node]];
            node = self.0[node];
        }
        node
    }

    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.of(a), self.of(b));
        self.0[a.max(b)] = a.min(b);
    }
}
