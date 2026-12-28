//! How uncertain one keyframe is as seen from the others.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64};

use super::information::{Whitening, is_full_rank, leading};
use super::manifold::Basis;
use super::solve::adjoint;
use super::{EdgeId, GraphError, PoseGraph};
use crate::fusion::KeyframeId;

/// Paths are compared by the variance of the position of a point this far from
/// the keyframe, metres: about the size of a room.
const ARM: f64 = 5.0;

/// The edges from one keyframe to another, as one.
#[derive(Debug, Clone, Default)]
pub(super) struct Link {
    pub(super) edges: Vec<EdgeId>,
    /// Of their joint error, in the frame of the second keyframe; zero in the
    /// directions the manifold holds. `None` if they leave it free.
    pub(super) covariance: Option<Mat6F64>,
}

/// The covariance that `whitenings`, all at a pose with `rotation`, give
/// together. `None` if they leave a free direction of `basis` open.
pub(super) fn joint_covariance(
    whitenings: impl Iterator<Item = Whitening>,
    basis: &Basis,
    rotation: &Mat3F64,
) -> Option<Mat6F64> {
    let sum = whitenings.fold(Mat6F64::zeros(), |sum, w| sum + w.rows.transpose() * w.rows);
    let body = basis.in_body(rotation, Vec3F64::ZERO);
    let mut information = leading(&(body.transpose() * sum * body), basis.dof);
    if !is_full_rank(&information, basis) {
        return None;
    }
    for held in basis.dof..6 {
        information[(held, held)] = 1.0;
    }
    let covariance = leading(&information.try_inverse()?, basis.dof);
    Some(body * covariance * body.transpose())
}

/// A keyframe reached with this much variance, first the least.
struct Reached {
    variance: f64,
    node: usize,
    covariance: Mat6F64,
}

impl PartialEq for Reached {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Reached {}
impl PartialOrd for Reached {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Reached {
    fn cmp(&self, other: &Self) -> Ordering {
        // The heap gives the greatest first.
        other
            .variance
            .total_cmp(&self.variance)
            .then(other.node.cmp(&self.node))
    }
}

impl PoseGraph {
    /// Covariance of the pose of `id` relative to each keyframe, in the order
    /// of [`Self::keyframes`]: over a small motion of `id` in its own frame,
    /// `[ρ; ω]`, zero in the directions the manifold holds. `None` for a
    /// keyframe that no chain of edges which fix every free direction reaches.
    ///
    /// It is the sum of the edges' covariances along the best chain between
    /// the two. The true one is never larger, as more chains only add
    /// information; it is much cheaper than the marginals of the whole graph.
    /// Edges between the same two keyframes count as one if they point the same
    /// way. Kernels do not count.
    pub fn uncertainty_of(&self, id: KeyframeId) -> Result<Vec<Option<Mat6F64>>, GraphError> {
        let start = self.index(id)?;
        let from_world = self.keyframes[start].1.inverse();
        let mut neighbours = vec![Vec::new(); self.keyframes.len()];
        for (&(a, b), link) in &self.links {
            // An error of the pose at the link's end, moved to the frame of
            // `id`: the same whichever way the chain runs.
            let Some(covariance) = link.covariance else {
                continue;
            };
            let to = adjoint(&from_world.compose(&self.keyframes[b].1));
            let moved = to * covariance * to.transpose();
            neighbours[a].push((b, moved));
            neighbours[b].push((a, moved));
        }
        let mut out: Vec<Option<Mat6F64>> = vec![None; self.keyframes.len()];
        let mut open = BinaryHeap::from([Reached {
            variance: 0.0,
            node: start,
            covariance: Mat6F64::zeros(),
        }]);
        while let Some(Reached {
            node, covariance, ..
        }) = open.pop()
        {
            if out[node].is_some() {
                continue;
            }
            out[node] = Some(covariance);
            for &(next, step) in &neighbours[node] {
                if out[next].is_none() {
                    let covariance = covariance + step;
                    open.push(Reached {
                        variance: variance(&covariance),
                        node: next,
                        covariance,
                    });
                }
            }
        }
        Ok(out)
    }
}

pub(super) fn variance(covariance: &Mat6F64) -> f64 {
    let trace = |from: usize| (from..from + 3).map(|i| covariance[(i, i)]).sum::<f64>();
    trace(0) + ARM.powi(2) * trace(3)
}
