//! Takes keyframes out of the graph and leaves in edges what they held.

use std::collections::BTreeSet;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat6F64, SE3F64, Vec3F64, Vec6F64};

use super::information::{
    Whitening, is_full_rank, leading, on_range, scaled, symmetric, unit_scales,
};
use super::manifold::Basis;
use super::solve::{Constraint, adjoint};
use super::uncertainty::variance;
use super::{EdgeId, EdgeKernel, GraphError, PoseGraph};
use crate::fusion::{Edge, EdgeKind, KeyframeId};

/// Steps to the error of a new edge. The first is right for a small one; each
/// further one leaves a share of what is missing that is as small as the error
/// in radians.
const PULL_STEPS: usize = 6;

/// All edges between a keyframe that goes and one of its neighbours, over the
/// free directions of the manifold at the one that goes.
struct Spoke {
    neighbour: usize,
    information: Mat6F64,
    /// How hard the edges pull at the neighbour.
    pull: Vec6F64,
    /// `None` if they leave a free direction open.
    covariance: Option<Mat6F64>,
}

/// What edges do to the keyframe at their end, in its body frame.
struct Hold {
    information: Mat6F64,
    pull: Vec6F64,
}

impl PoseGraph {
    /// Takes keyframes out, with their edges. New edges of kind
    /// [`EdgeKind::Condensed`] between their neighbours keep what those edges
    /// said: at an optimum no other keyframe moves in the next
    /// [`Self::solve`], and later edges pull on the rest much as before.
    ///
    /// There is at most one such edge between two keyframes.
    ///
    /// Of a keyframe with two neighbours nothing is lost. With more, the new
    /// edges run from the neighbour it is tied to best to each of the others,
    /// and what the others said of each other directly is lost: the graph stays
    /// sparse, and its [uncertainty](Self::uncertainty_of) can only seem a
    /// little larger along such a pair. Edges with a kernel count by the weight
    /// that they have now, for good.
    ///
    /// Returns the keyframes taken out. One of `ids` stays if it is the first of
    /// the graph, which holds all others in place, or if it has two neighbours
    /// or more and none that it is tied to in every free direction.
    ///
    /// # Errors
    /// [`GraphError::UnknownKeyframe`], or [`GraphError::NonFinite`] if the
    /// edges of a keyframe are too large for f64. The graph is then unchanged.
    pub fn remove_keyframes(&mut self, ids: &[KeyframeId]) -> Result<Vec<KeyframeId>, GraphError> {
        let mut going = Vec::with_capacity(ids.len());
        for &id in ids {
            going.push(self.index(id)?);
        }
        if going.is_empty() {
            return Ok(Vec::new());
        }
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); self.keyframes.len()];
        for &(a, b) in self.links.keys() {
            neighbours[a].push(b);
            neighbours[b].push(a);
        }
        // On a copy, so that an error leaves the graph as it was.
        let mut left = self.clone();
        let mut gone = BTreeSet::new();
        for node in going {
            if node > 0 && !gone.contains(&node) && left.condense(node, &mut neighbours)? {
                gone.insert(node);
            }
        }
        left.forget(&gone);
        let gone = gone.iter().map(|&node| self.keyframes[node].0).collect();
        *self = left;
        Ok(gone)
    }

    /// Replaces the edges of `node`. `false` if it has to stay.
    fn condense(&mut self, node: usize, neighbours: &mut [Vec<usize>]) -> Result<bool, GraphError> {
        let mut around = std::mem::take(&mut neighbours[node]);
        around.sort_unstable();
        around.dedup();
        let basis = self.basis;
        let body = basis.in_body(&self.keyframes[node].1.rotation, Vec3F64::ZERO);
        let spokes = around
            .iter()
            .map(|&neighbour| self.spoke(node, neighbour, &body))
            .collect::<Result<Vec<_>, _>>()?;
        let tightest = spokes
            .iter()
            .filter_map(|spoke| Some((spoke.neighbour, spoke.covariance?)))
            .min_by(|(_, a), (_, b)| {
                let of = |m: &Mat6F64| variance(&(body * m * body.transpose()));
                of(a).total_cmp(&of(b))
            });
        // One with a single neighbour holds nothing but itself.
        if tightest.is_none() && spokes.len() > 1 {
            neighbours[node] = around;
            return Ok(false);
        }
        let mut edges = Vec::new();
        if let Some((hub, covariance)) = tightest {
            for spoke in spokes.iter().filter(|spoke| spoke.neighbour != hub) {
                let hold = self.told_by(node, &covariance, spoke, &body)?;
                edges.extend(hold.map(|hold| (hub, spoke.neighbour, hold)));
            }
        }
        for &other in &around {
            for ends in [(node, other), (other, node)] {
                for id in self.links.remove(&ends).unwrap_or_default().edges {
                    self.edges.remove(&id);
                }
            }
            neighbours[other].retain(|&n| n != node);
        }
        for (hub, other, mut hold) in edges {
            self.take_condensed(hub, other, &mut hold)?;
            self.add_edge(self.condensed(hub, other, &hold), EdgeKernel::LEAST_SQUARES)?;
            neighbours[hub].push(other);
            neighbours[other].push(hub);
        }
        Ok(true)
    }

    fn spoke(&self, node: usize, neighbour: usize, body: &Mat6F64) -> Result<Spoke, GraphError> {
        let ends = [(node, neighbour), (neighbour, node)];
        let links = ends.iter().filter_map(|ends| self.links.get(ends));
        let mut information = Mat6F64::zeros();
        let mut pull = Vec6F64::zeros();
        for id in links.flat_map(|link| &link.edges) {
            let stored = self.edges.get(id).ok_or(GraphError::UnknownEdge(*id))?;
            let constraint = self.constraint(stored)?;
            let end = usize::from(constraint.to == node);
            let poses = [constraint.from, constraint.to].map(|index| self.keyframes[index].1);
            let error = constraint.between().error(&poses);
            let weight = stored.kernel.weight(error.whitened.norm_squared());
            // Only the motion between the two counts: the neighbour's is that of
            // `node` the other way.
            let jacobian = -(error.jacobians[end] * body);
            information += jacobian.transpose() * jacobian * weight;
            pull += jacobian.transpose() * error.whitened * weight;
        }
        let finite = information.iter().chain(pull.iter()).all(|v| v.is_finite());
        if !finite {
            return Err(GraphError::NonFinite);
        }
        let dof = self.basis.dof;
        let information = leading(&symmetric(&information), dof);
        Ok(Spoke {
            neighbour,
            information,
            pull: Vec6F64::from_fn(|i, _| if i < dof { pull[i] } else { 0.0 }),
            covariance: inverse(&information, &self.basis),
        })
    }

    /// What `node`, known with `covariance` from another neighbour, told of the
    /// end of `spoke`. `None` if that is nothing.
    fn told_by(
        &self,
        node: usize,
        covariance: &Mat6F64,
        spoke: &Spoke,
        body: &Mat6F64,
    ) -> Result<Option<Hold>, GraphError> {
        // Along the two edges the covariances add up: (A⁻¹ + B⁻¹)⁻¹, for a B
        // that may leave directions open, is B (1 + A⁻¹ B)⁻¹.
        let both = Mat6F64::identity() + covariance * spoke.information;
        let both = both.try_inverse().ok_or(GraphError::NonFinite)?;
        let information = symmetric(&(spoke.information * both));
        if information.iter().all(|&value| value == 0.0) {
            return Ok(None);
        }
        let end = self.keyframes[spoke.neighbour].1;
        let from_end = body.transpose() * adjoint(&self.keyframes[node].1.inverse().compose(&end));
        Ok(Some(Hold {
            information: symmetric(&(from_end.transpose() * information * from_end)),
            pull: from_end.transpose() * spoke.pull,
        }))
    }

    /// Takes out the condensed edges between two keyframes and adds to `hold`
    /// what they do to `end`: rounds over the same places would pile them up.
    fn take_condensed(
        &mut self,
        hub: usize,
        end: usize,
        hold: &mut Hold,
    ) -> Result<(), GraphError> {
        let ends = [(hub, end), (end, hub)];
        let links = ends.iter().filter_map(|ends| self.links.get(ends));
        let ids: Vec<EdgeId> = links.flat_map(|link| link.edges.clone()).collect();
        for id in ids {
            let stored = self.edges.get(&id).ok_or(GraphError::UnknownEdge(id))?;
            if stored.edge.kind != EdgeKind::Condensed {
                continue;
            }
            let constraint = self.constraint(stored)?;
            let poses = [constraint.from, constraint.to].map(|index| self.keyframes[index].1);
            let side = usize::from(constraint.to == end);
            let error = constraint.between().error(&poses);
            let jacobian = error.jacobians[side];
            hold.information += symmetric(&(jacobian.transpose() * jacobian));
            hold.pull += jacobian.transpose() * error.whitened;
            self.remove_edge(id)?;
        }
        Ok(())
    }

    /// The edge from `hub` that does `hold` to `end`, where the two are now.
    fn condensed(&self, hub: usize, end: usize, hold: &Hold) -> Edge {
        let basis = &self.basis;
        let poses = [hub, end].map(|node| self.keyframes[node].1);
        let now = poses[0].inverse().compose(&poses[1]);
        let mut edge = Constraint {
            from: 0,
            to: 1,
            relative: now,
            whitening: Whitening::new(&hold.information, basis, &poses[1].rotation),
            kernel: EdgeKernel::LEAST_SQUARES,
        };
        // The error at which the new edge pulls as hard as the old ones did.
        let body = basis.in_body(&poses[1].rotation, Vec3F64::ZERO);
        let information = symmetric(&(body.transpose() * hold.information * body));
        let information = leading(&information, basis.dof);
        let scales = unit_scales(&information, |col| basis.is_turn(col));
        let unscale = Mat6F64::from_diagonal(&Vec6F64::from_fn(|i, _| 1.0 / scales[i]));
        let yields =
            unscale * on_range(&symmetric(&scaled(&information, &scales)), f64::recip) * unscale;
        let yields = body * yields * body.transpose();
        let mut error = Vec6F64::zeros();
        for _ in 0..PULL_STEPS {
            let pull = edge.error(&poses);
            let pull = pull.jacobians[1].transpose() * pull.whitened;
            error += yields * (hold.pull - pull);
            let step = SE3F64::exp(
                Vec3F64::new(-error[0], -error[1], -error[2]),
                Vec3F64::new(-error[3], -error[4], -error[5]),
            );
            edge.relative = now.compose(&Pose3d::from(step)).orthonormalized();
        }
        let ends = [hub, end].map(|node| self.keyframes[node].0);
        // A direction that stays open is a sum that rounding may leave below zero.
        let mut information = hold.information;
        for i in 0..6 {
            information[(i, i)] = information[(i, i)].max(0.0);
        }
        Edge::new(
            ends[0],
            ends[1],
            edge.relative,
            information,
            EdgeKind::Condensed,
        )
    }

    /// Drops the keyframes `gone`, which have no edge any more.
    fn forget(&mut self, gone: &BTreeSet<usize>) {
        let mut left = 0;
        let at: Vec<usize> = (0..self.keyframes.len())
            .map(|node| {
                let at = left;
                left += usize::from(!gone.contains(&node));
                at
            })
            .collect();
        let mut node = 0;
        self.keyframes.retain(|_| {
            node += 1;
            !gone.contains(&(node - 1))
        });
        let keyframes = self.keyframes.iter().enumerate();
        self.index_of = keyframes.map(|(at, &(id, _))| (id, at)).collect();
        let links = std::mem::take(&mut self.links).into_iter();
        self.links = links.map(|((a, b), link)| ((at[a], at[b]), link)).collect();
    }
}

fn inverse(information: &Mat6F64, basis: &Basis) -> Option<Mat6F64> {
    if !is_full_rank(information, basis) {
        return None;
    }
    let mut whole = *information;
    for held in basis.dof..6 {
        whole[(held, held)] = 1.0;
    }
    Some(leading(&whole.try_inverse()?, basis.dof))
}
