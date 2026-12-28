//! The pose graph: corrected keyframe poses from the edges of every front end.
//!
//! [`PoseGraph`] holds body-in-world poses keyed by [`KeyframeId`] and
//! [`Edge`]s between them, both as [`crate::fusion`] defines them, and solves
//! in f64 with exact Jacobians. The first keyframe added is fixed. An edge may
//! fix only some directions; a graph whose edges together leave a pose free is
//! refused, never damped into an answer.
//!
//! ```
//! use kornia_3d::pose::Pose3d;
//! use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64, Vec6F64};
//! use kornia_slam::fusion::{Edge, EdgeKind, KeyframeId, SourceId};
//! use kornia_slam::graph::{EdgeKernel, Manifold, PoseGraph};
//!
//! # fn main() -> Result<(), kornia_slam::graph::GraphError> {
//! let id = |index| KeyframeId { source: SourceId(0), index };
//! let forward = |x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0));
//! // A 2D lidar: 1 cm and 1 mrad, nothing about z, roll and pitch.
//! let lidar = Mat6F64::from_diagonal(&Vec6F64::new(1e4, 1e4, 0.0, 0.0, 0.0, 1e6));
//!
//! let mut graph = PoseGraph::new(Manifold::Planar)?;
//! graph.add_keyframe(id(0), forward(0.0))?;
//! graph.add_keyframe(id(1), forward(1.2))?;
//! let edge = Edge::new(id(0), id(1), forward(1.0), lidar, EdgeKind::Odometry);
//! graph.add_edge(edge, EdgeKernel::LEAST_SQUARES)?;
//! graph.solve(50)?;
//! assert!((graph.pose(id(1)).unwrap().translation.x - 1.0).abs() < 1e-9);
//! # Ok(())
//! # }
//! ```
//!
//! The camera's loop closer keeps its own graph type (`camera`), with
//! world-to-camera poses, keyframes named by map index and an f32 solve.

pub(crate) mod camera;
mod information;
mod manifold;
mod observability;
mod removal;
mod solve;
pub(crate) mod sparse_pgo;
mod system;
mod uncertainty;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::Vec3F64;
use thiserror::Error;

use crate::config_check::is_positive;
use crate::fusion::{Edge, KeyframeId};
use crate::pose_conversion::RIGID_TOLERANCE;

pub use manifold::Manifold;

use information::Whitening;
use manifold::Basis;
use observability::Freedom;
use solve::Constraint;
use uncertainty::{Link, joint_covariance};

/// An edge of one [`PoseGraph`]; never reused, also after a removal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EdgeId(u64);

/// How much of a large error an edge may put on the graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeKernel {
    pub kind: RobustKernelKind,
    /// Error in sigmas from which the kernel holds back. It and its square must
    /// be finite and positive.
    pub scale: f64,
}

impl EdgeKernel {
    /// Every error counts in full.
    pub const LEAST_SQUARES: Self = Self {
        kind: RobustKernelKind::Identity,
        scale: 1.0,
    };

    pub const fn new(kind: RobustKernelKind, scale: f64) -> Self {
        Self { kind, scale }
    }
}

/// How well an edge agrees with the graph's poses.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct EdgeFit {
    /// Squared error in sigmas, over the directions the edge fixes and the
    /// manifold can move in: chi-squared with `rank` degrees of freedom.
    pub squared_error: f64,
    pub rank: usize,
    /// What the edge's kernel leaves of its information, 0 to 1.
    pub weight: f64,
}

/// How a solve ended. Costs are `½ Σ ρ` over the squared errors in sigmas.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SolveReport {
    pub iterations: usize,
    pub cost_before: f64,
    pub cost_after: f64,
}

/// A motion no edge measures, along or about a unit vector in the world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FreeMotion {
    Shift(Vec3F64),
    Turn(Vec3F64),
}

/// Why the graph refused an input or a solve. The graph is then unchanged.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum GraphError {
    #[error("the gravity direction must be finite and not zero")]
    InvalidGravity,
    #[error("the pose of keyframe {} is not a finite rigid transform", name(.0))]
    InvalidPose(KeyframeId),
    #[error("keyframe {} is already in the graph", name(.0))]
    DuplicateKeyframe(KeyframeId),
    #[error("keyframe {} is not in the graph", name(.0))]
    UnknownKeyframe(KeyframeId),
    #[error("an edge joins keyframe {} to itself", name(.0))]
    SelfEdge(KeyframeId),
    #[error("the relative pose from {} to {} is not a finite rigid transform", name(.from), name(.to))]
    InvalidRelativePose { from: KeyframeId, to: KeyframeId },
    #[error("the information from {} to {} is unusable: {reason}", name(.from), name(.to))]
    InvalidInformation {
        from: KeyframeId,
        to: KeyframeId,
        reason: &'static str,
    },
    #[error("a kernel scale and its square must be finite and positive, got {0}")]
    InvalidKernelScale(f64),
    #[error("{0:?} is not in the graph")]
    UnknownEdge(EdgeId),
    #[error("the graph has no keyframe")]
    Empty,
    #[error("no chain of edges joins keyframe {} to the first one", name(.0))]
    Disconnected(KeyframeId),
    #[error("the edges leave keyframe {} free: {motion:?}", name(.keyframe))]
    Free {
        keyframe: KeyframeId,
        motion: FreeMotion,
    },
    #[error("the solve did not converge in {0} iterations")]
    NotConverged(usize),
    #[error("the errors of the edges exceed the range of f64")]
    NonFinite,
    #[error("the sparse solver failed: {0}")]
    LinearSolver(String),
}

fn name(id: &KeyframeId) -> String {
    format!("{}/{}", id.source.0, id.index)
}

#[derive(Debug, Clone)]
struct Stored {
    edge: Edge,
    kernel: EdgeKernel,
    /// Of `edge`. Kept, as it takes longer than all else a solve does with the
    /// edge; it holds as long as the keyframes keep their tilt.
    whitening: Whitening,
}

/// See the module documentation.
#[derive(Debug, Clone)]
pub struct PoseGraph {
    basis: Basis,
    keyframes: Vec<(KeyframeId, Pose3d)>,
    index_of: HashMap<KeyframeId, usize>,
    edges: BTreeMap<EdgeId, Stored>,
    /// The edges by the indices of the keyframes they join.
    links: BTreeMap<(usize, usize), Link>,
    next_edge: u64,
}

impl PoseGraph {
    /// # Errors
    /// [`GraphError::InvalidGravity`].
    pub fn new(manifold: Manifold) -> Result<Self, GraphError> {
        Ok(Self {
            basis: Basis::new(manifold)?,
            keyframes: Vec::new(),
            index_of: HashMap::new(),
            edges: BTreeMap::new(),
            links: BTreeMap::new(),
            next_edge: 0,
        })
    }

    /// Adds a keyframe at body-in-world `pose`: the starting point of the next
    /// solve, and for good in the directions the manifold holds. The first
    /// keyframe never moves.
    pub fn add_keyframe(&mut self, id: KeyframeId, pose: Pose3d) -> Result<(), GraphError> {
        if !is_rigid(&pose) {
            return Err(GraphError::InvalidPose(id));
        }
        if self.index_of.contains_key(&id) {
            return Err(GraphError::DuplicateKeyframe(id));
        }
        self.index_of.insert(id, self.keyframes.len());
        self.keyframes.push((id, pose));
        Ok(())
    }

    /// Adds an edge between two keyframes of the graph. The poses do not move
    /// before the next [`Self::solve`].
    pub fn add_edge(&mut self, edge: Edge, kernel: EdgeKernel) -> Result<EdgeId, GraphError> {
        let (from, to) = (edge.from, edge.to);
        let ends = (self.index(from)?, self.index(to)?);
        if from == to {
            return Err(GraphError::SelfEdge(from));
        }
        if !is_rigid(&edge.relative) {
            return Err(GraphError::InvalidRelativePose { from, to });
        }
        if let Some(reason) = information::defect(&edge.information) {
            return Err(GraphError::InvalidInformation { from, to, reason });
        }
        if !is_positive(kernel.scale) || !is_positive(kernel.scale.powi(2)) {
            return Err(GraphError::InvalidKernelScale(kernel.scale));
        }
        let id = EdgeId(self.next_edge);
        self.next_edge += 1;
        let rotation = &self.keyframes[ends.1].1.rotation;
        let stored = Stored {
            edge,
            kernel,
            whitening: Whitening::new(&edge.information, &self.basis, rotation),
        };
        self.edges.insert(id, stored);
        self.links.entry(ends).or_default().edges.push(id);
        self.update_link(ends);
        Ok(id)
    }

    /// Takes an edge out again, such as a loop that later edges contradict.
    /// The poses keep its effect until the next [`Self::solve`].
    pub fn remove_edge(&mut self, id: EdgeId) -> Result<Edge, GraphError> {
        let Stored { edge, .. } = self.edges.remove(&id).ok_or(GraphError::UnknownEdge(id))?;
        let ends = (self.index(edge.from)?, self.index(edge.to)?);
        if let Some(link) = self.links.get_mut(&ends) {
            link.edges.retain(|&other| other != id);
            if link.edges.is_empty() {
                self.links.remove(&ends);
            }
        }
        self.update_link(ends);
        Ok(edge)
    }

    /// Moves a keyframe to the pose another copy of this graph solved for it.
    pub(crate) fn set_pose(&mut self, id: KeyframeId, pose: Pose3d) -> Result<(), GraphError> {
        let index = self.index(id)?;
        if !is_rigid(&pose) {
            return Err(GraphError::InvalidPose(id));
        }
        self.keyframes[index].1 = pose;
        Ok(())
    }

    fn update_link(&mut self, ends: (usize, usize)) {
        let rotation = &self.keyframes[ends.1].1.rotation;
        if let Some(link) = self.links.get_mut(&ends) {
            let whitenings = link
                .edges
                .iter()
                .filter_map(|id| self.edges.get(id))
                .map(|stored| stored.whitening);
            link.covariance = joint_covariance(whitenings, &self.basis, rotation);
        }
    }

    /// Body in world, `None` for a keyframe that was never added.
    pub fn pose(&self, id: KeyframeId) -> Option<Pose3d> {
        let index = *self.index_of.get(&id)?;
        self.keyframes.get(index).map(|&(_, pose)| pose)
    }

    /// Keyframes and their poses, in the order they were added.
    pub fn keyframes(&self) -> &[(KeyframeId, Pose3d)] {
        &self.keyframes
    }

    /// Edges in the order they were added.
    pub fn edges(&self) -> impl Iterator<Item = (EdgeId, &Edge)> {
        self.edges.iter().map(|(&id, stored)| (id, &stored.edge))
    }

    /// How well an edge agrees with the poses as they are now.
    pub fn edge_fit(&self, id: EdgeId) -> Result<EdgeFit, GraphError> {
        let stored = self.edges.get(&id).ok_or(GraphError::UnknownEdge(id))?;
        let constraint = self.constraint(stored)?;
        let ends = [constraint.from, constraint.to].map(|index| self.keyframes[index].1);
        let squared_error = Constraint {
            from: 0,
            to: 1,
            ..constraint
        }
        .squared(&ends);
        Ok(EdgeFit {
            squared_error,
            rank: constraint.whitening.rank,
            weight: stored.kernel.weight(squared_error),
        })
    }

    /// Moves every keyframe but the first to the poses that agree best with
    /// the edges. The same graph gives the same bits on any number of threads.
    ///
    /// # Errors
    /// [`GraphError::Disconnected`] or [`GraphError::Free`] when the edges do
    /// not fix every keyframe, or no longer do once a kernel has given an edge
    /// no weight; [`GraphError::NotConverged`], [`GraphError::NonFinite`] or
    /// [`GraphError::LinearSolver`] when the solve itself fails. No keyframe
    /// moves then.
    pub fn solve(&mut self, max_iterations: usize) -> Result<SolveReport, GraphError> {
        if self.keyframes.is_empty() {
            return Err(GraphError::Empty);
        }
        let constraints = self
            .edges
            .values()
            .map(|stored| self.constraint(stored))
            .collect::<Result<Vec<_>, _>>()?;
        let solved = solve::solve(&self.basis, self.poses(), &constraints, max_iterations)?
            .map_err(|freedom| match freedom {
                Freedom::Disconnected(node) => GraphError::Disconnected(self.keyframes[node].0),
                Freedom::Free(node, motion) => GraphError::Free {
                    keyframe: self.keyframes[node].0,
                    motion,
                },
            })?;
        for ((_, pose), solved_pose) in self.keyframes.iter_mut().zip(solved.poses) {
            *pose = solved_pose;
        }
        Ok(SolveReport {
            iterations: solved.iterations,
            cost_before: solved.cost_before,
            cost_after: solved.cost_after,
        })
    }

    fn index(&self, id: KeyframeId) -> Result<usize, GraphError> {
        self.index_of
            .get(&id)
            .copied()
            .ok_or(GraphError::UnknownKeyframe(id))
    }

    fn poses(&self) -> Vec<Pose3d> {
        self.keyframes.iter().map(|&(_, pose)| pose).collect()
    }

    fn constraint(&self, stored: &Stored) -> Result<Constraint, GraphError> {
        let Stored { edge, kernel, .. } = stored;
        Ok(Constraint {
            from: self.index(edge.from)?,
            to: self.index(edge.to)?,
            relative: edge.relative,
            whitening: stored.whitening,
            kernel: *kernel,
        })
    }
}

/// Whether `pose` is finite and its rotation is one.
pub(crate) fn is_rigid(pose: &Pose3d) -> bool {
    pose.translation.to_array().iter().all(|v| v.is_finite())
        && pose.rotation_defect() <= RIGID_TOLERANCE
        && pose
            .rotation
            .x_axis
            .cross(pose.rotation.y_axis)
            .dot(pose.rotation.z_axis)
            > 0.0
}
