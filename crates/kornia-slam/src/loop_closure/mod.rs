//! Loop closing: place recognition, geometric verification, consistency,
//! fusion, and pose-graph optimization.

mod closer;
mod counters;
mod episode;
mod fusion;
mod fusion_plan;
mod gate;
mod odometry_gate;
pub mod place_recognition;
mod pose_graph;
mod verification;
mod worker;

pub(crate) use closer::{
    KeyframeGap, LoopCloser, LoopClosingContext, LoopClosingOutcome, LoopTiming,
};
pub use closer::{
    LoopClosingConfig, LoopClosureEvent, LoopGraphInformation, LoopGraphSettings,
    OdometryRandomWalk,
};
pub use counters::LoopCounters;
pub use episode::{LoopEpisodeConfig, LoopEpisodeDecision, LoopEpisodeTracker};
pub use fusion::{LoopFusionConfig, LoopFusionStats, fuse_verified_loop};
use gate::{
    GateDecision, LoopGate, LoopProposal, OdometryConsistencyGate, TemporalConsistencyGate,
};
pub use odometry_gate::{DriftModel, LoopOdometryGate, LoopTemporalConsistency};
use odometry_gate::{LoopCorrection, TemporalDecision};
pub use pose_graph::{InertialPgoContext, PgoConfig, PgoError, PgoResult};
pub use verification::{
    LoopVerificationConfig, LoopVerificationReject, VerifiedLoopEdge, verify_loop_candidate,
};
pub(crate) use worker::LoopSolver;

use crate::graph::camera::{
    GraphManifold, KeyframeLink, LoopMeasurement, PoseGraph, PoseGraphConfig, PoseGraphError,
};

#[cfg(test)]
use closer::{gap_link, keyframe_poses, snapshot_graph_config, solve_in_graph};
#[cfg(test)]
use pose_graph::max_gravity_alignment_error;
#[cfg(test)]
use verification::verification_input;

#[cfg(test)]
mod tests;
