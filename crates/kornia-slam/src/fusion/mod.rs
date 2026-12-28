//! What a sensor front end reports to the pose graph.
//!
//! A front end (planar lidar, 3D range, visual-inertial) estimates the motion
//! of the body from its own sensor. It names the places it passed as
//! [`Keyframe`]s and measures them against each other as [`Edge`]s. The graph
//! joins the edges of all front ends, and never sees sensor data.
//!
//! A pose is the body in a z-up world, `T_wb`. An error of a pose is a tangent
//! vector `[ρ; ω]`, translation first, applied on the right, `T · Exp([ρ; ω])`,
//! as in `kornia_factors::relative_pose`. Information matrices use the same
//! order.
//!
//! [`FusionRunner`] runs the front ends and owns the graph.

mod runner;

use kornia_3d::pose::Pose3d;
use kornia_algebra::Mat6F64;

pub use runner::{
    Correction, FusionConfig, FusionError, FusionRunner, FusionUpdate, LoopResult, LoopTask,
    Retired,
};

/// Tells the front ends of one graph apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceId(pub u16);

/// The name of a keyframe, unique over all front ends of a graph.
///
/// The order is by source, then by age: of two keyframes of one source, the
/// later one is the greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyframeId {
    pub source: SourceId,
    /// Counts up within `source`, through resets too: no index comes twice.
    pub index: u64,
}

/// What an [`Edge`] stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeKind {
    /// The motion from a keyframe to the next one of its source.
    Odometry,
    /// A place seen again, by the same source or by another.
    Loop,
    /// What the edges of a keyframe that is
    /// [no longer in the graph](crate::graph::PoseGraph::remove_keyframes) said
    /// of two others.
    Condensed,
}

/// A measurement of the pose of one keyframe from another.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Edge {
    pub from: KeyframeId,
    pub to: KeyframeId,
    /// `T_from_to`: the body at `to`, in the frame of the body at `from`.
    pub relative: Pose3d,
    /// The inverse covariance of the error of `relative`, which is a tangent
    /// vector at `to`. Symmetric and positive semidefinite, with zero for each
    /// direction that the data leaves open: a 2D lidar measures x, y and yaw,
    /// so its edges have rank 3 at most.
    ///
    /// It holds what the sensor data says and nothing else. A motion prior that
    /// guided the match stays out, because the graph may have an edge for that
    /// prior and would count it twice.
    pub information: Mat6F64,
    pub kind: EdgeKind,
}

impl Edge {
    pub fn new(
        from: KeyframeId,
        to: KeyframeId,
        relative: Pose3d,
        information: Mat6F64,
        kind: EdgeKind,
    ) -> Self {
        Self {
            from,
            to,
            relative,
            information,
            kind,
        }
    }
}

/// A place on the path of the body that the graph may move, and the sensor
/// data `D` to match against when the place is seen again.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Keyframe<D> {
    pub id: KeyframeId,
    /// When the body was at `pose`, seconds.
    pub time: f64,
    /// As the front end estimated it. A correction by the graph is not written
    /// back here.
    pub pose: Pose3d,
    /// In the sensor frame at `time`, with the motion during the measurement
    /// taken out.
    pub data: D,
}

impl<D> Keyframe<D> {
    pub fn new(id: KeyframeId, time: f64, pose: Pose3d, data: D) -> Self {
        Self {
            id,
            time,
            pose,
            data,
        }
    }
}

/// How much the latest pose of a front end is worth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Health {
    /// The pose comes from the sensor data.
    Tracked,
    /// The data did not fix the pose, which happens for a moment: it is the
    /// last tracked pose, moved by the motion prior.
    Holding,
    /// The pose is worthless, and no edge comes before the front end has
    /// recovered or was reset.
    Lost,
}

/// The answer of a front end to one input.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrontEndUpdate<D> {
    /// The time of the input, seconds.
    pub time: f64,
    /// The body at `time`, in the front end's own world.
    pub pose: Pose3d,
    pub health: Health,
    /// The keyframe that the input became, if it became one.
    pub keyframe: Option<Keyframe<D>>,
    /// The edge that ends at `keyframe`, from the keyframe before it. `None`
    /// for the first keyframe, for the first after a reset, and for a match
    /// whose information would contain the motion prior.
    pub edge: Option<Edge>,
}

impl<D> FrontEndUpdate<D> {
    /// The update of an input that became no keyframe.
    pub fn new(time: f64, pose: Pose3d, health: Health) -> Self {
        Self {
            time,
            pose,
            health,
            keyframe: None,
            edge: None,
        }
    }
}
