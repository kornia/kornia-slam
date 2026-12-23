//! What a sensor front end reports to the pose graph.
//!
//! A front end (planar lidar, 3D range, visual-inertial) follows its own
//! sensor. It reports [`Keyframe`]s and the [`Edge`]s between them, and the
//! graph joins the edges of all front ends without ever seeing sensor data.
//!
//! Every pose is the body in the world, `T_wb`, in a z-up world. Tangent
//! vectors and information matrices are ordered `[ρ; ω]`, translation first,
//! and perturb a pose on the right, `T ← T · Exp(ξ)`: the convention of
//! `kornia_factors::relative_pose`.

use kornia_3d::pose::Pose3d;
use kornia_algebra::Mat6F64;

/// The front end that a keyframe comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceId(pub u16);

/// Names a keyframe among those of every front end. Within one source, a later
/// keyframe has the greater id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KeyframeId {
    pub source: SourceId,
    /// Counts the keyframes of `source`. A reset does not start it again: an
    /// index is never given twice.
    pub index: u64,
}

/// How far the latest pose of a front end can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Health {
    /// The sensor data fixed the pose.
    Tracked,
    /// The data was missing or weak, for a short time: the pose is the last
    /// tracked one, moved by the motion prior.
    Holding,
    /// The pose means nothing. No edge follows until the front end recovers or
    /// is reset.
    Lost,
}

/// A place the graph may correct, with the sensor data that a later match
/// against it needs, for a loop or for a new map.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Keyframe<D> {
    pub id: KeyframeId,
    /// When the body was at `pose`, seconds.
    pub time: f64,
    /// The estimate of the front end. The graph corrects a copy of its own.
    pub pose: Pose3d,
    /// In the frame of the sensor at `time`, its motion compensated.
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

/// What an edge joins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeKind {
    /// A keyframe and the next one of the same source.
    Odometry,
    /// Two visits of one place, by one source or by two.
    Loop,
}

/// The pose of one keyframe as measured from another.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Edge {
    pub from: KeyframeId,
    pub to: KeyframeId,
    /// `T_from_to`: the body at `to` in the frame of the body at `from`.
    pub relative: Pose3d,
    /// Inverse covariance of the error of `relative`, in the frame of `to`:
    /// symmetric and positive semidefinite. A direction the data does not fix
    /// has zero information, so a 2D lidar gives rank 3 (x, y and yaw).
    ///
    /// Of the sensor data alone. A motion prior that started or bounded the
    /// match must not be in it: the graph may hold that prior as an edge of its
    /// own, and would count it twice.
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

/// What a front end made of one input.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FrontEndUpdate<D> {
    /// Time of the input, seconds.
    pub time: f64,
    /// The body at `time`, in the world of the front end.
    pub pose: Pose3d,
    pub health: Health,
    /// Set when the input became a keyframe.
    pub keyframe: Option<Keyframe<D>>,
    /// From the keyframe before to `keyframe`. `None` where there is none
    /// before, as after a reset, and where the information of the match would
    /// hold the motion prior.
    pub edge: Option<Edge>,
}

impl<D> FrontEndUpdate<D> {
    /// An input that became no keyframe.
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
