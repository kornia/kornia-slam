//! The multi-sensor runner: front ends in, one corrected trajectory out.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat3F64, Mat6F64, Vec3F64};
use kornia_factors::wheel_odometry::WheelOdomMeasurement;
use kornia_sensors::wheel::PlanarMotion;
use thiserror::Error;

mod retire;
#[cfg(test)]
mod tests;

pub use retire::Retired;

use super::{Edge, EdgeKind, FrontEndUpdate, Keyframe, KeyframeId, SourceId};
use crate::config_check::{check_fields, is_not_negative, is_positive};
use crate::graph::{EdgeId, EdgeKernel, GraphError, Manifold, PoseGraph, is_rigid};
use crate::planar::information::{is_finite, planar_of, planar_part, squared_error};
use crate::planar::{
    LoopCloser, LoopConfig, LoopRefusal, LoopSearch, LoopView, PlanarConfig, PlanarError,
    PlanarOdometry, PlanarScan, PlanarUpdate,
};

/// x, y and yaw.
const PLANAR_DIRECTIONS: usize = 3;

/// Errors of [`FusionRunner`].
#[derive(Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum FusionError {
    #[error(transparent)]
    Planar(#[from] PlanarError),
    #[error(transparent)]
    Graph(#[from] GraphError),
    /// The update comes from the source of the runner's own lidar.
    #[error("source {} is the runner's own lidar", .0.0)]
    OwnSource(SourceId),
    /// A configuration field is out of range.
    #[error("invalid fusion configuration: {0}")]
    InvalidConfig(&'static str),
    /// The motion of the base is not finite.
    #[error("the motion of the base must be finite")]
    NonFiniteMotion,
    /// A motion of the base comes with a matrix that is no covariance: not
    /// symmetric, or with a negative variance in some direction.
    #[error("the covariance of the motion of the base is not positive semidefinite")]
    MotionCovariance,
}

/// Settings of a [`FusionRunner`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FusionConfig {
    pub planar: PlanarConfig,
    /// `None` closes no loops. The laser mount is taken from
    /// [`Self::planar`].
    pub loops: Option<LoopConfig>,
    /// Metres driven after a loop was closed before the next one is looked
    /// for: scans nearer than this see the same walls again.
    pub loop_spacing: f64,
    /// Wheels slip far more often than a Gaussian says. The kernel must be
    /// convex: another one lets a loop break the chain at one slip instead of
    /// spreading the drift.
    pub wheel_kernel: EdgeKernel,
    pub loop_kernel: EdgeKernel,
    /// A loop whose squared error in sigmas is above this after a solve is
    /// contradicted by the others, and is taken out.
    pub max_loop_error: f64,
    /// Takes an old keyframe of the lidar out of the graph, and its scan out of
    /// [`FusionRunner::scans`], once a loop ties it to a newer one at the same
    /// place, by the travel and the turn that make a keyframe. The oldest at a
    /// place stays, so that the map keeps its place. The lidar's keyframes
    /// then grow with the places seen and not with the way driven; those of
    /// other sources stay. A loop through a keyframe that is gone can no longer
    /// be taken out.
    pub retire_covered: bool,
    /// Of one solve.
    pub max_iterations: usize,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            planar: PlanarConfig::default(),
            loops: Some(LoopConfig::default()),
            loop_spacing: 1.0,
            wheel_kernel: EdgeKernel::new(RobustKernelKind::Huber, 3.0),
            loop_kernel: EdgeKernel::new(RobustKernelKind::Cauchy, 3.0),
            max_loop_error: LoopConfig::default().max_squared_error,
            retire_covered: false,
            max_iterations: 200,
        }
    }
}

impl FusionConfig {
    /// Checks the fields that no part of the runner checks itself. A NaN here
    /// would silently turn a check off.
    fn validate(&self) -> Result<(), FusionError> {
        check_fields(&[
            (is_not_negative(self.loop_spacing), "loop_spacing"),
            (is_positive(self.wheel_kernel.scale), "wheel_kernel"),
            (is_positive(self.loop_kernel.scale), "loop_kernel"),
            (is_not_negative(self.max_loop_error), "max_loop_error"),
            (self.max_iterations > 0, "max_iterations"),
        ])
        .map_err(FusionError::InvalidConfig)
    }
}

/// Where the base is after one input.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FusionUpdate {
    pub planar: PlanarUpdate,
    /// Corrected base in the map.
    pub pose: Pose3d,
    /// The odometry's frame in the map. The odometry frame is the base at the
    /// start, moved by the motions alone: smooth, but it drifts. This moves
    /// with every match, and jumps when a loop is closed.
    pub map_from_odom: Pose3d,
}

/// What a closed loop changed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Correction {
    /// Of the base as it is now: metres, and radians.
    pub shift: f64,
    pub turn: f64,
    /// Farthest any keyframe moved, metres.
    pub largest_shift: f64,
    /// Loops added, and loops taken out because others contradict them.
    pub closed: usize,
    pub dropped: usize,
    /// Of all solves of the graph for this correction.
    pub iterations: usize,
}

/// Where a front end's world lies in the map.
#[derive(Debug, Clone, Copy)]
struct Track {
    /// Its last keyframe, and the pose the front end gave it.
    keyframe: KeyframeId,
    pose: Pose3d,
}

type Scan = Keyframe<Arc<PlanarScan>>;

/// Runs the planar lidar front end, joins its keyframes and those of any other
/// front end in one [`PoseGraph`], and closes loops.
///
/// Every sensor counts once. Two keyframes that follow each other in time,
/// whatever their sources, are joined by one edge from the motion of the
/// wheels; the front ends' own edges, which hold nothing of that motion, lie
/// beside it.
///
/// A loop is looked for and the graph solved in a [`LoopTask`], away from the
/// scans:
///
/// ```no_run
/// # use kornia_slam::fusion::*;
/// # use kornia_slam::planar::PlanarScan;
/// # use kornia_sensors::wheel::PlanarMotion;
/// # fn run(scans: Vec<(PlanarScan, PlanarMotion)>) -> Result<(), FusionError> {
/// let mut runner = FusionRunner::new(FusionConfig::default())?;
/// for (scan, motion) in &scans {
///     let update = runner.process_scan(scan, motion)?;
///     println!("{:?}", update.pose.translation);
///     // On a robot: `run` on a background thread, `apply` once it is done.
///     if let Some(task) = runner.loop_task()
///         && let Some(correction) = runner.apply(task.run()?)?
///     {
///         println!("moved by {} m", correction.shift);
///     }
/// }
/// # Ok(())
/// # }
/// ```
pub struct FusionRunner {
    config: FusionConfig,
    planar: PlanarOdometry,
    closer: Option<LoopCloser>,
    /// Shared with the tasks: copied only if one still runs when it changes.
    graph: Arc<PoseGraph>,
    scans: Arc<Vec<Scan>>,
    /// For each scan that was not looked at for loops yet, the first one in the
    /// map it was matched against.
    held: Vec<usize>,
    tracks: HashMap<SourceId, Track>,
    last_node: Option<KeyframeId>,
    /// Motion of the base since the last node, and since the last scan.
    since_node: PlanarMotion,
    since_scan: PlanarMotion,
    odometry: PlanarMotion,
    /// The last base pose in the map, before any later correction.
    pose: Pose3d,
    /// Scans up to here were looked at for loops.
    searched: usize,
    /// Metres driven since a loop was closed.
    since_loop: f64,
    retired: Vec<Retired>,
    /// Stands for the poses since the last correction: the result of a task
    /// fits only the runner and the poses that the task was made from.
    state: Arc<()>,
}

impl FusionRunner {
    /// # Errors
    ///
    /// [`FusionError::InvalidConfig`] or [`FusionError::Planar`] if a field of
    /// the configuration is out of range.
    pub fn new(config: FusionConfig) -> Result<Self, FusionError> {
        config.validate()?;
        let planar = PlanarOdometry::new(config.planar.clone())?;
        let closer = config
            .loops
            .map(|loops| {
                let loops = LoopConfig {
                    laser_mount: config.planar.laser_mount,
                    ..loops
                };
                LoopCloser::new(loops, config.planar.resolution, config.planar.sigma)
            })
            .transpose()?;
        Ok(Self {
            planar,
            closer,
            graph: Arc::new(PoseGraph::new(Manifold::Planar)?),
            scans: Arc::new(Vec::new()),
            held: Vec::new(),
            tracks: HashMap::new(),
            last_node: None,
            since_node: PlanarMotion::IDENTITY,
            since_scan: PlanarMotion::IDENTITY,
            odometry: PlanarMotion::IDENTITY,
            pose: Pose3d::IDENTITY,
            searched: 0,
            since_loop: f64::INFINITY,
            retired: Vec::new(),
            state: Arc::new(()),
            config,
        })
    }

    /// Tracks one scan. `motion` is how the base moved since the last input of
    /// any kind, by the wheels, or by the wheels with the heading of a gyro that
    /// no other front end uses.
    ///
    /// Its covariance holds the error of the wheels' calibration too: that one
    /// has the same sign at every step, so it adds up along the chain. No motion
    /// between two keyframes is taken as better known than a tenth of a
    /// millimetre and of a milliradian.
    ///
    /// # Errors
    ///
    /// With [`FusionError::Planar`], [`FusionError::NonFiniteMotion`] and
    /// [`FusionError::MotionCovariance`] nothing has changed, so the next
    /// motion must start where this one did. With any other error the scan and
    /// the motion have been taken in.
    pub fn process_scan(
        &mut self,
        scan: &PlanarScan,
        motion: &PlanarMotion,
    ) -> Result<FusionUpdate, FusionError> {
        refuse_unusable(motion)?;
        let since_scan = self.since_scan.compose(motion);
        // Of the map this scan is matched against: it loses its oldest one after.
        let held = self.scans.len() - self.planar.map_scans();
        let planar = self.planar.process(scan, &since_scan)?;
        self.since_scan = PlanarMotion::IDENTITY;
        self.advance(motion);
        let update = self.planar.front_end_update(&planar);
        if let Some(keyframe) = &update.keyframe {
            // The front end needs the last one only, for its next edge.
            self.planar.forget_keyframes_before(keyframe.id.index);
            Arc::make_mut(&mut self.scans).push(keyframe.clone());
            if self.closer.is_some() {
                self.held.push(held);
            }
        }
        self.pose = self.join(&update)?;
        Ok(FusionUpdate {
            planar,
            pose: self.pose,
            map_from_odom: self.pose.compose(&self.odometry.delta_pose().inverse()),
        })
    }

    /// Adds what another front end made of its input. `motion` as in
    /// [`Self::process_scan`]; the front end's own guess must span the time since
    /// its own last input. The world of the front end starts at the base's pose
    /// at the start, as the lidar's does.
    ///
    /// # Errors
    ///
    /// [`FusionError`] if a pose, the edge or the motion is not usable. After a
    /// bad edge the keyframe is in the graph all the same, held by the wheels.
    pub fn process_update<D>(
        &mut self,
        update: &FrontEndUpdate<D>,
        motion: &PlanarMotion,
    ) -> Result<(), FusionError> {
        if let Some(keyframe) = &update.keyframe
            && keyframe.id.source == self.config.planar.source
        {
            return Err(FusionError::OwnSource(keyframe.id.source));
        }
        refuse_unusable(motion)?;
        self.advance(motion);
        self.since_scan = self.since_scan.compose(motion);
        self.join(update)?;
        Ok(())
    }

    fn advance(&mut self, motion: &PlanarMotion) {
        self.since_node = self.since_node.compose(motion);
        self.odometry = self.odometry.compose(motion);
    }

    /// Where the wheels say the base is, from the last node on.
    fn by_wheels(&self) -> Option<Pose3d> {
        let last = self.graph.pose(self.last_node?)?;
        Some(last.compose(&self.since_node.delta_pose()))
    }

    /// The pose of `update` in the map.
    fn corrected<D>(&self, update: &FrontEndUpdate<D>) -> Pose3d {
        let own = self.config.planar.source;
        let source = update.keyframe.as_ref().map_or(own, |k| k.id.source);
        let by_track = self.tracks.get(&source).and_then(|track| {
            let corrected = self.graph.pose(track.keyframe)?;
            Some(corrected.compose(&track.pose.inverse().compose(&update.pose)))
        });
        // The first of its source has no track.
        by_track.or_else(|| self.by_wheels()).unwrap_or(update.pose)
    }

    /// Puts the keyframe of `update` in the graph, with its edges, and returns
    /// the corrected pose of `update`.
    fn join<D>(&mut self, update: &FrontEndUpdate<D>) -> Result<Pose3d, FusionError> {
        let pose = self.corrected(update);
        let Some(keyframe) = &update.keyframe else {
            return Ok(pose);
        };
        let id = keyframe.id;
        let graph = Arc::make_mut(&mut self.graph);
        graph.add_keyframe(id, pose)?;
        // From here on the keyframe counts, whatever becomes of its edges.
        let last = self.last_node.replace(id);
        let motion = std::mem::replace(&mut self.since_node, PlanarMotion::IDENTITY);
        self.since_loop += motion.delta[0].hypot(motion.delta[1]);
        let track = Track {
            keyframe: id,
            pose: keyframe.pose,
        };
        let before = self.tracks.insert(id.source, track);

        let mut wheels = doubted(motion);
        // Where the lidar's match leaves a direction open, or cannot say how
        // much it fixes, its pose rests on the wheels already, and on what the
        // match still says: the wheels then hold that pose, not their own.
        let is_lidar = id.source == self.config.planar.source;
        let mut relative = before
            .filter(|track| is_lidar && Some(track.keyframe) == last)
            .map_or(motion.delta_pose(), |track| {
                track.pose.inverse().compose(&keyframe.pose)
            });
        let mut refused = None;
        if let Some(edge) = update.edge {
            let rank = graph
                .add_edge(edge, EdgeKernel::LEAST_SQUARES)
                .and_then(|added| Ok(graph.edge_fit(added)?.rank));
            match rank {
                Ok(rank) if Some(edge.from) == last => {
                    if rank == PLANAR_DIRECTIONS {
                        relative = motion.delta_pose();
                    }
                    wheels = slipped(&wheels, &edge);
                }
                Ok(_) => {}
                // The wheels must still hold the keyframe.
                Err(error) => refused = Some(error),
            }
        }
        if let Some((last, information)) = last.zip(information_of(wheels)) {
            let edge = Edge::new(last, id, relative, information, EdgeKind::Odometry);
            graph.add_edge(edge, self.config.wheel_kernel)?;
        }
        match refused {
            Some(error) => Err(error.into()),
            None => Ok(pose),
        }
    }

    /// Starts a new local map for the lidar, at the place the wheels give, and
    /// forgets the old one. For a front end that stays
    /// [`Lost`](crate::fusion::Health::Lost), as it does in a corridor, where no
    /// place looks like the only one. The robot must have got there on its wheels:
    /// if it was carried, the new map lies off by as much for good.
    ///
    /// The graph stays as it is. Its next keyframe hangs on the last one by the
    /// wheels alone, until a loop corrects it.
    ///
    /// # Errors
    ///
    /// [`FusionError::Planar`] if no grid reaches that far from the origin. Then
    /// nothing has changed.
    pub fn reset(&mut self) -> Result<(), FusionError> {
        let start = self.by_wheels().unwrap_or(self.pose);
        self.planar.reset(planar_of(&start))?;
        self.pose = start;
        // `start` has the wheels up to here: they are no prior for the next scan.
        // The last pose of the lidar was in the old map.
        self.since_scan = PlanarMotion::IDENTITY;
        self.tracks.remove(&self.config.planar.source);
        Ok(())
    }

    /// Corrected poses of the keyframes, body in the map, in the order they
    /// were added.
    pub fn keyframes(&self) -> &[(KeyframeId, Pose3d)] {
        self.graph.keyframes()
    }

    /// The scans of the lidar's keyframes, in time order: with
    /// [`Self::graph`]'s poses, a map.
    pub fn scans(&self) -> &[Keyframe<Arc<PlanarScan>>] {
        &self.scans
    }

    pub fn graph(&self) -> &PoseGraph {
        &self.graph
    }

    /// The keyframes that the last [`Correction`] took out, see
    /// [`FusionConfig::retire_covered`].
    pub fn retired(&self) -> &[Retired] {
        &self.retired
    }

    /// The search for loops at the keyframes since the last call; `None` when
    /// there is nothing to look for.
    pub fn loop_task(&mut self) -> Option<LoopTask> {
        let closer = self.closer.as_ref()?;
        let from = std::mem::replace(&mut self.searched, self.scans.len());
        let held = std::mem::take(&mut self.held);
        if from == self.scans.len() || self.since_loop < self.config.loop_spacing {
            return None;
        }
        Some(LoopTask {
            closer: closer.clone(),
            from,
            held,
            graph: Arc::clone(&self.graph),
            scans: Arc::clone(&self.scans),
            config: self.config.clone(),
            state: Arc::clone(&self.state),
        })
    }

    /// Takes the result of a [`LoopTask`]. Keyframes added since the task was
    /// made move with the last one it knew. `None` if no loop was closed or
    /// taken out, or if the task is of another runner or was made before the
    /// last correction.
    ///
    /// # Errors
    ///
    /// [`FusionError::Graph`] if a solved pose is not usable; the runner is
    /// unchanged.
    pub fn apply(&mut self, result: LoopResult) -> Result<Option<Correction>, FusionError> {
        let Some(solved) = result.solved else {
            return Ok(None);
        };
        if !Arc::ptr_eq(&result.state, &self.state) {
            return Ok(None);
        }
        let Some(&(last, last_solved)) = solved.poses.last() else {
            return Ok(None);
        };
        let graph = Arc::make_mut(&mut self.graph);
        let last_before = graph.pose(last).ok_or(GraphError::UnknownKeyframe(last))?;
        // The inverse is a transpose: what `last_before` is off a rotation by goes into every later
        // pose, and the next correction starts from one of those. Uncleaned it doubles each time.
        let moved = last_solved
            .compose(&last_before.inverse())
            .orthonormalized();
        let later: Vec<_> = graph.keyframes()[solved.poses.len()..]
            .iter()
            .map(|&(id, pose)| (id, moved.compose(&pose).orthonormalized()))
            .collect();
        // Every pose is checked before the first one moves: a graph moved in part is no graph.
        let poses = [solved.poses, later].concat();
        let mut largest_shift: f64 = 0.0;
        for (id, pose) in &poses {
            let before = graph.pose(*id).ok_or(GraphError::UnknownKeyframe(*id))?;
            if !is_rigid(pose) {
                return Err(GraphError::InvalidPose(*id).into());
            }
            let shift = (pose.translation - before.translation).length();
            largest_shift = largest_shift.max(shift);
        }
        for (id, pose) in poses {
            graph.set_pose(id, pose)?;
        }
        self.state = Arc::new(());
        if let Some(edge) = solved.closed {
            graph.add_edge(edge, self.config.loop_kernel)?;
            self.since_loop = 0.0;
        }
        for &id in &solved.dropped {
            graph.remove_edge(id)?;
        }
        let covered: Vec<_> = solved.retired.iter().map(|r| r.keyframe).collect();
        // The correction stands without it: what cannot be taken out stays for a later loop.
        let gone = graph.remove_keyframes(&covered).unwrap_or_default();
        let gone: HashSet<_> = gone.into_iter().collect();
        self.retired = solved.retired;
        self.retired.retain(|r| gone.contains(&r.keyframe));
        if !gone.is_empty() {
            Arc::make_mut(&mut self.scans).retain(|scan| !gone.contains(&scan.id));
            // They all lie before the map of any scan that was not looked at.
            self.searched -= gone.len();
            self.held.iter_mut().for_each(|held| *held -= gone.len());
        }
        let corrected = moved.compose(&self.pose).orthonormalized();
        let step = self.pose.inverse().compose(&corrected);
        self.pose = corrected;
        Ok(Some(Correction {
            shift: step.translation.length(),
            turn: step.rotation.x_axis.y.atan2(step.rotation.x_axis.x).abs(),
            largest_shift,
            closed: solved.closed.is_some().into(),
            dropped: solved.dropped.len(),
            iterations: solved.iterations,
        }))
    }
}

/// Of the motion between two keyframes, m² and rad²: a tenth of a millimetre
/// and of a milliradian, finer than wheels or a scan can tell.
const LEAST_VARIANCE: f64 = 1e-8;

/// `motion` with some doubt in every direction. A direction without any, or
/// with next to none beside the others, has no usable information: the edge
/// would hold nothing, and one free keyframe makes the graph refuse every solve.
fn doubted(motion: PlanarMotion) -> PlanarMotion {
    let covariance = motion.covariance + Mat3F64::IDENTITY * LEAST_VARIANCE;
    PlanarMotion {
        covariance,
        ..motion
    }
}

/// `None` unless the covariance is positive definite.
fn information_of(motion: PlanarMotion) -> Option<Mat6F64> {
    WheelOdomMeasurement::new(motion).information()
}

/// Finds what the graph would refuse, before the runner has taken anything in.
fn refuse_unusable(motion: &PlanarMotion) -> Result<(), FusionError> {
    if !is_finite(motion) {
        Err(FusionError::NonFiniteMotion)
    } else if information_of(doubted(*motion)).is_none() {
        Err(FusionError::MotionCovariance)
    } else {
        Ok(())
    }
}

/// `wheels` with the covariance that explains how far they are from `edge`, a
/// front end's own measurement of the same motion. In a slip the wheels are off
/// by many of their sigmas, and would bend the chain in every direction that
/// the front end does not hold firmly.
fn slipped(wheels: &PlanarMotion, edge: &Edge) -> PlanarMotion {
    let off = wheels.delta_pose().inverse().compose(&edge.relative);
    // The covariance is on the axes at the start of the motion.
    let turn = wheels.delta_pose().rotation;
    let covariance = turn.transpose() * wheels.covariance * turn;
    let squared = squared_error(
        Vec3F64::from_array(planar_of(&off)),
        &planar_part(&edge.information),
        &covariance,
    );
    let per_direction = squared / PLANAR_DIRECTIONS as f64;
    PlanarMotion {
        delta: wheels.delta,
        covariance: if per_direction > 1.0 && per_direction.is_finite() {
            wheels.covariance * per_direction
        } else {
            wheels.covariance
        },
    }
}

/// The search for loops at the newest keyframes, and the solve if there is
/// one: work for a background thread. It holds its own copy of all it needs.
pub struct LoopTask {
    closer: LoopCloser,
    from: usize,
    /// Of each scan from `from` on, as in [`FusionRunner`].
    held: Vec<usize>,
    graph: Arc<PoseGraph>,
    scans: Arc<Vec<Scan>>,
    config: FusionConfig,
    state: Arc<()>,
}

/// Result of a [`LoopTask`], for [`FusionRunner::apply`].
#[derive(Debug, Clone)]
pub struct LoopResult {
    /// What the search said at each keyframe it looked at.
    pub searches: Vec<(KeyframeId, LoopSearch)>,
    solved: Option<Solved>,
    state: Arc<()>,
}

#[derive(Debug, Clone)]
struct Solved {
    poses: Vec<(KeyframeId, Pose3d)>,
    /// The new loop, if the solve kept it.
    closed: Option<Edge>,
    /// Loops of the runner's graph that others contradict.
    dropped: Vec<EdgeId>,
    retired: Vec<Retired>,
    iterations: usize,
}

impl LoopTask {
    /// # Errors
    ///
    /// [`FusionError`] if the graph cannot be solved. The runner is unchanged,
    /// and goes on without this loop.
    pub fn run(mut self) -> Result<LoopResult, FusionError> {
        let state = Arc::clone(&self.state);
        let mut searches = Vec::new();
        let mut solved = None;
        for (at, held) in (self.from..).zip(self.held.clone()) {
            let search = self.search(at, held)?;
            searches.push((self.scans[at].id, search));
            if let LoopSearch::Closed(found) = search {
                // The scans after it see the same walls again.
                solved = self.close(found.edge)?;
                break;
            }
        }
        Ok(LoopResult {
            searches,
            solved,
            state,
        })
    }

    fn search(&mut self, at: usize, held: usize) -> Result<LoopSearch, FusionError> {
        let current = &self.scans[at];
        let nowhere = LoopSearch::Refused(LoopRefusal::NoCandidate);
        let Some(pose) = self.graph.pose(current.id) else {
            return Ok(nowhere);
        };
        let uncertainty = self.graph.uncertainty_of(current.id)?;
        let of: HashMap<KeyframeId, _> = self
            .graph
            .keyframes()
            .iter()
            .zip(uncertainty)
            .map(|(&(id, pose), uncertainty)| (id, (pose, uncertainty)))
            .collect();
        let old: Vec<LoopView> = self.scans[..at]
            .iter()
            .filter_map(|keyframe| {
                let &(pose, uncertainty) = of.get(&keyframe.id)?;
                Some(LoopView {
                    keyframe,
                    pose,
                    uncertainty,
                })
            })
            .collect();
        let held = self.scans[held].id;
        let held = old.partition_point(|view| view.keyframe.id.index < held.index);
        Ok(self.closer.search(current, pose, &old, held)?)
    }

    /// The first scan in the map that the front end matched `keyframe` against.
    fn held_by(&self, keyframe: KeyframeId) -> Option<usize> {
        let searched = self.scans.get(self.from..)?;
        let at = searched.iter().position(|scan| scan.id == keyframe)?;
        self.held.get(at).copied()
    }

    /// The graph with the loop `found`. `None` if it does not keep it and drops
    /// no older one: such a solve would still bend the chain wherever its own
    /// edges disagree, and that is not what a loop showed.
    fn close(self, found: Edge) -> Result<Option<Solved>, FusionError> {
        let solved = self.solve(found)?;
        let changed = solved.closed.is_some() || !solved.dropped.is_empty();
        Ok(changed.then_some(solved))
    }

    /// Solves with the loop `found`, and again without the worst loop for as
    /// long as one is contradicted.
    fn solve(self, found: Edge) -> Result<Solved, FusionError> {
        let held = self.held_by(found.to);
        let mut graph = Arc::unwrap_or_clone(self.graph);
        let new = graph.add_edge(found, self.config.loop_kernel)?;
        let mut closed = Some(found);
        let mut dropped = Vec::new();
        let mut iterations = 0;
        loop {
            iterations += graph.solve(self.config.max_iterations)?.iterations;
            let Some(worst) = worst_loop(&graph, self.config.max_loop_error)? else {
                break;
            };
            graph.remove_edge(worst)?;
            if worst == new {
                closed = None;
            } else {
                dropped.push(worst);
            }
        }
        let retired = match (closed, held) {
            (Some(edge), Some(held)) if self.config.retire_covered => {
                retire::covered(&graph, &self.scans, held, edge.to, &self.config.planar)?
            }
            _ => Vec::new(),
        };
        Ok(Solved {
            poses: graph.keyframes().to_vec(),
            closed,
            dropped,
            retired,
            iterations,
        })
    }
}

/// The loop with the largest squared error above `limit`.
fn worst_loop(graph: &PoseGraph, limit: f64) -> Result<Option<EdgeId>, GraphError> {
    let mut worst = None;
    let mut largest = limit;
    for (id, edge) in graph.edges() {
        if edge.kind != EdgeKind::Loop {
            continue;
        }
        let error = graph.edge_fit(id)?.squared_error;
        if error > largest {
            (worst, largest) = (Some(id), error);
        }
    }
    Ok(worst)
}
