//! Loop closing for one keyframe: place recognition, verification, episode
//! consistency, pose-graph optimization and map writeback.
//!
//! [`LoopCloser`] owns the bag-of-words database and the acceptance history,
//! and decides what happens to the map. It reports what the runtime must apply
//! to its own tracking state through [`LoopClosingOutcome`] rather than
//! reaching into it.

use crate::features::RBrief;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;

use crate::features::Descriptor;
use crate::loop_closure::counters::LoopCounters;
use crate::loop_closure::fusion_plan::{FusionOp, FusionSnapshot, apply_fusion};
use crate::loop_closure::place_recognition::{BowEncoder, Candidate, KeyFrameDatabase};
use crate::loop_closure::pose_graph::{max_gravity_alignment_error, unusable_reason};
use crate::loop_closure::worker::{LoopSolveJob, LoopSolveOutcome, LoopSolver, WorkerStopped};
use crate::loop_closure::{
    GateDecision, GraphManifold, InertialPgoContext, KeyframeLink, LoopCorrection,
    LoopEpisodeConfig, LoopEpisodeDecision, LoopEpisodeTracker, LoopFusionConfig, LoopGate,
    LoopMeasurement, LoopOdometryGate, LoopProposal, LoopTemporalConsistency,
    LoopVerificationConfig, OdometryConsistencyGate, PgoConfig, PgoError, PgoResult, PoseGraph,
    PoseGraphConfig, PoseGraphError, TemporalConsistencyGate, VerifiedLoopEdge, fuse_verified_loop,
    verify_loop_candidate,
};
use crate::mapping::Map;
use crate::mapping::map::KeyframePoseChange;
use crate::pose_conversion::apply_reference_pose_correction;

/// Verification, episode consistency, fusion and pose-graph settings of loop correction.
#[derive(Debug, Clone)]
pub struct LoopClosingConfig<D: Descriptor = RBrief> {
    pub episode: LoopEpisodeConfig,
    pub fusion: LoopFusionConfig<D::Distance>,
    pub verification: LoopVerificationConfig<D>,
    pub odometry_gate: LoopOdometryGate,
    pub temporal_consistency: LoopTemporalConsistency,
    pub optimizer: PgoConfig,
    /// Set from [`LoopClosingMode::Enabled`] when the system is built.
    ///
    /// [`LoopClosingMode::Enabled`]: crate::system::LoopClosingMode::Enabled
    pub graph: LoopGraphSettings,
}

impl Default for LoopClosingConfig {
    fn default() -> Self {
        Self {
            episode: LoopEpisodeConfig::default(),
            fusion: LoopFusionConfig::default(),
            verification: LoopVerificationConfig::default(),
            odometry_gate: LoopOdometryGate::default(),
            temporal_consistency: LoopTemporalConsistency::default(),
            optimizer: PgoConfig::default(),
            graph: LoopGraphSettings::default(),
        }
    }
}

/// How accepted loops are solved: a pose graph of the map's keyframes, built at every solve.
/// The default is `w * I` information from [`PgoConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct LoopGraphSettings {
    pub information: LoopGraphInformation,
}

/// The information odometry and loop edges carry in the pose graph.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LoopGraphInformation {
    /// `w * I` from [`PgoConfig`]: its scalar loop-edge weight, 1 on odometry edges.
    #[default]
    ScalarWeights,
    /// Odometry edges a random walk in path; loop edges at the verified pose's own noise
    /// (`loop_sigma_m`, `loop_sigma_rad`) under a Cauchy kernel at `loop_cauchy_scale` sigmas.
    /// Every field must be given.
    Drift {
        odometry: OdometryRandomWalk,
        loop_sigma_m: f64,
        loop_sigma_rad: f64,
        loop_cauchy_scale: f64,
    },
}

/// Odometry noise between keyframes as a random walk in path: `sigma = sqrt(rate * path)`, so a
/// chain of odometry edges has the same sigma whatever the keyframe spacing.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct OdometryRandomWalk {
    pub translation_m2_per_m: f64,
    /// Applied to every rotation axis; only yaw moves on a gravity manifold.
    pub rotation_rad2_per_m: f64,
    /// Conditioning floors for edges that barely move; small, because a per-edge floor
    /// compounds along the chain like density-dependent noise.
    pub floor_m: f64,
    pub floor_rad: f64,
}

/// Concise externally visible result of a loop-closure attempt.
#[derive(Debug, Clone)]
pub enum LoopClosureEvent {
    Accepted {
        edge: VerifiedLoopEdge,
        applied: bool,
    },
    PgoFailed {
        query_kf_idx: usize,
        candidate_kf_idx: usize,
        reason: String,
    },
}

/// Tracking state the loop closer reads but never owns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopClosingContext {
    pub pose_world_to_cam: Pose3d,
    pub velocity_world: Vec3F64,
    pub current_keyframe_idx: Option<usize>,
    /// While lost: the keyframe the last tracked pose was tracked against.
    pub loss_anchor_kf: Option<usize>,
    pub imu_initialized: bool,
    pub gravity_world: Vec3F64,
}

/// What the runtime must apply after a loop-closure attempt.
#[derive(Debug, Default)]
pub(crate) struct LoopClosingOutcome {
    /// The best place-recognition match, for the runtime's debug log.
    pub debug_message: Option<String>,
    /// One `[loop-gate]`, `[loop-temporal]` or `[loop-reject]` line per decision.
    pub gate_messages: Vec<String>,
    pub events: Vec<LoopClosureEvent>,
    /// Corrected `(pose_world_to_cam, velocity_world)`, set only when the map
    /// was actually corrected.
    pub tracking_correction: Option<(Pose3d, Vec3F64)>,
    /// The loss anchor keyframe's `(before, after)` pose of each applied
    /// correction that moved it, in order: the last tracked pose of a loss
    /// moves with them.
    pub loss_anchor_corrections: Vec<(Pose3d, Pose3d)>,
    pub pgo_applied: bool,
    /// The applied solve had stopped at its iteration cap.
    pub pgo_capped: bool,
    pub timing: LoopTiming,
    /// A loop was accepted and waits for a background solve.
    pub queued: bool,
    /// A background solve was written back (or discarded) this long after it was submitted.
    pub written_back: Option<Duration>,
}

impl LoopClosingOutcome {
    /// Adds a later outcome to this one: its messages and events after these, and its tracking
    /// correction, computed from where this one left the camera, in place of this one's.
    fn absorb(&mut self, later: Self) {
        self.gate_messages.extend(later.gate_messages);
        self.events.extend(later.events);
        if later.tracking_correction.is_some() {
            self.tracking_correction = later.tracking_correction;
        }
        self.loss_anchor_corrections
            .extend(later.loss_anchor_corrections);
        self.pgo_applied |= later.pgo_applied;
        self.pgo_capped |= later.pgo_capped;
        self.written_back = later.written_back.or(self.written_back);
    }
}

/// Where one loop-closure attempt spent its time, for the runtime's `[loop-time]` log.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct LoopTiming {
    /// BoW and database query.
    pub detect: Duration,
    /// Verification, gates and episode logic: everything not counted below.
    pub verify: Duration,
    /// Building the graph and the solve.
    pub solve: Duration,
    /// Map writeback, landmark geometry included.
    pub writeback: Duration,
    pub fuse: Duration,
    /// Copying the loop neighbourhoods at submit, on the calling thread.
    pub fuse_capture: Duration,
    /// The background fusion search on the solved snapshot, its operations and the stale ones.
    pub fuse_plan: Duration,
    pub fusion_ops: usize,
    pub fusion_stale: usize,
    pub graph_edges: usize,
    pub iterations: usize,
}

/// Place recognition and loop closing for every keyframe.
///
/// Keyframes are indexed even while correction is held back until inertial
/// initialization, so the database is complete by the time a closure is
/// allowed.
pub(crate) struct LoopCloser<D: Descriptor = RBrief> {
    vocabulary: Box<dyn BowEncoder<D>>,
    kf_database: KeyFrameDatabase,
    acceptance: LoopAcceptance<D>,
}

impl<D: Descriptor> LoopCloser<D> {
    /// `require_imu_initialized` holds correction back until inertial
    /// initialization.
    pub(crate) fn new(
        vocabulary: impl BowEncoder<D> + 'static,
        config: LoopClosingConfig<D>,
        require_imu_initialized: bool,
    ) -> Self {
        Self {
            vocabulary: Box::new(vocabulary),
            kf_database: KeyFrameDatabase::new(),
            acceptance: LoopAcceptance::new(config, require_imu_initialized),
        }
    }

    /// Records how keyframe `kf_idx` joins the keyframe before it in the pose graph, when
    /// tracked odometry does not join them.
    pub(crate) fn note_keyframe_gap(&mut self, kf_idx: usize, gap: KeyframeGap) {
        self.acceptance.gaps.insert(kf_idx, gap);
    }

    /// Keyframes of `map` that look like the given descriptors, best first,
    /// for relocalization. The database outlives map resets, so entries of
    /// keyframes no longer in the map are skipped.
    pub(crate) fn relocalization_candidates(
        &self,
        descriptors: &[D],
        map: &Map<D>,
        max_candidates: usize,
    ) -> Vec<usize> {
        let query = self.vocabulary.encode(descriptors);
        self.kf_database
            .detect_candidates(&query, &HashSet::new(), 0.0)
            .into_iter()
            .map(|candidate| candidate.kf_idx)
            .filter(|&kf_idx| map.get_keyframe(kf_idx).is_some())
            .take(max_candidates)
            .collect()
    }

    /// Indexes a freshly inserted keyframe for place recognition, queries the
    /// database for appearance-based loop candidates, and closes a verified
    /// loop when correction is allowed.
    ///
    /// Mirrors ORB-SLAM3's `LoopClosing::DetectLoop`: the acceptance threshold is
    /// the lowest BoW similarity to a covisible neighbour, and the covisibility
    /// set is excluded so only a revisited place can match. The query runs before
    /// this keyframe is added, so it never matches itself.
    pub(crate) fn on_keyframe(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        kf_idx: usize,
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        const MIN_COVIS_WEIGHT: usize = 15;
        let started = Instant::now();
        let Some(kf) = map.get_keyframe(kf_idx) else {
            return LoopClosingOutcome::default();
        };
        let bow = self.vocabulary.encode(&kf.frame.features.descriptors);
        if bow.0.is_empty() {
            return LoopClosingOutcome::default();
        }
        let neighbors = map.covisible_keyframes_min_weight(kf_idx, MIN_COVIS_WEIGHT);
        let candidates = self.kf_database.detect_loop_candidates(
            kf_idx,
            &bow,
            neighbors.iter().map(|&(nb_idx, _w)| nb_idx),
        );
        self.kf_database.add(kf_idx, bow);
        if !candidates.is_empty() {
            self.acceptance.counters.loop_candidate_keyframes += 1;
        }

        let debug_message = candidates.first().map(|best| {
            format!(
                "[loop] kf={kf_idx} matched kf={} score={:.3} shared_words={} ({} candidates)",
                best.kf_idx,
                best.score,
                best.shared_words,
                candidates.len()
            )
        });

        if self.acceptance.awaits_imu(context) {
            if !candidates.is_empty() {
                self.acceptance.counters.loop_awaiting_imu += 1;
            }
            return LoopClosingOutcome {
                debug_message,
                ..Default::default()
            };
        }
        let detect = started.elapsed();
        let mut outcome = self
            .acceptance
            .close(map, camera, kf_idx, &candidates, context);
        outcome.timing.detect = detect;
        self.acceptance.counters.record_outcome(&outcome);
        LoopClosingOutcome {
            debug_message,
            ..outcome
        }
    }

    /// Runs solves on `solver` instead of inline.
    pub(crate) fn with_solver(mut self, solver: LoopSolver<D>) -> Self {
        self.acceptance.solver = solver;
        self
    }

    /// Whether solves are written back at frame boundaries, through [`Self::on_frame`].
    pub(crate) fn runs_in_background(&self) -> bool {
        !self.acceptance.solver.is_synchronous()
    }

    /// At the end of a run: waits for the background solve in flight and writes it back, then
    /// solves and writes back the loops queued meanwhile, until none is left. Loops that cannot
    /// be written back for lack of a reference keyframe or of inertial initialization are
    /// reported unapplied.
    pub(crate) fn finish(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let outcome = self.acceptance.finish(map, camera, context);
        self.acceptance.counters.record_outcome(&outcome);
        outcome
    }

    /// Called at every frame boundary: writes back a finished background solve, then submits
    /// the loops accepted meanwhile.
    pub(crate) fn on_frame(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let outcome = self.acceptance.on_frame(map, camera, context);
        self.acceptance.counters.record_outcome(&outcome);
        outcome
    }

    /// Tallies since the closer was built. A background solve still in flight is not counted
    /// until it is written back.
    pub(crate) fn counters(&self) -> LoopCounters {
        self.acceptance.counters
    }
}

#[cfg(test)]
impl<D: Descriptor> LoopCloser<D> {
    pub(crate) fn correction_requires_imu(&self) -> bool {
        self.acceptance.require_imu_initialized
    }

    pub(crate) fn indexed_keyframes(&self) -> usize {
        self.kf_database.len()
    }

    pub(crate) fn verified_loop_count(&self) -> usize {
        self.acceptance.verified_loops.len()
    }

    pub(crate) fn gaps_for_test(&self) -> &HashMap<usize, KeyframeGap> {
        &self.acceptance.gaps
    }

    pub(crate) fn forget_departed_loops_for_test(&mut self, map: &Map<D>) {
        self.acceptance.forget_departed_loops(map);
    }

    /// What the closer does with a loop the episode tracker made ready, inline or queued.
    pub(crate) fn handle_accepted_for_test(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        representative: VerifiedLoopEdge,
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let mut outcome = LoopClosingOutcome::default();
        self.acceptance
            .handle_accepted(map, camera, representative, context, &mut outcome);
        outcome
    }

    /// Whether a background solve is running or waiting for its writeback.
    pub(crate) fn solve_in_flight(&self) -> bool {
        self.acceptance.solver.in_flight()
    }

    pub(crate) fn queued_for_test(&self) -> usize {
        self.acceptance.queued.len()
    }

    pub(crate) fn region_has_loop_for_test(&self, map: &Map<D>, candidate_order: usize) -> bool {
        self.acceptance.region_has_loop(map, candidate_order)
    }

    pub(crate) fn mark_verified_for_test(&mut self, a: usize, b: usize) {
        self.acceptance
            .verified_loop_pairs
            .insert(normalized_loop_pair(a, b));
    }
}

/// Verifies loop candidates and applies accepted closures to the map, keeping
/// the history that makes acceptance consistent across keyframes.
struct LoopAcceptance<D: Descriptor> {
    config: LoopClosingConfig<D>,
    require_imu_initialized: bool,
    episode_tracker: LoopEpisodeTracker,
    odometry_gate: OdometryConsistencyGate,
    temporal_gate: TemporalConsistencyGate,
    verified_loops: Vec<VerifiedLoopEdge>,
    verified_loop_pairs: HashSet<(usize, usize)>,
    /// Keyframes joined across a gap in tracked odometry; a culled one's gap moves to the next.
    gaps: HashMap<usize, KeyframeGap>,
    solver: LoopSolver<D>,
    /// Accepted loops waiting for a background solve; each reports `Accepted` at its writeback.
    queued: Vec<VerifiedLoopEdge>,
    /// The loops the solve in flight reports, and when it was submitted.
    in_flight: Vec<VerifiedLoopEdge>,
    submitted_at: Option<Instant>,
    /// Background results discarded in a row because the map changed world during the solve.
    discards: usize,
    /// The worker stopped: loops are still accepted, never corrected.
    stopped: bool,
    counters: LoopCounters,
}

/// A background result is discarded while the map keeps changing world under it, and the loops
/// are given up on after this many in a row.
const MAX_DISCARDS: usize = 3;

impl<D: Descriptor> LoopAcceptance<D> {
    fn new(config: LoopClosingConfig<D>, require_imu_initialized: bool) -> Self {
        let episode_tracker = LoopEpisodeTracker::new(config.episode);
        let odometry_gate = OdometryConsistencyGate(config.odometry_gate);
        let temporal_gate =
            TemporalConsistencyGate::new(config.temporal_consistency, config.episode);
        Self {
            config,
            require_imu_initialized,
            episode_tracker,
            odometry_gate,
            temporal_gate,
            verified_loops: Vec::new(),
            verified_loop_pairs: HashSet::new(),
            gaps: HashMap::new(),
            solver: LoopSolver::Synchronous,
            queued: Vec::new(),
            in_flight: Vec::new(),
            submitted_at: None,
            discards: 0,
            stopped: false,
            counters: LoopCounters::default(),
        }
    }

    /// Whether correction is held back until inertial initialization.
    fn awaits_imu(&self, context: LoopClosingContext) -> bool {
        self.require_imu_initialized && !context.imu_initialized
    }

    /// Verifies `candidates` against `kf_idx`, and on an accepted closure
    /// optimizes the pose graph, corrects the map and fuses the loop, inline or in the
    /// background.
    fn close(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        kf_idx: usize,
        candidates: &[Candidate],
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let started = Instant::now();
        let mut outcome = LoopClosingOutcome::default();
        if let Some(representative) =
            self.accept(map, camera, kf_idx, candidates, context, &mut outcome)
        {
            self.handle_accepted(map, camera, representative, context, &mut outcome);
        }
        let timing = &mut outcome.timing;
        timing.verify = started
            .elapsed()
            .saturating_sub(timing.solve + timing.writeback + timing.fuse + timing.fuse_capture);
        outcome
    }

    /// Verification, the gates and episode consistency: the loop to close, once an episode is
    /// ready.
    fn accept(
        &mut self,
        map: &Map<D>,
        camera: &PinholeCamera,
        kf_idx: usize,
        candidates: &[Candidate],
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) -> Option<VerifiedLoopEdge> {
        for candidate in candidates {
            let pair = normalized_loop_pair(kf_idx, candidate.kf_idx);
            if self.verified_loop_pairs.contains(&pair) {
                continue;
            }
            let edge = match verify_loop_candidate(
                map,
                camera,
                kf_idx,
                candidate.kf_idx,
                &self.config.verification,
            ) {
                Ok(edge) => edge,
                Err(reject) => {
                    self.counters.loop_verify_rejects += 1;
                    outcome.gate_messages.push(format!(
                        "[loop-reject] kf={kf_idx} candidate={} stage=verify {reject:?}",
                        candidate.kf_idx
                    ));
                    continue;
                }
            };
            let query_order = map
                .keyframes()
                .iter()
                .position(|keyframe| keyframe.frame.idx == kf_idx)
                .expect("verified query keyframe must be in the map");
            let candidate_order = map
                .keyframes()
                .iter()
                .position(|keyframe| keyframe.frame.idx == candidate.kf_idx)
                .expect("verified candidate keyframe must be in the map");
            let gravity = context.imu_initialized.then_some(context.gravity_world);
            // Only the gates read the correction, and it walks the whole loop span.
            let gated = self.odometry_gate.is_enabled() || self.temporal_gate.is_enabled();
            let correction = gated
                .then(|| loop_correction(map, query_order, candidate_order, &edge, gravity))
                .flatten();
            if let Some(correction) = correction {
                let proposal = LoopProposal {
                    edge: &edge,
                    correction,
                    query_order,
                    candidate_order,
                };
                let log = &mut outcome.gate_messages;
                if let GateDecision::Reject(_) = self.odometry_gate.decide(&proposal, log) {
                    self.counters.loop_odometry_rejects += 1;
                    continue;
                }
                if self.temporal_gate.is_enabled()
                    && !self.region_has_loop(map, candidate_order)
                    && self.temporal_gate.decide(&proposal, log) == GateDecision::Hold
                {
                    self.counters.loop_temporal_holds += 1;
                    break;
                }
            }
            let decision = self
                .episode_tracker
                .observe(query_order, candidate_order, edge.clone());
            return match decision {
                LoopEpisodeDecision::Ready { representative, .. } => {
                    if self.ready_representative_still_accepted(
                        map,
                        &representative,
                        &edge,
                        gravity,
                        kf_idx,
                        candidate.kf_idx,
                        outcome,
                    ) {
                        self.counters.loop_episodes_ready += 1;
                        Some(representative)
                    } else {
                        None
                    }
                }
                held => {
                    self.counters.loop_episode_holds += 1;
                    outcome.gate_messages.push(format!(
                        "[loop-reject] kf={kf_idx} candidate={} stage=episode {held:?}",
                        candidate.kf_idx
                    ));
                    None
                }
            };
        }
        None
    }

    /// Re-checks an earlier episode representative against the current map and
    /// odometry gate before accepting it into the pose graph.
    #[allow(clippy::too_many_arguments)]
    fn ready_representative_still_accepted(
        &mut self,
        map: &Map<D>,
        representative: &VerifiedLoopEdge,
        current_edge: &VerifiedLoopEdge,
        gravity: Option<Vec3F64>,
        kf_idx: usize,
        candidate_kf_idx: usize,
        outcome: &mut LoopClosingOutcome,
    ) -> bool {
        if !self.odometry_gate.is_enabled() || representative == current_edge {
            return true;
        }
        let order_of = |idx: usize| {
            map.keyframes()
                .iter()
                .position(|keyframe| keyframe.frame.idx == idx)
        };
        let correction = order_of(representative.query_kf_idx)
            .zip(order_of(representative.candidate_kf_idx))
            .and_then(|(query_order, candidate_order)| {
                loop_correction(map, query_order, candidate_order, representative, gravity)
                    .map(|correction| (query_order, candidate_order, correction))
            });
        let Some((query_order, candidate_order, correction)) = correction else {
            outcome.gate_messages.push(format!(
                "[loop-reject] kf={kf_idx} candidate={candidate_kf_idx} stage=odometry_gate representative={}~{} outside map",
                representative.query_kf_idx, representative.candidate_kf_idx,
            ));
            self.episode_tracker.clear_ready();
            return false;
        };
        let proposal = LoopProposal {
            edge: representative,
            correction,
            query_order,
            candidate_order,
        };
        match self
            .odometry_gate
            .decide(&proposal, &mut outcome.gate_messages)
        {
            GateDecision::Reject(reason) => {
                outcome.gate_messages.push(format!(
                    "[loop-reject] kf={kf_idx} candidate={candidate_kf_idx} stage=odometry_gate representative={}~{} {reason}",
                    representative.query_kf_idx, representative.candidate_kf_idx,
                ));
                self.episode_tracker.clear_ready();
                self.counters.loop_odometry_rejects += 1;
                false
            }
            GateDecision::Accept | GateDecision::Hold => true,
        }
    }

    /// Drops the loops whose keyframes left the map, as a reset or a keyframe removal leaves
    /// them: a graph built from the map has no node for them, so they would refuse every later
    /// solve. A departed keyframe's gap moves to the next live keyframe, whose edge now spans it,
    /// and a relocalization whose found keyframe departed points at a live keyframe of the same
    /// odometry chain, or with none becomes a re-seed at the jump's sigmas.
    fn forget_departed_loops(&mut self, map: &Map<D>) {
        let live = |kf: usize| map.get_keyframe(kf).is_some();
        self.verified_loops
            .retain(|edge| live(edge.query_kf_idx) && live(edge.candidate_kf_idx));
        self.verified_loop_pairs
            .retain(|&(a, b)| live(a) && live(b));
        let found_live = |gap: &KeyframeGap| match *gap {
            KeyframeGap::Relocalized { found_kf, .. } => live(found_kf),
            KeyframeGap::Reseeded { .. } => true,
        };
        if self
            .gaps
            .iter()
            .all(|(&kf, gap)| live(kf) && found_live(gap))
        {
            return;
        }
        let mut departed: Vec<(usize, KeyframeGap)> = self
            .gaps
            .iter()
            .filter(|&(&kf, _)| !live(kf))
            .map(|(&kf, &gap)| (kf, gap))
            .collect();
        // Newest first, so a gap already moved to `next` is always the newer one it follows:
        // the map iterates in no order.
        departed.sort_unstable_by_key(|&(kf, _)| std::cmp::Reverse(kf));
        // Chain bounds as noted: a culled segment start moves its gap into its own chain. One
        // entry per gap, which the map already holds.
        let mut chain_starts: Vec<usize> = self.gaps.keys().copied().collect();
        chain_starts.sort_unstable();
        self.gaps.retain(|&kf, _| live(kf));
        for (kf, gap) in departed {
            // Keyframe indices grow in map order; past the last keyframe nothing spans the gap.
            let Some(next) = map
                .keyframes()
                .iter()
                .map(|keyframe| keyframe.frame.idx)
                .find(|&idx| idx > kf)
            else {
                continue;
            };
            self.gaps
                .entry(next)
                .and_modify(|kept| *kept = gap.followed_by(*kept))
                .or_insert(gap);
        }
        // The measurement is rebuilt from map poses at each solve, so any live keyframe of the
        // found keyframe's own odometry chain serves; another chain drifted on its own.
        let indices = || map.keyframes().iter().map(|keyframe| keyframe.frame.idx);
        for gap in self.gaps.values_mut() {
            let KeyframeGap::Relocalized { found_kf, .. } = gap else {
                continue;
            };
            if live(*found_kf) {
                continue;
            }
            match chain_neighbour(&chain_starts, *found_kf, indices) {
                Some(idx) => *found_kf = idx,
                None => *gap = gap.without_found_keyframe(),
            }
        }
    }

    /// Remembers an accepted loop, so its pair is never verified again and its edge joins every
    /// later solve.
    fn record(&mut self, edge: VerifiedLoopEdge) {
        self.verified_loop_pairs.insert(normalized_loop_pair(
            edge.query_kf_idx,
            edge.candidate_kf_idx,
        ));
        self.verified_loops.push(edge);
    }

    /// Closes `representative` inline, or queues it for the worker.
    fn handle_accepted(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        representative: VerifiedLoopEdge,
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) {
        if self.solver.is_synchronous() {
            self.forget_departed_loops(map);
            self.close_loop(map, camera, representative, context, outcome);
        } else if self.stopped {
            // No solve will run: report the loop now rather than queue it forever.
            outcome.events.push(LoopClosureEvent::Accepted {
                edge: representative.clone(),
                applied: false,
            });
            self.record(representative);
        } else {
            self.record(representative.clone());
            self.queued.push(representative);
            outcome.queued = true;
            self.submit_queued(map, camera, context, outcome);
        }
    }

    /// Solves the graph with `representative` and every earlier loop inline, corrects the map
    /// when the solve is usable, and records the loop either way.
    fn close_loop(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        representative: VerifiedLoopEdge,
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) {
        let mut loops = self.verified_loops.clone();
        loops.push(representative.clone());
        let solved = self.solve_job(map, loops, context, None).run();
        self.apply_synchronous(map, camera, solved, &representative, context, outcome);
        outcome.events.push(LoopClosureEvent::Accepted {
            edge: representative.clone(),
            applied: outcome.pgo_applied,
        });
        self.record(representative);
    }

    /// The solve of `loops` (the last is the newest), detached from the map: the keyframe poses
    /// as they are now.
    fn solve_job(
        &self,
        map: &Map<D>,
        loops: Vec<VerifiedLoopEdge>,
        context: LoopClosingContext,
        fusion: Option<FusionSnapshot<D>>,
    ) -> LoopSolveJob<D> {
        LoopSolveJob {
            world_epoch: map.world_epoch(),
            keyframe_poses: keyframe_poses(map),
            gaps: self.gaps.clone(),
            loops,
            optimizer: self.config.optimizer.clone(),
            settings: self.config.graph,
            inertial: context.imu_initialized.then_some(InertialPgoContext {
                gravity_world: context.gravity_world,
            }),
            fusion,
        }
    }

    /// The inline path: the snapshot is the live map, so the solved poses are written as they
    /// are.
    fn apply_synchronous(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        solved: LoopSolveOutcome,
        representative: &VerifiedLoopEdge,
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) {
        outcome.timing.solve = solved.solve_time;
        outcome.timing.graph_edges = solved.graph_edges;
        let failed = |reason: String| LoopClosureEvent::PgoFailed {
            query_kf_idx: representative.query_kf_idx,
            candidate_kf_idx: representative.candidate_kf_idx,
            reason,
        };
        let result = match solved.solved {
            Ok(result) => result,
            Err(error) => return outcome.events.push(failed(error.to_string())),
        };
        outcome.timing.iterations = result.iterations;
        if !result.usable {
            return outcome
                .events
                .push(failed(result.unusable_reason.unwrap_or_default()));
        }
        let tracking_correction = context
            .current_keyframe_idx
            .and_then(|reference_kf_idx| {
                pose_graph_reference_correction(
                    reference_kf_idx,
                    &result.keyframe_indices,
                    &result.original_poses,
                    &result.optimized_poses,
                )
            })
            .map(|(reference_before, reference_after, world)| {
                (
                    apply_reference_pose_correction(
                        context.pose_world_to_cam,
                        reference_before,
                        reference_after,
                    ),
                    world.rotation * context.velocity_world,
                )
            });
        let Some((pose, velocity)) = tracking_correction else {
            return outcome.events.push(failed(
                "current reference keyframe is outside the PGO snapshot".into(),
            ));
        };
        let writeback_started = Instant::now();
        let written = map.apply_pose_graph_correction(
            &result.keyframe_indices,
            &result.original_poses,
            &result.optimized_poses,
        );
        outcome.timing.writeback = writeback_started.elapsed();
        if let Err(error) = written {
            return outcome
                .events
                .push(failed(format!("live map correction rejected: {error}")));
        }
        let fuse_started = Instant::now();
        fuse_verified_loop(map, camera, representative, &self.config.fusion);
        outcome.timing.fuse = fuse_started.elapsed();
        outcome.tracking_correction = Some((pose, velocity));
        let anchor = context.loss_anchor_kf.and_then(|anchor| {
            let node = result
                .keyframe_indices
                .iter()
                .position(|&kf| kf == anchor)?;
            let before = *result.original_poses.get(node)?;
            Some((before, map.get_keyframe(anchor)?.frame.pose_world_to_cam))
        });
        outcome.loss_anchor_corrections.extend(anchor);
        outcome.pgo_applied = true;
        outcome.pgo_capped = result.capped;
    }

    /// Submits every queued loop as one solve when none is in flight: loops accepted during a
    /// solve coalesce into the next, which is never aborted. Queued loops wait for inertial
    /// initialization, as [`LoopCloser::on_keyframe`] holds new ones back.
    fn submit_queued(
        &mut self,
        map: &Map<D>,
        camera: &PinholeCamera,
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) {
        if self.stopped
            || self.queued.is_empty()
            || self.solver.in_flight()
            || self.awaits_imu(context)
            || reference_keyframe(map, context).is_none()
        {
            return;
        }
        self.forget_departed_loops(map);
        self.report_departed_queued(map, outcome);
        if self.queued.is_empty() {
            return;
        }
        let capture_started = Instant::now();
        let fusion = FusionSnapshot::capture(map, camera, &self.queued, &self.config.fusion);
        outcome.timing.fuse_capture = capture_started.elapsed();
        let job = self.solve_job(map, self.verified_loops.clone(), context, Some(fusion));
        self.in_flight = std::mem::take(&mut self.queued);
        self.submitted_at = Some(Instant::now());
        self.counters.loop_solves_submitted += 1;
        if let Err(WorkerStopped) = self.solver.submit(job) {
            self.stop(outcome);
        }
    }

    /// Reports the queued loops whose keyframes left the map unapplied: the solve drops their
    /// edges, so it cannot apply them.
    fn report_departed_queued(&mut self, map: &Map<D>, outcome: &mut LoopClosingOutcome) {
        let live = |kf: usize| map.get_keyframe(kf).is_some();
        let (live_loops, departed): (Vec<_>, Vec<_>) = std::mem::take(&mut self.queued)
            .into_iter()
            .partition(|edge| live(edge.query_kf_idx) && live(edge.candidate_kf_idx));
        self.queued = live_loops;
        let Some(newest) = departed.last() else {
            return;
        };
        outcome.events.push(LoopClosureEvent::PgoFailed {
            query_kf_idx: newest.query_kf_idx,
            candidate_kf_idx: newest.candidate_kf_idx,
            reason: "loop keyframe left the map before its solve".into(),
        });
        outcome
            .events
            .extend(departed.into_iter().map(|edge| LoopClosureEvent::Accepted {
                edge,
                applied: false,
            }));
    }

    fn on_frame(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let mut outcome = LoopClosingOutcome::default();
        match self.solver.poll() {
            Ok(Some(solved)) => self.apply_background(map, camera, solved, context, &mut outcome),
            Ok(None) => {}
            Err(WorkerStopped) => self.stop(&mut outcome),
        }
        self.submit_queued(map, camera, context, &mut outcome);
        outcome
    }

    fn finish(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        mut context: LoopClosingContext,
    ) -> LoopClosingOutcome {
        let mut finished = LoopClosingOutcome::default();
        loop {
            let mut outcome = LoopClosingOutcome::default();
            match self.solver.wait() {
                Ok(Some(solved)) => {
                    self.apply_background(map, camera, solved, context, &mut outcome)
                }
                Ok(None) => {}
                Err(WorkerStopped) => self.stop(&mut outcome),
            }
            self.submit_queued(map, camera, context, &mut outcome);
            // The next writeback moves the camera from where this one put it.
            if let Some((pose, velocity)) = outcome.tracking_correction {
                context.pose_world_to_cam = pose;
                context.velocity_world = velocity;
            }
            finished.absorb(outcome);
            if !self.solver.in_flight() {
                break;
            }
        }
        let unapplied = std::mem::take(&mut self.queued);
        if let Some(newest) = unapplied.last() {
            let reason = if self.awaits_imu(context) {
                "inertial initialization pending at the end of the run"
            } else {
                "no reference keyframe at the end of the run"
            };
            finished.events.push(LoopClosureEvent::PgoFailed {
                query_kf_idx: newest.query_kf_idx,
                candidate_kf_idx: newest.candidate_kf_idx,
                reason: reason.into(),
            });
        }
        finished.events.extend(
            unapplied
                .into_iter()
                .map(|edge| LoopClosureEvent::Accepted {
                    edge,
                    applied: false,
                }),
        );
        finished
    }

    /// The worker is gone: loop correction stays off, and tracking carries on uncorrected.
    fn stop(&mut self, outcome: &mut LoopClosingOutcome) {
        self.stopped = true;
        self.submitted_at = None;
        let mut loops = std::mem::take(&mut self.in_flight);
        loops.append(&mut self.queued);
        let (query_kf_idx, candidate_kf_idx) = loops
            .last()
            .map_or((0, 0), |edge| (edge.query_kf_idx, edge.candidate_kf_idx));
        outcome.events.push(LoopClosureEvent::PgoFailed {
            query_kf_idx,
            candidate_kf_idx,
            reason: "loop-closing worker stopped; loop correction is off".into(),
        });
        outcome
            .events
            .extend(loops.into_iter().map(|edge| LoopClosureEvent::Accepted {
                edge,
                applied: false,
            }));
    }

    /// Writes a finished background solve back at a frame boundary. A result from another world
    /// is discarded and its loops queued again; anything else reports every loop it carried.
    fn apply_background(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        solved: LoopSolveOutcome,
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) {
        outcome.timing.solve = solved.solve_time;
        outcome.timing.graph_edges = solved.graph_edges;
        outcome.timing.fuse_plan = solved.fusion_plan_time;
        outcome.timing.fusion_ops = solved.fusion_ops.len();
        outcome.written_back = self
            .submitted_at
            .take()
            .map(|submitted| submitted.elapsed());
        let report = std::mem::take(&mut self.in_flight);
        let Some(newest) = report.last().cloned() else {
            return;
        };
        if reference_keyframe(map, context).is_none() {
            // Between keyframes nothing tells the camera which correction to take: the loops
            // wait for the next reference keyframe and a fresh solve.
            self.counters.loop_solves_requeued += 1;
            self.queued.splice(0..0, report);
            return;
        }
        let failed = |reason: String| LoopClosureEvent::PgoFailed {
            query_kf_idx: newest.query_kf_idx,
            candidate_kf_idx: newest.candidate_kf_idx,
            reason,
        };
        if solved.world_epoch != map.world_epoch() {
            self.counters.loop_solves_discarded += 1;
            self.discards += 1;
            if self.discards < MAX_DISCARDS {
                self.queued.splice(0..0, report);
                return;
            }
            self.discards = 0;
            outcome.events.push(failed(format!(
                "the map changed world during {MAX_DISCARDS} solves in a row"
            )));
        } else {
            self.discards = 0;
            match solved.solved {
                Ok(result) => {
                    outcome.timing.iterations = result.iterations;
                    let written = match result.unusable_reason.clone() {
                        Some(reason) => Err(reason),
                        None => self.write_back(
                            map,
                            camera,
                            &result,
                            solved.world_epoch,
                            &solved.fusion_ops,
                            context,
                            outcome,
                        ),
                    };
                    if let Err(reason) = written {
                        outcome.events.push(failed(reason));
                    }
                }
                Err(error) => outcome.events.push(failed(error.to_string())),
            }
        }
        let applied = outcome.pgo_applied;
        outcome.events.extend(
            report
                .into_iter()
                .map(|edge| LoopClosureEvent::Accepted { edge, applied }),
        );
    }

    /// Moves the live map by the solve, then the tracking state by the correction the camera's
    /// view takes ([`viewed_correction`]), and applies the fusion planned on the solve.
    #[allow(clippy::too_many_arguments)]
    fn write_back(
        &mut self,
        map: &mut Map<D>,
        camera: &PinholeCamera,
        result: &PgoResult,
        world_epoch: u64,
        fusion: &[FusionOp],
        context: LoopClosingContext,
        outcome: &mut LoopClosingOutcome,
    ) -> Result<(), String> {
        let reference = reference_keyframe(map, context)
            .ok_or("current reference keyframe is not in the map")?;
        let seen = local_landmark_references(map, reference);
        let writeback_started = Instant::now();
        let written = map.apply_graph_correction(
            world_epoch,
            &result.keyframe_indices,
            &result.original_poses,
            &result.optimized_poses,
        );
        outcome.timing.writeback = writeback_started.elapsed();
        let written = written.map_err(|error| format!("live map correction rejected: {error}"))?;
        outcome.pgo_applied = true;
        outcome.pgo_capped = result.capped;
        outcome.loss_anchor_corrections.extend(
            written
                .keyframes
                .iter()
                .find(|change| Some(change.kf_idx) == context.loss_anchor_kf)
                .map(|change| (change.before, change.after)),
        );
        if let Some(change) = viewed_correction(
            &written.keyframes,
            reference,
            &seen,
            context.pose_world_to_cam,
        ) {
            if change.kf_idx != reference {
                outcome.gate_messages.push(format!(
                    "[loop-view] reference kf={reference} follows kf={}: most of its local map does",
                    change.kf_idx
                ));
            }
            let world = change.after.inverse().compose(&change.before);
            outcome.tracking_correction = Some((
                apply_reference_pose_correction(
                    context.pose_world_to_cam,
                    change.before,
                    change.after,
                ),
                world.rotation * context.velocity_world,
            ));
        }
        let fuse_started = Instant::now();
        let fused = apply_fusion(map, camera, fusion, &self.config.fusion);
        outcome.timing.fuse = fuse_started.elapsed();
        outcome.timing.fusion_stale = fused.stale;
        Ok(())
    }

    /// Whether an accepted loop, both its keyframes still in the map, already matched a keyframe
    /// within the episode neighbourhood of `candidate_order`.
    fn region_has_loop(&self, map: &Map<D>, candidate_order: usize) -> bool {
        let radius = self.config.episode.candidate_neighborhood_radius;
        self.verified_loops.iter().any(|accepted| {
            map.get_keyframe(accepted.query_kf_idx).is_some()
                && map
                    .keyframes()
                    .iter()
                    .position(|keyframe| keyframe.frame.idx == accepted.candidate_kf_idx)
                    .is_some_and(|order| order.abs_diff(candidate_order) <= radius)
        })
    }
}

/// Tracking's reference keyframe, when it is in the map.
fn reference_keyframe<D: Descriptor>(map: &Map<D>, context: LoopClosingContext) -> Option<usize> {
    context
        .current_keyframe_idx
        .filter(|&kf_idx| map.get_keyframe(kf_idx).is_some())
}

/// The keyframes whose views make up the camera's local map: the reference keyframe and its
/// best covisible neighbours, as tracking's local map selects them.
const VIEWED_NEIGHBOURS: usize = 10;
const VIEWED_MIN_COVISIBILITY: usize = 15;

/// Where a correction may move the camera centre and still count as the same correction (m).
const VIEWED_AGREEMENT_M: f64 = 0.01;

/// For every live landmark of the reference keyframe's local map, the keyframe it moves with.
fn local_landmark_references<D: Descriptor>(map: &Map<D>, reference: usize) -> Vec<usize> {
    let mut keyframes = vec![reference];
    keyframes.extend(
        map.covisible_keyframes_min_weight(reference, VIEWED_MIN_COVISIBILITY)
            .into_iter()
            .take(VIEWED_NEIGHBOURS)
            .map(|(kf, _)| kf),
    );
    let mut seen = HashSet::new();
    keyframes
        .iter()
        .filter_map(|&kf| map.get_keyframe(kf))
        .flat_map(|keyframe| keyframe.map_point_by_desc_idx.iter().flatten())
        .filter(|&&landmark| seen.insert(landmark))
        .filter_map(|&landmark| map.map_points().get(landmark))
        .filter(|point| !point.culled)
        .map(|point| point.keyframe_idx)
        .collect()
}

/// The keyframe whose correction the camera takes from a background writeback: the one most
/// landmarks of its local map move like, judged by where each would move the camera centre.
///
/// A landmark moves with its own reference keyframe. After loop fusion much of the local map is
/// referenced by keyframes of the earlier visit, which a later solve may barely move while the
/// current reference keyframe moves by the full correction. Tracking then puts the camera back on
/// those landmarks, so moving it by the reference keyframe alone makes the tracked pose jump. The
/// reference keyframe's correction is kept whenever at least as many landmarks agree with it as
/// with any other.
fn viewed_correction(
    changes: &[KeyframePoseChange],
    reference: usize,
    landmark_references: &[usize],
    camera: Pose3d,
) -> Option<KeyframePoseChange> {
    let change = |kf: usize| changes.iter().find(|change| change.kf_idx == kf).copied();
    let correction =
        |kf: usize| change(kf).map(|change| change.after.inverse().compose(&change.before));
    let reference_correction = correction(reference)?;
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for &kf in landmark_references {
        match counts.iter_mut().find(|(seen, _)| *seen == kf) {
            Some((_, count)) => *count += 1,
            None => counts.push((kf, 1)),
        }
    }
    let centre = camera.camera_centre();
    let moved: Vec<(usize, Vec3F64, usize)> = counts
        .into_iter()
        .filter_map(|(kf, count)| Some((kf, correction(kf)?.transform_point(&centre), count)))
        .collect();
    let support = |to: Vec3F64| -> usize {
        moved
            .iter()
            .filter(|(_, other, _)| (*other - to).length() <= VIEWED_AGREEMENT_M)
            .map(|(_, _, count)| count)
            .sum()
    };
    let reference_support = support(reference_correction.transform_point(&centre));
    let best = moved
        .iter()
        .map(|&(kf, to, _)| (support(to), std::cmp::Reverse(kf)))
        .max();
    match best {
        Some((count, std::cmp::Reverse(kf))) if count > reference_support => change(kf),
        _ => change(reference),
    }
}

/// The correction `edge` would apply, over the keyframe path between its ends.
fn loop_correction<D: Descriptor>(
    map: &Map<D>,
    query_order: usize,
    candidate_order: usize,
    edge: &VerifiedLoopEdge,
    gravity: Option<Vec3F64>,
) -> Option<LoopCorrection> {
    let keyframes = map.keyframes();
    let pose = |order: usize| keyframes.get(order).map(|kf| kf.frame.pose_world_to_cam);
    let span = candidate_order.min(query_order)..=candidate_order.max(query_order);
    Some(LoopCorrection::measure(
        pose(candidate_order)?,
        pose(query_order)?,
        keyframes
            .get(span)?
            .iter()
            .map(|kf| kf.frame.pose_world_to_cam),
        edge,
        gravity,
    ))
}

/// The map's keyframes in map order with their world-to-camera poses: what a solve reads.
pub(super) fn keyframe_poses<D: Descriptor>(map: &Map<D>) -> Vec<(usize, Pose3d)> {
    map.keyframes()
        .iter()
        .map(|keyframe| (keyframe.frame.idx, keyframe.frame.pose_world_to_cam))
        .collect()
}

/// Builds the pose graph of `keyframes` (map order, world-to-camera), each joined across its
/// entry in `gaps` as the gap says, adds `loops` (the last is the new one) and solves. A loop
/// whose keyframe is not among `keyframes` is refused.
pub(super) fn solve_in_graph(
    keyframes: &[(usize, Pose3d)],
    gaps: &HashMap<usize, KeyframeGap>,
    loops: &[VerifiedLoopEdge],
    config: &PgoConfig,
    settings: LoopGraphSettings,
    inertial: Option<InertialPgoContext>,
) -> Result<PgoResult, PgoError> {
    let information = settings.information;
    let solver = |error: PoseGraphError| PgoError::Solver(error.to_string());
    if keyframes.len() < 2 {
        return Err(PgoError::TooFewKeyframes);
    }
    if loops.is_empty() {
        return Err(PgoError::MissingLoopKeyframe);
    }
    let mut graph = PoseGraph::new(snapshot_graph_config(config, information, inertial));
    let (sigma_m, sigma_rad) = loop_sigmas(config, information);
    for &(kf, pose) in keyframes {
        match gaps.get(&kf) {
            Some(gap) => {
                let link = gap_link(&graph, gap, &pose, (sigma_m, sigma_rad));
                graph.add_linked_keyframe(kf, pose, link)
            }
            None => graph.add_keyframe(kf, pose),
        }
        .map_err(solver)?;
    }
    let measured = loops.iter().map(|edge| {
        let measurement = LoopMeasurement {
            candidate_to_query: edge.candidate_to_query,
            sigma_m,
            sigma_rad,
        };
        (edge.candidate_kf_idx, edge.query_kf_idx, measurement)
    });
    let report = graph
        .add_loop_edges(measured)
        .map_err(|error| match error {
            PoseGraphError::UnknownKeyframe(_) => PgoError::MissingLoopKeyframe,
            error => PgoError::Solver(error.to_string()),
        })?;
    let (keyframe_indices, original_poses, optimized_poses) = graph.poses_before_after();
    let gravity_error = inertial.map(|context| {
        max_gravity_alignment_error(&original_poses, &optimized_poses, context.gravity_world)
    });
    let unusable_reason = unusable_reason(
        report.converged,
        report.iterations,
        config.max_iterations,
        (report.cost_before, report.cost_after),
        (report.loop_residual_before, report.loop_residual_after),
        gravity_error,
    );
    Ok(PgoResult {
        keyframe_indices,
        original_poses,
        optimized_poses,
        iterations: report.iterations,
        usable: unusable_reason.is_none(),
        capped: !report.converged && unusable_reason.is_none(),
        unusable_reason,
    })
}

/// How a keyframe joins the one before it in map order when tracked odometry does not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum KeyframeGap {
    /// Re-seeded after a loss, or relocalized across a jump, at a pose this uncertain relative
    /// to the keyframe before it; the edge keeps at least the drift sigmas.
    Reseeded { sigma_m: f64, sigma_rad: f64 },
    /// Relocalized against `found_kf` after a give-up: nothing measured the step from the
    /// keyframe before, so the keyframe joins `found_kf` by a loop edge instead. The sigmas
    /// bound the jump from the coasted pose, for an edge from the keyframe before once no
    /// keyframe can stand in for `found_kf`.
    Relocalized {
        found_kf: usize,
        sigma_m: f64,
        sigma_rad: f64,
    },
}

impl KeyframeGap {
    /// The gap of a keyframe whose edge spans `self` and then the newer `later`, never less
    /// uncertain than either: a later relocalization keeps its found keyframe, a later re-seed
    /// leaves the pose as uncertain as itself, and each sigma is the larger of the two.
    pub(crate) fn followed_by(self, later: Self) -> Self {
        let (m, r) = self.sigmas();
        match later {
            Self::Reseeded { sigma_m, sigma_rad } => Self::Reseeded {
                sigma_m: sigma_m.max(m),
                sigma_rad: sigma_rad.max(r),
            },
            Self::Relocalized {
                found_kf,
                sigma_m,
                sigma_rad,
            } => Self::Relocalized {
                found_kf,
                sigma_m: sigma_m.max(m),
                sigma_rad: sigma_rad.max(r),
            },
        }
    }

    /// The `(sigma_m, sigma_rad)` the gap bounds its jump by.
    fn sigmas(self) -> (f64, f64) {
        match self {
            Self::Reseeded { sigma_m, sigma_rad }
            | Self::Relocalized {
                sigma_m, sigma_rad, ..
            } => (sigma_m, sigma_rad),
        }
    }

    /// The gap once no keyframe can stand in for a relocalization's found one: an edge from the
    /// keyframe before, which measures the jump as motion, so it takes the jump's sigmas.
    pub(crate) fn without_found_keyframe(self) -> Self {
        match self {
            Self::Relocalized {
                sigma_m, sigma_rad, ..
            } => Self::Reseeded { sigma_m, sigma_rad },
            reseeded => reseeded,
        }
    }
}

/// The nearest live keyframe of `found_kf`'s odometry chain, newer first. A chain runs from the
/// gap key at or below `found_kf` (ascending `chain_starts`) to just before the next one;
/// `indices` yields the live keyframes in map order.
fn chain_neighbour<I>(
    chain_starts: &[usize],
    found_kf: usize,
    indices: impl Fn() -> I,
) -> Option<usize>
where
    I: DoubleEndedIterator<Item = usize>,
{
    let above = chain_starts.partition_point(|&start| start <= found_kf);
    let end = chain_starts.get(above).copied().unwrap_or(usize::MAX);
    let start = above.checked_sub(1).map_or(0, |i| chain_starts[i]);
    indices()
        .find(|&idx| idx > found_kf && idx < end)
        .or_else(|| indices().rev().find(|&idx| idx >= start && idx < found_kf))
}

/// The edge `gap` makes into its keyframe at world-to-camera `pose`, in `graph` as built so far;
/// a relocalization's edge takes the loop sigmas.
pub(super) fn gap_link(
    graph: &PoseGraph,
    gap: &KeyframeGap,
    pose: &Pose3d,
    loop_sigmas: (f64, f64),
) -> KeyframeLink {
    match *gap {
        KeyframeGap::Reseeded { sigma_m, sigma_rad } => {
            KeyframeLink::Bridged { sigma_m, sigma_rad }
        }
        // The found keyframe is older, so it has a node unless it left the map since
        // `forget_departed_loops` re-pointed the gap.
        KeyframeGap::Relocalized { found_kf, .. } => match graph.node_of_keyframe(found_kf) {
            Some(from) => KeyframeLink::Jump {
                from,
                measurement: LoopMeasurement {
                    candidate_to_query: Pose3d::between(&graph.nodes()[from.0].snapshot, pose),
                    sigma_m: loop_sigmas.0,
                    sigma_rad: loop_sigmas.1,
                },
            },
            None => gap_link(graph, &gap.without_found_keyframe(), pose, loop_sigmas),
        },
    }
}

/// The loop edges' `(sigma_m, sigma_rad)` at `information`.
fn loop_sigmas(config: &PgoConfig, information: LoopGraphInformation) -> (f64, f64) {
    match information {
        LoopGraphInformation::ScalarWeights => {
            let sigma = 1.0 / f64::from(config.loop_edge_weight);
            (sigma, sigma)
        }
        LoopGraphInformation::Drift {
            loop_sigma_m,
            loop_sigma_rad,
            ..
        } => (loop_sigma_m, loop_sigma_rad),
    }
}

/// Scalar weights put `sigma = 1 / w = 1` on odometry edges; `Drift` makes them its random walk.
pub(super) fn snapshot_graph_config(
    config: &PgoConfig,
    information: LoopGraphInformation,
    inertial: Option<InertialPgoContext>,
) -> PoseGraphConfig {
    let (walk_m2_per_m, walk_rad2_per_m, min_sigma_m, min_sigma_rad, loop_cauchy_scale) =
        match information {
            LoopGraphInformation::ScalarWeights => (0.0, 0.0, 1.0, 1.0, None),
            LoopGraphInformation::Drift {
                odometry,
                loop_cauchy_scale,
                ..
            } => (
                odometry.translation_m2_per_m,
                odometry.rotation_rad2_per_m,
                odometry.floor_m,
                odometry.floor_rad,
                Some(loop_cauchy_scale),
            ),
        };
    PoseGraphConfig {
        manifold: inertial.map_or(GraphManifold::Se3, |context| {
            GraphManifold::Gravity(context.gravity_world)
        }),
        walk_m2_per_m,
        walk_rad2_per_m,
        min_sigma_m,
        min_sigma_rad,
        loop_cauchy_scale,
        max_iterations: config.max_iterations,
        cost_tolerance: config.cost_tolerance,
        gradient_tolerance: config.gradient_tolerance,
        initial_lambda: config.initial_lambda,
    }
}

fn normalized_loop_pair(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

#[cfg(test)]
fn pose_graph_tracking_correction(
    current_pose: Pose3d,
    reference_kf_idx: usize,
    keyframe_indices: &[usize],
    poses_before: &[Pose3d],
    poses_after: &[Pose3d],
) -> Option<Pose3d> {
    let (reference_before, reference_after, _) = pose_graph_reference_correction(
        reference_kf_idx,
        keyframe_indices,
        poses_before,
        poses_after,
    )?;
    Some(apply_reference_pose_correction(
        current_pose,
        reference_before,
        reference_after,
    ))
}

fn pose_graph_reference_correction(
    reference_kf_idx: usize,
    keyframe_indices: &[usize],
    poses_before: &[Pose3d],
    poses_after: &[Pose3d],
) -> Option<(Pose3d, Pose3d, Pose3d)> {
    let node = keyframe_indices
        .iter()
        .position(|&keyframe_idx| keyframe_idx == reference_kf_idx)?;
    let reference_before = *poses_before.get(node)?;
    let reference_after = *poses_after.get(node)?;
    let world_correction = reference_after.inverse().compose(&reference_before);
    Some((reference_before, reference_after, world_correction))
}

#[cfg(test)]
mod tests {
    use super::LoopClosingConfig;
    use super::{
        LoopAcceptance, LoopClosingContext, pose_graph_reference_correction,
        pose_graph_tracking_correction,
    };
    use crate::loop_closure::place_recognition::Candidate;
    use crate::mapping::Map;
    use crate::pose_conversion::apply_reference_pose_correction;
    use kornia_3d::camera::PinholeCamera;
    use kornia_3d::pose::Pose3d;
    use kornia_algebra::{SO3F64, Vec3F64};

    fn assert_pose_close(actual: Pose3d, expected: Pose3d) {
        assert!((actual.translation - expected.translation).length() < 1e-10);
        for (actual, expected) in actual
            .rotation
            .to_cols_array()
            .iter()
            .zip(expected.rotation.to_cols_array())
        {
            assert!((actual - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn reference_pose_correction_preserves_relative_camera_pose() {
        let reference_before = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.3)).matrix(),
            Vec3F64::new(-1.0, 0.5, 0.2),
        );
        let relative_pose = Pose3d::new(
            SO3F64::exp(Vec3F64::new(-0.15, 0.05, 0.2)).matrix(),
            Vec3F64::new(-0.5, 0.1, 0.3),
        );
        let current_before = relative_pose.compose(&reference_before);
        let reference_after = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.25, 0.1, -0.1)).matrix(),
            Vec3F64::new(-2.0, -0.3, 0.8),
        );

        let corrected =
            apply_reference_pose_correction(current_before, reference_before, reference_after);

        assert_pose_close(Pose3d::between(&reference_after, &corrected), relative_pose);
    }

    #[test]
    fn pose_graph_tracking_correction_uses_current_reference_keyframe() {
        let reference_before = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.1, -0.2, 0.3)).matrix(),
            Vec3F64::new(-1.0, 0.5, 0.2),
        );
        let reference_after = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.25, 0.1, -0.1)).matrix(),
            Vec3F64::new(-2.0, -0.3, 0.8),
        );
        let relative_pose = Pose3d::new(
            SO3F64::exp(Vec3F64::new(-0.15, 0.05, 0.2)).matrix(),
            Vec3F64::new(-0.5, 0.1, 0.3),
        );
        let current_before = relative_pose.compose(&reference_before);

        let corrected = pose_graph_tracking_correction(
            current_before,
            20,
            &[10, 20],
            &[Pose3d::IDENTITY, reference_before],
            &[Pose3d::IDENTITY, reference_after],
        )
        .unwrap();

        assert_pose_close(Pose3d::between(&reference_after, &corrected), relative_pose);
        assert!(
            pose_graph_tracking_correction(
                current_before,
                99,
                &[10, 20],
                &[Pose3d::IDENTITY, reference_before],
                &[Pose3d::IDENTITY, reference_after],
            )
            .is_none()
        );
    }

    #[test]
    fn pose_graph_reference_correction_rotates_live_world_velocity() {
        let yaw = SO3F64::exp(Vec3F64::new(0.0, 0.4, 0.0)).matrix();
        let reference_before = Pose3d::IDENTITY;
        let reference_after = Pose3d::new(yaw.transpose(), Vec3F64::ZERO);
        let (_, _, correction) = pose_graph_reference_correction(
            20,
            &[10, 20],
            &[Pose3d::IDENTITY, reference_before],
            &[Pose3d::IDENTITY, reference_after],
        )
        .unwrap();
        let velocity = Vec3F64::new(1.0, 0.2, -0.5);

        let corrected = correction.rotation * velocity;

        assert!((corrected - yaw * velocity).length() < 1e-10);
    }

    fn test_camera() -> PinholeCamera {
        PinholeCamera {
            fx: 400.0,
            fy: 400.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn context() -> LoopClosingContext {
        LoopClosingContext {
            pose_world_to_cam: Pose3d::IDENTITY,
            velocity_world: Vec3F64::new(1.0, 0.0, 0.0),
            current_keyframe_idx: Some(0),
            loss_anchor_kf: None,
            imu_initialized: false,
            gravity_world: Vec3F64::new(0.0, 0.0, -9.81),
        }
    }

    /// An attempt that verifies nothing must leave the runtime's tracking state
    /// alone: no correction to apply, no PGO, nothing to report.
    #[test]
    fn outcome_is_inert_when_no_candidate_verifies() {
        let mut closer = LoopAcceptance::new(LoopClosingConfig::default(), false);
        let mut map = Map::new();
        let candidates = [Candidate {
            kf_idx: 7,
            shared_words: 40,
            score: 0.9,
        }];

        let outcome = closer.close(&mut map, &test_camera(), 3, &candidates, context());

        assert!(outcome.tracking_correction.is_none());
        assert!(!outcome.pgo_applied);
        assert!(outcome.events.is_empty());
    }

    /// With no candidates at all the closer must not touch the map or report.
    #[test]
    fn outcome_is_inert_without_candidates() {
        let mut closer = LoopAcceptance::new(LoopClosingConfig::default(), false);
        let mut map = Map::new();

        let outcome = closer.close(&mut map, &test_camera(), 0, &[], context());

        assert!(outcome.tracking_correction.is_none());
        assert!(!outcome.pgo_applied);
        assert!(outcome.events.is_empty());
        assert_eq!(map.keyframes().len(), 0);
    }

    /// A correction the runtime applies must move the pose and rotate the world
    /// velocity by the same world correction.
    #[test]
    fn reference_correction_yields_pose_and_velocity_together() {
        let yaw = SO3F64::exp(Vec3F64::new(0.0, 0.3, 0.0)).matrix();
        let reference_before = Pose3d::IDENTITY;
        let reference_after = Pose3d::new(yaw.transpose(), Vec3F64::ZERO);
        let (before, after, world) =
            pose_graph_reference_correction(4, &[4], &[reference_before], &[reference_after])
                .expect("reference keyframe is in the snapshot");

        let pose = apply_reference_pose_correction(Pose3d::IDENTITY, before, after);
        let velocity = world.rotation * Vec3F64::new(1.0, 0.0, 0.0);

        assert_pose_close(pose, reference_after);
        assert!((velocity.length() - 1.0).abs() < 1e-10);
        assert!(velocity.x < 1.0);
    }
}
