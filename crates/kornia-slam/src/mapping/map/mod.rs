//! Map storage and the operations that read and change it.
//!
//! [`Map`] owns the keyframes, map points, IMU factors and the world epoch;
//! nothing else stores them. Entities live beside it as [`Keyframe`] and
//! [`MapPoint`], and every operation is an inherent `impl Map` block under the
//! private `ops` module, grouped by responsibility:
//!
//! | Group | Examples |
//! |---|---|
//! | `mutation` | `insert_keyframe`, `insert_landmark`, `link_observation`, `apply_insertion`, `merge_map_points` |
//! | `correction` | `apply_pose_graph_correction`, `apply_graph_correction`, `apply_inertial_alignment`, `apply_ba_update` |
//! | `geometry` | derived landmark geometry and the refresh set each correction owes |
//! | `removal` | `remove_keyframe` — the IMU chain through it is merged, never cut |
//! | `queries` | `covisible_keyframes`, `covisible_keyframes_min_weight` — thresholds belong to consumers |
//! | `snapshot` | `ba_snapshot` — owned, immutable copies of a BA window |
//!
//! ## Invariants
//!
//! A link exists on both sides or neither: a keyframe feature holding landmark
//! `L` implies `L` holds a matching [`LandmarkObservation`], and vice versa.
//! Within one keyframe, a feature holds at most one landmark and a landmark is
//! seen through at most one feature. Conflicts with either rule are refused
//! with a typed error; re-stating a link that already exists is a no-op, not an
//! error.
//!
//! Landmark deletion is logical. `remove_landmark` clears every referencing feature and
//! marks the landmark culled; its slot, observation records and derived
//! geometry stay in place, so readers must check `culled`. Landmark ids are
//! stable indices held inside keyframes, so the vector is never compacted and a
//! retired id is never reused.
//! Unlinking the last observation retires the landmark; unlinking the reference
//! observation promotes the smallest remaining `(keyframe, feature)` in its
//! place.
//!
//! Keyframes, unlike landmarks, are removed physically by `remove_keyframe`.
//! Their ids are frame indices, so the remaining ids keep their meaning; only
//! slot positions shift, and slots are never held across a lock release.
//!
//! Ids are valid for the current map lifetime only. `clear_active` is a whole-
//! map reset that invalidates every previous id and advances the world epoch;
//! ids are not unique across resets.
//!
//! [`Map::apply_insertion`] validates a whole batch — against the live map and
//! against the request's own claims — before its first write, so a rejected
//! request leaves entities, links, counters, factors and the epoch untouched.
//! That is validation-before-write, not rollback: it does not survive a panic,
//! and the map is never cloned to provide it. Single-operation methods share
//! the same primitives, so the two cannot drift apart.
//!
//! Callers are unaffected by the grouping: the methods stay inherent on `Map`,
//! so `map.keyframes()` and `map::MapPoint` resolve exactly as before. Culling
//! policy lives in [`crate::mapping::culling`], BA selection and solving in
//! [`crate::mapping::ba`], and scheduling in
//! [`crate::mapping::local_mapping`].

mod imu_factor;
mod keyframe;
mod map_point;
mod ops;

use crate::features::RBrief;
use crate::features::ScalePyramid;
use crate::mapping::ba::marginalization::MarginalPrior;

pub use imu_factor::ImuFactor;
pub use keyframe::Keyframe;
pub use map_point::{LandmarkObservation, MapPoint, ObservationKey};
pub(crate) use ops::PriorUpdate;
pub use ops::{
    BaSnapshot, BaUpdate, BaUpdateError, BaWindow, GraphCorrectionResult, InertialAlignment,
    InertialAlignmentError, KeyframeBaCorrection, KeyframePoseChange, KeyframeVelocity,
    LocalBaMerge, LocalBaMergeResult, LocalBaStats, MapPointMergeResult, PoseGraphCorrectionError,
    PoseGraphCorrectionResult,
};
pub use ops::{
    InsertionResult, LandmarkSeed, LandmarkTarget, MapInsertion, MapMutationError, ObservationLink,
};
pub use ops::{KeyframeRemoval, KeyframeRemovalError, StillNeighbour, StillSide};

/// In-memory map storage for keyframes and persistent map points, over
/// descriptor type `D` (ORB's by default).
#[derive(Debug, Clone)]
pub struct Map<D = RBrief> {
    keyframes: Vec<Keyframe<D>>,
    map_points: Vec<MapPoint<D>>,
    imu_factors: Vec<ImuFactor>,
    // Incremented whenever the map's world coordinate frame changes. Local BA
    // snapshots from an older epoch must never be merged into the new frame.
    world_epoch: u64,
    scale_pyramid: ScalePyramid,
    /// The marginal prior the last `BoundaryPrior::Marginal` local solve left,
    /// valid only in its own world epoch.
    marginal_prior: Option<MarginalPrior>,
    /// Keyframes removed so far. A merge captured before a removal drops the
    /// prior it carries: it may have been eliminated over the removed keyframe.
    keyframe_removals: u64,
    /// Tracking resets and give-up re-seeds so far: local mapping starts the
    /// online calibration of the map that follows one from the factory value.
    resets: u64,
    /// Product of the scales inertial alignments applied to the world.
    world_scale: f64,
}

impl Default for Map {
    fn default() -> Self {
        Self::new()
    }
}

impl<D> Map<D> {
    /// Creates an empty map whose keyframe octaves index `scale_pyramid`.
    pub fn with_scale_pyramid(scale_pyramid: ScalePyramid) -> Self {
        Self {
            keyframes: Vec::new(),
            map_points: Vec::new(),
            imu_factors: Vec::new(),
            world_epoch: 0,
            scale_pyramid,
            marginal_prior: None,
            keyframe_removals: 0,
            resets: 0,
            world_scale: 1.0,
        }
    }

    /// The pyramid keyframe octaves and landmark scale predictions refer to.
    pub fn scale_pyramid(&self) -> ScalePyramid {
        self.scale_pyramid
    }
}

impl Map {
    /// Creates an empty map for ORB features.
    pub fn new() -> Self {
        Self::with_scale_pyramid(ScalePyramid::ORB)
    }
}

impl<D> Map<D> {
    /// Returns all keyframes.
    pub fn keyframes(&self) -> &[Keyframe<D>] {
        &self.keyframes
    }

    /// Numeric writeback over stored keyframes, for correction and bundle
    /// adjustment.
    ///
    /// Private to this module tree — `map` and its descendants. Everything
    /// outside changes structure only through the canonical operations, which
    /// keep both sides of every link in step.
    fn keyframes_mut(&mut self) -> &mut [Keyframe<D>] {
        &mut self.keyframes
    }

    /// Returns the keyframe with frame index `idx`, if present.
    pub fn get_keyframe(&self, idx: usize) -> Option<&Keyframe<D>> {
        self.keyframes.iter().find(|kf| kf.frame.idx == idx)
    }

    /// Mutable access to one stored keyframe, for numeric writeback. Private
    /// for the same reason as [`Map::keyframes_mut`].
    fn get_keyframe_mut(&mut self, idx: usize) -> Option<&mut Keyframe<D>> {
        self.keyframes.iter_mut().find(|kf| kf.frame.idx == idx)
    }

    /// Returns all map points.
    pub fn map_points(&self) -> &[MapPoint<D>] {
        &self.map_points
    }

    /// Numeric writeback over stored landmarks.
    ///
    /// Private, like the keyframe accessors above. A slice rather than the
    /// `Vec` narrows the damage — no push or remove — but does not prevent it:
    /// `swap` and `sort` would still reassign landmark identities without
    /// repairing the associations that index them, so this stays inside the
    /// module tree where every caller is auditable.
    fn map_points_mut(&mut self) -> &mut [MapPoint<D>] {
        &mut self.map_points
    }

    /// Returns the number of persistent map points.
    pub fn num_map_points(&self) -> usize {
        self.map_points.len()
    }

    /// Returns the number of non-culled (active) map points.
    pub fn num_active_map_points(&self) -> usize {
        self.map_points.iter().filter(|mp| !mp.culled).count()
    }

    /// Advances whenever the map's world frame changes; a result computed from an older epoch
    /// belongs to another world.
    pub(crate) fn world_epoch(&self) -> u64 {
        self.world_epoch
    }

    /// Product of the scales every inertial alignment so far applied to the
    /// world; a length measured at scale `a` is `world_scale / a` times
    /// longer now.
    pub fn world_scale(&self) -> f64 {
        self.world_scale
    }

    /// Counts a tracking reset or give-up re-seed.
    pub(crate) fn note_reset(&mut self) {
        self.resets = self.resets.wrapping_add(1);
    }

    /// The stored marginal prior, if it was built in the current world epoch.
    pub(crate) fn marginal_prior(&self) -> Option<&MarginalPrior> {
        self.marginal_prior
            .as_ref()
            .filter(|prior| prior.world_epoch == self.world_epoch)
    }

    /// Returns all keyframe-to-keyframe IMU factors in insertion order.
    pub fn imu_factors(&self) -> &[ImuFactor] {
        &self.imu_factors
    }
}

#[cfg(test)]
pub(crate) mod tests;
