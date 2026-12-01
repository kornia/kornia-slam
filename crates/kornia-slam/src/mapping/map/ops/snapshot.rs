//! Owned inputs and numerical updates for optimization outside the map lock.
//!
//! Capture has no window or solver policy: mapping chooses a [`BaWindow`], the
//! map copies exactly those entities, and correction applies the numeric result.

use crate::features::Descriptor;
use crate::features::RBrief;
use crate::features::ScalePyramid;
use crate::mapping::ba::marginalization::MarginalPrior;
use crate::mapping::ba::online_calibration::OnlineCalibrationState;
use crate::mapping::ba::outlier_erase::{ErasedTested, OutlierLink};
use crate::mapping::map::{ImuFactor, Keyframe, LocalBaMerge, Map, MapPoint};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, Vec3F64};
use kornia_sensors::imu::{ImuBias, PreintegratedImu};
use std::collections::HashSet;

/// The entities a BA capture copies, chosen by `mapping::ba`.
#[derive(Debug, Clone, Default)]
pub struct BaWindow {
    /// Keyframe slots in [`Map::keyframes`] order.
    pub keyframe_slots: Vec<usize>,
    /// Landmark ids.
    pub landmark_ids: Vec<usize>,
}

/// Consistent map inputs captured under the caller's map lock.
///
/// Holds only the entities of one [`BaWindow`], so capture cost follows the
/// window rather than the map. Keyframes keep map insertion order; landmarks
/// are sorted by id. IMU edges are those joining two captured keyframes.
#[derive(Debug, Clone)]
pub struct BaSnapshot<D = RBrief> {
    pub(super) keyframes: Vec<Keyframe<D>>,
    pub(super) landmark_ids: Vec<usize>,
    pub(super) map_points: Vec<MapPoint<D>>,
    pub(super) imu_factors: Vec<ImuFactor>,
    pub(super) world_epoch: u64,
    pub(super) scale_pyramid: ScalePyramid,
    pub(super) marginal_prior: Option<MarginalPrior>,
    pub(super) keyframe_removals: u64,
    pub(super) map_resets: u64,
}

/// Estimated quantities for a captured keyframe; identity stays in the snapshot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyframeBaState {
    pub pose_world_to_cam: Pose3d,
    pub velocity_world: Vec3F64,
    pub imu_bias: ImuBias,
}

/// Numerical output tied to its immutable capture and world epoch.
///
/// Only numeric estimates and refreshed preintegrations can be published;
/// observations, landmark lifetimes and other live structure are never copied
/// back. An unchanged update is still an accepted local-mapping completion.
#[derive(Debug)]
pub struct BaUpdate<D = RBrief> {
    pub(crate) keyframes: Vec<KeyframeBaState>,
    pub(crate) map_points: Vec<Vec3F64>,
    pub(crate) imu_preintegrations: Vec<PreintegratedImu>,
    pub(crate) snapshot: BaSnapshot<D>,
    pub(crate) solve_stats: Option<LocalBaStats>,
    /// The newest keyframe's id and marginal covariance, when the solve was
    /// asked for it.
    pub(crate) newest_marginal: Option<(usize, Mat15F64)>,
    /// Window observations the solution rejected, for the erase after an
    /// accepted merge; empty unless the solve was asked to test them.
    pub(crate) outlier_links: Vec<OutlierLink>,
    pub(crate) erase_tested: ErasedTested,
    /// What the merge does with the map's marginal prior.
    pub(crate) prior_update: PriorUpdate,
    /// Whether [`Map::apply_ba_update`] carries the result to keyframes
    /// inserted after the snapshot.
    pub(crate) merge: LocalBaMerge,
    /// Gravity and `T_bc` of a VI-BA solve, with which that merge re-predicts
    /// their velocities.
    pub(crate) merge_inertial: Option<(Vec3F64, Option<Pose3d>)>,
    /// The online calibration estimate the next solve starts from, kept by
    /// the local-mapping worker once this update merges; `None` from a solve
    /// without calibration states.
    pub(crate) online_calibration: Option<OnlineCalibrationState>,
}

/// What merging a local solve does with the map's marginal prior.
#[derive(Debug, Clone, Default)]
pub(crate) enum PriorUpdate {
    /// Leave it as it is.
    #[default]
    Keep,
    /// Store this one; boxed, as the prior is 2 kB.
    Set(Box<MarginalPrior>),
    /// Drop it: it sits on a keyframe the solve freed and moved.
    Clear,
}

/// What a local solve did, for the caller to log; set by
/// `mapping::ba::run_local_inertial_ba` when its solver ran.
/// `#[non_exhaustive]`, so a figure can be added without a semver break.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[non_exhaustive]
pub struct LocalBaStats {
    /// Robust cost at the starting state.
    pub initial_cost: f64,
    /// Robust cost after the last accepted step (`f64::MAX` if none was).
    pub final_cost: f64,
    pub iterations: usize,
    pub converged: bool,
    /// Stereo depth rows left out of the solve because the landmark's depth
    /// in that camera disagreed with the measurement at the start.
    pub depth_rows_gated: usize,
    /// Landmarks moved back along their ray to the stereo depth before the
    /// solve, because every depth row on them was beyond the depth gate.
    pub points_reseeded: usize,
    /// LM steps refused because their camera motion moved a landmark behind
    /// a camera whose observation of it is a Huber inlier.
    pub cheirality_rejections: usize,
    /// Landmark steps held back because they would have moved the landmark
    /// behind an observing camera.
    pub cheirality_points_held: usize,
    /// Landmarks whose optimized position was not written back: behind an
    /// observing keyframe, or flung far from every observer.
    pub points_rejected: usize,
    /// The online calibration gate held the states: no column, the carried
    /// estimate as constants.
    pub calibration_gated: bool,
    /// Columns the online calibration states added to the reduced system.
    pub calibration_columns: usize,
    /// With the gyro state on, window IMU edges without raw samples; any
    /// holds the gyro state out of the solve.
    pub calibration_edges_without_samples: usize,
}

impl<D> BaUpdate<D> {
    /// What the solve that produced this update did, if one ran and reports
    /// it (see [`LocalBaStats`]).
    pub fn solve_stats(&self) -> Option<&LocalBaStats> {
        self.solve_stats.as_ref()
    }

    /// The IMU bias this update would write on each captured keyframe, in capture order
    /// (fixed context keyframes included, unchanged).
    ///
    /// Read-only, so a caller can refuse an update whose bias left the physically plausible
    /// range before [`Map::apply_ba_update`] writes it: the solver has no absolute prior on
    /// the gyro bias, only random-walk edges between keyframes, so a window can return a bias
    /// no sensor of the class could have.
    pub fn keyframe_biases(&self) -> impl Iterator<Item = ImuBias> + '_ {
        self.keyframes.iter().map(|kf| kf.imu_bias)
    }
}

impl<D> BaSnapshot<D> {
    pub fn keyframes(&self) -> &[Keyframe<D>] {
        &self.keyframes
    }

    /// Captured landmarks, parallel to [`BaSnapshot::landmark_ids`].
    pub fn map_points(&self) -> &[MapPoint<D>] {
        &self.map_points
    }

    /// Map ids of the captured landmarks, ascending.
    pub fn landmark_ids(&self) -> &[usize] {
        &self.landmark_ids
    }

    /// Snapshot slot of landmark `id`, if captured.
    pub fn landmark_slot(&self, id: usize) -> Option<usize> {
        self.landmark_ids.binary_search(&id).ok()
    }

    pub fn imu_factors(&self) -> &[ImuFactor] {
        &self.imu_factors
    }

    /// The pyramid the captured keyframes' octaves index.
    pub fn scale_pyramid(&self) -> ScalePyramid {
        self.scale_pyramid
    }

    /// The map's marginal prior at capture, if it was built in this world epoch.
    pub fn marginal_prior(&self) -> Option<&MarginalPrior> {
        self.marginal_prior.as_ref()
    }

    /// The map's count of tracking resets at capture.
    pub(crate) fn map_resets(&self) -> u64 {
        self.map_resets
    }

    /// The snapshot's world epoch.
    pub(crate) fn world_epoch(&self) -> u64 {
        self.world_epoch
    }

    /// Starts an unchanged numeric result, including the original IMU edges.
    /// Solvers replace estimates in this result without changing their inputs.
    pub(crate) fn into_update(self) -> BaUpdate<D> {
        BaUpdate {
            keyframes: self
                .keyframes
                .iter()
                .map(|kf| KeyframeBaState {
                    pose_world_to_cam: kf.frame.pose_world_to_cam,
                    velocity_world: kf.velocity_world,
                    imu_bias: kf.imu_bias,
                })
                .collect(),
            map_points: self.map_points.iter().map(|mp| mp.position).collect(),
            imu_preintegrations: self
                .imu_factors
                .iter()
                .map(|factor| factor.preintegrated.clone())
                .collect(),
            snapshot: self,
            solve_stats: None,
            newest_marginal: None,
            outlier_links: Vec::new(),
            erase_tested: ErasedTested::default(),
            prior_update: PriorUpdate::Keep,
            merge: LocalBaMerge::SnapshotOnly,
            merge_inertial: None,
            online_calibration: None,
        }
    }
}

impl<D: Descriptor> Map<D> {
    /// Captures owned copies of the window's entities without selecting or
    /// solving a problem. Out-of-range slots and ids are skipped.
    pub fn ba_snapshot(&self, window: &BaWindow) -> BaSnapshot<D> {
        let mut keyframe_slots = window.keyframe_slots.clone();
        keyframe_slots.sort_unstable();
        keyframe_slots.dedup();
        let keyframes: Vec<Keyframe<D>> = keyframe_slots
            .iter()
            .filter_map(|&slot| self.keyframes.get(slot).cloned())
            .collect();

        let mut landmark_ids = window.landmark_ids.clone();
        landmark_ids.sort_unstable();
        landmark_ids.dedup();
        landmark_ids.retain(|&id| id < self.map_points.len());
        let map_points = landmark_ids
            .iter()
            .map(|&id| self.map_points[id].clone())
            .collect();

        let captured: HashSet<usize> = keyframes.iter().map(|kf| kf.frame.idx).collect();
        let imu_factors = self
            .imu_factors
            .iter()
            .filter(|f| captured.contains(&f.prev_kf_idx) && captured.contains(&f.curr_kf_idx))
            .cloned()
            .collect();

        BaSnapshot {
            keyframes,
            landmark_ids,
            map_points,
            imu_factors,
            world_epoch: self.world_epoch,
            scale_pyramid: self.scale_pyramid,
            marginal_prior: self
                .marginal_prior
                .clone()
                .filter(|prior| prior.world_epoch == self.world_epoch),
            keyframe_removals: self.keyframe_removals,
            map_resets: self.resets,
        }
    }

    /// Captures every entity; for tests that index updates by map slot.
    #[cfg(test)]
    pub(crate) fn full_ba_snapshot(&self) -> BaSnapshot<D> {
        self.ba_snapshot(&BaWindow {
            keyframe_slots: (0..self.keyframes.len()).collect(),
            landmark_ids: (0..self.map_points.len()).collect(),
        })
    }
}
