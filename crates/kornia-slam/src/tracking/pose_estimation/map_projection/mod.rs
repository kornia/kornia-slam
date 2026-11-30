//! Map-projection-based estimator: matching, PnP, and tracking flow.
//!
//! ```text
//!        Map Points (3D)
//!        *   *       *
//!         \  |      /
//!    project & match (ORB)
//!           \|/
//!    .---------------.
//!   /    * . *      /   current frame
//!  /       *       /    (2D keypoints)
//!  '---------------'
//!          |
//!      solve PnP
//!          |
//!     [pose_w2c]
//!          |
//!   refine with local map
//!          |
//! Estimated { pose, inliers, matches }
//! ```

mod keypoint_grid;

use crate::features::RBrief;
use std::collections::HashMap;

use kornia_3d::camera::{Camera, PinholeCamera};
use kornia_3d::pose::{Pose3d, RansacParams, ransac_fundamental_8point};
use kornia_algebra::{Vec2F32, Vec2F64, Vec3F64};
use kornia_image::ImageSize;

use super::pnp::{self, PnpConfig};

use crate::features::{Descriptor, ScalePyramid};
use crate::frame::{Frame, is_finite_xy, undistort_keypoint};
use crate::mapping::map::{Keyframe, Map, MapPoint};
use crate::rig::project_in_view;
use crate::tracking::local_map::{LocalMapRules, LocalMapSelectionConfig, select_local_map_points};
use crate::tracking::timings::{TrackingTimings, timed};

use super::Estimate;
use super::rig_pnp::{RigObservation, solve_rig_pnp};
use keypoint_grid::KeypointGrid;

/// The keypoints of one camera of the current frame, binned for projection
/// search. A rig frame has one per camera; any other frame has one.
struct ViewGrid {
    /// Index of this camera's first keypoint in the frame.
    offset: usize,
    len: usize,
    camera: PinholeCamera,
    /// `None` for the primary camera, whose pose is the tracked one.
    camera_from_primary: Option<Pose3d>,
    image_size: ImageSize,
    /// Raw fisheye model of this camera; `image_size` is then the raw size.
    raw: Option<Camera>,
    grid: KeypointGrid,
}

/// Projection matches `(map point, keypoint)`, the undistorted keypoints and
/// the per-camera grids they were matched in.
type FrameMatches = (Vec<(usize, usize)>, Vec<[f32; 2]>, Vec<ViewGrid>);

impl ViewGrid {
    fn pose(&self, pose_world_to_primary: &Pose3d) -> Pose3d {
        match &self.camera_from_primary {
            Some(t) => t.compose(pose_world_to_primary),
            None => *pose_world_to_primary,
        }
    }
}

/// Half-width of the pyramid-octave window for projection matching. ORB-SLAM3
/// uses `[predicted-1, predicted]` (effectively half-width ~1, biased down);
/// our ORB extractor's octave assignments are noisier, so we widen it.
const OCTAVE_WINDOW_HALF_WIDTH: usize = 2;

/// Tunable parameters for projection-guided matching.
#[derive(Debug, Clone, Copy)]
pub struct ProjectionMatchConfig<T = u32> {
    /// Reject projected points with depth `<= min_depth`.
    pub min_depth: f64,
    /// Keypoint search radius around each projected pixel.
    pub search_radius: f32,
    /// Maximum descriptor distance to accept a match.
    pub max_distance: T,
}

impl Default for ProjectionMatchConfig {
    fn default() -> Self {
        Self {
            min_depth: 0.0,
            search_radius: 15.0,
            max_distance: 50,
        }
    }
}

/// Map-projection tracking thresholds.
#[derive(Debug, Clone)]
pub struct MapProjectionConfig<D: Descriptor = RBrief> {
    /// Descriptor matcher settings for tracking against reference observations.
    pub match_config: D::MatchConfig,
    /// PnP pose-estimation thresholds.
    pub pnp: PnpConfig,
    /// Projection matching config for initial tracking.
    pub projection: ProjectionMatchConfig<D::Distance>,
    /// Projection matching config for local-map refinement (wider search).
    pub local_projection: ProjectionMatchConfig<D::Distance>,
    /// Upper bound on `search_scale`, reached at once when the prediction is
    /// inertial (see `search_scale_for`).
    pub lost_search_scale: f32,
    /// Growth in `search_scale` per second spent lost without a trusted
    /// inertial prediction.
    pub search_widen_per_sec: f32,
    /// Inliers an estimate needs when a trusted inertial prediction is
    /// available (ORB-SLAM3's 15 for inertial tracking).
    pub min_inliers_with_prediction: usize,
    /// Fundamental-matrix RANSAC inlier threshold in pixels.
    pub geometric_filter_threshold_px: f64,
    /// Which tracked matches the estimate hands on to the keyframe.
    pub keyframe_observations: KeyframeObservations,
}

/// `(map point, keypoint)` pairs.
type MatchPairs = Vec<(usize, usize)>;

/// Which matches of an accepted pose become keyframe observations (and
/// landmark found counts and optical-flow tracks).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KeyframeObservations {
    /// Every projection match, outliers of the final PnP gate included.
    #[default]
    AllMatches,
    /// Only matches within the final PnP gate at the accepted pose, as
    /// ORB-SLAM3 nulls pose-optimization outliers in `TrackLocalMap`; a
    /// mismatch linked into a keyframe would stay in every later BA.
    PnpInliers,
    /// `PnpInliers`, and the dropped matches' features stay claimed at the
    /// keyframe, so stereo seeding does not make them duplicates of the
    /// landmarks they matched.
    PnpInliersClaimed,
}

impl Default for MapProjectionConfig {
    fn default() -> Self {
        Self {
            match_config: kornia_imgproc::features::OrbMatchConfig {
                nn_ratio: 0.6,
                th_low: 50,
                check_orientation: true,
                histo_length: 30,
            },
            pnp: PnpConfig::default(),
            projection: ProjectionMatchConfig::default(),
            local_projection: ProjectionMatchConfig {
                search_radius: 30.0,
                max_distance: 60,
                ..ProjectionMatchConfig::default()
            },
            lost_search_scale: 4.0,
            search_widen_per_sec: 1.0,
            min_inliers_with_prediction: 15,
            geometric_filter_threshold_px: 1.0,
            keyframe_observations: KeyframeObservations::AllMatches,
        }
    }
}

impl<D: Descriptor> MapProjectionConfig<D> {
    /// `search_scale` to pass to `MapProjectionEstimator::estimate_pose` given
    /// how long tracking has been failing.
    ///
    /// Once lost, the predicted pose has been compounding error and the camera
    /// may have turned well past the last tracked view. An inertial prediction
    /// stays close enough that the search widens at once, as ORB-SLAM3 widens
    /// its local-map search in RECENTLY_LOST; a constant-velocity prediction
    /// does not, and a wide search around it accepts wrong matches, so it
    /// widens gradually.
    pub fn search_scale_for(&self, currently_lost_for_sec: f64, inertial_prediction: bool) -> f32 {
        if currently_lost_for_sec <= 0.0 {
            1.0
        } else if inertial_prediction {
            self.lost_search_scale
        } else {
            (1.0 + currently_lost_for_sec as f32 * self.search_widen_per_sec)
                .min(self.lost_search_scale)
        }
    }
}

/// Rejection reasons specific to the map-projection tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapProjectionRejectReason {
    /// Too few projection-guided matches were available to run the first PnP stage.
    LowProjectionMatches,
    /// PnP solving failed for the provided correspondences.
    PnpFailed,
    /// PnP solved, but too few final inliers remained after validation.
    LowPnpInliers,
    /// Too few descriptor matches were found against the current reference keyframe.
    LowReferenceMatches,
    /// Too few valid 3D-2D correspondences could be built from reference matches.
    LowReferenceCorrespondences,
    /// The pose gate refused the pose, its rotation the larger part of the
    /// disagreement with the inertial prediction.
    RotationGap,
    /// The pose gate refused the pose, its position the larger part.
    TranslationGap,
}

/// Map-projection-based pose estimator.
///
/// Estimates the camera pose by projecting map points into the current frame,
/// matching their descriptors, and solving PnP.
pub struct MapProjectionEstimator<D: Descriptor = RBrief> {
    config: MapProjectionConfig<D>,
    local_map_rules: LocalMapRules,
    window_start_kf: Option<usize>,
}

impl<D: Descriptor> MapProjectionEstimator<D> {
    pub fn new(config: MapProjectionConfig<D>) -> Self {
        Self {
            config,
            local_map_rules: LocalMapRules::default(),
            window_start_kf: None,
        }
    }

    pub fn config(&self) -> &MapProjectionConfig<D> {
        &self.config
    }

    pub(crate) fn set_local_map_rules(&mut self, rules: LocalMapRules) {
        self.local_map_rules = rules;
    }

    /// Restricts the local map to keyframes at or after `window_start_kf`.
    pub(crate) fn set_window_start(&mut self, window_start_kf: Option<usize>) {
        self.window_start_kf = window_start_kf;
    }

    /// The one local-map selection every caller uses, so the visibility count
    /// sees what the search searched.
    pub(crate) fn local_map_config(&self) -> LocalMapSelectionConfig {
        LocalMapSelectionConfig {
            rules: self.local_map_rules,
            window_start_kf: self.window_start_kf,
            ..LocalMapSelectionConfig::default()
        }
    }

    /// Estimate the pose of `frame` against the map.
    ///
    /// `search_scale` (1.0 = normal) grows the projection search radius and PnP
    /// reprojection gate; see [`MapProjectionConfig::search_scale_for`].
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_pose(
        &self,
        frame: &Frame<D>,
        candidate_pose: &Pose3d,
        pose_before_tracking: &Pose3d,
        map: &Map<D>,
        camera: &PinholeCamera,
        current_keyframe_idx: Option<usize>,
        search_scale: f32,
        pre_seeded: Option<Vec<(usize, usize)>>,
    ) -> Result<Estimate, MapProjectionRejectReason> {
        let pnp = &self.config.pnp;

        // Bound the initial projection search to the local map around the
        // reference keyframe (its points plus covisibility neighbors'), so
        // per-frame tracking cost is independent of total map size. With no
        // reference KF yet the builder falls back to all non-culled points.
        let current_kf = current_keyframe_idx.and_then(|ki| map.get_keyframe(ki));
        let local_indices =
            select_local_map_points(map, &[], current_kf, self.local_map_config()).points;

        let (projection_matches, curr_keypoints_undist, grids) = self.match_map_to_frame(
            map,
            &local_indices,
            frame,
            candidate_pose,
            camera,
            search_scale,
        );

        // Shared logic: try_track → refine_pose → Estimate, or propagate rejection.
        let try_track_and_refine = |mut correspondences: Vec<(usize, usize)>,
                                    pose_init: &Pose3d|
         -> Result<Estimate, MapProjectionRejectReason> {
            correspondences
                .retain(|&(_, kp_idx)| curr_keypoints_undist.get(kp_idx).is_some_and(is_finite_xy));
            let correspondences = self.geometric_consistency_filter(
                current_kf,
                &correspondences,
                frame,
                &curr_keypoints_undist,
                camera,
            );
            let (mut pose, mut inliers) = self
                .solve_pnp(
                    map.map_points(),
                    &correspondences,
                    &curr_keypoints_undist,
                    &grids,
                    pose_init,
                    search_scale,
                )
                .ok_or(MapProjectionRejectReason::PnpFailed)?;
            if inliers < pnp.min_inliers_early {
                return Err(MapProjectionRejectReason::LowPnpInliers);
            }
            let mut matches = correspondences;
            let mut most_voted_keyframe = None;
            if let Some(local) = self.refine_with_local_map(
                map,
                current_keyframe_idx,
                &matches,
                &curr_keypoints_undist,
                &frame.features.descriptors,
                &frame.features.octaves,
                &grids,
                &pose,
                search_scale,
            ) {
                most_voted_keyframe = local.most_voted_keyframe;
                (pose, inliers, matches) = self.adopt_local((pose, inliers, matches), local);
            }
            let (matches, withheld) = self.keyframe_matches(
                map.map_points(),
                matches,
                &curr_keypoints_undist,
                &grids,
                &pose,
            );
            Ok(Estimate {
                pose,
                inliers: self.capped_inliers(inliers, &matches),
                matches,
                withheld,
                most_voted_keyframe,
            })
        };

        if let Some(seeded) = eligible_pre_seeded(pre_seeded, pnp.min_correspondences)
            && let Ok(estimate) = try_track_and_refine(seeded, candidate_pose)
        {
            return Ok(estimate);
        }

        // PnP from projection matches.
        let last_reject = if projection_matches.len() >= pnp.min_correspondences {
            match try_track_and_refine(projection_matches, candidate_pose) {
                Ok(estimate) => return Ok(estimate),
                Err(reason) => reason,
            }
        } else {
            MapProjectionRejectReason::LowProjectionMatches
        };

        // Fallback: match against reference keyframe descriptors.
        let Some(current_kf) = current_kf else {
            return Err(last_reject);
        };

        let ref_matches = D::match_sets(
            current_kf.frame.features.descriptor_set(),
            frame.features.descriptor_set(),
            &self.config.match_config,
        );

        const MIN_REF_MATCHES: usize = 15;
        if ref_matches.len() < MIN_REF_MATCHES {
            return Err(MapProjectionRejectReason::LowReferenceMatches);
        }

        let mut ref_correspondences = Vec::with_capacity(ref_matches.len());
        for (kf_desc_idx, curr_idx) in ref_matches {
            if let Some(Some(mp_idx)) = current_kf.map_point_by_desc_idx.get(kf_desc_idx)
                && *mp_idx < map.map_points().len()
            {
                ref_correspondences.push((*mp_idx, curr_idx));
            }
        }

        if ref_correspondences.len() < pnp.min_correspondences {
            return Err(MapProjectionRejectReason::LowReferenceCorrespondences);
        }

        try_track_and_refine(ref_correspondences, pose_before_tracking)
    }

    /// Pose of `frame` from `seeded` `(map point, keypoint)` pairs alone:
    /// the consistency filter against the reference keyframe, then PnP from
    /// `candidate_pose`. No projection search or local refinement runs, so
    /// `frame` needs no descriptors of its own. Accepts at `min_inliers`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn estimate_from_seeds(
        &self,
        frame: &Frame<D>,
        candidate_pose: &Pose3d,
        map: &Map<D>,
        camera: &PinholeCamera,
        current_keyframe_idx: Option<usize>,
        search_scale: f32,
        mut seeded: Vec<(usize, usize)>,
        timings: &mut TrackingTimings,
    ) -> Result<Estimate, MapProjectionRejectReason> {
        let pnp = &self.config.pnp;
        if seeded.len() < pnp.min_correspondences {
            return Err(MapProjectionRejectReason::LowProjectionMatches);
        }
        let current_kf = current_keyframe_idx.and_then(|ki| map.get_keyframe(ki));
        let keypoints_undist = undistorted_keypoints(frame, camera);
        seeded.retain(|&(_, kp_idx)| keypoints_undist.get(kp_idx).is_some_and(is_finite_xy));
        let grids = view_grids(frame, &keypoints_undist, camera);
        let matches = timed(&mut timings.consistency_filter, || {
            self.geometric_consistency_filter(current_kf, &seeded, frame, &keypoints_undist, camera)
        });
        let (pose, inliers) = timed(&mut timings.pnp, || {
            self.solve_pnp(
                map.map_points(),
                &matches,
                &keypoints_undist,
                &grids,
                candidate_pose,
                search_scale,
            )
        })
        .ok_or(MapProjectionRejectReason::PnpFailed)?;
        if inliers < pnp.min_inliers {
            return Err(MapProjectionRejectReason::LowPnpInliers);
        }
        let (matches, withheld) =
            self.keyframe_matches(map.map_points(), matches, &keypoints_undist, &grids, &pose);
        Ok(Estimate {
            pose,
            inliers: self.capped_inliers(inliers, &matches),
            matches,
            withheld,
            most_voted_keyframe: None,
        })
    }

    /// The pose, inlier count and matches after the local refinement `local`:
    /// its own when it keeps `min_inliers`. Refused, the first stage's pose
    /// and count stay; under `AllMatches` with the local matches, as before,
    /// otherwise with the first stage's, so the filter judges the matches of
    /// the pose it keeps.
    fn adopt_local(
        &self,
        first: (Pose3d, usize, MatchPairs),
        local: Estimate,
    ) -> (Pose3d, usize, MatchPairs) {
        let (pose, inliers, matches) = first;
        if local.inliers >= self.config.pnp.min_inliers {
            (local.pose, local.inliers, local.matches)
        } else if self.config.keyframe_observations == KeyframeObservations::AllMatches {
            (pose, inliers, local.matches)
        } else {
            (pose, inliers, matches)
        }
    }

    /// `matches` split by `keyframe_observations` into the ones handed on and
    /// the withheld ones; `AllMatches` hands on every match.
    fn keyframe_matches(
        &self,
        map_points: &[MapPoint<D>],
        matches: Vec<(usize, usize)>,
        keypoints_undist: &[[f32; 2]],
        grids: &[ViewGrid],
        pose: &Pose3d,
    ) -> (MatchPairs, MatchPairs) {
        if self.config.keyframe_observations == KeyframeObservations::AllMatches {
            return (matches, Vec::new());
        }
        let threshold_sq = self.config.pnp.final_reproj_threshold_px.powi(2);
        let within_gate = |&(mp_idx, kp_idx): &(usize, usize)| {
            let (Some(mp), Some(kp)) = (map_points.get(mp_idx), keypoints_undist.get(kp_idx))
            else {
                return false;
            };
            grids
                .iter()
                .find(|g| (g.offset..g.offset + g.len).contains(&kp_idx))
                .and_then(|view| {
                    view.camera.reprojection_error_sq_world(
                        &view.pose(pose),
                        &mp.position,
                        kp[0] as f64,
                        kp[1] as f64,
                    )
                })
                .is_some_and(|error_sq| error_sq <= threshold_sq)
        };
        let (kept, dropped): (Vec<_>, Vec<_>) = matches.into_iter().partition(within_gate);
        let withheld = match self.config.keyframe_observations {
            KeyframeObservations::PnpInliersClaimed => dropped,
            _ => Vec::new(),
        };
        (kept, withheld)
    }

    /// The PnP inlier count, at most the matches handed on when they were
    /// filtered, so the keyframe policy compares counts from one gate.
    fn capped_inliers(&self, inliers: usize, matches: &[(usize, usize)]) -> usize {
        match self.config.keyframe_observations {
            KeyframeObservations::AllMatches => inliers,
            _ => inliers.min(matches.len()),
        }
    }

    /// Reject matches that disagree with reference-to-current epipolar geometry.
    /// Matches without a reference-keyframe observation remain unfiltered.
    fn geometric_consistency_filter(
        &self,
        current_kf: Option<&Keyframe<D>>,
        correspondences: &[(usize, usize)],
        current: &Frame<D>,
        curr_keypoints_undist: &[[f32; 2]],
        camera: &PinholeCamera,
    ) -> Vec<(usize, usize)> {
        const MIN_PAIRS_FOR_FILTER: usize = 8;

        let Some(current_kf) = current_kf else {
            return correspondences.to_vec();
        };
        // One fundamental matrix relates only primary-camera views.
        let mp_to_desc: HashMap<usize, usize> = current_kf
            .map_point_by_desc_idx
            .iter()
            .enumerate()
            .filter(|&(desc_idx, _)| current_kf.frame.camera_of(desc_idx) == 0)
            .filter_map(|(desc_idx, mp_idx)| mp_idx.map(|mp_idx| (mp_idx, desc_idx)))
            .collect();

        let mut checkable_indices = Vec::new();
        let mut reference_points = Vec::new();
        let mut current_points = Vec::new();
        for (index, &(mp_idx, kp_idx)) in correspondences.iter().enumerate() {
            let Some(&desc_idx) = mp_to_desc.get(&mp_idx) else {
                continue;
            };
            if current.camera_of(kp_idx) != 0 {
                continue;
            }
            let Some(reference) = current_kf.frame.undistorted_xy(desc_idx, camera) else {
                continue;
            };
            let Some(&current) = curr_keypoints_undist.get(kp_idx) else {
                continue;
            };
            checkable_indices.push(index);
            reference_points.push(Vec2F64::new(reference[0] as f64, reference[1] as f64));
            current_points.push(Vec2F64::new(current[0] as f64, current[1] as f64));
        }

        if checkable_indices.len() < MIN_PAIRS_FOR_FILTER {
            return correspondences.to_vec();
        }
        let params = RansacParams {
            threshold: self.config.geometric_filter_threshold_px,
            ..RansacParams::default()
        };
        let Ok(result) = ransac_fundamental_8point(&reference_points, &current_points, &params)
        else {
            return correspondences.to_vec();
        };

        let mut keep = vec![true; correspondences.len()];
        for (&index, &is_inlier) in checkable_indices.iter().zip(&result.inliers) {
            if !is_inlier {
                keep[index] = false;
            }
        }
        correspondences
            .iter()
            .zip(keep)
            .filter_map(|(&correspondence, keep)| keep.then_some(correspondence))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_with_local_map(
        &self,
        map: &Map<D>,
        current_kf_idx: Option<usize>,
        tracked_matches: &[(usize, usize)],
        curr_keypoints_undist: &[[f32; 2]],
        curr_descriptors: &[D],
        curr_octaves: &[u8],
        grids: &[ViewGrid],
        pose_init: &Pose3d,
        search_scale: f32,
    ) -> Option<Estimate> {
        let current_kf = current_kf_idx.and_then(|ki| map.get_keyframe(ki));
        let selection =
            select_local_map_points(map, tracked_matches, current_kf, self.local_map_config());
        let local_indices = selection.points;
        let min_corr = self.config.pnp.min_correspondences;
        if local_indices.len() < min_corr {
            return None;
        }

        let local_config = ProjectionMatchConfig {
            search_radius: self.config.local_projection.search_radius * search_scale,
            ..self.config.local_projection
        };
        let global_matches = self.match_by_projection(
            map.map_points(),
            map.scale_pyramid(),
            &local_indices,
            curr_keypoints_undist,
            curr_descriptors,
            curr_octaves,
            grids,
            pose_init,
            local_config,
        );
        if global_matches.len() < min_corr {
            return None;
        }

        let (new_pose, inliers) = self.solve_pnp(
            map.map_points(),
            &global_matches,
            curr_keypoints_undist,
            grids,
            pose_init,
            search_scale,
        )?;
        Some(Estimate {
            pose: new_pose,
            inliers,
            matches: global_matches,
            most_voted_keyframe: selection.most_voted_keyframe,
            withheld: Vec::new(),
        })
    }

    /// Gather 3D-2D correspondences from map points and keypoints, then solve PnP.
    ///
    /// `search_scale` widens the coarse prior-reprojection gate (see
    /// [`Self::estimate_pose`]) so a drifted `pose_init` doesn't starve the
    /// LM solve of correspondences; the tight final-inlier threshold that
    /// actually accepts the solution is unaffected.
    fn solve_pnp(
        &self,
        map_points: &[MapPoint<D>],
        correspondences: &[(usize, usize)],
        keypoints_undist: &[[f32; 2]],
        grids: &[ViewGrid],
        pose_init: &Pose3d,
        search_scale: f32,
    ) -> Option<(Pose3d, usize)> {
        let pnp_config = if search_scale > 1.0 {
            PnpConfig {
                prior_reproj_threshold_px: self.config.pnp.prior_reproj_threshold_px
                    * search_scale as f64,
                ..self.config.pnp.clone()
            }
        } else {
            self.config.pnp.clone()
        };
        let primary = grids.first()?;
        let mut points_world = Vec::with_capacity(correspondences.len());
        let mut points_image = Vec::with_capacity(correspondences.len());
        for &(mp_idx, kp_idx) in correspondences {
            if kp_idx >= primary.offset + primary.len {
                continue;
            }
            if let (Some(mp), Some(&kp)) = (map_points.get(mp_idx), keypoints_undist.get(kp_idx)) {
                points_world.push(mp.position);
                points_image.push(Vec2F32::new(kp[0], kp[1]));
            }
        }
        let primary_solution = pnp::solve_pnp(
            &points_world,
            &points_image,
            &primary.camera,
            pose_init,
            &pnp_config,
        );
        if grids.len() == 1 {
            return primary_solution;
        }
        let observations: Vec<RigObservation> = correspondences
            .iter()
            .filter_map(|&(mp_idx, kp_idx)| {
                let mp = map_points.get(mp_idx)?;
                let kp = keypoints_undist.get(kp_idx)?;
                let view = grids
                    .iter()
                    .find(|g| (g.offset..g.offset + g.len).contains(&kp_idx))?;
                Some(RigObservation {
                    point_world: mp.position,
                    pixel: [kp[0] as f64, kp[1] as f64],
                    camera: &view.camera,
                    camera_from_primary: view.camera_from_primary.as_ref(),
                })
            })
            .collect();
        // The rig solve starts from the primary camera's solution when there
        // is one: on real data the single-camera solver lands in the better
        // basin from a drifted prediction.
        let rig_start = primary_solution.map_or(*pose_init, |(pose, _)| pose);
        solve_rig_pnp(&observations, &rig_start, &pnp_config)
    }

    /// Undistorts keypoints, builds one spatial grid per camera, and runs
    /// projection matching with narrow-to-wide fallback over the candidate
    /// map-point indices.
    fn match_map_to_frame(
        &self,
        map: &Map<D>,
        candidates: &[usize],
        frame: &Frame<D>,
        pose: &Pose3d,
        camera: &PinholeCamera,
        search_scale: f32,
    ) -> FrameMatches {
        const MIN_MATCHES_BEFORE_WIDE: usize = 20;

        // Use the frame's undistortion cache when filled (the pipeline fills
        // it once per frame); only frames built outside the pipeline pay the
        // per-keypoint undistortion here.
        let keypoints_undist = undistorted_keypoints(frame, camera);

        let grids = view_grids(frame, &keypoints_undist, camera);

        let config = ProjectionMatchConfig {
            search_radius: self.config.projection.search_radius * search_scale,
            ..self.config.projection
        };
        let mut matches = self.match_by_projection(
            map.map_points(),
            map.scale_pyramid(),
            candidates,
            &keypoints_undist,
            &frame.features.descriptors,
            &frame.features.octaves,
            &grids,
            pose,
            config,
        );

        if matches.len() < MIN_MATCHES_BEFORE_WIDE {
            matches = self.match_by_projection(
                map.map_points(),
                map.scale_pyramid(),
                candidates,
                &keypoints_undist,
                &frame.features.descriptors,
                &frame.features.octaves,
                &grids,
                pose,
                ProjectionMatchConfig {
                    search_radius: config.search_radius * 2.0,
                    ..config
                },
            );
        }

        (matches, keypoints_undist, grids)
    }

    /// Matches each candidate map point to at most one keypoint: the best
    /// descriptor among the cameras it projects into.
    #[allow(clippy::too_many_arguments)]
    fn match_by_projection(
        &self,
        map_points: &[MapPoint<D>],
        pyramid: ScalePyramid,
        candidates: &[usize],
        keypoints_xy: &[[f32; 2]],
        descriptors: &[D],
        octaves: &[u8],
        grids: &[ViewGrid],
        pose_world_to_primary: &Pose3d,
        config: ProjectionMatchConfig<D::Distance>,
    ) -> Vec<(usize, usize)> {
        let mut matched_kp = vec![false; keypoints_xy.len()];
        let mut matches = Vec::new();
        let poses: Vec<(Pose3d, Vec3F64)> = grids
            .iter()
            .map(|g| {
                let pose = g.pose(pose_world_to_primary);
                (pose, pose.camera_centre())
            })
            .collect();

        for &mp_idx in candidates {
            let Some(mp) = map_points.get(mp_idx) else {
                continue;
            };
            if mp.culled {
                continue;
            }

            let mut best: Option<(D::Distance, usize)> = None;
            for (view, (pose_world_to_cam, camera_center)) in grids.iter().zip(&poses) {
                let p_cam = pose_world_to_cam.transform_point(&mp.position);
                let Some(pixel) = project_in_view(
                    &view.camera,
                    view.raw.as_ref(),
                    view.image_size,
                    &p_cam,
                    config.min_depth,
                ) else {
                    continue;
                };
                let u = pixel.x as f32;
                let v = pixel.y as f32;

                // Scale-invariance gates (ORB-SLAM3, relaxed):
                //  - distance gate: only match within [0.8*min, 1.2*max]
                //  - octave gate: candidates must be near the predicted level
                // Active once the point's scale geometry has been computed.
                let octave_window = if mp.max_distance > 0.0 {
                    let dist = (mp.position - *camera_center).length();
                    if dist < mp.min_distance_invariance() || dist > mp.max_distance_invariance() {
                        continue;
                    }
                    let level = mp.predict_scale(dist, pyramid) as i32;
                    let half = OCTAVE_WINDOW_HALF_WIDTH as i32;
                    let lo = (level - half).max(0) as u8;
                    let hi = (level + half).min(pyramid.n_levels as i32 - 1) as u8;
                    Some((lo, hi))
                } else {
                    None
                };

                let view_keypoints = &keypoints_xy[view.offset..view.offset + view.len];
                let nearby = view
                    .grid
                    .query_radius(u, v, config.search_radius, view_keypoints);
                for kp_idx in nearby.into_iter().map(|i| i + view.offset) {
                    if matched_kp[kp_idx] {
                        continue;
                    }
                    if let Some((lo, hi)) = octave_window {
                        let kp_octave = octaves.get(kp_idx).copied().unwrap_or(0);
                        if kp_octave < lo || kp_octave > hi {
                            continue;
                        }
                    }
                    let dist = mp.descriptor.distance(&descriptors[kp_idx]);
                    if best.is_none_or(|(best_dist, _)| dist < best_dist) {
                        best = Some((dist, kp_idx));
                    }
                }
            }

            if let Some((best_dist, best_kp)) = best
                && best_dist <= config.max_distance
            {
                matched_kp[best_kp] = true;
                matches.push((mp_idx, best_kp));
            }
        }

        matches
    }
}

fn undistorted_keypoints<D>(frame: &Frame<D>, camera: &PinholeCamera) -> Vec<[f32; 2]> {
    if frame.keypoints_undist.len() == frame.features.keypoints_xy.len() {
        frame.keypoints_undist.clone()
    } else {
        frame
            .features
            .keypoints_xy
            .iter()
            .map(|kp| undistort_keypoint(camera, kp))
            .collect()
    }
}

fn eligible_pre_seeded(
    pre_seeded: Option<Vec<(usize, usize)>>,
    min_correspondences: usize,
) -> Option<Vec<(usize, usize)>> {
    pre_seeded.filter(|correspondences| correspondences.len() >= min_correspondences)
}

/// One grid per camera of `frame`: per rig camera for a rig frame, else one
/// over every keypoint with `camera`.
fn view_grids<D>(
    frame: &Frame<D>,
    keypoints_undist: &[[f32; 2]],
    camera: &PinholeCamera,
) -> Vec<ViewGrid> {
    const KEYPOINT_GRID_CELL_SIZE: f32 = 64.0;
    let grid = |range: std::ops::Range<usize>, size: ImageSize| {
        KeypointGrid::new(
            &keypoints_undist[range],
            size.width as f32,
            size.height as f32,
            KEYPOINT_GRID_CELL_SIZE,
        )
    };
    let Some(rig) = frame.rig.geometry.as_ref().filter(|_| frame.is_rig()) else {
        return vec![ViewGrid {
            offset: 0,
            len: keypoints_undist.len(),
            camera: camera.clone(),
            camera_from_primary: None,
            image_size: frame.image_size,
            raw: None,
            grid: grid(0..keypoints_undist.len(), frame.image_size),
        }];
    };
    frame
        .rig
        .camera_ranges
        .iter()
        .zip(rig.views())
        .enumerate()
        .map(|(c, (range, view))| ViewGrid {
            offset: range.start,
            len: range.len(),
            camera: if c == 0 {
                camera.clone()
            } else {
                view.pinhole.clone()
            },
            camera_from_primary: (c > 0).then_some(*view.camera_from_primary),
            raw: view.fisheye_model().cloned(),
            image_size: if c == 0 {
                frame.image_size
            } else {
                view.camera.size
            },
            grid: grid(
                range.clone(),
                if c == 0 {
                    frame.image_size
                } else {
                    view.camera.size
                },
            ),
        })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod estimator_tests {
    use super::MapProjectionConfig;
    use crate::tracking::KeyframePolicy;

    #[test]
    fn the_search_widens_once_tracking_has_failed() {
        let config = MapProjectionConfig::default();
        assert_eq!(config.search_scale_for(0.0, true), 1.0);
        assert_eq!(
            config.search_scale_for(0.05, true),
            config.lost_search_scale
        );
        assert!(config.search_scale_for(0.05, false) < config.lost_search_scale);
        assert_eq!(
            config.search_scale_for(60.0, false),
            config.lost_search_scale
        );
    }

    #[test]
    fn test_need_new_keyframe_forced_by_gap() {
        let policy = KeyframePolicy::default();
        assert!(policy.should_insert(100, Some(90), 50, 100));
    }

    #[test]
    fn test_need_new_keyframe_too_soon() {
        let policy = KeyframePolicy::default();
        assert!(!policy.should_insert(2, Some(1), 50, 100));
    }
}

#[cfg(test)]
mod matching_tests {
    use super::*;
    use crate::features::{Features, RBrief};
    use kornia_algebra::{Mat3F64, Vec3F64};

    fn single_view(grid: KeypointGrid, camera: &PinholeCamera, len: usize) -> ViewGrid {
        ViewGrid {
            offset: 0,
            len,
            camera: camera.clone(),
            camera_from_primary: None,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            raw: None,
            grid,
        }
    }

    fn make_test_estimator() -> MapProjectionEstimator {
        MapProjectionEstimator::new(MapProjectionConfig::default())
    }

    fn test_camera() -> PinholeCamera {
        PinholeCamera {
            fx: 200.0,
            fy: 200.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn test_frame(keypoints: Vec<[f32; 2]>) -> Frame {
        let count = keypoints.len();
        Frame {
            idx: 0,
            features: Features {
                keypoints_xy: keypoints.clone(),
                orientations: Some(vec![0.0; count]),
                descriptors: vec![RBrief([0; 32]); count],
                octaves: vec![0; count],
            },
            pose_world_to_cam: Pose3d::IDENTITY,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            keypoint_colors: vec![[0; 3]; count],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: keypoints,
            keypoints_raw: Vec::new(),
            rig: Default::default(),
        }
    }

    fn two_view_keypoints(camera: &PinholeCamera, count: usize) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
        let angle = 5.0_f64.to_radians();
        let (sin, cos) = angle.sin_cos();
        let rotation = Mat3F64::from_cols(
            Vec3F64::new(cos, 0.0, -sin),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(sin, 0.0, cos),
        );
        let current_pose = Pose3d::new(rotation, Vec3F64::new(0.2, 0.05, 0.0));
        let mut random_state = 12_345_678_901_234_567_u64;
        let random = |state: &mut u64| -> f64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*state >> 32) as f64 / 4_294_967_296.0
        };
        let mut reference = Vec::with_capacity(count);
        let mut current = Vec::with_capacity(count);
        for _ in 0..count {
            let point = Vec3F64::new(
                (random(&mut random_state) - 0.5) * 3.0,
                (random(&mut random_state) - 0.5) * 2.0,
                random(&mut random_state) * 3.0 + 3.0,
            );
            let reference_pixel = camera.project_to_pixel(&point, 0.0).unwrap();
            let current_pixel = camera
                .project_to_pixel(&current_pose.transform_point(&point), 0.0)
                .unwrap();
            reference.push([reference_pixel.x as f32, reference_pixel.y as f32]);
            current.push([current_pixel.x as f32, current_pixel.y as f32]);
        }
        (reference, current)
    }

    #[test]
    fn geometric_filter_rejects_epipolar_outlier() {
        let estimator = make_test_estimator();
        let camera = test_camera();
        let (reference, mut current) = two_view_keypoints(&camera, 30);
        current[29] = [80.0, 430.0];
        current.push([10.0, 10.0]);

        let mut keyframe = Keyframe::from_frame(test_frame(reference));
        for index in 0..30 {
            keyframe.associate_map_point(index, index);
        }
        let mut correspondences: Vec<(usize, usize)> = (0..30).map(|i| (i, i)).collect();
        let uncheckable = (1000, 30);
        correspondences.push(uncheckable);

        let filtered = estimator.geometric_consistency_filter(
            Some(&keyframe),
            &correspondences,
            &test_frame(current.clone()),
            &current,
            &camera,
        );

        assert!(!filtered.contains(&(29, 29)));
        assert!(filtered.contains(&uncheckable));
        assert_eq!(filtered.len(), 30);
    }

    /// The outlier's landmark is also held by a later secondary-camera
    /// feature of the keyframe; its primary observation still gets checked.
    #[test]
    fn geometric_filter_checks_the_primary_observation_of_a_rig_landmark() {
        let estimator = make_test_estimator();
        let camera = test_camera();
        let (mut reference, mut current) = two_view_keypoints(&camera, 30);
        current[29] = [80.0, 430.0];
        reference.push([5.0, 5.0]);

        let mut keyframe = Keyframe::from_frame(test_frame(reference));
        keyframe.frame.rig.camera_ranges = vec![0..30, 30..31];
        for index in 0..30 {
            keyframe.associate_map_point(index, index);
        }
        keyframe.associate_map_point(30, 29);
        let correspondences: Vec<(usize, usize)> = (0..30).map(|i| (i, i)).collect();

        let filtered = estimator.geometric_consistency_filter(
            Some(&keyframe),
            &correspondences,
            &test_frame(current.clone()),
            &current,
            &camera,
        );

        assert!(!filtered.contains(&(29, 29)));
        assert_eq!(filtered.len(), 29);
    }

    #[test]
    fn geometric_filter_is_noop_without_enough_reference_pairs() {
        let estimator = make_test_estimator();
        let camera = test_camera();
        let (reference, current) = two_view_keypoints(&camera, 7);
        let mut keyframe = Keyframe::from_frame(test_frame(reference));
        for index in 0..7 {
            keyframe.associate_map_point(index, index);
        }
        let correspondences: Vec<(usize, usize)> = (0..7).map(|i| (i, i)).collect();

        assert_eq!(
            estimator.geometric_consistency_filter(
                Some(&keyframe),
                &correspondences,
                &test_frame(current.clone()),
                &current,
                &camera,
            ),
            correspondences
        );
        assert_eq!(
            estimator.geometric_consistency_filter(
                None,
                &correspondences,
                &test_frame(current.clone()),
                &current,
                &camera,
            ),
            correspondences
        );
    }

    #[test]
    fn klt_source_is_eligible_at_minimum_size() {
        let seeded = vec![(0, 0), (1, 1), (2, 2), (3, 3)];

        assert_eq!(eligible_pre_seeded(Some(seeded.clone()), 4), Some(seeded));
        assert_eq!(eligible_pre_seeded(Some(vec![(0, 0); 3]), 4), None);
        assert_eq!(eligible_pre_seeded(None, 4), None);
    }

    /// A point 70° off-axis projects far outside the 640x480 virtual window:
    /// a raw fisheye view sees it, a pinhole view does not. The query centre
    /// lies outside the grid, so this also covers the border-cell clamp.
    #[test]
    fn raw_fisheye_projection_search_sees_wide_points() {
        let estimator = make_test_estimator();
        let camera = test_camera();
        let desc_a = RBrief([0u8; 32]);
        let (s, c) = 70f64.to_radians().sin_cos();
        let position = Vec3F64::new(s, 0.0, c) * 4.0;
        let map_points = vec![MapPoint::new(position, desc_a, 0, [0; 3], 0)];
        let virtual_px = camera.project_to_pixel(&position, 0.0).unwrap();
        assert!(virtual_px.x > 640.0);
        let keypoints_xy = vec![[virtual_px.x as f32, virtual_px.y as f32]];
        let descriptors = vec![desc_a];
        let octaves = vec![0u8];
        let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO);
        let raw = Camera::from(kornia_3d::camera::Fisheye624Camera {
            f: camera.fx,
            ..crate::rig::tests::aria_lens()
        });
        let search = |raw: Option<Camera>| {
            let grid = KeypointGrid::new(&keypoints_xy, 640.0, 480.0, 64.0);
            let view = ViewGrid {
                raw,
                ..single_view(grid, &camera, keypoints_xy.len())
            };
            estimator.match_by_projection(
                &map_points,
                ScalePyramid::ORB,
                &[0],
                &keypoints_xy,
                &descriptors,
                &octaves,
                &[view],
                &pose,
                ProjectionMatchConfig::default(),
            )
        };
        assert_eq!(search(Some(raw)), vec![(0, 0)]);
        assert!(search(None).is_empty());
    }

    /// Map point 0 seen at its projection, map point 1 seen 30 px off (the
    /// final PnP gate is 3 px), at the identity pose.
    fn kept_and_withheld(observations: KeyframeObservations) -> (MatchPairs, MatchPairs, usize) {
        let mut estimator = make_test_estimator();
        estimator.config.keyframe_observations = observations;
        let camera = test_camera();
        let point = |x| MapPoint::new(Vec3F64::new(x, 0.0, 5.0), RBrief([0u8; 32]), 0, [0; 3], 0);
        let map_points = vec![point(0.0), point(0.5)];
        // 0.5 m at 5 m projects 20 px right of the centre.
        let keypoints = vec![[320.0f32, 240.0], [370.0, 240.0]];
        let grid = KeypointGrid::new(&keypoints, 640.0, 480.0, 64.0);
        let grids = [single_view(grid, &camera, keypoints.len())];
        let (kept, withheld) = estimator.keyframe_matches(
            &map_points,
            vec![(0, 0), (1, 1)],
            &keypoints,
            &grids,
            &Pose3d::IDENTITY,
        );
        let inliers = estimator.capped_inliers(2, &kept);
        (kept, withheld, inliers)
    }

    /// A refused local refinement (10 inliers, below 30): the first stage's
    /// pose and count stay; `AllMatches` keeps the local matches as main
    /// does, the filtering variants the first stage's.
    #[test]
    fn a_refused_refinement_keeps_the_first_stages_matches_when_filtering() {
        let adopt = |observations| {
            let mut estimator = make_test_estimator();
            estimator.config.keyframe_observations = observations;
            let local_pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0));
            let local = Estimate {
                pose: local_pose,
                matches: vec![(7, 7)],
                withheld: Vec::new(),
                inliers: 10,
                most_voted_keyframe: None,
            };
            estimator.adopt_local((Pose3d::IDENTITY, 20, vec![(1, 1), (2, 2)]), local)
        };
        let first_pose = Pose3d::IDENTITY;
        assert_eq!(
            adopt(KeyframeObservations::AllMatches),
            (first_pose, 20, vec![(7, 7)])
        );
        for observations in [
            KeyframeObservations::PnpInliers,
            KeyframeObservations::PnpInliersClaimed,
        ] {
            assert_eq!(adopt(observations), (first_pose, 20, vec![(1, 1), (2, 2)]));
        }
    }

    #[test]
    fn all_matches_hands_on_every_match() {
        assert_eq!(
            kept_and_withheld(KeyframeObservations::AllMatches),
            (vec![(0, 0), (1, 1)], vec![], 2)
        );
    }

    #[test]
    fn a_pnp_outlier_is_not_linked_into_the_keyframe() {
        assert_eq!(
            kept_and_withheld(KeyframeObservations::PnpInliers),
            (vec![(0, 0)], vec![], 1)
        );
        assert_eq!(
            kept_and_withheld(KeyframeObservations::PnpInliersClaimed),
            (vec![(0, 0)], vec![(1, 1)], 1)
        );
    }

    #[test]
    fn test_match_by_projection_simple() {
        let estimator = make_test_estimator();
        let camera = test_camera();

        let desc_a = RBrief([0u8; 32]);
        let map_points = vec![MapPoint::new(
            Vec3F64::new(0.0, 0.0, 5.0),
            desc_a,
            0,
            [0; 3],
            0,
        )];

        let keypoints_xy = vec![[320.0f32, 240.0], [100.0, 100.0]];
        let descriptors = vec![desc_a, RBrief([0xFF; 32])];
        let octaves = vec![0u8, 0u8];

        let grid = KeypointGrid::new(&keypoints_xy, 640.0, 480.0, 64.0);
        let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO);

        let matches = estimator.match_by_projection(
            &map_points,
            ScalePyramid::ORB,
            &[0],
            &keypoints_xy,
            &descriptors,
            &octaves,
            &[single_view(grid, &camera, keypoints_xy.len())],
            &pose,
            ProjectionMatchConfig {
                min_depth: 0.0,
                search_radius: 15.0,
                max_distance: 50,
            },
        );

        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0], (0, 0));
    }

    #[test]
    fn a_keypoint_without_an_undistorted_pixel_is_never_matched() {
        let estimator = make_test_estimator();
        let camera = test_camera();
        let descriptor = RBrief([0u8; 32]);
        // Projects to (10, 10), in the grid cell a NaN keypoint falls into.
        let map_points = vec![MapPoint::new(
            Vec3F64::new(-7.75, -5.75, 5.0),
            descriptor,
            0,
            [0; 3],
            0,
        )];
        let keypoints_xy = vec![[f32::NAN; 2], [12.0, 11.0]];
        let grid = KeypointGrid::new(&keypoints_xy, 640.0, 480.0, 64.0);

        let matches = estimator.match_by_projection(
            &map_points,
            ScalePyramid::ORB,
            &[0],
            &keypoints_xy,
            &[descriptor; 2],
            &[0, 0],
            &[single_view(grid, &camera, keypoints_xy.len())],
            &Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO),
            ProjectionMatchConfig {
                min_depth: 0.0,
                search_radius: 15.0,
                max_distance: 50,
            },
        );

        assert_eq!(matches, vec![(0, 1)]);
    }

    #[test]
    fn test_behind_camera_rejected() {
        let estimator = make_test_estimator();
        let camera = test_camera();

        let map_points = vec![MapPoint::new(
            Vec3F64::new(0.0, 0.0, -5.0),
            RBrief([0u8; 32]),
            0,
            [0; 3],
            0,
        )];

        let keypoints_xy = vec![[320.0f32, 240.0]];
        let descriptors = vec![RBrief([0u8; 32])];
        let octaves = vec![0u8];
        let grid = KeypointGrid::new(&keypoints_xy, 640.0, 480.0, 64.0);

        let matches = estimator.match_by_projection(
            &map_points,
            ScalePyramid::ORB,
            &[0],
            &keypoints_xy,
            &descriptors,
            &octaves,
            &[single_view(grid, &camera, keypoints_xy.len())],
            &Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO),
            ProjectionMatchConfig {
                min_depth: 0.0,
                search_radius: 15.0,
                max_distance: 50,
            },
        );

        assert!(matches.is_empty());
    }

    #[test]
    fn test_high_hamming_rejected() {
        let estimator = make_test_estimator();
        let camera = test_camera();

        let map_points = vec![MapPoint::new(
            Vec3F64::new(0.0, 0.0, 5.0),
            RBrief([0u8; 32]),
            0,
            [0; 3],
            0,
        )];

        let keypoints_xy = vec![[320.0f32, 240.0]];
        let descriptors = vec![RBrief([0xFF; 32])];
        let octaves = vec![0u8];
        let grid = KeypointGrid::new(&keypoints_xy, 640.0, 480.0, 64.0);

        let matches = estimator.match_by_projection(
            &map_points,
            ScalePyramid::ORB,
            &[0],
            &keypoints_xy,
            &descriptors,
            &octaves,
            &[single_view(grid, &camera, keypoints_xy.len())],
            &Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO),
            ProjectionMatchConfig {
                min_depth: 0.0,
                search_radius: 15.0,
                max_distance: 50,
            },
        );

        assert!(matches.is_empty());
    }
}
