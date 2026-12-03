//! Persistent KLT track state and map-point associations.

use std::collections::{HashMap, HashSet};

use kornia_algebra::Vec3F64;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::filter::scharr_spatial_gradient_float;
use kornia_imgproc::optical_flow_pyr_lk::{
    LkPyramidU8, PYR_LK_MAX_LEVEL, PyrLKError, PyrLKParams, PyrLKPrecomputed, PyrLKResult,
    PyrLkU8Error, calc_optical_flow_pyr_lk, calc_optical_flow_pyr_lk_u8,
    calc_optical_flow_pyr_lk_with_precomputed,
};
use kornia_imgproc::pyramid::pyrdown_f32;
use thiserror::Error;

use crate::mapping::Map;
use crate::tracking::flow_tracker::ShardLayout;
use crate::tracking::timings::{TrackingTimings, timed};

// The `WindowedU8` flow step, public for the zero-allocation test only.
#[doc(hidden)]
pub use crate::tracking::flow_tracker::{
    FlowOutput, FlowSeeds, FlowStepCounts, FlowStepInput, RefillCameras, RigFlow, RigFlowCamera,
    RigFlowSettings, RoundTrip, TrackDeath,
};

/// Stable identity for a feature track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrackId(u64);

impl TrackId {
    /// Returns the numeric identifier for logging or serialization.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

/// One point tracked frame-to-frame by optical flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Track {
    id: TrackId,
    pixel: [f32; 2],
    map_point_idx: Option<usize>,
    age: u32,
    /// The associated map point's world position, copied when the track is
    /// associated and refreshed after every map change, so `WindowedU8`
    /// shards predict without the map lock; `None` once the point is culled.
    position: Option<Vec3F64>,
    /// Rig camera the track lives in; 0 outside a rig.
    camera: usize,
    /// Flow shard fixed at spawn.
    shard: usize,
}

impl Track {
    /// An unassociated track at `pixel`, outside any set: what the survivor
    /// filter measures a solve's movement from.
    pub(crate) fn at(pixel: [f32; 2]) -> Self {
        Self {
            id: TrackId(0),
            pixel,
            map_point_idx: None,
            age: 1,
            position: None,
            camera: 0,
            shard: 0,
        }
    }

    /// Stable identity across frames.
    pub fn id(&self) -> TrackId {
        self.id
    }

    /// Raw, distorted pixel position in the current frame.
    pub fn pixel(&self) -> [f32; 2] {
        self.pixel
    }

    /// Associated map-point index, if any.
    pub fn map_point_idx(&self) -> Option<usize> {
        self.map_point_idx
    }

    /// Number of consecutive frames represented by this track.
    pub fn age(&self) -> u32 {
        self.age
    }

    /// World position of the associated map point, as last refreshed.
    pub fn position(&self) -> Option<Vec3F64> {
        self.position
    }

    /// Rig camera the track lives in.
    pub fn camera(&self) -> usize {
        self.camera
    }

    /// Flow shard the track runs on.
    pub fn shard(&self) -> usize {
        self.shard
    }
}

/// A map point matched to a detected keypoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapKeypointMatch {
    pub map_point_idx: usize,
    pub keypoint_idx: usize,
}

/// One accepted numerical-flow result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowSurvivor {
    pub track_id: TrackId,
    pub pixel: [f32; 2],
    pub error: f32,
}

/// A one-to-one association between a track, map point, and keypoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeypointCorrespondence {
    pub track_id: TrackId,
    pub map_point_idx: usize,
    pub keypoint_idx: usize,
    pub distance_sq: f32,
}

/// Invalid input to a persistent track-state transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum TrackSetError {
    #[error("unknown track ID {0:?}")]
    UnknownTrackId(TrackId),
    #[error("duplicate track ID {0:?}")]
    DuplicateTrackId(TrackId),
    #[error("duplicate map-point index {0}")]
    DuplicateMapPoint(usize),
    #[error("duplicate keypoint index {0}")]
    DuplicateKeypoint(usize),
    #[error("invalid keypoint index {0}")]
    InvalidKeypointIndex(usize),
}

/// Persistent owner of track identity, age, and map-point associations.
#[derive(Debug, Default)]
pub struct TrackSet {
    next_id: u64,
    tracks: Vec<Track>,
    /// Flow shard of each new track; every track on shard 0 by default.
    layout: ShardLayout,
    /// Identities never restart, since flow shards cache templates by them.
    monotonic_ids: bool,
    /// `(id, index)` of every track, by id, and the advanced tracks, reused
    /// by [`Self::advance_kept`] so a warm flow-only frame allocates nothing.
    lookup: Vec<(TrackId, usize)>,
    advanced: Vec<Track>,
    seen: Vec<bool>,
}

impl TrackSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty set whose new tracks are spread over `threads` flow shards
    /// of a `cameras`-camera rig.
    pub fn with_flow_threads(threads: usize, cameras: usize) -> Self {
        Self {
            layout: ShardLayout::new(threads, cameras),
            ..Self::default()
        }
    }

    /// Keeps identities unique across [`Self::clear`], for flow shards that
    /// cache templates by track identity.
    pub(crate) fn with_monotonic_ids(mut self) -> Self {
        self.monotonic_ids = true;
        self
    }

    /// Drops every track, keeping the shard layout. Identities restart, as
    /// in a new set, unless they must stay unique.
    pub fn clear(&mut self) {
        self.tracks.clear();
        if !self.monotonic_ids {
            self.next_id = 0;
        }
    }

    /// Flow shard that refills `camera`.
    pub(crate) fn refill_shard(&self, camera: usize) -> usize {
        self.layout.refill_shard(camera)
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// Inserts a new, unassociated track and returns its identity.
    pub fn spawn(&mut self, pixel: [f32; 2]) -> TrackId {
        self.spawn_in(pixel, 0, 0)
    }

    /// As [`Self::spawn`], in rig camera `camera`, on flow shard `shard`.
    pub fn spawn_in(&mut self, pixel: [f32; 2], camera: usize, shard: usize) -> TrackId {
        let id = self.allocate_id();
        self.tracks.push(Track {
            id,
            pixel,
            map_point_idx: None,
            age: 1,
            position: None,
            camera,
            shard,
        });
        id
    }

    /// As [`Self::spawn_in`], on the shard the layout gives `camera`.
    pub fn spawn_on(&mut self, pixel: [f32; 2], camera: usize) -> TrackId {
        let shard = self.layout.assign(camera);
        self.spawn_in(pixel, camera, shard)
    }

    /// A new track already associated with map point `map_point_idx` at
    /// `position` (world frame).
    #[doc(hidden)]
    pub fn spawn_associated(
        &mut self,
        pixel: [f32; 2],
        camera: usize,
        map_point_idx: usize,
        position: Vec3F64,
    ) -> TrackId {
        let id = self.spawn_on(pixel, camera);
        if let Some(track) = self.tracks.last_mut() {
            track.map_point_idx = Some(map_point_idx);
            track.position = Some(position);
        }
        id
    }

    /// Rewrites every associated track's `position` from `map`, `None` for a
    /// culled point; returns how many it rewrote.
    pub fn refresh_positions(&mut self, map: &Map) -> u64 {
        let mut rewritten = 0;
        for track in &mut self.tracks {
            let Some(idx) = track.map_point_idx else {
                continue;
            };
            track.position = map
                .map_points()
                .get(idx)
                .filter(|mp| !mp.culled)
                .map(|mp| mp.position);
            rewritten += 1;
        }
        rewritten
    }

    /// Gives map point `map_point_idx` at `position` to the unassociated
    /// track of `camera` nearest `pixel`, within `max_distance_px`; keeps its
    /// identity, so its shard and template. Returns whether one was found.
    pub(crate) fn associate_nearest(
        &mut self,
        pixel: [f32; 2],
        camera: usize,
        max_distance_px: f32,
        map_point_idx: usize,
        position: Vec3F64,
    ) -> bool {
        let distance = |track: &Track| (track.pixel[0] - pixel[0]).hypot(track.pixel[1] - pixel[1]);
        let nearest = self
            .tracks
            .iter_mut()
            .filter(|track| track.map_point_idx.is_none() && track.camera() == camera)
            .filter(|track| distance(track) <= max_distance_px)
            .min_by(|a, b| distance(a).total_cmp(&distance(b)));
        let Some(track) = nearest else {
            return false;
        };
        track.map_point_idx = Some(map_point_idx);
        track.position = Some(position);
        true
    }

    /// The tracks without a map point that `survivors` advance, one frame on,
    /// for [`Self::restore`] after a reconcile drops them.
    pub(crate) fn advanced_unassociated(&self, survivors: &[FlowSurvivor]) -> Vec<Track> {
        let unassociated: HashMap<TrackId, Track> = self
            .tracks
            .iter()
            .filter(|track| track.map_point_idx.is_none())
            .map(|track| (track.id, *track))
            .collect();
        survivors
            .iter()
            .filter_map(|survivor| {
                let previous = unassociated.get(&survivor.track_id)?;
                Some(Track {
                    pixel: survivor.pixel,
                    age: previous.age.saturating_add(1),
                    ..*previous
                })
            })
            .collect()
    }

    /// Adds back tracks of [`Self::advanced_unassociated`]; their identities
    /// predate any reconcile, so they cannot collide with its new ones.
    pub(crate) fn restore(&mut self, tracks: Vec<Track>) {
        self.tracks.extend(tracks);
    }

    /// Keeps per camera at most `per_camera` tracks, each `min_spacing_px`
    /// from every kept one, oldest first; the kept tracks stay in order.
    pub(crate) fn thin(&mut self, per_camera: usize, min_spacing_px: f32) {
        let mut by_age: Vec<usize> = (0..self.tracks.len()).collect();
        by_age
            .sort_unstable_by_key(|&k| (std::cmp::Reverse(self.tracks[k].age), self.tracks[k].id));
        let mut keep = vec![false; self.tracks.len()];
        let mut kept: Vec<Track> = Vec::with_capacity(self.tracks.len());
        for k in by_age {
            let track = self.tracks[k];
            let mut same_camera = kept.iter().filter(|t| t.camera == track.camera);
            let full = same_camera.clone().count() >= per_camera;
            let crowded = same_camera.any(|t| {
                (t.pixel[0] - track.pixel[0]).hypot(t.pixel[1] - track.pixel[1]) < min_spacing_px
            });
            if !full && !crowded {
                keep[k] = true;
                kept.push(track);
            }
        }
        let mut keep = keep.into_iter();
        self.tracks.retain(|_| keep.next().unwrap_or(false));
    }

    /// Advances the set onto the `survivors` whose track `keep` accepts, as
    /// [`Self::advance`].
    /// In place: validation completes before state changes, so an error
    /// leaves the set unchanged, and once warm nothing allocates.
    #[doc(hidden)]
    pub fn advance_kept(
        &mut self,
        survivors: &[FlowSurvivor],
        keep: impl Fn(&Track) -> bool,
    ) -> Result<(), TrackSetError> {
        self.lookup.clear();
        self.lookup.extend(
            self.tracks
                .iter()
                .enumerate()
                .map(|(k, track)| (track.id, k)),
        );
        self.lookup.sort_unstable();
        self.seen.clear();
        self.seen.resize(self.tracks.len(), false);
        let lookup = &self.lookup;
        let index_of = |id: TrackId| {
            lookup
                .binary_search_by_key(&id, |&(id, _)| id)
                .map(|slot| lookup[slot].1)
                .map_err(|_| TrackSetError::UnknownTrackId(id))
        };
        for survivor in survivors {
            let k = index_of(survivor.track_id)?;
            if std::mem::replace(&mut self.seen[k], true) {
                return Err(TrackSetError::DuplicateTrackId(survivor.track_id));
            }
        }
        self.advanced.clear();
        for survivor in survivors {
            let previous = self.tracks[index_of(survivor.track_id)?];
            if keep(&previous) {
                self.advanced.push(Track {
                    pixel: survivor.pixel,
                    age: previous.age.saturating_add(1),
                    ..previous
                });
            }
        }
        std::mem::swap(&mut self.tracks, &mut self.advanced);
        Ok(())
    }

    /// Whether some track follows map point `map_point_idx`.
    pub(crate) fn follows(&self, map_point_idx: usize) -> bool {
        self.tracks
            .iter()
            .any(|track| track.map_point_idx == Some(map_point_idx))
    }

    /// Advances the active set to the supplied KLT survivors.
    ///
    /// Validation completes before state changes, so an error leaves the set
    /// unchanged.
    pub fn advance(&mut self, survivors: Vec<FlowSurvivor>) -> Result<(), TrackSetError> {
        let by_id: HashMap<TrackId, Track> =
            self.tracks.iter().map(|track| (track.id, *track)).collect();
        let mut seen = HashSet::with_capacity(survivors.len());
        for survivor in &survivors {
            if !by_id.contains_key(&survivor.track_id) {
                return Err(TrackSetError::UnknownTrackId(survivor.track_id));
            }
            if !seen.insert(survivor.track_id) {
                return Err(TrackSetError::DuplicateTrackId(survivor.track_id));
            }
        }

        self.tracks = survivors
            .into_iter()
            .map(|survivor| {
                let previous = by_id[&survivor.track_id];
                Track {
                    pixel: survivor.pixel,
                    age: previous.age.saturating_add(1),
                    ..previous
                }
            })
            .collect();
        Ok(())
    }

    /// Reconciles active tracks with detector/map matches for this frame.
    ///
    /// Existing map points retain identity and advance one frame. New map
    /// points receive fresh identities at age one. Unmatched tracks are
    /// removed. Validation is transactional.
    pub fn reconcile_from_matches(
        &mut self,
        matches: &[MapKeypointMatch],
        keypoints: &[[f32; 2]],
    ) -> Result<(), TrackSetError> {
        self.reconcile_in_cameras(matches, keypoints, |_| 0)
    }

    /// As [`Self::reconcile_from_matches`] over every rig camera's keypoints:
    /// `camera_of` gives the camera of a keypoint index. A map point now seen
    /// by another camera starts a new track, since its template and shard
    /// belong to the old camera.
    pub(crate) fn reconcile_in_cameras(
        &mut self,
        matches: &[MapKeypointMatch],
        keypoints: &[[f32; 2]],
        camera_of: impl Fn(usize) -> usize,
    ) -> Result<(), TrackSetError> {
        let mut seen_map_points = HashSet::with_capacity(matches.len());
        let mut seen_keypoints = HashSet::with_capacity(matches.len());
        for matched in matches {
            if matched.keypoint_idx >= keypoints.len() {
                return Err(TrackSetError::InvalidKeypointIndex(matched.keypoint_idx));
            }
            if !seen_map_points.insert(matched.map_point_idx) {
                return Err(TrackSetError::DuplicateMapPoint(matched.map_point_idx));
            }
            if !seen_keypoints.insert(matched.keypoint_idx) {
                return Err(TrackSetError::DuplicateKeypoint(matched.keypoint_idx));
            }
        }

        let old_by_map_point: HashMap<usize, Track> = self
            .tracks
            .iter()
            .filter_map(|track| track.map_point_idx.map(|idx| (idx, *track)))
            .collect();
        let retained = |matched: &MapKeypointMatch| {
            old_by_map_point
                .get(&matched.map_point_idx)
                .filter(|previous| previous.camera() == camera_of(matched.keypoint_idx))
        };
        let new_count = matches
            .iter()
            .filter(|matched| retained(matched).is_none())
            .count();
        let start_id = self.reserve_ids(new_count);
        let mut next_new_id = start_id;

        let mut tracks = Vec::with_capacity(matches.len());
        for matched in matches {
            let pixel = keypoints[matched.keypoint_idx];
            let track = if let Some(previous) = retained(matched) {
                Track {
                    pixel,
                    map_point_idx: Some(matched.map_point_idx),
                    age: previous.age.saturating_add(1),
                    ..*previous
                }
            } else {
                let id = TrackId(next_new_id);
                next_new_id += 1;
                let camera = camera_of(matched.keypoint_idx);
                Track {
                    id,
                    pixel,
                    map_point_idx: Some(matched.map_point_idx),
                    age: 1,
                    position: None,
                    camera,
                    shard: self.layout.assign(camera),
                }
            };
            tracks.push(track);
        }
        self.tracks = tracks;
        Ok(())
    }

    fn allocate_id(&mut self) -> TrackId {
        let id = TrackId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("track ID space exhausted");
        id
    }

    fn reserve_ids(&mut self, count: usize) -> u64 {
        let start = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(count as u64)
            .expect("track ID space exhausted");
        start
    }
}

/// SLAM-specific acceptance thresholds for numerical KLT results.
#[derive(Debug, Clone, Copy)]
pub struct SurvivorFilterConfig {
    pub max_error: f32,
    pub max_movement_px: f32,
    pub border_margin_px: f32,
}

impl Default for SurvivorFilterConfig {
    fn default() -> Self {
        Self {
            max_error: 20.0,
            max_movement_px: 60.0,
            border_margin_px: 10.0,
        }
    }
}

/// A start pixel per track and a shallower search, for a frame whose motion
/// is predicted well.
#[derive(Debug, Clone, Copy)]
pub struct FlowPrediction<'a> {
    /// Raw pixel where each track is expected, in track order.
    pub initial_pixels: &'a [[f32; 2]],
    /// Deepest pyramid level searched; capped at the tracker's own.
    pub max_level: usize,
    /// Gauss-Newton iterations per level.
    pub max_iter: usize,
}

/// Stateless numerical KLT executor.
#[derive(Debug, Clone)]
pub struct KltTracker {
    params: PyrLKParams,
    survivor_filter: SurvivorFilterConfig,
    kernel: LkKernel,
}

/// The pyramidal LK implementation behind [`KltTracker::track_cached`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LkKernel {
    /// kornia-imgproc's f32 LK on f32 pyramids and Scharr gradients.
    #[default]
    F32,
    /// OpenCV's scheme: u8 pyramid, i16 Scharr, Q14 fixed-point windows.
    FixedPointU8,
    /// Window-only fixed-point LK on cached per-track templates, run by the
    /// flow shards of `RigFlow`.
    WindowedU8,
}

/// A failed flow solve, from either kernel.
#[derive(Debug, Error)]
pub enum FlowError {
    #[error(transparent)]
    F32(#[from] PyrLKError),
    #[error(transparent)]
    FixedPoint(#[from] PyrLkU8Error),
}

impl Default for KltTracker {
    fn default() -> Self {
        Self::new(PyrLKParams::default(), SurvivorFilterConfig::default())
    }
}

impl KltTracker {
    pub fn new(params: PyrLKParams, survivor_filter: SurvivorFilterConfig) -> Self {
        Self {
            params,
            survivor_filter,
            kernel: LkKernel::default(),
        }
    }

    /// Tracks with `kernel` in [`Self::track_cached`].
    pub fn with_kernel(mut self, kernel: LkKernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// Tracks with `win × win` LK windows; the f32 kernel supports 21 only.
    pub fn with_window(mut self, win: usize) -> Self {
        self.params.win_size = win;
        self
    }

    pub fn params(&self) -> &PyrLKParams {
        &self.params
    }

    /// The kernel [`Self::track_cached`] runs on.
    pub fn kernel(&self) -> LkKernel {
        self.kernel
    }

    pub fn survivor_filter(&self) -> SurvivorFilterConfig {
        self.survivor_filter
    }

    pub fn track(
        &self,
        tracks: &[Track],
        previous: &Image<u8, 1>,
        current: &Image<u8, 1>,
    ) -> Result<Vec<FlowSurvivor>, PyrLKError> {
        self.track_impl(tracks, None, previous, current)
    }

    pub fn track_with_initial(
        &self,
        tracks: &[Track],
        initial_pixels: &[[f32; 2]],
        previous: &Image<u8, 1>,
        current: &Image<u8, 1>,
    ) -> Result<Vec<FlowSurvivor>, PyrLKError> {
        if initial_pixels.len() != tracks.len() {
            return Err(PyrLKError::InitialFlowLengthMismatch {
                expected: tracks.len(),
                provided: initial_pixels.len(),
            });
        }
        self.track_impl(tracks, Some(initial_pixels), previous, current)
    }

    fn track_impl(
        &self,
        tracks: &[Track],
        initial_pixels: Option<&[[f32; 2]]>,
        previous: &Image<u8, 1>,
        current: &Image<u8, 1>,
    ) -> Result<Vec<FlowSurvivor>, PyrLKError> {
        if tracks.is_empty() {
            return Ok(Vec::new());
        }

        let previous_f32 = previous
            .cast::<f32>()
            .expect("u8 -> f32 image cast is always representable");
        let current_f32 = current
            .cast::<f32>()
            .expect("u8 -> f32 image cast is always representable");
        let previous_pixels: Vec<[f32; 2]> = tracks.iter().map(Track::pixel).collect();
        let mut params = self.params.clone();
        params.use_initial_flow = initial_pixels.is_some();
        let result = calc_optical_flow_pyr_lk(
            &previous_f32,
            &current_f32,
            &previous_pixels,
            initial_pixels,
            &params,
        )?;

        Ok(self.survivors(tracks, &result, current.size()))
    }

    /// Like [`Self::track`], reusing the pyramid `cache` built for the
    /// previous call's `current` image when it is this call's `previous`,
    /// and adding the pyramid build and the flow solve to `timings`. On
    /// [`LkKernel::F32`] the flow is bit-identical to [`Self::track`]: the
    /// same kornia-imgproc calls run on the same inputs.
    ///
    /// With a `prediction`, LK starts each track at its predicted pixel and
    /// searches only the prediction's levels of the same pyramid.
    pub fn track_cached(
        &self,
        cache: &mut KltPyramidCache,
        tracks: &[Track],
        prediction: Option<FlowPrediction<'_>>,
        previous: &Image<u8, 1>,
        current: &Image<u8, 1>,
        timings: &mut TrackingTimings,
    ) -> Result<Vec<FlowSurvivor>, FlowError> {
        if tracks.is_empty() {
            return Ok(Vec::new());
        }
        check_same_size(previous, current)?;
        // `WindowedU8` runs on `RigFlow`'s shards; here it means the same
        // fixed-point scheme on a full pyramid.
        if matches!(self.kernel, LkKernel::FixedPointU8 | LkKernel::WindowedU8) {
            return self.track_cached_u8(cache, tracks, prediction, previous, current, timings);
        }
        let max_level = self.params.max_level;
        // Checked before `max_level + 1` sizes any pyramid, as the uncached
        // path does.
        if max_level > PYR_LK_MAX_LEVEL {
            return Err(PyrLKError::InvalidMaxLevel {
                max_level,
                max_supported: PYR_LK_MAX_LEVEL,
            }
            .into());
        }
        let (mut precomputed, next_image) = timed(&mut timings.klt_build, || {
            let (prev_pyr, grad_x_pyr, grad_y_pyr) = match cache.take_for(previous, max_level) {
                Some(cached) => cached.into_parts()?,
                None => LevelPyramid::build(previous, max_level)?.into_parts()?,
            };
            let next = LevelPyramid::build(current, max_level)?;
            let precomputed = PyrLKPrecomputed {
                prev_pyr,
                next_pyr: next.levels,
                grad_x_pyr,
                grad_y_pyr,
            };
            Ok::<_, PyrLKError>((precomputed, next.image))
        })?;
        let survivors = match prediction {
            None => self.solve(
                tracks,
                None,
                &precomputed,
                &self.params,
                current.size(),
                timings,
            ),
            Some(prediction) => {
                let levels = prediction.max_level.min(max_level) + 1;
                let params = PyrLKParams {
                    max_level: levels - 1,
                    max_iter: prediction.max_iter,
                    ..self.params.clone()
                };
                // The coarse levels stay in the cache for the next frame.
                let mut next_tail = precomputed.next_pyr.split_off(levels);
                precomputed.prev_pyr.truncate(levels);
                precomputed.grad_x_pyr.truncate(levels);
                precomputed.grad_y_pyr.truncate(levels);
                let survivors = self.solve(
                    tracks,
                    Some(prediction.initial_pixels),
                    &precomputed,
                    &params,
                    current.size(),
                    timings,
                );
                precomputed.next_pyr.append(&mut next_tail);
                survivors
            }
        };
        cache.entry = Some(LevelPyramid {
            image: next_image,
            levels: precomputed.next_pyr,
        });
        Ok(survivors?)
    }

    /// [`Self::track_cached`] on the fixed-point kernel. The current frame's
    /// pyramid is built with derivatives so it serves as the next previous;
    /// the two pyramids are recycled.
    fn track_cached_u8(
        &self,
        cache: &mut KltPyramidCache,
        tracks: &[Track],
        prediction: Option<FlowPrediction<'_>>,
        previous: &Image<u8, 1>,
        current: &Image<u8, 1>,
        timings: &mut TrackingTimings,
    ) -> Result<Vec<FlowSurvivor>, FlowError> {
        let (win, max_level) = (self.params.win_size, self.params.max_level);
        let (prev_pyr, next_pyr) = timed(&mut timings.klt_build, || {
            let cached = cache.take_u8_for(previous);
            let next_pyr = match cache.u8_spare.take() {
                Some(mut spare) => {
                    spare.rebuild(current, win, max_level, true)?;
                    spare
                }
                None => LkPyramidU8::new(current, win, max_level, true)?,
            };
            // A pyramid cached by a tracker of another depth or window is
            // rebuilt: LK needs both pyramids alike.
            let prev_pyr = match cached.filter(|pyr| {
                pyr.win_size() == next_pyr.win_size() && pyr.num_levels() == next_pyr.num_levels()
            }) {
                Some(cached) => cached,
                None => LkPyramidU8::new(previous, win, max_level, true)?,
            };
            Ok::<_, PyrLkU8Error>((prev_pyr, next_pyr))
        })?;
        let mut params = self.params.clone();
        if let Some(prediction) = &prediction {
            params.max_level = prediction.max_level.min(max_level);
            params.max_iter = prediction.max_iter;
        }
        params.use_initial_flow = prediction.is_some();
        let previous_pixels: Vec<[f32; 2]> = tracks.iter().map(Track::pixel).collect();
        let initial = prediction.map(|p| p.initial_pixels);
        let result = timed(&mut timings.klt_track, || {
            calc_optical_flow_pyr_lk_u8(&prev_pyr, &next_pyr, &previous_pixels, initial, &params)
        });
        cache.u8_spare = Some(prev_pyr);
        cache.u8_entry = Some((current.clone(), next_pyr));
        Ok(self.survivors(tracks, &result?, current.size()))
    }

    fn solve(
        &self,
        tracks: &[Track],
        initial_pixels: Option<&[[f32; 2]]>,
        precomputed: &PyrLKPrecomputed,
        params: &PyrLKParams,
        image_size: ImageSize,
        timings: &mut TrackingTimings,
    ) -> Result<Vec<FlowSurvivor>, PyrLKError> {
        let previous_pixels: Vec<[f32; 2]> = tracks.iter().map(Track::pixel).collect();
        let mut params = params.clone();
        params.use_initial_flow = initial_pixels.is_some();
        let result = timed(&mut timings.klt_track, || {
            calc_optical_flow_pyr_lk_with_precomputed(
                precomputed,
                &previous_pixels,
                initial_pixels,
                &params,
            )
        })?;
        Ok(self.survivors(tracks, &result, image_size))
    }

    fn survivors(
        &self,
        tracks: &[Track],
        result: &PyrLKResult,
        image_size: ImageSize,
    ) -> Vec<FlowSurvivor> {
        let width = image_size.width as f32;
        let height = image_size.height as f32;
        let mut survivors = Vec::with_capacity(tracks.len());
        for (index, track) in tracks.iter().enumerate() {
            let next_pt = result.next_pts[index];
            if Self::accepts(
                track,
                result.status[index],
                result.error[index],
                next_pt,
                [width, height],
                &self.survivor_filter,
            ) {
                survivors.push(FlowSurvivor {
                    track_id: track.id,
                    pixel: next_pt,
                    error: result.error[index],
                });
            }
        }
        survivors
    }

    /// Whether a flow result for `track` survives `filter`.
    pub(crate) fn accepts(
        track: &Track,
        status: u8,
        error: f32,
        next_pixel: [f32; 2],
        image_size: [f32; 2],
        filter: &SurvivorFilterConfig,
    ) -> bool {
        Self::rejects(track, status, error, next_pixel, image_size, filter).is_none()
    }

    /// The first test of [`Self::accepts`] a flow result fails, `None` when
    /// it survives.
    pub(crate) fn rejects(
        track: &Track,
        status: u8,
        error: f32,
        next_pixel: [f32; 2],
        image_size: [f32; 2],
        filter: &SurvivorFilterConfig,
    ) -> Option<TrackDeath> {
        if status == 0 {
            return Some(TrackDeath::FlowFail);
        }
        if !error.is_finite() || error > filter.max_error {
            return Some(TrackDeath::Error);
        }
        if !next_pixel[0].is_finite() || !next_pixel[1].is_finite() {
            return Some(TrackDeath::FlowFail);
        }
        let margin = filter.border_margin_px;
        if next_pixel[0] < margin
            || next_pixel[1] < margin
            || next_pixel[0] > image_size[0] - margin
            || next_pixel[1] > image_size[1] - margin
        {
            return Some(TrackDeath::OutOfImage);
        }
        let dx = next_pixel[0] - track.pixel[0];
        let dy = next_pixel[1] - track.pixel[1];
        let max_movement_sq = filter.max_movement_px * filter.max_movement_px;
        (dx * dx + dy * dy > max_movement_sq).then_some(TrackDeath::Movement)
    }
}

fn check_same_size(previous: &Image<u8, 1>, current: &Image<u8, 1>) -> Result<(), PyrLKError> {
    if previous.size() != current.size() {
        return Err(PyrLKError::ImageSizeMismatch {
            prev_width: previous.width(),
            prev_height: previous.height(),
            next_width: current.width(),
            next_height: current.height(),
        });
    }
    Ok(())
}

/// One image's LK pyramid, built exactly as `build_lk_precomputed` builds
/// each side, so a cached pyramid yields bit-identical flow.
struct LevelPyramid {
    image: Image<u8, 1>,
    levels: Vec<Image<f32, 1>>,
}

type PyramidParts = (Vec<Image<f32, 1>>, Vec<Image<f32, 1>>, Vec<Image<f32, 1>>);

impl LevelPyramid {
    fn build(image: &Image<u8, 1>, max_level: usize) -> Result<Self, PyrLKError> {
        let mut levels = Vec::with_capacity(max_level + 1);
        levels.push(image.cast::<f32>()?);
        for level in 1..=max_level {
            let src = &levels[level - 1];
            let size = ImageSize {
                width: src.width().div_ceil(2),
                height: src.height().div_ceil(2),
            };
            let mut down = Image::from_size_val(size, 0.0f32)?;
            pyrdown_f32(src, &mut down)?;
            levels.push(down);
        }
        Ok(Self {
            image: image.clone(),
            levels,
        })
    }

    /// Splits into `(levels, grad_x, grad_y)`. The gradients are computed
    /// only here: an image needs them only once it is the previous frame.
    fn into_parts(self) -> Result<PyramidParts, PyrLKError> {
        let mut grad_x = Vec::with_capacity(self.levels.len());
        let mut grad_y = Vec::with_capacity(self.levels.len());
        for level in &self.levels {
            let mut ix = Image::from_size_val(level.size(), 0.0f32)?;
            let mut iy = Image::from_size_val(level.size(), 0.0f32)?;
            scharr_spatial_gradient_float(level, &mut ix, &mut iy)?;
            grad_x.push(ix);
            grad_y.push(iy);
        }
        Ok((self.levels, grad_x, grad_y))
    }
}

/// The last tracked frame's LK pyramid, kept so the next frame does not
/// rebuild it as its previous image.
#[derive(Default)]
pub struct KltPyramidCache {
    entry: Option<LevelPyramid>,
    u8_entry: Option<(Image<u8, 1>, LkPyramidU8)>,
    u8_spare: Option<LkPyramidU8>,
}

impl std::fmt::Debug for KltPyramidCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KltPyramidCache")
            .field("cached", &self.entry.is_some())
            .finish()
    }
}

impl KltPyramidCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes the cached pyramid if it was built from exactly `image`'s
    /// pixels; a byte compare is cheap next to a pyramid and makes a stale
    /// cache impossible to use.
    fn take_for(&mut self, image: &Image<u8, 1>, max_level: usize) -> Option<LevelPyramid> {
        let entry = self.entry.take()?;
        (entry.levels.len() == max_level + 1
            && entry.image.size() == image.size()
            && entry.image.as_slice() == image.as_slice())
        .then_some(entry)
    }

    /// Like [`Self::take_for`] for the fixed-point kernel's pyramid; a stale
    /// one is kept as the spare to rebuild into.
    fn take_u8_for(&mut self, image: &Image<u8, 1>) -> Option<LkPyramidU8> {
        let (source, pyramid) = self.u8_entry.take()?;
        if source.size() == image.size() && source.as_slice() == image.as_slice() {
            Some(pyramid)
        } else {
            self.u8_spare = Some(pyramid);
            None
        }
    }
}

/// Deterministically snaps associated survivors to unique detected keypoints.
///
/// Candidates are considered greedily by distance, then track ID and
/// keypoint index. This guarantees one-to-one output but does not promise a
/// globally maximum-cardinality assignment.
pub fn snap_unique(
    tracks: &TrackSet,
    survivors: &[FlowSurvivor],
    keypoints: &[[f32; 2]],
    radius_px: f32,
) -> Result<Vec<KeypointCorrespondence>, TrackSetError> {
    let by_id: HashMap<TrackId, &Track> = tracks
        .tracks
        .iter()
        .map(|track| (track.id, track))
        .collect();
    let mut seen_survivors = HashSet::with_capacity(survivors.len());
    for survivor in survivors {
        if !by_id.contains_key(&survivor.track_id) {
            return Err(TrackSetError::UnknownTrackId(survivor.track_id));
        }
        if !seen_survivors.insert(survivor.track_id) {
            return Err(TrackSetError::DuplicateTrackId(survivor.track_id));
        }
    }

    if radius_px < 0.0 || !radius_px.is_finite() {
        return Ok(Vec::new());
    }
    let radius_sq = radius_px * radius_px;
    let mut candidates = Vec::new();
    for survivor in survivors {
        let track = by_id[&survivor.track_id];
        let Some(map_point_idx) = track.map_point_idx else {
            continue;
        };
        if !survivor.pixel[0].is_finite() || !survivor.pixel[1].is_finite() {
            continue;
        }
        for (keypoint_idx, keypoint) in keypoints.iter().enumerate() {
            let dx = keypoint[0] - survivor.pixel[0];
            let dy = keypoint[1] - survivor.pixel[1];
            let distance_sq = dx * dx + dy * dy;
            if distance_sq.is_finite() && distance_sq <= radius_sq {
                candidates.push(KeypointCorrespondence {
                    track_id: survivor.track_id,
                    map_point_idx,
                    keypoint_idx,
                    distance_sq,
                });
            }
        }
    }

    candidates.sort_by(|left, right| {
        left.distance_sq
            .total_cmp(&right.distance_sq)
            .then_with(|| left.track_id.cmp(&right.track_id))
            .then_with(|| left.keypoint_idx.cmp(&right.keypoint_idx))
            .then_with(|| left.map_point_idx.cmp(&right.map_point_idx))
    });

    let mut used_tracks = HashSet::new();
    let mut used_map_points = HashSet::new();
    let mut used_keypoints = HashSet::new();
    let mut accepted = Vec::new();
    for candidate in candidates {
        if used_tracks.contains(&candidate.track_id)
            || used_map_points.contains(&candidate.map_point_idx)
            || used_keypoints.contains(&candidate.keypoint_idx)
        {
            continue;
        }
        used_tracks.insert(candidate.track_id);
        used_map_points.insert(candidate.map_point_idx);
        used_keypoints.insert(candidate.keypoint_idx);
        accepted.push(candidate);
    }
    Ok(accepted)
}

/// Advances the track set onto this frame's optical-flow survivors, clearing it
/// when flow failed or the survivors cannot be applied. A cleared set simply
/// re-seeds from the next successful frame.
pub(crate) fn carry_klt_survivors(track_set: &mut TrackSet, survivors: Option<Vec<FlowSurvivor>>) {
    if survivors.is_none_or(|survivors| track_set.advance(survivors).is_err()) {
        track_set.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;

    /// A map with one keyframe and a landmark per position, each seen by
    /// its own feature.
    fn map_with(positions: &[Vec3F64]) -> Map {
        use crate::mapping::map::tests::test_frame;
        use crate::mapping::map::{Keyframe, LandmarkSeed, ObservationKey};
        let mut map = Map::new();
        let descriptors = (0..positions.len()).map(|i| [i as u8; 32]).collect();
        map.insert_keyframe(Keyframe::from_frame(test_frame(0, descriptors)))
            .unwrap();
        for (feature, &position) in positions.iter().enumerate() {
            map.insert_landmark(LandmarkSeed {
                position,
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: feature,
                },
            })
            .unwrap();
        }
        map
    }

    #[test]
    fn refresh_positions_follows_moved_and_culled_points() {
        let before = Vec3F64::new(0.0, 0.0, 4.0);
        let moved = Vec3F64::new(0.5, 0.0, 4.0);
        let mut tracks = TrackSet::new();
        tracks
            .reconcile_from_matches(
                &[
                    MapKeypointMatch {
                        map_point_idx: 0,
                        keypoint_idx: 0,
                    },
                    MapKeypointMatch {
                        map_point_idx: 1,
                        keypoint_idx: 1,
                    },
                ],
                &[[10.0, 10.0], [20.0, 20.0]],
            )
            .unwrap();
        tracks.spawn([30.0, 30.0]);

        assert_eq!(tracks.refresh_positions(&map_with(&[before, before])), 2);
        assert!(
            tracks.tracks()[..2]
                .iter()
                .all(|t| t.position() == Some(before))
        );
        assert_eq!(tracks.tracks()[2].position(), None);

        // The map changed under the tracks: one point moved, the other merged away.
        let mut map = map_with(&[moved, before]);
        let merged = map.merge_map_points(0, 1).unwrap();
        assert_eq!(tracks.refresh_positions(&map), 2);
        let position_of = |idx: usize| {
            tracks
                .tracks()
                .iter()
                .find(|t| t.map_point_idx() == Some(idx))
                .unwrap()
                .position()
        };
        assert_eq!(position_of(merged.replaced), None);
        assert_eq!(
            position_of(merged.survivor),
            Some(map.map_points()[merged.survivor].position)
        );
    }

    /// A set for `WindowedU8` shards never reuses an identity after a clear,
    /// since templates are cached by it; the default set restarts at 0.
    #[test]
    fn monotonic_identities_survive_a_clear() {
        let mut plain = TrackSet::new();
        plain.spawn([1.0, 1.0]);
        plain.clear();
        assert_eq!(plain.spawn([1.0, 1.0]).as_u64(), 0);
        let mut windowed = TrackSet::new().with_monotonic_ids();
        windowed.spawn([1.0, 1.0]);
        windowed.clear();
        assert_eq!(windowed.spawn([1.0, 1.0]).as_u64(), 1);
    }

    /// Camera and shard indices are kept whole, so a track never reads
    /// another camera's image.
    #[test]
    fn camera_and_shard_indices_do_not_wrap() {
        let mut tracks = TrackSet::with_flow_threads(1, 257);
        tracks.spawn_on([1.0, 1.0], 256);
        tracks.spawn_in([1.0, 1.0], 300, 256);
        let ids: Vec<_> = tracks
            .tracks()
            .iter()
            .map(|t| (t.camera(), t.shard()))
            .collect();
        assert_eq!(ids, [(256, 0), (300, 256)]);
    }

    /// A map point now seen by another rig camera starts a new track there.
    #[test]
    fn a_map_point_seen_by_another_camera_starts_a_new_track() {
        let mut tracks = TrackSet::with_flow_threads(2, 2);
        let matched = [MapKeypointMatch {
            map_point_idx: 7,
            keypoint_idx: 0,
        }];
        tracks
            .reconcile_in_cameras(&matched, &[[10.0, 10.0], [50.0, 10.0]], |_| 0)
            .unwrap();
        let first = tracks.tracks()[0];
        let moved = [MapKeypointMatch {
            map_point_idx: 7,
            keypoint_idx: 1,
        }];
        tracks
            .reconcile_in_cameras(&moved, &[[10.0, 10.0], [50.0, 10.0]], |kp| kp)
            .unwrap();
        let second = tracks.tracks()[0];
        assert_ne!(first.id(), second.id());
        assert_eq!((second.camera(), second.shard(), second.age()), (1, 1, 1));
    }

    #[test]
    fn spawn_inserts_tracks_with_unique_ids() {
        let mut tracks = TrackSet::new();
        let a = tracks.spawn([1.0, 2.0]);
        let b = tracks.spawn([3.0, 4.0]);

        assert_ne!(a, b);
        assert_eq!(a.as_u64(), 0);
        assert_eq!(b.as_u64(), 1);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks.tracks()[0].id(), a);
        assert_eq!(tracks.tracks()[0].pixel(), [1.0, 2.0]);
        assert_eq!(tracks.tracks()[0].map_point_idx(), None);
        assert_eq!(tracks.tracks()[0].age(), 1);
    }

    #[test]
    fn advance_replaces_tracks_and_increments_age_once() {
        let mut tracks = TrackSet::new();
        let kept = tracks.spawn([1.0, 2.0]);
        tracks.spawn([3.0, 4.0]);

        tracks
            .advance(vec![FlowSurvivor {
                track_id: kept,
                pixel: [2.0, 3.0],
                error: 0.5,
            }])
            .unwrap();

        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks.tracks()[0].id(), kept);
        assert_eq!(tracks.tracks()[0].pixel(), [2.0, 3.0]);
        assert_eq!(tracks.tracks()[0].age(), 2);
    }

    #[test]
    fn advance_rejects_unknown_and_duplicate_ids_transactionally() {
        let mut tracks = TrackSet::new();
        let id = tracks.spawn([1.0, 2.0]);
        let before = tracks.tracks().to_vec();

        let duplicate = FlowSurvivor {
            track_id: id,
            pixel: [2.0, 3.0],
            error: 0.5,
        };
        assert_eq!(
            tracks.advance(vec![duplicate, duplicate]),
            Err(TrackSetError::DuplicateTrackId(id))
        );
        assert_eq!(tracks.tracks(), before);

        let unknown = TrackId(u64::MAX);
        assert_eq!(
            tracks.advance(vec![FlowSurvivor {
                track_id: unknown,
                pixel: [2.0, 3.0],
                error: 0.5,
            }]),
            Err(TrackSetError::UnknownTrackId(unknown))
        );
        assert_eq!(tracks.tracks(), before);
    }

    #[test]
    fn reconcile_preserves_identity_and_validates_matches() {
        let mut tracks = TrackSet::new();
        tracks
            .reconcile_from_matches(
                &[MapKeypointMatch {
                    map_point_idx: 42,
                    keypoint_idx: 0,
                }],
                &[[1.0, 2.0]],
            )
            .unwrap();
        let id_42 = tracks.tracks()[0].id();

        tracks
            .reconcile_from_matches(
                &[
                    MapKeypointMatch {
                        map_point_idx: 42,
                        keypoint_idx: 0,
                    },
                    MapKeypointMatch {
                        map_point_idx: 7,
                        keypoint_idx: 1,
                    },
                ],
                &[[5.0, 6.0], [10.0, 11.0]],
            )
            .unwrap();

        let retained = tracks
            .tracks()
            .iter()
            .find(|track| track.map_point_idx() == Some(42))
            .unwrap();
        assert_eq!(retained.id(), id_42);
        assert_eq!(retained.age(), 2);
        assert_eq!(retained.pixel(), [5.0, 6.0]);

        let new = tracks
            .tracks()
            .iter()
            .find(|track| track.map_point_idx() == Some(7))
            .unwrap();
        assert_ne!(new.id(), id_42);
        assert_eq!(new.age(), 1);
        let new_id = new.id();
        let spawned_after_reconcile = tracks.spawn([20.0, 21.0]);
        assert_ne!(spawned_after_reconcile, id_42);
        assert_ne!(spawned_after_reconcile, new_id);

        let before = tracks.tracks().to_vec();
        assert_eq!(
            tracks.reconcile_from_matches(
                &[
                    MapKeypointMatch {
                        map_point_idx: 42,
                        keypoint_idx: 0,
                    },
                    MapKeypointMatch {
                        map_point_idx: 42,
                        keypoint_idx: 1,
                    },
                ],
                &[[0.0, 0.0], [1.0, 1.0]],
            ),
            Err(TrackSetError::DuplicateMapPoint(42))
        );
        assert_eq!(tracks.tracks(), before);

        assert_eq!(
            tracks.reconcile_from_matches(
                &[
                    MapKeypointMatch {
                        map_point_idx: 42,
                        keypoint_idx: 0,
                    },
                    MapKeypointMatch {
                        map_point_idx: 7,
                        keypoint_idx: 0,
                    },
                ],
                &[[0.0, 0.0]],
            ),
            Err(TrackSetError::DuplicateKeypoint(0))
        );
        assert_eq!(tracks.tracks(), before);

        assert_eq!(
            tracks.reconcile_from_matches(
                &[MapKeypointMatch {
                    map_point_idx: 42,
                    keypoint_idx: 3,
                }],
                &[[0.0, 0.0]],
            ),
            Err(TrackSetError::InvalidKeypointIndex(3))
        );
        assert_eq!(tracks.tracks(), before);
    }

    #[test]
    fn age_saturates_at_u32_max() {
        let id = TrackId(0);
        let mut tracks = TrackSet {
            next_id: 1,
            tracks: vec![Track {
                id,
                pixel: [1.0, 2.0],
                map_point_idx: None,
                age: u32::MAX,
                position: None,
                camera: 0,
                shard: 0,
            }],
            ..TrackSet::default()
        };

        tracks
            .advance(vec![FlowSurvivor {
                track_id: id,
                pixel: [2.0, 3.0],
                error: 0.0,
            }])
            .unwrap();
        assert_eq!(tracks.tracks()[0].age(), u32::MAX);
    }

    /// Builds a black image with a white square whose corner is trackable.
    fn square_image(origin: [usize; 2]) -> Image<u8, 1> {
        const SIZE: usize = 200;
        let mut data = vec![0u8; SIZE * SIZE];
        for y in origin[1]..(origin[1] + 40).min(SIZE) {
            for x in origin[0]..(origin[0] + 40).min(SIZE) {
                data[y * SIZE + x] = 255;
            }
        }
        Image::new(
            ImageSize {
                width: SIZE,
                height: SIZE,
            },
            data,
        )
        .unwrap()
    }

    #[test]
    fn track_follows_a_known_shift() {
        let prev_img = square_image([90, 90]);
        let next_img = square_image([93, 92]); // shifted by (+3, +2)

        let mut tracks = TrackSet::new();
        let id = tracks.spawn([90.0, 90.0]);

        let survivors = KltTracker::default()
            .track(tracks.tracks(), &prev_img, &next_img)
            .expect("KLT should succeed on a clean synthetic shift");

        assert_eq!(survivors.len(), 1, "the corner should track successfully");
        let got = survivors[0].pixel;
        assert!(
            (got[0] - 93.0).abs() < 1.5 && (got[1] - 92.0).abs() < 1.5,
            "expected tracked pixel near (93, 92), got {got:?}"
        );
        assert_eq!(survivors[0].track_id, id);
    }

    #[test]
    fn cached_pyramid_tracks_bit_identically() {
        let frames = [
            square_image([90, 90]),
            square_image([93, 92]),
            square_image([95, 95]),
            square_image([96, 97]),
        ];
        let tracker = KltTracker::default();
        let mut cache = KltPyramidCache::new();
        let mut timings = TrackingTimings::default();
        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        tracks.spawn([129.0, 90.0]);

        // Frames 1->2 hit the cache; 0->2 after it misses and rebuilds.
        for (prev, next) in [(0, 1), (1, 2), (0, 2), (2, 3)] {
            let plain = tracker
                .track(tracks.tracks(), &frames[prev], &frames[next])
                .unwrap();
            let cached = tracker
                .track_cached(
                    &mut cache,
                    tracks.tracks(),
                    None,
                    &frames[prev],
                    &frames[next],
                    &mut timings,
                )
                .unwrap();
            assert_eq!(plain.len(), cached.len());
            for (a, b) in plain.iter().zip(&cached) {
                assert_eq!(a.track_id, b.track_id);
                assert_eq!(a.pixel[0].to_bits(), b.pixel[0].to_bits());
                assert_eq!(a.pixel[1].to_bits(), b.pixel[1].to_bits());
                assert_eq!(a.error.to_bits(), b.error.to_bits());
            }
        }
    }

    #[test]
    fn predicted_flow_lands_on_the_motion_and_keeps_the_cache_whole() {
        let frames = [
            square_image([90, 90]),
            square_image([93, 92]),
            square_image([95, 95]),
        ];
        let tracker = KltTracker::default();
        let mut cache = KltPyramidCache::new();
        let mut timings = TrackingTimings::default();
        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        tracks.spawn([129.0, 90.0]);

        let initial = [[93.0, 92.0], [132.0, 92.0]];
        let prediction = FlowPrediction {
            initial_pixels: &initial,
            max_level: 1,
            max_iter: 10,
        };
        let predicted = tracker
            .track_cached(
                &mut cache,
                tracks.tracks(),
                Some(prediction),
                &frames[0],
                &frames[1],
                &mut timings,
            )
            .unwrap();
        let plain = tracker
            .track(tracks.tracks(), &frames[0], &frames[1])
            .unwrap();
        assert_eq!(predicted.len(), plain.len());
        for (a, b) in predicted.iter().zip(&plain) {
            assert!((a.pixel[0] - b.pixel[0]).abs() < 0.05);
            assert!((a.pixel[1] - b.pixel[1]).abs() < 0.05);
        }

        // The cached pyramid of frame 1 still has every level: a full
        // search from it matches an uncached one bit for bit.
        let cached = tracker
            .track_cached(
                &mut cache,
                tracks.tracks(),
                None,
                &frames[1],
                &frames[2],
                &mut timings,
            )
            .unwrap();
        let uncached = tracker
            .track(tracks.tracks(), &frames[1], &frames[2])
            .unwrap();
        assert_eq!(cached, uncached);
    }

    /// Built from the system default, as the tracker the system runs.
    fn default_tracker() -> KltTracker {
        KltTracker::default().with_kernel(crate::system::FlowConfig::default().kernel.lk())
    }

    #[test]
    fn fixed_point_kernel_agrees_with_f32_and_caches_exactly() {
        let frames = [
            square_image([90, 90]),
            square_image([93, 92]),
            square_image([95, 95]),
        ];
        let f32_tracker = default_tracker();
        assert_eq!(f32_tracker.kernel(), LkKernel::F32);
        let u8_tracker = default_tracker().with_kernel(LkKernel::FixedPointU8);
        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        tracks.spawn([129.0, 90.0]);
        let mut timings = TrackingTimings::default();

        let mut cache = KltPyramidCache::new();
        let mut cached = Vec::new();
        for (prev, next) in [(0, 1), (1, 2)] {
            let fixed = u8_tracker
                .track_cached(
                    &mut cache,
                    tracks.tracks(),
                    None,
                    &frames[prev],
                    &frames[next],
                    &mut timings,
                )
                .unwrap();
            let float = f32_tracker
                .track(tracks.tracks(), &frames[prev], &frames[next])
                .unwrap();
            assert_eq!(fixed.len(), float.len());
            for (a, b) in fixed.iter().zip(&float) {
                assert!((a.pixel[0] - b.pixel[0]).abs() < 0.1);
                assert!((a.pixel[1] - b.pixel[1]).abs() < 0.1);
            }
            cached.push(fixed);
        }
        // Frame 1 -> 2 above reused frame 1's pyramid; a cold cache agrees.
        let cold = u8_tracker
            .track_cached(
                &mut KltPyramidCache::new(),
                tracks.tracks(),
                None,
                &frames[1],
                &frames[2],
                &mut timings,
            )
            .unwrap();
        assert_eq!(cold, cached[1]);
    }

    /// One cache passed between trackers of different pyramid depths: an
    /// entry of the wrong depth is rebuilt, not handed to LK.
    #[test]
    fn a_cache_of_another_depth_is_rebuilt() {
        let frames = [
            square_image([90, 90]),
            square_image([93, 92]),
            square_image([95, 95]),
        ];
        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        let mut timings = TrackingTimings::default();
        for kernel in [LkKernel::F32, LkKernel::FixedPointU8] {
            let tracker = |max_level| {
                KltTracker::new(
                    PyrLKParams {
                        max_level,
                        ..PyrLKParams::default()
                    },
                    SurvivorFilterConfig::default(),
                )
                .with_kernel(kernel)
            };
            let (shallow, deep) = (tracker(0), tracker(3));
            let mut cache = KltPyramidCache::new();
            shallow
                .track_cached(
                    &mut cache,
                    tracks.tracks(),
                    None,
                    &frames[0],
                    &frames[1],
                    &mut timings,
                )
                .unwrap();
            let shared = deep.track_cached(
                &mut cache,
                tracks.tracks(),
                None,
                &frames[1],
                &frames[2],
                &mut timings,
            );
            let cold = deep.track_cached(
                &mut KltPyramidCache::new(),
                tracks.tracks(),
                None,
                &frames[1],
                &frames[2],
                &mut timings,
            );
            assert_eq!(shared.unwrap(), cold.unwrap(), "{kernel:?}");
        }
    }

    #[test]
    fn an_unsupported_depth_is_an_error() {
        let frames = [square_image([90, 90]), square_image([93, 92])];
        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        let tracker = KltTracker::new(
            PyrLKParams {
                max_level: usize::MAX,
                ..PyrLKParams::default()
            },
            SurvivorFilterConfig::default(),
        );
        let tracked = tracker.track_cached(
            &mut KltPyramidCache::new(),
            tracks.tracks(),
            None,
            &frames[0],
            &frames[1],
            &mut TrackingTimings::default(),
        );
        assert!(matches!(
            tracked,
            Err(FlowError::F32(PyrLKError::InvalidMaxLevel { .. }))
        ));
    }

    #[test]
    fn tracker_handles_empty_and_explicit_initial_flow() {
        let image = square_image([90, 90]);
        let params = PyrLKParams {
            use_initial_flow: true,
            ..PyrLKParams::default()
        };
        let tracker = KltTracker::new(params, SurvivorFilterConfig::default());
        assert!(tracker.track(&[], &image, &image).unwrap().is_empty());

        let mut tracks = TrackSet::new();
        tracks.spawn([90.0, 90.0]);
        let mismatch = tracker
            .track_with_initial(tracks.tracks(), &[], &image, &image)
            .unwrap_err();
        assert!(matches!(
            mismatch,
            PyrLKError::InitialFlowLengthMismatch {
                expected: 1,
                provided: 0
            }
        ));

        // `track` overrides a configured true flag because no initial pixels
        // were supplied through its type-level contract.
        assert_eq!(
            tracker
                .track(tracks.tracks(), &image, &image)
                .unwrap()
                .len(),
            1
        );

        let shifted = square_image([93, 92]);
        let survivors = tracker
            .track_with_initial(tracks.tracks(), &[[93.0, 92.0]], &image, &shifted)
            .unwrap();
        assert_eq!(survivors.len(), 1);
        assert!((survivors[0].pixel[0] - 93.0).abs() < 1.5);
        assert!((survivors[0].pixel[1] - 92.0).abs() < 1.5);
    }

    #[test]
    fn survivor_filters_reject_each_failure_mode() {
        let filter = SurvivorFilterConfig::default();
        let track = Track {
            id: TrackId(0),
            pixel: [50.0, 50.0],
            map_point_idx: None,
            age: 1,
            position: None,
            camera: 0,
            shard: 0,
        };

        assert!(!KltTracker::accepts(
            &track,
            0,
            0.0,
            [51.0, 51.0],
            [100.0, 100.0],
            &filter
        ));
        assert!(!KltTracker::accepts(
            &track,
            1,
            filter.max_error + 1.0,
            [51.0, 51.0],
            [100.0, 100.0],
            &filter,
        ));
        assert!(!KltTracker::accepts(
            &track,
            1,
            0.0,
            [track.pixel()[0] + filter.max_movement_px + 1.0, 50.0],
            [200.0, 200.0],
            &filter,
        ));
        assert!(!KltTracker::accepts(
            &track,
            1,
            0.0,
            [filter.border_margin_px - 1.0, 50.0],
            [100.0, 100.0],
            &filter,
        ));
        assert!(KltTracker::accepts(
            &track,
            1,
            0.0,
            [51.0, 51.0],
            [100.0, 100.0],
            &filter,
        ));
    }

    #[test]
    fn survivor_filter_names_the_test_a_result_fails() {
        let filter = SurvivorFilterConfig::default();
        let track = Track {
            id: TrackId(0),
            pixel: [50.0, 50.0],
            map_point_idx: None,
            age: 1,
            position: None,
            camera: 0,
            shard: 0,
        };
        let reject = |status, error, pixel, size| {
            KltTracker::rejects(&track, status, error, pixel, size, &filter)
        };
        let far = [50.0 + filter.max_movement_px + 1.0, 50.0];
        assert_eq!(
            reject(0, 0.0, [51.0, 51.0], [100.0; 2]),
            Some(TrackDeath::FlowFail)
        );
        assert_eq!(
            reject(1, f32::NAN, [51.0, 51.0], [100.0; 2]),
            Some(TrackDeath::Error)
        );
        assert_eq!(
            reject(1, 0.0, [5.0, 50.0], [100.0; 2]),
            Some(TrackDeath::OutOfImage)
        );
        assert_eq!(reject(1, 0.0, far, [200.0; 2]), Some(TrackDeath::Movement));
        assert_eq!(reject(1, 0.0, [51.0, 51.0], [100.0; 2]), None);
    }

    fn associated_tracks() -> TrackSet {
        let mut tracks = TrackSet::new();
        tracks
            .reconcile_from_matches(
                &[
                    MapKeypointMatch {
                        map_point_idx: 10,
                        keypoint_idx: 0,
                    },
                    MapKeypointMatch {
                        map_point_idx: 20,
                        keypoint_idx: 1,
                    },
                ],
                &[[10.0, 10.0], [12.0, 10.0]],
            )
            .unwrap();
        tracks
    }

    #[test]
    fn snapping_is_unique_and_deterministic() {
        let tracks = associated_tracks();
        let a = tracks.tracks()[0].id();
        let b = tracks.tracks()[1].id();
        let survivors = [
            FlowSurvivor {
                track_id: a,
                pixel: [10.0, 10.0],
                error: 0.0,
            },
            FlowSurvivor {
                track_id: b,
                pixel: [10.0, 10.0],
                error: 0.0,
            },
        ];

        let first = snap_unique(&tracks, &survivors, &[[10.0, 10.0]], 3.0).unwrap();
        let second = snap_unique(&tracks, &survivors, &[[10.0, 10.0]], 3.0).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].track_id, a.min(b));
        assert_eq!(first[0].keypoint_idx, 0);
    }

    #[test]
    fn snapping_uses_nearest_keypoint_and_omits_invalid_candidates() {
        let mut tracks = associated_tracks();
        let associated = tracks.tracks()[0].id();
        let unassociated = tracks.spawn([50.0, 50.0]);
        let survivors = [
            FlowSurvivor {
                track_id: associated,
                pixel: [11.0, 10.0],
                error: 0.0,
            },
            FlowSurvivor {
                track_id: unassociated,
                pixel: [50.0, 50.0],
                error: 0.0,
            },
        ];

        let matches = snap_unique(
            &tracks,
            &survivors,
            &[[9.0, 10.0], [11.25, 10.0], [100.0, 100.0]],
            3.0,
        )
        .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].keypoint_idx, 1);
        assert_eq!(matches[0].distance_sq, 0.0625);

        let unknown = TrackId(u64::MAX);
        assert_eq!(
            snap_unique(
                &tracks,
                &[FlowSurvivor {
                    track_id: unknown,
                    pixel: [0.0, 0.0],
                    error: 0.0,
                }],
                &[],
                3.0,
            ),
            Err(TrackSetError::UnknownTrackId(unknown))
        );

        assert_eq!(
            snap_unique(&tracks, &[survivors[0], survivors[0]], &[], 3.0),
            Err(TrackSetError::DuplicateTrackId(associated))
        );
    }

    #[test]
    fn snapping_never_emits_a_duplicate_map_point() {
        let a = TrackId(0);
        let b = TrackId(1);
        let tracks = TrackSet {
            next_id: 2,
            tracks: vec![
                Track {
                    id: a,
                    pixel: [10.0, 10.0],
                    map_point_idx: Some(42),
                    age: 1,
                    position: None,
                    camera: 0,
                    shard: 0,
                },
                Track {
                    id: b,
                    pixel: [20.0, 20.0],
                    map_point_idx: Some(42),
                    age: 1,
                    position: None,
                    camera: 0,
                    shard: 0,
                },
            ],
            ..TrackSet::default()
        };
        let survivors = [
            FlowSurvivor {
                track_id: a,
                pixel: [10.0, 10.0],
                error: 0.0,
            },
            FlowSurvivor {
                track_id: b,
                pixel: [20.0, 20.0],
                error: 0.0,
            },
        ];

        let matches = snap_unique(&tracks, &survivors, &[[10.0, 10.0], [20.0, 20.0]], 1.0).unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].map_point_idx, 42);
    }
    #[test]
    fn klt_tracks_survive_skipped_frame_and_clear_without_survivors() {
        let mut tracks = TrackSet::new();
        tracks
            .reconcile_from_matches(
                &[MapKeypointMatch {
                    map_point_idx: 42,
                    keypoint_idx: 0,
                }],
                &[[10.0, 20.0]],
            )
            .unwrap();
        let track_id = tracks.tracks()[0].id();

        carry_klt_survivors(
            &mut tracks,
            Some(vec![FlowSurvivor {
                track_id,
                pixel: [12.0, 21.0],
                error: 0.5,
            }]),
        );

        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks.tracks()[0].id(), track_id);
        assert_eq!(tracks.tracks()[0].map_point_idx(), Some(42));
        assert_eq!(tracks.tracks()[0].pixel(), [12.0, 21.0]);
        assert_eq!(tracks.tracks()[0].age(), 2);

        carry_klt_survivors(&mut tracks, None);
        assert!(tracks.is_empty());
    }
}
