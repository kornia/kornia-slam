//! Local-map selection for tracking.
//!
//! Which landmarks tracking searches each frame is a tracking policy, not a
//! property of the map: the vote limits, the covisibility threshold and the
//! all-active fallback exist to bound per-frame cost. The map supplies the raw
//! observations and covisibility; the choices below are tracking's.

use std::collections::{HashMap, HashSet};

use kornia_3d::camera::{Camera, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_image::ImageSize;

use crate::features::Descriptor;
use crate::mapping::{Keyframe, Map};
use crate::rig::project_in_view;

/// Bounds on the local-map search. The defaults are the values this system has
/// been running, lifted out of the function body unchanged.
#[derive(Debug, Clone, Copy)]
pub struct LocalMapSelectionConfig {
    /// Most-voted keyframes to admit.
    pub max_voted_keyframes: usize,
    /// Covisibility neighbours to admit during the no-vote expansion.
    pub max_covis_neighbors: usize,
    /// Minimum shared landmarks for a covisibility neighbour to count.
    pub min_covis_weight: usize,
    /// Below this many selected landmarks, fall back to the whole active map.
    pub min_selected_before_fallback: usize,
    /// Which keyframes the selection admits.
    pub rules: LocalMapRules,
    /// Keep only points observed by a keyframe at or after this one: a
    /// re-seeded segment tracking its own window. `None` keeps every point.
    pub window_start_kf: Option<usize>,
}

/// How tracking picks its local keyframes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LocalMapRules {
    /// The reference keyframe plus the 10 most-voted keyframes.
    #[default]
    Kornia,
    /// ORB-SLAM3's inertial `Tracking::UpdateLocalKeyFrames`
    /// (`Tracking.cc:3457-3606`), without children and parent: this map has
    /// no spanning tree. Tracking then takes the most-voted keyframe as its
    /// reference. Costs up to 2 x 80 covisibility scans per tracked frame
    /// (one per local keyframe, in the refine and in the visibility count),
    /// against none for `Kornia` once points are tracked.
    OrbSlam3,
}

/// One local-map selection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalMapSelection {
    /// Indices of the selected map points, ascending.
    pub points: Vec<usize>,
    /// The most-voted keyframe; `None` without votes or under
    /// [`LocalMapRules::Kornia`].
    pub most_voted_keyframe: Option<usize>,
}

impl Default for LocalMapSelectionConfig {
    fn default() -> Self {
        Self {
            max_voted_keyframes: 10,
            max_covis_neighbors: 10,
            min_covis_weight: 15,
            min_selected_before_fallback: 4,
            rules: LocalMapRules::Kornia,
            window_start_kf: None,
        }
    }
}

/// Builds the local map for tracking: the rules pick keyframes and points,
/// whole-map fallback included.
pub fn select_local_map_points<D: Descriptor>(
    map: &Map<D>,
    tracked_matches: &[(usize, usize)],
    current_keyframe: Option<&Keyframe<D>>,
    config: LocalMapSelectionConfig,
) -> LocalMapSelection {
    let mut selection = match config.rules {
        LocalMapRules::Kornia => LocalMapSelection {
            points: select_voted_points(map, tracked_matches, current_keyframe, config),
            most_voted_keyframe: None,
        },
        LocalMapRules::OrbSlam3 => {
            select_orb_slam3_points(map, tracked_matches, current_keyframe, config)
        }
    };
    if let Some(start) = config.window_start_kf {
        filter_to_window(map, &mut selection.points, start);
        // An open own window keeps the tracking reference in the window too.
        selection.most_voted_keyframe = selection.most_voted_keyframe.filter(|&kf| kf >= start);
    }
    selection
}

/// Keeps the points of `points` observed by a keyframe at or after
/// `window_start_kf`.
fn filter_to_window<D: Descriptor>(map: &Map<D>, points: &mut Vec<usize>, window_start_kf: usize) {
    points.retain(|&idx| {
        map.map_points()
            .get(idx)
            .is_some_and(|mp| mp.observer_keyframes().any(|kf| kf >= window_start_kf))
    });
}

/// ORB-SLAM3's local keyframes stop growing past 80 (`Tracking.cc:3535`).
const ORB_SLAM3_MAX_LOCAL_KEYFRAMES: usize = 80;
/// Best covisible keyframes each local keyframe offers one neighbour from.
const ORB_SLAM3_NEIGHBOUR_CANDIDATES: usize = 10;
/// ORB-SLAM3 links keyframes sharing at least 15 landmarks
/// (`KeyFrame::UpdateConnections`).
const ORB_SLAM3_MIN_COVISIBILITY_WEIGHT: usize = 15;
/// The most recent keyframes added for the IMU (`Tracking.cc:3585-3600`).
const ORB_SLAM3_TEMPORAL_KEYFRAMES: usize = 20;

/// ORB-SLAM3's inertial `UpdateLocalKeyFrames` (`Tracking.cc:3457-3606`):
/// every keyframe a tracked point votes for, each one's first new best
/// covisible neighbour, then the most recent keyframes. Children and parent
/// are left out: this map has no spanning tree. The neighbour pass visits at
/// most [`ORB_SLAM3_MAX_LOCAL_KEYFRAMES`] keyframes, one covisibility scan
/// each.
fn select_orb_slam3_points<D: Descriptor>(
    map: &Map<D>,
    tracked_matches: &[(usize, usize)],
    current_keyframe: Option<&Keyframe<D>>,
    config: LocalMapSelectionConfig,
) -> LocalMapSelection {
    let mut votes: HashMap<usize, usize> = HashMap::new();
    for &(mp_idx, _) in tracked_matches {
        if let Some(mp) = map.map_points().get(mp_idx).filter(|mp| !mp.culled) {
            for obs_kf in mp.observer_keyframes() {
                *votes.entry(obs_kf).or_insert(0) += 1;
            }
        }
    }
    let mut voted: Vec<(usize, usize)> = votes
        .into_iter()
        .filter(|&(kf_idx, _)| map.get_keyframe(kf_idx).is_some())
        .collect();
    voted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    let most_voted_keyframe = voted.first().map(|&(kf_idx, _)| kf_idx);

    let mut local: Vec<usize> = voted.into_iter().map(|(kf_idx, _)| kf_idx).collect();
    if local.is_empty()
        && let Some(kf) = current_keyframe
    {
        local.push(kf.frame.idx);
    }
    let mut admitted: HashSet<usize> = local.iter().copied().collect();
    for i in 0..local.len().min(ORB_SLAM3_MAX_LOCAL_KEYFRAMES) {
        if local.len() > ORB_SLAM3_MAX_LOCAL_KEYFRAMES {
            break;
        }
        let neighbour = map
            .covisible_keyframes_min_weight(local[i], ORB_SLAM3_MIN_COVISIBILITY_WEIGHT)
            .into_iter()
            .take(ORB_SLAM3_NEIGHBOUR_CANDIDATES)
            .map(|(kf_idx, _)| kf_idx)
            .find(|kf_idx| !admitted.contains(kf_idx));
        if let Some(neighbour) = neighbour {
            admitted.insert(neighbour);
            local.push(neighbour);
        }
    }
    if local.len() < ORB_SLAM3_MAX_LOCAL_KEYFRAMES {
        for kf in map
            .keyframes()
            .iter()
            .rev()
            .take(ORB_SLAM3_TEMPORAL_KEYFRAMES)
        {
            admitted.insert(kf.frame.idx);
        }
    }

    LocalMapSelection {
        points: points_of_keyframes(map, tracked_matches, &admitted, config),
        most_voted_keyframe,
    }
}

/// Indices of non-culled map points observed by the current keyframe, the
/// keyframes owning the tracked points, and their covisibility neighbors.
fn select_voted_points<D: Descriptor>(
    map: &Map<D>,
    tracked_matches: &[(usize, usize)],
    current_keyframe: Option<&Keyframe<D>>,
    config: LocalMapSelectionConfig,
) -> Vec<usize> {
    // Vote over every keyframe observing each tracked point (ORB-SLAM3's
    // UpdateLocalKeyFrames). The vote map already encodes covisibility
    // with the current frame, so no per-seed covisibility recomputation
    // is needed — that scan is O(KF points x observations) per seed and
    // dominated per-frame tracking cost.
    let mut keyframe_votes: HashMap<usize, usize> = HashMap::new();
    for &(mp_idx, _) in tracked_matches {
        if let Some(mp) = map.map_points().get(mp_idx) {
            for obs_kf in mp.observer_keyframes() {
                *keyframe_votes.entry(obs_kf).or_insert(0) += 1;
            }
        }
    }

    let mut voted_kfs: Vec<(usize, usize)> = keyframe_votes.into_iter().collect();
    voted_kfs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    // Local keyframes: the current KF plus the best-covisible KFs from
    // the votes. Only when there are no votes (start of tracking, before
    // any matches exist) fall back to one covisibility expansion around
    // the current KF — that scan is the expensive part, so it must not
    // run on every build.
    let mut local_kf_indices: HashSet<usize> = HashSet::new();
    if let Some(kf) = current_keyframe {
        local_kf_indices.insert(kf.frame.idx);
        if voted_kfs.is_empty() {
            for (nb_idx, _) in map
                .covisible_keyframes_min_weight(kf.frame.idx, config.min_covis_weight)
                .into_iter()
                .take(config.max_covis_neighbors)
            {
                local_kf_indices.insert(nb_idx);
            }
        }
    }
    for (kf_idx, _) in voted_kfs.into_iter().take(config.max_voted_keyframes) {
        local_kf_indices.insert(kf_idx);
    }

    points_of_keyframes(map, tracked_matches, &local_kf_indices, config)
}

/// The non-culled points that `local_kf_indices` hold or `tracked_matches`
/// name, ascending; every active point when fewer than
/// `min_selected_before_fallback` remain.
fn points_of_keyframes<D: Descriptor>(
    map: &Map<D>,
    tracked_matches: &[(usize, usize)],
    local_kf_indices: &HashSet<usize>,
    config: LocalMapSelectionConfig,
) -> Vec<usize> {
    let mut mp_indices: HashSet<usize> = HashSet::new();
    for &(mp_idx, _) in tracked_matches {
        if mp_idx < map.map_points().len() {
            mp_indices.insert(mp_idx);
        }
    }
    for kf in map.keyframes() {
        if !local_kf_indices.contains(&kf.frame.idx) {
            continue;
        }
        for mp_idx in kf.map_point_by_desc_idx.iter().flatten() {
            if *mp_idx < map.map_points().len() {
                mp_indices.insert(*mp_idx);
            }
        }
    }

    mp_indices.retain(|&idx| !map.map_points()[idx].culled);

    let mut global_indices: Vec<usize> = mp_indices.into_iter().collect();
    global_indices.sort_unstable();

    if global_indices.len() < config.min_selected_before_fallback
        && map.map_points().len() >= config.min_selected_before_fallback
    {
        global_indices = (0..map.map_points().len())
            .filter(|&idx| !map.map_points()[idx].culled)
            .collect();
    }

    global_indices
}

/// [`landmarks_in_frustum`] of every camera of `frame`'s rig, or of the
/// single camera outside one.
pub fn landmarks_in_frame_frustum<D: Descriptor>(
    map: &Map<D>,
    candidates: &[usize],
    camera: &PinholeCamera,
    pose_world_to_cam: &Pose3d,
    frame: &crate::Frame<D>,
) -> HashSet<usize> {
    let rig = frame.rig.geometry.as_ref().filter(|_| frame.is_rig());
    let primary = rig.and_then(|rig| rig.view(0));
    let primary_raw = primary.as_ref().and_then(|view| view.fisheye_model());
    let mut visible = landmarks_in_frustum(
        map,
        candidates,
        camera,
        primary_raw,
        pose_world_to_cam,
        frame.image_size,
    );
    if let Some(rig) = rig {
        for view in rig.views().skip(1) {
            visible.extend(landmarks_in_frustum(
                map,
                candidates,
                view.pinhole,
                view.fisheye_model(),
                &view.pose(pose_world_to_cam),
                view.camera.size,
            ));
        }
    }
    visible
}

/// The subset of `candidates` that are active and project inside the image.
///
/// A projection test only: it says nothing about occlusion, descriptor
/// distance, or the scale and viewing-angle gates the matcher applies later.
///
/// `raw` is the camera's fisheye model when its images are raw fisheye: a
/// point then counts within the 80° incidence cap and inside the raw image.
pub fn landmarks_in_frustum<D: Descriptor>(
    map: &Map<D>,
    candidates: &[usize],
    camera: &PinholeCamera,
    raw: Option<&Camera>,
    pose_world_to_cam: &Pose3d,
    image_size: ImageSize,
) -> HashSet<usize> {
    let mut visible = HashSet::new();
    for &mp_idx in candidates {
        let Some(mp) = map.map_points().get(mp_idx) else {
            continue;
        };
        if mp.culled {
            continue;
        }
        let p_cam = pose_world_to_cam.transform_point(&mp.position);
        if project_in_view(camera, raw, image_size, &p_cam, 0.0).is_some() {
            visible.insert(mp_idx);
        }
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::map::tests::test_frame;
    use crate::mapping::map::{LandmarkSeed, ObservationKey};

    /// Keyframes `0..n`, 40 features each: keyframe `k` seeds landmarks
    /// `20k..20k+20` from features `0..20` and links features `20..40` to
    /// keyframe `k - 1`'s, so neighbours share 20 landmarks.
    fn chain_map(n: usize) -> Map {
        let mut map = Map::new();
        for k in 0..n {
            map.insert_keyframe(Keyframe::from_frame(test_frame(k, vec![[0u8; 32]; 40])))
                .unwrap();
            if k > 0 {
                for f in 0..20 {
                    map.link_observation(k, 20 + f, (k - 1) * 20 + f).unwrap();
                }
            }
            for f in 0..20 {
                map.insert_landmark(LandmarkSeed {
                    position: kornia_algebra::Vec3F64::new(f as f64 * 0.1, k as f64 * 0.1, 5.0),
                    color: [0; 3],
                    reference: ObservationKey {
                        keyframe_idx: k,
                        feature_idx: f,
                    },
                })
                .unwrap();
            }
        }
        map
    }

    #[test]
    fn no_window_keeps_every_selected_point() {
        let map = chain_map(30);
        let tracked: Vec<(usize, usize)> = (0..20).map(|i| (i, i)).collect();
        let select = |window_start_kf| {
            select_local_map_points(
                &map,
                &tracked,
                map.get_keyframe(29),
                LocalMapSelectionConfig {
                    window_start_kf,
                    ..LocalMapSelectionConfig::default()
                },
            )
            .points
        };
        assert_eq!(LocalMapSelectionConfig::default().window_start_kf, None);
        assert!(select(None).iter().any(|&point| point < 560));
        assert_eq!(select(None), select(Some(0)));
    }

    /// A most-voted keyframe from before an open own window is no
    /// reference: the selection hands on none, and tracking keeps its own.
    #[test]
    fn an_own_window_keeps_the_most_voted_reference_inside_it() {
        let map = chain_map(30);
        let tracked: Vec<(usize, usize)> = (0..20).map(|i| (i, i)).collect();
        let select = |window_start_kf| {
            select_local_map_points(
                &map,
                &tracked,
                map.get_keyframe(29),
                LocalMapSelectionConfig {
                    rules: LocalMapRules::OrbSlam3,
                    window_start_kf,
                    ..LocalMapSelectionConfig::default()
                },
            )
            .most_voted_keyframe
        };
        assert_eq!(select(None), Some(1));
        assert_eq!(select(Some(0)), Some(1));
        assert_eq!(select(Some(29)), None);
    }

    /// A segment re-seeded at keyframe 29 keeps only the points its own
    /// keyframes observe, the 20 it seeded and the 20 it shares with 28,
    /// though the tracked points vote for keyframes 0 and 1.
    #[test]
    fn a_reseeded_segment_selects_only_its_own_points() {
        let map = chain_map(30);
        let tracked: Vec<(usize, usize)> = (0..20).map(|i| (i, i)).collect();
        let selection = select_local_map_points(
            &map,
            &tracked,
            map.get_keyframe(29),
            LocalMapSelectionConfig {
                window_start_kf: Some(29),
                ..LocalMapSelectionConfig::default()
            },
        );
        assert_eq!(selection.points, (560..600).collect::<Vec<_>>());
    }

    /// Captured on the selection before `LocalMapRules` existed: the
    /// reference, the 10 most-voted keyframes and the tracked points; with
    /// no votes, the reference's covisibility neighbours.
    #[test]
    fn the_default_rules_select_what_main_selects() {
        let map = chain_map(30);
        let tracked: Vec<(usize, usize)> = (0..20).map(|i| (i, i)).collect();
        let select = |tracked: &[(usize, usize)]| {
            let selection = select_local_map_points(
                &map,
                tracked,
                map.get_keyframe(29),
                LocalMapSelectionConfig::default(),
            );
            assert_eq!(selection.most_voted_keyframe, None);
            selection.points
        };
        let voted: Vec<usize> = (0..40).chain(560..600).collect();
        assert_eq!(select(&tracked), voted);
        let unvoted: Vec<usize> = (540..600).collect();
        assert_eq!(select(&[]), unvoted);
    }

    /// Tracked points of keyframe 0 vote for keyframes 1 and 0 (ties go to
    /// the newer); keyframe 1 adds its first new neighbour 2, keyframe 0 has
    /// none left; then the 20 newest keyframes 10..=29 join.
    #[test]
    fn orb_slam3_local_keyframes_add_temporal_and_one_neighbour_each() {
        let map = chain_map(30);
        let tracked: Vec<(usize, usize)> = (0..20).map(|i| (i, i)).collect();
        let selection = select_local_map_points(
            &map,
            &tracked,
            map.get_keyframe(29),
            LocalMapSelectionConfig {
                rules: LocalMapRules::OrbSlam3,
                ..LocalMapSelectionConfig::default()
            },
        );
        assert_eq!(selection.most_voted_keyframe, Some(1));
        let expected: Vec<usize> = (0..60).chain(180..600).collect();
        assert_eq!(selection.points, expected);
    }

    #[test]
    fn raw_fisheye_frustum_counts_wide_points() {
        let mut map = Map::new();
        map.insert_keyframe(Keyframe::from_frame(test_frame(0, vec![[0u8; 32]; 2])))
            .unwrap();
        let (s, c) = 70f64.to_radians().sin_cos();
        for (feature_idx, position) in [
            kornia_algebra::Vec3F64::new(0.0, 0.0, 5.0),
            kornia_algebra::Vec3F64::new(s, 0.0, c) * 5.0,
        ]
        .into_iter()
        .enumerate()
        {
            map.insert_landmark(LandmarkSeed {
                position,
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx,
                },
            })
            .unwrap();
        }
        let raw = crate::rig::tests::aria_lens();
        let camera = PinholeCamera {
            fx: raw.f,
            fy: raw.f,
            cx: raw.cx,
            cy: raw.cy,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let raw = Camera::from(raw);
        let size = ImageSize {
            width: 640,
            height: 480,
        };
        let visible =
            |raw| landmarks_in_frustum(&map, &[0, 1], &camera, raw, &Pose3d::IDENTITY, size);
        assert_eq!(visible(None), HashSet::from([0]));
        assert_eq!(visible(Some(&raw)), HashSet::from([0, 1]));
    }
}
