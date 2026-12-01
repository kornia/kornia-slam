//! Structural queries over stored relationships.
//!
//! Covisibility is a property of the stored observation graph, so the map owns
//! it. Search policy does not live here: callers choose the minimum weight and
//! any neighbour limit.

use crate::features::Descriptor;
use crate::mapping::map::Map;
use kornia_3d::pose::Pose3d;
use std::collections::HashMap;

impl<D: Descriptor> Map<D> {
    /// Median depth, in metres, of `kf_idx`'s live landmarks in its camera-0
    /// frame. `None` for an unknown keyframe or when no landmark has a valid
    /// depth.
    pub fn scene_median_depth(&self, kf_idx: usize) -> Option<f64> {
        let kf = self.get_keyframe(kf_idx)?;
        median_positive_depth(
            kf.map_point_by_desc_idx
                .iter()
                .flatten()
                .filter_map(|&mp_idx| self.map_points().get(mp_idx))
                .filter(|mp| !mp.culled)
                .map(|mp| kf.frame.pose_world_to_cam.transform_point(&mp.position).z),
        )
    }

    /// Median depth, in metres, of the live landmarks rig camera `camera` of
    /// `kf_idx` observes, in that camera's frame (`pose_cw`, world to that
    /// camera). `None` as [`Map::scene_median_depth`].
    pub fn camera_median_depth(
        &self,
        kf_idx: usize,
        camera: usize,
        pose_cw: &Pose3d,
    ) -> Option<f64> {
        let kf = self.get_keyframe(kf_idx)?;
        median_positive_depth(
            kf.frame
                .camera_range(camera)
                .filter_map(|feature| kf.map_point(feature))
                .filter_map(|mp_idx| self.map_points().get(mp_idx))
                .filter(|mp| !mp.culled)
                .map(|mp| pose_cw.transform_point(&mp.position).z),
        )
    }

    /// Covisibility neighbours of `kf_idx` as `(frame_idx, weight)`, where
    /// weight counts the active map points both keyframes observe.
    ///
    /// Every neighbour with a positive weight is returned, sorted by descending
    /// weight and then descending frame index for determinism. An unknown
    /// keyframe yields an empty result.
    ///
    /// Derived on demand by inverting each landmark's observation records — no
    /// cached graph state, so it stays correct across culls and fuses.
    pub fn covisible_keyframes(&self, kf_idx: usize) -> Vec<(usize, usize)> {
        let Some(kf) = self.get_keyframe(kf_idx) else {
            return Vec::new();
        };

        let mut weights: HashMap<usize, usize> = HashMap::new();
        for mp_idx in kf.map_point_by_desc_idx.iter().flatten() {
            let Some(mp) = self.map_points().get(*mp_idx) else {
                continue;
            };
            if mp.culled {
                continue;
            }
            for obs_kf in mp.observer_keyframes() {
                if obs_kf != kf_idx {
                    *weights.entry(obs_kf).or_insert(0) += 1;
                }
            }
        }

        let mut connections: Vec<(usize, usize)> = weights.into_iter().collect();
        connections.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        connections
    }

    /// [`Self::covisible_keyframes`] restricted to neighbours with at least
    /// `min_weight` shared landmarks, keeping its order.
    ///
    /// Mirrors ORB-SLAM3's `KeyFrame::UpdateConnections`: if none reach
    /// `min_weight`, the single strongest neighbour is kept so an
    /// under-connected keyframe is never orphaned. Callers apply any neighbour
    /// limit afterwards.
    pub(crate) fn covisible_keyframes_min_weight(
        &self,
        kf_idx: usize,
        min_weight: usize,
    ) -> Vec<(usize, usize)> {
        let connections = self.covisible_keyframes(kf_idx);
        let strongest = connections.first().copied();
        let mut kept: Vec<(usize, usize)> = connections
            .into_iter()
            .filter(|&(_, w)| w >= min_weight)
            .collect();
        if kept.is_empty() {
            kept.extend(strongest);
        }
        kept
    }
}

/// The median of the finite positive `depths`; `None` when there is none.
fn median_positive_depth(depths: impl Iterator<Item = f64>) -> Option<f64> {
    let mut depths: Vec<f64> = depths.filter(|z| z.is_finite() && *z > 0.0).collect();
    if depths.is_empty() {
        return None;
    }
    let mid = depths.len() / 2;
    let (_, median, _) = depths.select_nth_unstable_by(mid, f64::total_cmp);
    Some(*median)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::map::{Keyframe, LandmarkSeed, ObservationKey, tests::test_frame};
    use kornia_algebra::Vec3F64;

    /// KF0 shares two points with KF1 and one with KF2.
    fn covis_map() -> Map {
        let mut map = Map::new();
        for idx in 0..3 {
            map.insert_keyframe(Keyframe::from_frame(test_frame(
                idx,
                vec![[idx as u8; 32]; 3],
            )))
            .unwrap();
        }
        for (slot, observers) in [(0usize, [0usize, 1]), (1, [0, 1]), (2, [0, 2])] {
            let mut observers = observers.into_iter();
            let reference = observers.next().expect("each landmark has an observer");
            let mp = map
                .insert_landmark(LandmarkSeed {
                    position: Vec3F64::new(0.0, 0.0, 1.0),
                    color: [0; 3],
                    reference: ObservationKey {
                        keyframe_idx: reference,
                        feature_idx: slot,
                    },
                })
                .unwrap();
            for kf in observers {
                map.link_observation(kf, slot, mp).unwrap();
            }
        }
        map
    }

    #[test]
    fn raw_covisibility_returns_every_positive_weight() {
        let map = covis_map();
        assert_eq!(map.covisible_keyframes(0), vec![(1, 2), (2, 1)]);
    }

    #[test]
    fn an_unknown_keyframe_has_no_neighbours() {
        assert!(covis_map().covisible_keyframes(99).is_empty());
    }

    #[test]
    fn min_weight_drops_weaker_neighbours() {
        let map = covis_map();
        assert_eq!(
            map.covisible_keyframes_min_weight(0, 1),
            vec![(1, 2), (2, 1)]
        );
        assert_eq!(map.covisible_keyframes_min_weight(0, 2), vec![(1, 2)]);
    }

    #[test]
    fn min_weight_keeps_the_strongest_when_none_pass() {
        let map = covis_map();
        assert_eq!(map.covisible_keyframes_min_weight(0, 15), vec![(1, 2)]);
        assert!(map.covisible_keyframes_min_weight(99, 15).is_empty());
    }

    #[test]
    fn scene_median_depth_is_the_median_camera_depth_of_live_landmarks() {
        let mut map = Map::new();
        for idx in 0..2 {
            map.insert_keyframe(Keyframe::from_frame(test_frame(
                idx,
                vec![[idx as u8; 32]; 3],
            )))
            .unwrap();
        }
        for (slot, depth) in [(0usize, 1.0), (1, 2.0), (2, 9.0)] {
            map.insert_landmark(LandmarkSeed {
                position: Vec3F64::new(0.0, 0.0, depth),
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: slot,
                },
            })
            .unwrap();
        }
        assert_eq!(map.scene_median_depth(0), Some(2.0));
        assert_eq!(map.scene_median_depth(1), None);
        assert_eq!(map.scene_median_depth(99), None);
    }
}
