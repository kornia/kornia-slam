//! Relocalization: recovering the camera pose against the existing map after
//! tracking has failed, from place-recognition candidates.
//!
//! After ORB-SLAM3's `Tracking::Relocalization`: descriptor matches against
//! each candidate keyframe give 3D-2D correspondences, PnP RANSAC proposes a
//! pose, and the map-projection estimator refines it against the candidate's
//! local map. A pose is accepted only with as much support as normal tracking
//! would need from a cold start.

use crate::features::RBrief;
use kornia_3d::camera::{PinholeCamera, Ray};
use kornia_3d::pnp::rig::{RayMatch, ransac_lifted_ap3p};
use kornia_3d::pnp::{PnPMethod, RansacParams, solve_pnp_ransac};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Vec2F32, Vec3AF32, Vec3F64};
use kornia_imgproc::features::OrbMatchConfig;

use crate::Frame;
use crate::features::Descriptor;
use crate::frame::is_finite_xy;
use crate::mapping::{Keyframe, Map};
use crate::pose_conversion::{mat3_to_f32, mat3_to_f64, vec3_to_f32, vec3_to_f64};
use crate::tracking::pose_estimation::pnp::PnpConfig;
use crate::tracking::pose_estimation::rig_pnp::{
    RigObservation, count_inliers_within, solve_rig_pnp,
};
use crate::tracking::pose_estimation::{Estimate, MapProjectionEstimator};

/// Thresholds for relocalization (ORB-SLAM3's values).
#[derive(Debug, Clone)]
pub struct RelocalizationConfig<D: Descriptor = RBrief> {
    /// Descriptor matcher against candidate keyframes.
    pub match_config: D::MatchConfig,
    /// Correspondences a candidate needs before PnP RANSAC is attempted.
    pub min_correspondences: usize,
    /// RANSAC inliers a candidate pose needs before refinement.
    pub min_ransac_inliers: usize,
    /// Refined inliers needed to accept the pose.
    pub min_inliers: usize,
    /// RANSAC reprojection threshold, in pixels.
    pub ransac_threshold_px: f32,
    /// RANSAC iteration budget per candidate.
    pub ransac_iterations: usize,
    pub solver: RelocalizationSolver,
}

/// How a relocalization hypothesis is drawn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RelocalizationSolver {
    /// EPnP RANSAC on primary-camera matches.
    #[default]
    PrimaryEpnp,
    /// Three-point RANSAC on primary-camera matches: a minimal set of 3, not 5.
    /// The kernel is the P3P solver of Ding et al. (CVPR 2023), which returns
    /// the poses AP3P returns and also the real roots AP3P's quartic misses.
    /// The variant keeps its name so existing run files still parse.
    PrimaryAp3p,
    /// AP3P on the camera with the most matches, lifted to the rig and scored
    /// on every camera's rays, then refined by rig PnP.
    RigAp3p,
}

impl Default for RelocalizationConfig {
    fn default() -> Self {
        Self {
            match_config: OrbMatchConfig {
                nn_ratio: 0.75,
                th_low: 50,
                check_orientation: true,
                histo_length: 30,
            },
            min_correspondences: 15,
            min_ransac_inliers: 10,
            min_inliers: 50,
            ransac_threshold_px: 4.0,
            ransac_iterations: 300,
            solver: RelocalizationSolver::PrimaryEpnp,
        }
    }
}

/// A recovered pose and the keyframe it was recovered against.
#[derive(Debug, Clone)]
pub struct Relocalization {
    pub estimate: Estimate,
    pub keyframe_idx: usize,
}

/// Tries each candidate keyframe in order and returns the first pose with
/// enough support that `accept` also takes.
pub fn relocalize<D: Descriptor>(
    frame: &Frame<D>,
    candidates: &[usize],
    map: &Map<D>,
    camera: &PinholeCamera,
    estimator: &MapProjectionEstimator<D>,
    config: &RelocalizationConfig<D>,
    mut accept: impl FnMut(&Relocalization) -> bool,
) -> Option<Relocalization> {
    candidates.iter().find_map(|&keyframe_idx| {
        let keyframe = map.get_keyframe(keyframe_idx)?;
        let correspondences = keyframe_correspondences(frame, keyframe, map, config);
        if correspondences.len() < config.min_correspondences {
            return None;
        }
        let (pose, inliers) = hypothesis(
            frame,
            keyframe,
            map,
            camera,
            &correspondences,
            &estimator.config().pnp,
            config,
            0,
        )?;
        let estimate = estimator
            .estimate_pose(
                frame,
                &pose,
                &pose,
                map,
                camera,
                Some(keyframe_idx),
                1.0,
                Some(inliers),
            )
            .ok()?;
        (estimate.inliers >= config.min_inliers)
            .then_some(Relocalization {
                estimate,
                keyframe_idx,
            })
            .filter(|found| accept(found))
    })
}

// TODO: adapt for global descriptors (e.g. NetVLAD/DINO) — retrieve candidate
// keyframes by global embedding instead of BoW.
/// `(map_point_idx, keypoint_idx)` pairs from descriptor matches against the
/// keyframe's associated landmarks.
fn keyframe_correspondences<D: Descriptor>(
    frame: &Frame<D>,
    keyframe: &Keyframe<D>,
    map: &Map<D>,
    config: &RelocalizationConfig<D>,
) -> Vec<(usize, usize)> {
    // Only the rig solver models cameras other than the primary; for the
    // others only primary features compete for a match.
    let query = if config.solver == RelocalizationSolver::RigAp3p {
        frame.features.descriptor_set()
    } else {
        frame.primary_descriptor_set()
    };
    D::match_sets(
        keyframe.frame.features.descriptor_set(),
        query,
        &config.match_config,
    )
    .into_iter()
    .filter_map(|(keyframe_desc, keypoint)| {
        let map_point = keyframe.map_point(keyframe_desc)?;
        let point = map.map_points().get(map_point)?;
        let undistorted = frame
            .keypoints_undist
            .get(keypoint)
            .is_some_and(is_finite_xy);
        (undistorted && !point.culled).then_some((map_point, keypoint))
    })
    .collect()
}

/// A pose hypothesis from the correspondences with `config.solver`, and its
/// inlier correspondences; `seed` seeds the RANSAC sampler.
#[allow(clippy::too_many_arguments)]
fn hypothesis<D: Descriptor>(
    frame: &Frame<D>,
    keyframe: &Keyframe<D>,
    map: &Map<D>,
    camera: &PinholeCamera,
    correspondences: &[(usize, usize)],
    pnp_config: &PnpConfig,
    config: &RelocalizationConfig<D>,
    seed: u64,
) -> Option<(Pose3d, Vec<(usize, usize)>)> {
    let pnp = |method| {
        ransac_pose(
            frame,
            keyframe,
            map,
            camera,
            correspondences,
            config,
            method,
            seed,
        )
    };
    match config.solver {
        RelocalizationSolver::PrimaryEpnp => pnp(PnPMethod::EPnPDefault),
        RelocalizationSolver::PrimaryAp3p => pnp(PnPMethod::P3P),
        RelocalizationSolver::RigAp3p => rig_ransac_pose(
            frame,
            map,
            camera,
            correspondences,
            pnp_config,
            config,
            seed,
        ),
    }
}

/// PnP RANSAC over the correspondences, returning the pose and its inlier
/// correspondences. Points are expressed relative to the keyframe's camera
/// centre and scaled to unit median depth for the f32 solver.
#[allow(clippy::too_many_arguments)]
fn ransac_pose<D: Descriptor>(
    frame: &Frame<D>,
    keyframe: &Keyframe<D>,
    map: &Map<D>,
    camera: &PinholeCamera,
    correspondences: &[(usize, usize)],
    config: &RelocalizationConfig<D>,
    method: PnPMethod,
    seed: u64,
) -> Option<(Pose3d, Vec<(usize, usize)>)> {
    let keyframe_pose = keyframe.frame.pose_world_to_cam;
    let center = keyframe_pose.camera_centre();
    let mut depths: Vec<f64> = correspondences
        .iter()
        .map(|&(mp, _)| {
            keyframe_pose
                .transform_point(&map.map_points()[mp].position)
                .z
                .abs()
        })
        .collect();
    let mid = depths.len() / 2;
    depths.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let scale = 1.0 / depths[mid].max(1e-9);

    let world: Vec<Vec3AF32> = correspondences
        .iter()
        .map(|&(mp, _)| vec3_to_f32((map.map_points()[mp].position - center) * scale))
        .collect();
    let image: Vec<Vec2F32> = correspondences
        .iter()
        .map(|&(_, kp)| {
            let [u, v] = frame.keypoints_undist[kp];
            Vec2F32::new(u, v)
        })
        .collect();
    let k = mat3_to_f32(camera.intrinsic_matrix());
    let result = solve_pnp_ransac(
        &world,
        &image,
        &k,
        None,
        method,
        &RansacParams {
            max_iterations: config.ransac_iterations,
            threshold: f64::from(config.ransac_threshold_px),
            random_seed: Some(seed),
            ..RansacParams::default()
        },
    )
    .ok()?;
    if result.inliers.len() < config.min_ransac_inliers {
        return None;
    }
    let rotation = mat3_to_f64(result.pose.rotation);
    let translation = vec3_to_f64(result.pose.translation);
    let pose = Pose3d::new(rotation, translation / scale - rotation * center);
    let inliers = result.inliers.iter().map(|&i| correspondences[i]).collect();
    Some((pose, inliers))
}

/// `RigAp3p`: AP3P on three rays of the camera with the most matches (ties to
/// the lower index), lifted by its `T_PC` and scored on every camera's rays,
/// then refined by rig PnP from that hypothesis. ORB-SLAM3's MLPnP draws and
/// scores camera 0 only (`MLPnPsolver.cpp:55-78, 262-290`).
fn rig_ransac_pose<D: Descriptor>(
    frame: &Frame<D>,
    map: &Map<D>,
    camera: &PinholeCamera,
    correspondences: &[(usize, usize)],
    pnp_config: &PnpConfig,
    config: &RelocalizationConfig<D>,
    seed: u64,
) -> Option<(Pose3d, Vec<(usize, usize)>)> {
    let cameras = frame.rig.geometry.as_ref().map_or(1, |rig| rig.len());
    let camera_of: Vec<usize> = correspondences
        .iter()
        .map(|&(_, kp)| frame.camera_of(kp))
        .collect();
    // A camera the geometry lacks has no model to score its rays with.
    if camera_of.iter().any(|&c| c >= cameras) {
        return None;
    }
    let mut counts = vec![0usize; cameras];
    for &c in &camera_of {
        counts[c] += 1;
    }
    let hypothesis_camera =
        (0..cameras).max_by(|&a, &b| counts[a].cmp(&counts[b]).then(b.cmp(&a)))?;
    // The pin draws from the first `counts[hypothesis_camera]` rays, which
    // must share one origin.
    let mut order: Vec<usize> = (0..correspondences.len()).collect();
    order.sort_by_key(|&i| camera_of[i] != hypothesis_camera);

    let pixel_of = |kp: usize| {
        let [u, v] = frame.keypoints_undist[kp];
        [f64::from(u), f64::from(v)]
    };
    let optical_axis = Vec3F64::new(0.0, 0.0, 1.0);
    let rays: Vec<RayMatch> = order
        .iter()
        .map(|&i| {
            let (mp, kp) = correspondences[i];
            let view = frame.secondary_view(kp);
            let pinhole = view.map_or(camera, |view| view.pinhole);
            let bearing = undistorted_bearing(pinhole, pixel_of(kp));
            // The origin is copied from `T_PC`: one recomputed per feature
            // could differ in the last bit and split the hypothesis camera.
            let (ray, axis) = match view {
                Some(view) => {
                    let primary_from_camera = &view.camera.primary_from_camera;
                    (
                        Ray {
                            origin: primary_from_camera.translation,
                            direction: primary_from_camera.rotation * bearing,
                        },
                        primary_from_camera.rotation * optical_axis,
                    )
                }
                None => (
                    Ray {
                        origin: Vec3F64::ZERO,
                        direction: bearing,
                    },
                    optical_axis,
                ),
            };
            RayMatch {
                ray,
                axis,
                point_world: map.map_points()[mp].position,
                // `RayMatch` takes one scale: square pixels (fx = fy to
                // within calibration) are assumed.
                pixel_scale: pinhole.fx,
            }
        })
        .collect();
    let result = ransac_lifted_ap3p(
        &rays,
        counts[hypothesis_camera],
        f64::from(config.ransac_threshold_px),
        config.ransac_iterations,
        seed,
    )
    .ok()
    .flatten()?;
    let inliers: Vec<(usize, usize)> = order
        .iter()
        .zip(&result.inliers)
        .filter(|&(_, &inlier)| inlier)
        .map(|(&i, _)| correspondences[i])
        .collect();
    if inliers.len() < config.min_ransac_inliers {
        return None;
    }

    // A group past the RANSAC threshold but inside the refine's prior gate
    // would pull the refine off the hypothesis: only the inliers are refined.
    let observations: Vec<RigObservation> = inliers
        .iter()
        .map(|&(mp, kp)| {
            let view = frame.secondary_view(kp);
            RigObservation {
                point_world: map.map_points()[mp].position,
                pixel: pixel_of(kp),
                camera: view.map_or(camera, |view| view.pinhole),
                camera_from_primary: view.map(|view| view.camera_from_primary),
            }
        })
        .collect();
    let hypothesis = result.pose_world_to_rig;
    // Both counts at the refine's final threshold: a refinement that keeps
    // fewer inliers than the hypothesis, or none, leaves the hypothesis.
    let supported = count_inliers_within(
        &observations,
        &hypothesis,
        pnp_config.final_reproj_threshold_px,
    );
    let pose = match solve_rig_pnp(&observations, &hypothesis, pnp_config) {
        Some((refined, refined_inliers)) if refined_inliers >= supported => refined,
        _ => hypothesis,
    };
    Some((pose, inliers))
}

/// Unit bearing of an undistorted pixel. `PinholeCamera::unproject` would
/// undistort it a second time.
fn undistorted_bearing(camera: &PinholeCamera, [u, v]: [f64; 2]) -> Vec3F64 {
    Vec3F64::new(
        (u - camera.cx) / camera.fx,
        (v - camera.cy) / camera.fy,
        1.0,
    )
    .normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::Features;
    use crate::frame::RigFeatures;
    use crate::mapping::map::{LandmarkSeed, ObservationKey};
    use crate::rig::RigGeometry;
    use crate::tracking::pose_estimation::map_projection::MapProjectionConfig;
    use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
    use kornia_image::ImageSize;
    use kornia_sensors::{RigCamera, SensorRig};
    use std::sync::Arc;

    const LANDMARKS: usize = 80;

    fn camera() -> PinholeCamera {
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

    fn descriptor(index: usize) -> [u8; 32] {
        std::array::from_fn(|byte| (index.wrapping_mul(37).wrapping_add(byte * 13)) as u8)
    }

    fn landmark(index: usize) -> Vec3F64 {
        Vec3F64::new(
            (index % 10) as f64 * 0.3 - 1.35,
            (index / 10) as f64 * 0.25 - 0.9,
            4.0 + (index % 3) as f64 * 0.3,
        )
    }

    fn frame(idx: usize, pose: Pose3d, descriptors: Vec<[u8; 32]>) -> Frame {
        let camera = camera();
        let pixels: Vec<[f32; 2]> = (0..LANDMARKS)
            .map(|index| {
                let p = pose.transform_point(&landmark(index));
                [
                    (camera.fx * p.x / p.z + camera.cx) as f32,
                    (camera.fy * p.y / p.z + camera.cy) as f32,
                ]
            })
            .collect();
        Frame {
            idx,
            features: Features {
                keypoints_xy: pixels.clone(),
                orientations: Some(vec![0.0; LANDMARKS]),
                descriptors: descriptors.into_iter().map(RBrief).collect(),
                octaves: vec![0; LANDMARKS],
            },
            pose_world_to_cam: pose,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            keypoint_colors: vec![[0; 3]; LANDMARKS],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: pixels,
            keypoints_raw: Vec::new(),
            rig: Default::default(),
        }
    }

    fn mapped_keyframe() -> Map {
        let mut map = Map::new();
        let descriptors = (0..LANDMARKS).map(descriptor).collect();
        map.insert_keyframe(Keyframe::from_frame(frame(
            0,
            Pose3d::IDENTITY,
            descriptors,
        )))
        .unwrap();
        for index in 0..LANDMARKS {
            map.insert_landmark(LandmarkSeed {
                position: landmark(index),
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: index,
                },
            })
            .unwrap();
        }
        map
    }

    fn query_pose() -> Pose3d {
        Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.02, -0.15, 0.03)).matrix(),
            Vec3F64::new(0.4, -0.1, 0.2),
        )
    }

    fn relocalize_query(
        query: &Frame,
        map: &Map,
        candidates: &[usize],
        accept: impl FnMut(&Relocalization) -> bool,
    ) -> Option<Relocalization> {
        let estimator = MapProjectionEstimator::new(MapProjectionConfig::default());
        relocalize(
            query,
            candidates,
            map,
            &camera(),
            &estimator,
            &RelocalizationConfig::default(),
            accept,
        )
    }

    #[test]
    fn recovers_the_pose_against_a_candidate_keyframe() {
        let map = mapped_keyframe();
        let truth = query_pose();
        let query = frame(50, truth, (0..LANDMARKS).map(descriptor).collect());

        let found =
            relocalize_query(&query, &map, &[0], |_| true).expect("the keyframe sees the query");

        assert_eq!(found.keyframe_idx, 0);
        assert!(found.estimate.inliers >= 50);
        let rotation_error = SO3F64::from_matrix(
            &(found.estimate.pose.rotation * Mat3F64::transpose(truth.rotation)),
        )
        .log()
        .length();
        assert!(rotation_error < 1e-3, "rotation error {rotation_error}");
        assert!((found.estimate.pose.translation - truth.translation).length() < 1e-2);
    }

    /// A secondary rig camera's exact descriptor copy must not take the match
    /// from the primary feature the single-camera PnP can use.
    #[test]
    fn secondary_rig_features_do_not_take_primary_matches() {
        let map = mapped_keyframe();
        let truth = query_pose();
        let near = |index: usize| {
            let mut d = descriptor(index);
            d[0] ^= 0b1111;
            d
        };
        let mut query = frame(50, truth, (0..LANDMARKS).map(near).collect());
        let features = &mut query.features;
        features.keypoints_xy.extend_from_within(..);
        query.keypoints_undist.extend_from_within(..);
        if let Some(orientations) = features.orientations.as_mut() {
            orientations.extend_from_within(..);
        }
        features.octaves.extend_from_within(..);
        features
            .descriptors
            .extend((0..LANDMARKS).map(|i| RBrief(descriptor(i))));
        query.rig.camera_ranges = vec![0..LANDMARKS, LANDMARKS..2 * LANDMARKS];

        let found = relocalize_query(&query, &map, &[0], |_| true)
            .expect("the primary features still match the keyframe");
        assert!(found.estimate.inliers >= 50);
    }

    #[test]
    fn keypoints_without_an_undistorted_pixel_are_not_matched() {
        let map = mapped_keyframe();
        let mut query = frame(50, query_pose(), (0..LANDMARKS).map(descriptor).collect());
        let unusable = 10;
        for xy in &mut query.keypoints_undist[..unusable] {
            *xy = [f32::NAN; 2];
        }

        let found =
            relocalize_query(&query, &map, &[0], |_| true).expect("the keyframe sees the query");

        assert!(found.estimate.matches.iter().all(|&(_, kp)| kp >= unusable));
    }

    #[test]
    fn rejects_a_candidate_that_shares_no_appearance() {
        let map = mapped_keyframe();
        let unrelated = (0..LANDMARKS)
            .map(|index| descriptor(index + 1000))
            .collect();
        let query = frame(50, query_pose(), unrelated);

        assert!(relocalize_query(&query, &map, &[0], |_| true).is_none());
    }

    #[test]
    fn a_refused_pose_moves_on_to_the_next_candidate() {
        let map = mapped_keyframe();
        let query = frame(50, query_pose(), (0..LANDMARKS).map(descriptor).collect());
        let mut offered = 0;

        let found = relocalize_query(&query, &map, &[0, 0], |_| {
            offered += 1;
            offered > 1
        });

        assert!(found.is_some());
        assert_eq!(offered, 2);
    }

    #[test]
    fn fails_when_every_supported_pose_is_refused() {
        let map = mapped_keyframe();
        let query = frame(50, query_pose(), (0..LANDMARKS).map(descriptor).collect());

        assert!(relocalize_query(&query, &map, &[0, 0], |_| false).is_none());
    }

    struct Lcg(u64);

    impl Lcg {
        /// Uniform in `[0, 1)`.
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn pixel_of(camera: &PinholeCamera, camera_from_world: &Pose3d, point: &Vec3F64) -> [f32; 2] {
        let p = camera_from_world.transform_point(point);
        [
            (camera.fx * p.x / p.z + camera.cx) as f32,
            (camera.fy * p.y / p.z + camera.cy) as f32,
        ]
    }

    fn frame_with(idx: usize, pose: Pose3d, pixels: Vec<[f32; 2]>, rig: RigFeatures) -> Frame {
        let n = pixels.len();
        Frame {
            idx,
            features: Features {
                keypoints_xy: pixels.clone(),
                orientations: Some(vec![0.0; n]),
                descriptors: (0..n).map(|i| RBrief(descriptor(i))).collect(),
                octaves: vec![0; n],
            },
            pose_world_to_cam: pose,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            keypoint_colors: vec![[0; 3]; n],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: pixels,
            keypoints_raw: Vec::new(),
            rig,
        }
    }

    /// A map whose keyframe 0, at the identity, owns landmark `i` at `points[i]`
    /// through its feature `i`.
    fn map_of(points: &[Vec3F64]) -> Map {
        let mut map = Map::new();
        let pixels = vec![[320.0, 240.0]; points.len()];
        map.insert_keyframe(Keyframe::from_frame(frame_with(
            0,
            Pose3d::IDENTITY,
            pixels,
            RigFeatures::default(),
        )))
        .unwrap();
        for (index, &position) in points.iter().enumerate() {
            map.insert_landmark(LandmarkSeed {
                position,
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: index,
                },
            })
            .unwrap();
        }
        map
    }

    fn solver_config(solver: RelocalizationSolver) -> RelocalizationConfig {
        RelocalizationConfig {
            solver,
            ..RelocalizationConfig::default()
        }
    }

    /// The hypothesis from feature `i` matched to landmark `i`, for every `i`.
    fn hypothesis_with(
        solver: RelocalizationSolver,
        frame: &Frame,
        map: &Map,
        seed: u64,
    ) -> Option<(Pose3d, Vec<(usize, usize)>)> {
        let correspondences: Vec<(usize, usize)> = (0..frame.features.keypoints_xy.len())
            .map(|i| (i, i))
            .collect();
        hypothesis(
            frame,
            map.get_keyframe(0).unwrap(),
            map,
            &camera(),
            &correspondences,
            &PnpConfig::default(),
            &solver_config(solver),
            seed,
        )
    }

    fn rotation_error(truth: &Pose3d, pose: &Pose3d) -> f64 {
        SO3F64::from_matrix(&(pose.rotation * truth.rotation.transpose()))
            .log()
            .length()
    }

    /// One match in five is an inlier. A clean 3-point sample in 300 draws:
    /// 1 - (1 - 0.2^3)^300 = 0.91; for 5 points 0.09.
    #[test]
    fn three_point_hypotheses_survive_four_outliers_in_five() {
        let truth = query_pose();
        let points: Vec<Vec3F64> = (0..100)
            .map(|i| {
                Vec3F64::new(
                    (i % 10) as f64 * 0.3 - 1.35,
                    (i / 10) as f64 * 0.22 - 1.0,
                    4.0 + (i % 7) as f64 * 0.2,
                )
            })
            .collect();
        let mut noise = Lcg(11);
        let pixels = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i % 5 == 0 {
                    let [u, v] = pixel_of(&camera(), &truth, p);
                    [
                        u + (noise.unit() - 0.5) as f32,
                        v + (noise.unit() - 0.5) as f32,
                    ]
                } else {
                    [(noise.unit() * 640.0) as f32, (noise.unit() * 480.0) as f32]
                }
            })
            .collect();
        let frame = frame_with(50, truth, pixels, RigFeatures::default());
        let map = map_of(&points);
        let successes = |solver| {
            (0..100u64)
                .filter(|&seed| {
                    hypothesis_with(solver, &frame, &map, seed).is_some_and(|(pose, inliers)| {
                        rotation_error(&truth, &pose) < 5f64.to_radians() && inliers.len() >= 15
                    })
                })
                .count()
        };
        let epnp = successes(RelocalizationSolver::PrimaryEpnp);
        let ap3p = successes(RelocalizationSolver::PrimaryAp3p);
        let rig = successes(RelocalizationSolver::RigAp3p);
        assert!((3..=30).contains(&epnp), "PrimaryEpnp {epnp} of 100");
        assert!((80..=98).contains(&ap3p), "PrimaryAp3p {ap3p} of 100");
        assert!((80..=98).contains(&rig), "RigAp3p {rig} of 100");
    }

    const SIZE: ImageSize = ImageSize {
        width: 640,
        height: 480,
    };

    /// Camera 1 looks 70 deg to the side of the primary, 11 cm away.
    fn side_rig() -> Arc<RigGeometry> {
        let yaw = SO3F64::exp(Vec3F64::new(0.0, 70f64.to_radians(), 0.0)).matrix();
        let rig = SensorRig::from_cameras(vec![
            RigCamera::primary(camera(), SIZE),
            RigCamera::new(
                camera(),
                SIZE,
                Pose3d::new(yaw, Vec3F64::new(0.11, 0.0, 0.0)),
            ),
        ])
        .unwrap();
        Arc::new(RigGeometry::from_rig(&rig).unwrap())
    }

    /// 10 matches on the primary, 80 on camera 1, one in four of each 20 px
    /// off.
    fn starved_primary() -> (Frame, Map, Pose3d) {
        let truth = query_pose();
        let rig = side_rig();
        let side = rig.view(1).unwrap();
        let mut points = Vec::new();
        let mut pixels = Vec::new();
        for i in 0..90 {
            let (x, y) = ((i % 9) as f64 * 0.35 - 1.4, (i / 9 % 5) as f64 * 0.3 - 0.6);
            let p_camera = Vec3F64::new(x, y, 3.5 + (i % 4) as f64 * 0.6);
            let (point_world, mut pixel) = if i < 10 {
                let world = truth.inverse().transform_point(&p_camera);
                (world, pixel_of(&camera(), &truth, &world))
            } else {
                let p_primary = side.camera.primary_from_camera.transform_point(&p_camera);
                let world = truth.inverse().transform_point(&p_primary);
                (world, pixel_of(side.pinhole, &side.pose(&truth), &world))
            };
            if i % 4 == 0 {
                pixel[0] += 20.0;
            }
            points.push(point_world);
            pixels.push(pixel);
        }
        let features = RigFeatures {
            geometry: Some(Arc::clone(&rig)),
            camera_ranges: vec![0..10, 10..90],
            ..RigFeatures::default()
        };
        (
            frame_with(50, truth, pixels, features),
            map_of(&points),
            truth,
        )
    }

    #[test]
    fn a_starved_primary_relocalizes_only_on_the_rig() {
        let (query, map, truth) = starved_primary();
        let estimator = MapProjectionEstimator::new(MapProjectionConfig::default());
        for solver in [
            RelocalizationSolver::PrimaryEpnp,
            RelocalizationSolver::PrimaryAp3p,
        ] {
            let found = relocalize(
                &query,
                &[0],
                &map,
                &camera(),
                &estimator,
                &solver_config(solver),
                |_| true,
            );
            assert!(found.is_none(), "{solver:?} has 10 correspondences");
        }

        let (pose, inliers) =
            hypothesis_with(RelocalizationSolver::RigAp3p, &query, &map, 0).unwrap();
        assert!(inliers.len() >= 50, "inliers {}", inliers.len());
        assert!((pose.translation - truth.translation).length() < 0.01);
        assert!(rotation_error(&truth, &pose) < 1e-3);
    }

    /// On a single camera the rig solver is AP3P with another sampler. Both
    /// land on the truth; the primary path starts from the f32 solver, so the
    /// refined poses agree to its precision, a few micrometres, not to 1e-6 m.
    #[test]
    fn on_one_camera_the_rig_solver_agrees_with_primary_ap3p() {
        let map = mapped_keyframe();
        let truth = query_pose();
        let query = frame(50, truth, (0..LANDMARKS).map(descriptor).collect());
        let estimator = MapProjectionEstimator::new(MapProjectionConfig::default());
        let found = |solver| {
            relocalize(
                &query,
                &[0],
                &map,
                &camera(),
                &estimator,
                &solver_config(solver),
                |_| true,
            )
            .expect("the keyframe sees the query")
        };
        let ap3p = found(RelocalizationSolver::PrimaryAp3p);
        let rig = found(RelocalizationSolver::RigAp3p);
        assert_eq!(rig.estimate.inliers, ap3p.estimate.inliers);
        for (solver, found) in [("PrimaryAp3p", &ap3p), ("RigAp3p", &rig)] {
            let error = (found.estimate.pose.translation - truth.translation).length();
            assert!(error < 1e-5, "{solver} {error} m from the truth");
        }
    }

    /// 60 exact matches and 40 shifted 15 px: past the 4 px RANSAC threshold,
    /// inside the refine's 25 px prior gate. With one outlier round nothing
    /// drops the shifted group from the refine, unless the refine sees the
    /// RANSAC inliers only.
    #[test]
    fn the_rig_refine_ignores_a_coherent_outlier_group() {
        let truth = query_pose();
        let points: Vec<Vec3F64> = (0..100)
            .map(|i| {
                Vec3F64::new(
                    (i % 10) as f64 * 0.3 - 1.35,
                    (i / 10) as f64 * 0.22 - 1.0,
                    4.0 + (i % 7) as f64 * 0.2,
                )
            })
            .collect();
        let pixels = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let [u, v] = pixel_of(&camera(), &truth, p);
                if i % 5 < 2 { [u + 15.0, v] } else { [u, v] }
            })
            .collect();
        let frame = frame_with(50, truth, pixels, RigFeatures::default());
        let map = map_of(&points);

        let correspondences: Vec<(usize, usize)> = (0..points.len()).map(|i| (i, i)).collect();
        let one_round = PnpConfig {
            outlier_rounds: 1,
            ..PnpConfig::default()
        };

        let (pose, inliers) = hypothesis(
            &frame,
            map.get_keyframe(0).unwrap(),
            &map,
            &camera(),
            &correspondences,
            &one_round,
            &solver_config(RelocalizationSolver::RigAp3p),
            0,
        )
        .unwrap();

        assert!(inliers.len() >= 60, "inliers {}", inliers.len());
        let error = (pose.translation - truth.translation).length();
        assert!(error < 1e-3, "{error} m from the truth");
        assert!(rotation_error(&truth, &pose) < 1e-3);
    }

    /// `camera_ranges` naming a camera the rig geometry lacks: no feature is
    /// modelled by the wrong camera, and no count is sized by it.
    #[test]
    fn a_camera_index_outside_the_rig_gives_no_hypothesis() {
        let (mut query, map, _) = starved_primary();
        query.rig.camera_ranges = vec![0..10, 10..50, 50..90];
        assert!(hypothesis_with(RelocalizationSolver::RigAp3p, &query, &map, 0).is_none());
    }
}
