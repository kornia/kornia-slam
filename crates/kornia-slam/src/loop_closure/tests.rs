use std::collections::HashMap;

use super::*;
use crate::Frame;
use crate::features::{Features, RBrief};
use crate::loop_closure::fusion_plan::{FusionOp, FusionSnapshot, apply_fusion};
use crate::loop_closure::graph::{Edge, EdgeKind};
use crate::loop_closure::sparse_pgo::{
    Se3Manifold, sparse_pose_graph_optimize, weighted_relative_residual,
};
use crate::mapping::map::{Keyframe, LandmarkSeed, Map, ObservationKey};
use crate::pose_conversion::pose_to_se3;
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pgo::{PgoEdge, PgoParams, pose_graph_optimize};
use kornia_3d::pnp::RansacParams;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_image::ImageSize;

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

fn frame(idx: usize, pose: Pose3d, points: &[[f32; 2]], descriptors: Vec<[u8; 32]>) -> Frame {
    Frame {
        idx,
        features: Features {
            keypoints_xy: points.to_vec(),
            orientations: Some(vec![0.0; points.len()]),
            descriptors: descriptors.into_iter().map(RBrief).collect(),
            octaves: vec![0; points.len()],
        },
        pose_world_to_cam: pose,
        image_size: ImageSize {
            width: 640,
            height: 480,
        },
        keypoint_colors: vec![[0; 3]; points.len()],
        u_right: Vec::new(),
        depth: Vec::new(),
        keypoints_undist: points.to_vec(),
        keypoints_raw: Vec::new(),
        rig: Default::default(),
    }
}

fn descriptor(index: usize) -> [u8; 32] {
    let mut descriptor = [0_u8; 32];
    for (byte_index, value) in descriptor.iter_mut().enumerate() {
        *value = (index.wrapping_mul(37).wrapping_add(byte_index * 13)) as u8;
    }
    descriptor
}

fn verified_edge(
    query_kf_idx: usize,
    candidate_kf_idx: usize,
    inliers: usize,
    inlier_ratio: f32,
    reprojection_rmse_px: f32,
    occupied_cells: usize,
) -> VerifiedLoopEdge {
    VerifiedLoopEdge {
        query_kf_idx,
        candidate_kf_idx,
        candidate_to_query: Pose3d::IDENTITY,
        correspondences: inliers + 5,
        inliers,
        inlier_ratio,
        reprojection_rmse_px,
        occupied_cells,
    }
}

fn synthetic_loop_map() -> (Map, Pose3d) {
    let camera = camera();
    let query_pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.15, -0.05, 0.1));
    let mut map = Map::new();
    let mut world = Vec::new();
    let mut query_pixels = Vec::new();
    let mut candidate_pixels = Vec::new();
    let mut descriptors = Vec::new();
    for index in 0..36 {
        let x = (index % 6) as f64 * 0.35 - 0.875;
        let y = (index / 6) as f64 * 0.28 - 0.7;
        let point = Vec3F64::new(x, y, 4.0 + (index % 3) as f64 * 0.2);
        let query_point = query_pose.transform_point(&point);
        query_pixels.push([
            (camera.fx * query_point.x / query_point.z + camera.cx) as f32,
            (camera.fy * query_point.y / query_point.z + camera.cy) as f32,
        ]);
        candidate_pixels.push([
            (camera.fx * point.x / point.z + camera.cx) as f32,
            (camera.fy * point.y / point.z + camera.cy) as f32,
        ]);
        world.push(point);
        descriptors.push(descriptor(index));
    }
    let candidate = Keyframe::from_frame(frame(
        0,
        Pose3d::IDENTITY,
        &candidate_pixels,
        descriptors.clone(),
    ));
    let query = Keyframe::from_frame(frame(10, query_pose, &query_pixels, descriptors.clone()));
    map.insert_keyframe(candidate).unwrap();
    map.insert_keyframe(query).unwrap();
    for (index, point) in world.into_iter().enumerate() {
        map.insert_landmark(LandmarkSeed {
            position: point,
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: index,
            },
        })
        .unwrap();
    }
    (map, query_pose)
}

#[test]
fn correspondence_input_filters_unassociated_and_culled_points() {
    let (mut map, _) = synthetic_loop_map();
    map.unlink_observation(0, 0).unwrap();
    let culled = map.get_keyframe(0).unwrap().map_point(1).unwrap();
    map.remove_landmark(culled).unwrap();
    let config = LoopVerificationConfig {
        min_correspondences: 1,
        ..LoopVerificationConfig::default()
    };
    let input = verification_input(&map, &camera(), 10, 0, &config).unwrap();
    assert_eq!(input.world_points.len(), 34);
    assert_eq!(input.image_points.len(), 34);
}

#[test]
fn default_verification_sampling_is_reproducible() {
    assert!(
        LoopVerificationConfig::default()
            .pnp_ransac
            .random_seed
            .is_some()
    );
}

#[test]
fn verify_loop_recovers_metric_relative_pose() {
    let (map, expected_query_pose) = synthetic_loop_map();
    let config = LoopVerificationConfig {
        min_correspondences: 20,
        min_inliers: 20,
        min_inlier_ratio: 0.8,
        min_occupied_cells: 4,
        pnp_ransac: RansacParams {
            random_seed: Some(7),
            ..LoopVerificationConfig::default().pnp_ransac
        },
        ..LoopVerificationConfig::default()
    };
    let verified = verify_loop_candidate(&map, &camera(), 10, 0, &config).unwrap();
    assert!(verified.inliers >= 20);
    assert!(verified.reprojection_rmse_px < 1e-2);
    assert!(
        (verified.candidate_to_query.translation - expected_query_pose.translation).length() < 1e-2
    );
}

#[test]
fn loop_episode_requires_consistency_and_selects_strongest_edge() {
    let mut tracker = LoopEpisodeTracker::new(LoopEpisodeConfig::default());
    let first = verified_edge(100, 20, 31, 0.70, 1.6, 6);
    let strongest = verified_edge(108, 24, 42, 0.84, 1.4, 8);
    let third = verified_edge(116, 16, 36, 0.90, 1.1, 9);

    assert!(matches!(
        tracker.observe(20, 5, first),
        LoopEpisodeDecision::Pending {
            hits: 1,
            required: 3
        }
    ));
    assert!(matches!(
        tracker.observe(21, 6, strongest.clone()),
        LoopEpisodeDecision::Pending {
            hits: 2,
            required: 3
        }
    ));
    assert_eq!(
        tracker.observe(23, 4, third),
        LoopEpisodeDecision::Ready {
            representative: strongest,
            hits: 3,
        }
    );
}

#[test]
fn loop_episode_suppresses_redundant_edges_after_ready() {
    let mut tracker = LoopEpisodeTracker::new(LoopEpisodeConfig {
        min_consistent_edges: 2,
        ..LoopEpisodeConfig::default()
    });
    let representative = verified_edge(100, 20, 35, 0.8, 1.2, 8);
    tracker.observe(20, 5, representative.clone());
    assert!(matches!(
        tracker.observe(21, 6, verified_edge(108, 24, 32, 0.8, 1.3, 7)),
        LoopEpisodeDecision::Ready { .. }
    ));
    assert_eq!(
        tracker.observe(24, 7, verified_edge(120, 28, 45, 0.9, 1.0, 9)),
        LoopEpisodeDecision::Suppressed {
            representative_query_kf_idx: representative.query_kf_idx,
            representative_candidate_kf_idx: representative.candidate_kf_idx,
        }
    );
}

#[test]
fn loop_episode_can_retry_after_clear_ready() {
    let mut tracker = LoopEpisodeTracker::new(LoopEpisodeConfig {
        min_consistent_edges: 2,
        ..LoopEpisodeConfig::default()
    });
    let first = verified_edge(100, 20, 40, 0.9, 1.0, 8);
    let second = verified_edge(101, 21, 32, 0.8, 1.3, 7);
    assert!(matches!(
        tracker.observe(20, 5, first.clone()),
        LoopEpisodeDecision::Pending {
            hits: 1,
            required: 2
        }
    ));
    assert_eq!(
        tracker.observe(21, 6, second),
        LoopEpisodeDecision::Ready {
            representative: first,
            hits: 2,
        }
    );

    tracker.clear_ready();

    let retry_first = verified_edge(102, 22, 30, 0.8, 1.4, 7);
    let retry_second = verified_edge(103, 23, 36, 0.85, 1.1, 8);
    assert_eq!(
        tracker.observe(22, 7, retry_first),
        LoopEpisodeDecision::Pending {
            hits: 1,
            required: 2,
        }
    );
    assert_eq!(
        tracker.observe(23, 8, retry_second.clone()),
        LoopEpisodeDecision::Ready {
            representative: retry_second,
            hits: 2,
        }
    );
}

#[test]
fn loop_episode_resets_after_query_gap_or_candidate_jump() {
    let config = LoopEpisodeConfig {
        min_consistent_edges: 3,
        max_query_gap: 3,
        candidate_neighborhood_radius: 4,
    };
    let mut tracker = LoopEpisodeTracker::new(config);
    tracker.observe(10, 5, verified_edge(50, 20, 35, 0.8, 1.2, 8));
    assert!(matches!(
        tracker.observe(14, 6, verified_edge(70, 24, 36, 0.8, 1.2, 8)),
        LoopEpisodeDecision::Pending { hits: 1, .. }
    ));
    assert!(matches!(
        tracker.observe(15, 20, verified_edge(75, 100, 37, 0.8, 1.2, 8)),
        LoopEpisodeDecision::Pending { hits: 1, .. }
    ));
}

fn direct_loop_edge() -> VerifiedLoopEdge {
    verified_edge(10, 0, 35, 0.8, 1.0, 8)
}

/// Half the summed squared weighted residuals of `edges` at `poses`.
fn edge_cost(poses: &[Pose3d], edges: &[PgoEdge]) -> f64 {
    edges
        .iter()
        .flat_map(|edge| {
            weighted_relative_residual(
                &poses[edge.pose_a],
                &poses[edge.pose_b],
                &edge.t_ab_meas,
                edge.weight,
            )
            .unwrap()
        })
        .map(|value| 0.5 * f64::from(value).powi(2))
        .sum()
}

#[test]
fn sparse_se3_pgo_matches_dense_on_rotated_drifting_loop() {
    let poses = (0..5)
        .map(|index| {
            let progress = index as f64;
            let rotation = SO3F64::exp(Vec3F64::new(
                0.015 * progress,
                -0.01 * progress,
                0.04 * progress,
            ))
            .matrix();
            let center = Vec3F64::new(progress * 0.8, progress * 0.12, progress * -0.05);
            Pose3d::new(rotation, -(rotation * center))
        })
        .collect::<Vec<_>>();
    let mut edges = (0..poses.len() - 1)
        .map(|index| {
            let measurement = Pose3d::between(&poses[index], &poses[index + 1]);
            PgoEdge {
                pose_a: index,
                pose_b: index + 1,
                t_ab_meas: pose_to_se3(&measurement),
                weight: 1.0,
            }
        })
        .collect::<Vec<_>>();
    edges.push(PgoEdge {
        pose_a: 0,
        pose_b: poses.len() - 1,
        t_ab_meas: pose_to_se3(&Pose3d::IDENTITY),
        weight: 0.5,
    });
    let params = PgoParams::default();
    let initial_cost = edge_cost(&poses, &edges);

    let dense = pose_graph_optimize(&poses, &edges, &[0], &params).unwrap();
    let sparse = sparse_pose_graph_optimize(&poses, &edges, &[0], &params, &Se3Manifold).unwrap();

    assert!(dense.converged);
    assert!(sparse.converged);
    assert_eq!(dense.poses.len(), sparse.poses.len());
    assert!(edge_cost(&dense.poses, &edges) < initial_cost);
    assert!(edge_cost(&sparse.poses, &edges) < initial_cost);
    assert_eq!(dense.poses[0], poses[0]);
    assert_eq!(sparse.poses[0], poses[0]);
    for (dense_pose, sparse_pose) in dense.poses.iter().zip(&sparse.poses) {
        let translation_difference = (dense_pose.translation - sparse_pose.translation).length();
        let dense_rotation = SO3F64::from_matrix(&dense_pose.rotation);
        let sparse_rotation = SO3F64::from_matrix(&sparse_pose.rotation);
        let rotation_difference = dense_rotation.rminus(&sparse_rotation).length();
        assert!(
            translation_difference <= 2e-3,
            "translation difference {translation_difference} exceeds tolerance"
        );
        assert!(
            rotation_difference <= 2e-3,
            "rotation difference {rotation_difference} exceeds tolerance"
        );
    }
}

#[test]
fn loop_fusion_attaches_a_point_to_an_unassociated_loop_keypoint() {
    let mut map = Map::new();
    let descriptor = [7; 32];
    map.insert_keyframe(Keyframe::from_frame(frame(
        0,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    map.insert_keyframe(Keyframe::from_frame(frame(
        10,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    let point = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.0, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();

    let stats = fuse_verified_loop(
        &mut map,
        &camera(),
        &direct_loop_edge(),
        &LoopFusionConfig {
            max_neighbors_per_side: 0,
            ..LoopFusionConfig::default()
        },
    );

    assert_eq!(stats.observations_added, 1);
    assert_eq!(stats.map_points_merged, 0);
    assert_eq!(map.get_keyframe(10).unwrap().map_point(0), Some(point));
    assert!(map.map_points()[point].is_observed_by(10));
}

#[test]
fn loop_fusion_merges_consistent_duplicate_points() {
    let mut map = Map::new();
    let descriptor = [9; 32];
    map.insert_keyframe(Keyframe::from_frame(frame(
        0,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    map.insert_keyframe(Keyframe::from_frame(frame(
        10,
        Pose3d::IDENTITY,
        &[[320.8, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    // Seeded through the canonical API so each association has a matching
    // observation record; merge redirects records, not bare slots.
    let candidate_point = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.0, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();
    let query_point = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.01, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 10,
                feature_idx: 0,
            },
        })
        .unwrap();

    let stats = fuse_verified_loop(
        &mut map,
        &camera(),
        &direct_loop_edge(),
        &LoopFusionConfig {
            max_neighbors_per_side: 0,
            ..LoopFusionConfig::default()
        },
    );

    assert_eq!(stats.observations_added, 0);
    assert_eq!(stats.map_points_merged, 1);
    assert!(!map.map_points()[candidate_point].culled);
    assert!(map.map_points()[query_point].culled);
    assert_eq!(
        map.get_keyframe(10).unwrap().map_point(0),
        Some(candidate_point)
    );
}

#[test]
fn loop_fusion_rejects_descriptor_mismatch() {
    let mut map = Map::new();
    map.insert_keyframe(Keyframe::from_frame(frame(
        0,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![[0; 32]],
    )))
    .unwrap();
    map.insert_keyframe(Keyframe::from_frame(frame(
        10,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![[u8::MAX; 32]],
    )))
    .unwrap();
    map.insert_landmark(LandmarkSeed {
        position: Vec3F64::new(0.0, 0.0, 5.0),
        color: [0; 3],
        reference: ObservationKey {
            keyframe_idx: 0,
            feature_idx: 0,
        },
    })
    .unwrap();

    let stats = fuse_verified_loop(
        &mut map,
        &camera(),
        &direct_loop_edge(),
        &LoopFusionConfig {
            max_neighbors_per_side: 0,
            ..LoopFusionConfig::default()
        },
    );

    assert_eq!(stats, LoopFusionStats::default());
    assert_eq!(map.get_keyframe(10).unwrap().map_point(0), None);
}

#[test]
fn loop_fusion_rejects_duplicate_with_inconsistent_reciprocal_projection() {
    let mut map = Map::new();
    let descriptor = [5; 32];
    map.insert_keyframe(Keyframe::from_frame(frame(
        0,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    map.insert_keyframe(Keyframe::from_frame(frame(
        10,
        Pose3d::IDENTITY,
        &[[320.0, 240.0]],
        vec![descriptor],
    )))
    .unwrap();
    let source_point = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.0, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();
    let inconsistent_target = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(1.0, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 10,
                feature_idx: 0,
            },
        })
        .unwrap();

    let stats = fuse_verified_loop(
        &mut map,
        &camera(),
        &direct_loop_edge(),
        &LoopFusionConfig {
            max_neighbors_per_side: 0,
            ..LoopFusionConfig::default()
        },
    );

    assert_eq!(stats, LoopFusionStats::default());
    assert!(!map.map_points()[source_point].culled);
    assert!(!map.map_points()[inconsistent_target].culled);
}

#[test]
fn pgo_reduces_terminal_loop_gap_without_moving_anchor() {
    let mut map = Map::new();
    for index in 0..5 {
        let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-(index as f64), 0.0, 0.0));
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let verified = VerifiedLoopEdge {
        query_kf_idx: 4,
        candidate_kf_idx: 0,
        candidate_to_query: Pose3d::IDENTITY,
        correspondences: 40,
        inliers: 35,
        inlier_ratio: 0.875,
        reprojection_rmse_px: 1.0,
        occupied_cells: 8,
    };
    let result = optimize_through_graph(
        &map,
        &[verified],
        &PgoConfig::default(),
        LoopGraphInformation::ScalarWeights,
        None,
    )
    .unwrap();
    assert_eq!(result.optimized_poses[0], result.original_poses[0]);
    assert!(result.iterations > 0);
    assert!(result.usable);
    let before = result.original_poses[4].inverse().translation.length();
    let after = result.optimized_poses[4].inverse().translation.length();
    assert!(after < before, "expected {after} < {before}");
}

#[test]
fn inertial_pgo_uses_four_dof_and_preserves_gravity() {
    let gravity = Vec3F64::new(0.3, -9.4, 1.1);
    let gravity_axis = gravity.normalize();
    let tilt = kornia_algebra::SO3F64::exp(Vec3F64::new(0.2, -0.1, 0.05)).matrix();
    let mut map = Map::new();
    for index in 0..5 {
        let yaw = index as f64 * 0.03;
        let yaw_world = kornia_algebra::SO3F64::exp(gravity_axis * -yaw).matrix();
        let rotation = tilt * yaw_world;
        let center = Vec3F64::new(index as f64, index as f64 * 0.05, 0.0);
        let pose = Pose3d::new(rotation, -(rotation * center));
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let verified = VerifiedLoopEdge {
        query_kf_idx: 4,
        candidate_kf_idx: 0,
        candidate_to_query: Pose3d::IDENTITY,
        correspondences: 40,
        inliers: 35,
        inlier_ratio: 0.875,
        reprojection_rmse_px: 1.0,
        occupied_cells: 8,
    };

    let result = optimize_through_graph(
        &map,
        &[verified],
        &PgoConfig::default(),
        LoopGraphInformation::ScalarWeights,
        Some(InertialPgoContext {
            gravity_world: gravity,
        }),
    )
    .unwrap();

    assert_eq!(result.optimized_poses[0], result.original_poses[0]);
    assert!(result.iterations > 0);
    assert!(result.usable);
    assert!(
        max_gravity_alignment_error(&result.original_poses, &result.optimized_poses, gravity,)
            <= 1e-4
    );
}

fn closing_config() -> LoopClosingConfig {
    LoopClosingConfig {
        episode: LoopEpisodeConfig {
            min_consistent_edges: 1,
            ..LoopEpisodeConfig::default()
        },
        verification: LoopVerificationConfig {
            min_correspondences: 20,
            min_inliers: 20,
            min_inlier_ratio: 0.8,
            min_occupied_cells: 4,
            pnp_ransac: RansacParams {
                random_seed: Some(7),
                ..LoopVerificationConfig::default().pnp_ransac
            },
            ..LoopVerificationConfig::default()
        },
        ..LoopClosingConfig::default()
    }
}

/// Tracking state at the drifted query keyframe 10.
fn closing_context(map: &Map) -> LoopClosingContext {
    LoopClosingContext {
        pose_world_to_cam: map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        velocity_world: Vec3F64::ZERO,
        current_keyframe_idx: Some(10),
        loss_anchor_kf: None,
        imu_initialized: false,
        gravity_world: Vec3F64::ZERO,
    }
}

/// The synthetic loop with keyframe 10 drifted, a vocabulary trained on its
/// descriptors, and keyframe 0 already indexed.
fn closing_fixture(config: LoopClosingConfig, require_imu_initialized: bool) -> (LoopCloser, Map) {
    let (mut map, _) = synthetic_loop_map();
    // The observed pixels still describe the true pose, but odometry has drifted.
    let mut drifted = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    drifted.translation.x += 0.6;
    map.set_keyframe_pose_for_test(10, drifted);
    let descriptors: Vec<_> = map
        .get_keyframe(0)
        .unwrap()
        .frame
        .features
        .descriptors
        .iter()
        .map(|d| kornia_bow::orb_slam3::pack_orb_descriptor(&d.0))
        .collect();
    let vocabulary =
        crate::loop_closure::place_recognition::Vocabulary::train(&descriptors, 1).unwrap();
    let mut closer = LoopCloser::new(vocabulary, config, require_imu_initialized);
    let context = closing_context(&map);
    let first = closer.on_keyframe(&mut map, &camera(), 0, context);
    assert!(first.events.is_empty());
    assert!(first.debug_message.is_none());
    assert_eq!(closer.indexed_keyframes(), 1);
    (closer, map)
}

#[test]
fn loop_closer_imu_gate_preserves_indexing_without_accepting_loop() {
    let (mut closer, mut map) = closing_fixture(closing_config(), true);
    let context = closing_context(&map);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert_eq!(closer.indexed_keyframes(), 2);
    assert!(outcome.debug_message.is_some());
    assert!(outcome.events.is_empty());
    assert!(outcome.tracking_correction.is_none());
    assert_eq!(closer.verified_loop_count(), 0);
}

#[test]
fn loop_closer_applies_map_correction_and_returns_tracking_correction() {
    let mut config = closing_config();
    // Make this synthetic loop strong enough to bring projections within the
    // unchanged fusion gates; the default weight only partially corrects drift.
    config.optimizer.loop_edge_weight = 100.0;
    let (mut closer, mut map) = closing_fixture(config, false);
    let before = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let anchor = map.get_keyframe(0).unwrap().frame.pose_world_to_cam;
    let context = closing_context(&map);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(matches!(
        outcome.events.as_slice(),
        [LoopClosureEvent::Accepted { applied: true, .. }]
    ));
    assert!(outcome.pgo_applied);
    let (corrected_pose, _) = outcome.tracking_correction.unwrap();
    let after = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    // The tracking pose sat on keyframe 10, so it follows the keyframe.
    assert!((corrected_pose.translation - after.translation).length() < 1e-9);
    assert!((after.translation - before.translation).length() > 0.01);
    assert_eq!(map.get_keyframe(0).unwrap().frame.pose_world_to_cam, anchor);
    assert!(map.get_keyframe(10).unwrap().num_associated_points() > 0);
    assert_eq!(closer.verified_loop_count(), 1);
}

#[test]
fn loop_counters_tally_an_applied_closure() {
    let mut config = closing_config();
    config.optimizer.loop_edge_weight = 100.0;
    let (mut closer, mut map) = closing_fixture(config, false);
    let context = closing_context(&map);
    closer.on_keyframe(&mut map, &camera(), 10, context);
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 1,
            loop_episodes_ready: 1,
            loop_events_applied: 1,
            ..Default::default()
        }
    );
}

#[test]
fn loop_counters_count_a_keyframe_held_for_the_imu() {
    let (mut closer, mut map) = closing_fixture(closing_config(), true);
    let context = closing_context(&map);
    closer.on_keyframe(&mut map, &camera(), 10, context);
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 1,
            loop_awaiting_imu: 1,
            ..Default::default()
        }
    );
}

#[test]
fn loop_closer_skips_an_already_verified_pair() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    closer.mark_verified_for_test(0, 10);
    let before = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let context = closing_context(&map);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(outcome.debug_message.is_some());
    assert!(outcome.events.is_empty());
    assert!(outcome.tracking_correction.is_none());
    assert_eq!(closer.verified_loop_count(), 0);
    assert_eq!(
        map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        before
    );
}

#[test]
fn loop_closer_missing_reference_records_acceptance_without_mutating_map() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    let before = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let context = LoopClosingContext {
        current_keyframe_idx: Some(999),
        ..closing_context(&map)
    };
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(matches!(outcome.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("reference keyframe")));
    assert!(outcome.tracking_correction.is_none());
    assert_eq!(
        map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        before
    );
    assert_eq!(map.get_keyframe(10).unwrap().num_associated_points(), 0);
    assert_eq!(closer.verified_loop_count(), 1);
}

/// A 24-keyframe square lap with yaw and translation drift and two loop edges, for the golden test.
fn drifting_lap_map(gravity_axis: Vec3F64) -> (Map, Vec<VerifiedLoopEdge>) {
    let tilt = SO3F64::exp(Vec3F64::new(0.04, -0.03, 0.02)).matrix();
    let mut map = Map::new();
    for index in 0..24 {
        let side = index / 6;
        let along = (index % 6) as f64 * 0.5;
        let (x, y) = match side {
            0 => (along, 0.0),
            1 => (3.0, along),
            2 => (3.0 - along, 3.0),
            _ => (0.0, 3.0 - along),
        };
        let drift = index as f64;
        let yaw = side as f64 * std::f64::consts::FRAC_PI_2 + 0.004 * drift;
        let rotation = tilt * SO3F64::exp(gravity_axis * -yaw).matrix();
        let center = Vec3F64::new(x + 0.01 * drift, y - 0.006 * drift, 0.002 * drift);
        let pose = Pose3d::new(rotation, -(rotation * center));
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let edge = |candidate_kf_idx, query_kf_idx, candidate_to_query| VerifiedLoopEdge {
        query_kf_idx,
        candidate_kf_idx,
        candidate_to_query,
        correspondences: 40,
        inliers: 35,
        inlier_ratio: 0.875,
        reprojection_rmse_px: 1.0,
        occupied_cells: 8,
    };
    let quarter = SO3F64::exp(gravity_axis * -std::f64::consts::FRAC_PI_2).matrix();
    let loops = vec![
        edge(1, 23, Pose3d::new(quarter, Vec3F64::new(0.1, -0.2, 0.05))),
        edge(0, 22, Pose3d::new(quarter, Vec3F64::new(-0.3, 0.4, 0.0))),
    ];
    (map, loops)
}

/// FNV-1a over every bit of the optimizer's output, so any change in arithmetic order shows.
fn pgo_result_fingerprint(result: &PgoResult) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bits: u64| {
        for byte in bits.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for pose in &result.optimized_poses {
        for column in 0..3 {
            let value = pose.rotation.col(column);
            feed(value.x.to_bits());
            feed(value.y.to_bits());
            feed(value.z.to_bits());
        }
        feed(pose.translation.x.to_bits());
        feed(pose.translation.y.to_bits());
        feed(pose.translation.z.to_bits());
    }
    feed(result.iterations as u64);
    feed(u64::from(result.usable));
    hash
}

#[test]
fn pose_graph_output_matches_its_golden_fingerprint() {
    let gravity = Vec3F64::new(0.1, -9.7, 0.4);
    let (map, loops) = drifting_lap_map(gravity.normalize());
    let solve = |inertial| {
        optimize_through_graph(
            &map,
            &loops,
            &PgoConfig::default(),
            LoopGraphInformation::ScalarWeights,
            inertial,
        )
        .unwrap()
    };
    let se3 = solve(None);
    let inertial = solve(Some(InertialPgoContext {
        gravity_world: gravity,
    }));
    // The default solver's output bits: any change in its arithmetic order fails here.
    assert_eq!((se3.iterations, se3.usable), (9, true));
    assert_eq!((inertial.iterations, inertial.usable), (6, true));
    assert_eq!(pgo_result_fingerprint(&se3), 0x20f2_9bc0_6ce5_7eb4);
    assert_eq!(pgo_result_fingerprint(&inertial), 0x50bd_4665_6daf_6933);
    for result in [&se3, &inertial] {
        let moved = result
            .original_poses
            .iter()
            .zip(&result.optimized_poses)
            .map(|(b, a)| (b.inverse().translation - a.inverse().translation).length())
            .fold(0.0, f64::max);
        assert!(moved > 0.05, "the loops must move the lap: {moved} m");
    }
}

/// The closer's solve of a [`PoseGraph`] of every keyframe in `map`, at `information`.
fn optimize_through_graph(
    map: &Map,
    verified_loops: &[VerifiedLoopEdge],
    config: &PgoConfig,
    information: LoopGraphInformation,
    inertial: Option<InertialPgoContext>,
) -> Result<PgoResult, PgoError> {
    solve_in_graph(
        &keyframe_poses(map),
        &HashMap::new(),
        verified_loops,
        config,
        LoopGraphSettings { information },
        inertial,
    )
}

/// `Drift` at the worst EuRoC Machine Hall rates with loop closing off: translation from MH_04's
/// relative-displacement error over 5-40 m, yaw from MH_02's revisit drift; loop edges at the
/// noise of a stereo PnP pose at 2-3 m depth, under Cauchy at 3 sigma.
fn machine_hall_drift() -> LoopGraphInformation {
    LoopGraphInformation::Drift {
        odometry: OdometryRandomWalk {
            translation_m2_per_m: 0.0145,
            rotation_rad2_per_m: 2.7e-6,
            floor_m: 0.001,
            floor_rad: 1e-4,
        },
        loop_sigma_m: 0.10,
        loop_sigma_rad: 1.0_f64.to_radians(),
        loop_cauchy_scale: 3.0,
    }
}

/// Map rotations off orthonormal by 1e-6, as bundle adjustment leaves them: the graph must seed
/// its solve with the map's own poses, not with poses chained through `R^T` as an inverse.
#[test]
fn pose_graph_seeds_from_map_poses_that_are_not_quite_rotations() {
    let gravity = Vec3F64::new(0.1, -9.7, 0.4);
    let (clean, loops) = drifting_lap_map(gravity.normalize());
    let mut map = Map::new();
    for (index, keyframe) in clean.keyframes().iter().enumerate() {
        let mut pose = keyframe.frame.pose_world_to_cam;
        let wobble = 1e-6 * ((index * 7919) % 13) as f64 / 13.0;
        let mut columns = pose.rotation.to_cols_array();
        columns[..3]
            .iter_mut()
            .for_each(|value| *value *= 1.0 + wobble);
        columns[6..]
            .iter_mut()
            .for_each(|value| *value *= 1.0 - wobble);
        pose.rotation = Mat3F64::from_cols_array(&columns);
        map.insert_keyframe(Keyframe::from_frame(frame(
            keyframe.frame.idx,
            pose,
            &[],
            Vec::new(),
        )))
        .unwrap();
    }
    let inertial = Some(InertialPgoContext {
        gravity_world: gravity,
    });
    let actual = optimize_through_graph(
        &map,
        &loops,
        &PgoConfig::default(),
        LoopGraphInformation::ScalarWeights,
        inertial,
    )
    .unwrap();
    // Pinned bits of this graph on the same map.
    assert_eq!((actual.iterations, actual.usable), (10, true));
    assert_eq!(pgo_result_fingerprint(&actual), 0xde53_338b_d384_4e96);
}

/// A 24-keyframe square lap, 0.5 m apart, drifting `drift` rad of yaw and a few mm per
/// keyframe about gravity; `drift = 0` is the truth.
fn square_lap(gravity_axis: Vec3F64, drift: f64) -> Vec<Pose3d> {
    (0..24)
        .map(|index| {
            let side = index / 6;
            let along = (index % 6) as f64 * 0.5;
            let (x, y) = match side {
                0 => (along, 0.0),
                1 => (3.0, along),
                2 => (3.0 - along, 3.0),
                _ => (0.0, 3.0 - along),
            };
            let walked = index as f64 * drift;
            let yaw = side as f64 * std::f64::consts::FRAC_PI_2 + walked;
            let rotation = SO3F64::exp(gravity_axis * -yaw).matrix();
            let centre = Vec3F64::new(x + 2.5 * walked, y - 1.5 * walked, 0.0);
            Pose3d::new(rotation, -(rotation * centre))
        })
        .collect()
}

/// Drift information with a loop measured from the truth: the random walk over the 11.5 m lap
/// chains to ~0.41 m, softer than the loop's 0.10 m / 1 deg, so the true correction sits near
/// 1 sigma of the pair, Cauchy keeps its weight, and the end goes most of the way to the truth.
/// The floored per-edge sigmas this replaced chained to ~0.05 m and moved it 0.268 -> 0.255 m.
#[test]
fn drift_information_pulls_a_true_loop_towards_the_truth() {
    let gravity = Vec3F64::new(0.0, -9.81, 0.0);
    let truth = square_lap(gravity.normalize(), 0.0);
    let mut map = Map::new();
    for (index, pose) in square_lap(gravity.normalize(), 0.004)
        .into_iter()
        .enumerate()
    {
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let edge = VerifiedLoopEdge {
        candidate_to_query: Pose3d::between(&truth[0], &truth[23]),
        ..verified_edge(23, 0, 40, 0.875, 1.0, 8)
    };
    let result = optimize_through_graph(
        &map,
        std::slice::from_ref(&edge),
        &PgoConfig::default(),
        machine_hall_drift(),
        Some(InertialPgoContext {
            gravity_world: gravity,
        }),
    )
    .unwrap();
    let error = |poses: &[Pose3d]| {
        (poses[23].inverse().translation - truth[23].inverse().translation).length()
    };
    let (before, after) = (
        error(&result.original_poses),
        error(&result.optimized_poses),
    );
    assert!(result.usable);
    assert!(after < 0.25 * before, "end error {before} m -> {after} m");
}

/// `square_lap`'s 3 m square sampled every `spacing_m` from 0 to 11.5 m of path, drifting
/// `drift_rad_per_m` of yaw (and 2.5 / -1.5 m per rad of it) per metre: one trajectory, any
/// keyframe density. `drift = 0` is the truth.
fn square_lap_every(gravity_axis: Vec3F64, spacing_m: f64, drift_rad_per_m: f64) -> Vec<Pose3d> {
    let keyframes = (11.5 / spacing_m).round() as usize + 1;
    (0..keyframes)
        .map(|index| {
            let path = index as f64 * spacing_m;
            let side = ((path + 1e-9) / 3.0).floor();
            let along = path - 3.0 * side;
            let (x, y) = match side as usize {
                0 => (along, 0.0),
                1 => (3.0, along),
                2 => (3.0 - along, 3.0),
                _ => (0.0, 3.0 - along),
            };
            let walked = path * drift_rad_per_m;
            let yaw = side * std::f64::consts::FRAC_PI_2 + walked;
            let rotation = SO3F64::exp(gravity_axis * -yaw).matrix();
            let centre = Vec3F64::new(x + 2.5 * walked, y - 1.5 * walked, 0.0);
            Pose3d::new(rotation, -(rotation * centre))
        })
        .collect()
}

/// Solved camera centres at every keyframe of the 0.5 m lap, solving the lap sampled every
/// `spacing_m` (0.5 m or a divisor of it) with one true loop from its end to its start.
fn lap_solved_at_half_metre(information: LoopGraphInformation, spacing_m: f64) -> Vec<Vec3F64> {
    let gravity = Vec3F64::new(0.0, -9.81, 0.0);
    let mut map = Map::new();
    for (index, pose) in square_lap_every(gravity.normalize(), spacing_m, 0.008)
        .into_iter()
        .enumerate()
    {
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let truth = square_lap_every(gravity.normalize(), spacing_m, 0.0);
    let last = truth.len() - 1;
    let edge = VerifiedLoopEdge {
        candidate_to_query: Pose3d::between(&truth[0], &truth[last]),
        ..verified_edge(last, 0, 40, 0.875, 1.0, 8)
    };
    let result = optimize_through_graph(
        &map,
        std::slice::from_ref(&edge),
        &PgoConfig::default(),
        information,
        Some(InertialPgoContext {
            gravity_world: gravity,
        }),
    )
    .unwrap();
    assert!(result.usable);
    let stride = (0.5 / spacing_m).round() as usize;
    result
        .optimized_poses
        .iter()
        .step_by(stride)
        .map(|pose| pose.inverse().translation)
        .collect()
}

/// Theory: a random walk's variance adds along a chain, so splitting each 0.5 m edge in two (or
/// four) leaves the chain between any two 0.5 m keyframes, and so the solve, unchanged. What is
/// left is second order: rotation noise at the extra nodes reaches translation through their
/// lever arm (<= 0.25 m), adding about 1e-5 of the translation variance, and the f32 solve's own
/// convergence. 1 mm against a ~0.3 m correction covers both. Floored per-edge sigmas make the
/// denser chain stiffer instead, and the same loop moves the lap less.
#[test]
fn drift_information_solves_one_trajectory_alike_at_two_keyframe_densities() {
    let information = machine_hall_drift();
    let sparse = lap_solved_at_half_metre(information, 0.5);
    for spacing in [0.25, 0.125] {
        let dense = lap_solved_at_half_metre(information, spacing);
        assert_eq!(dense.len(), sparse.len());
        let largest = dense
            .iter()
            .zip(&sparse)
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0, f64::max);
        assert!(largest < 1e-3, "{spacing} m spacing: {largest} m apart");
    }
}

#[test]
fn loop_closer_gate_rejects_correction_beyond_odometry_drift() {
    let config = LoopClosingConfig {
        odometry_gate: LoopOdometryGate::sim_fitted(),
        ..closing_config()
    };
    let (mut closer, mut map) = closing_fixture(config, false);
    let before = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let context = closing_context(&map);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(outcome.events.is_empty());
    assert!(outcome.tracking_correction.is_none());
    assert!(matches!(
        outcome.gate_messages.as_slice(),
        [line] if line.starts_with("[loop-gate] kf=10~0 ") && line.ends_with(" reject")
    ));
    assert_eq!(closer.verified_loop_count(), 0);
    assert_eq!(
        map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        before
    );
}

#[test]
fn loop_counters_count_an_odometry_reject() {
    let config = LoopClosingConfig {
        odometry_gate: LoopOdometryGate::sim_fitted(),
        ..closing_config()
    };
    let (mut closer, mut map) = closing_fixture(config, false);
    let context = closing_context(&map);
    closer.on_keyframe(&mut map, &camera(), 10, context);
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 1,
            loop_odometry_rejects: 1,
            ..Default::default()
        }
    );
}

/// Out 12 m along x and 6 m back: the last keyframe sits 6 m from the first.
fn out_and_back_map() -> Map {
    let mut map = Map::new();
    let centres = (0..=12).chain((6..12).rev()).map(|x| x as f64);
    for (idx, x) in centres.enumerate() {
        let centre = Vec3F64::new(x, if idx > 12 { 0.5 } else { 0.0 }, 0.0);
        let pose = Pose3d::new(Mat3F64::IDENTITY, -centre);
        map.insert_keyframe(Keyframe::from_frame(frame(idx, pose, &[], Vec::new())))
            .unwrap();
    }
    map
}

fn edge_placing_query_at(map: &Map, query_kf_idx: usize, centre: Vec3F64) -> VerifiedLoopEdge {
    let candidate = map.get_keyframe(0).unwrap().frame.pose_world_to_cam;
    let query = Pose3d::new(Mat3F64::IDENTITY, -centre);
    VerifiedLoopEdge {
        candidate_to_query: Pose3d::between(&candidate, &query),
        ..verified_edge(query_kf_idx, 0, 62, 0.6, 0.73, 10)
    }
}

/// A repeated-structure match claims the last keyframe, 6 m from the first
/// along 18 m of path, is back at the start. Optimizing with that edge drags
/// the trajectory by metres; the gate refuses it and keeps a drift-sized loop.
#[test]
fn false_loop_edge_distorts_pose_graph_and_gate_rejects_it() {
    let map = out_and_back_map();
    let query_kf_idx = map.keyframes().last().unwrap().frame.idx;
    let query = map
        .get_keyframe(query_kf_idx)
        .unwrap()
        .frame
        .pose_world_to_cam;
    let candidate = map.get_keyframe(0).unwrap().frame.pose_world_to_cam;
    let path = || map.keyframes().iter().map(|kf| kf.frame.pose_world_to_cam);

    let false_edge = edge_placing_query_at(&map, query_kf_idx, Vec3F64::new(0.1, 0.0, 0.0));
    let config = PgoConfig {
        loop_edge_weight: 10.0,
        ..PgoConfig::default()
    };
    let distorted = optimize_through_graph(
        &map,
        std::slice::from_ref(&false_edge),
        &config,
        LoopGraphInformation::ScalarWeights,
        None,
    )
    .unwrap();
    let largest_shift = distorted
        .original_poses
        .iter()
        .zip(&distorted.optimized_poses)
        .map(|(before, after)| {
            (before.inverse().translation - after.inverse().translation).length()
        })
        .fold(0.0, f64::max);
    assert!(largest_shift > 3.0, "shift {largest_shift}");

    let gate = LoopOdometryGate::sim_fitted();
    let false_correction = LoopCorrection::measure(candidate, query, path(), &false_edge, None);
    assert!((false_correction.path_m - (17.0 + 1.25_f64.sqrt())).abs() < 1e-9);
    assert!((false_correction.translation_m() - 5.92).abs() < 0.01);
    assert!(!gate.judge(&false_correction).unwrap().accepted);

    let true_edge = edge_placing_query_at(&map, query_kf_idx, Vec3F64::new(6.2, 0.3, 0.0));
    let true_correction = LoopCorrection::measure(candidate, query, path(), &true_edge, None);
    assert!(gate.judge(&true_correction).unwrap().accepted);
}

/// The sim's false loop kf1398~345 in miniature: out 9.65 m along x and 3.65 m back, so the
/// path is 13.3 m and the last keyframe sits 6.0 m from the first, and a verified edge that
/// puts it back at the start.
fn false_loop_fixture() -> (Map, VerifiedLoopEdge) {
    let centres = (0..=28)
        .map(|step| 9.65 * step as f64 / 28.0)
        .chain((0..11).rev().map(|step| 6.0 + 3.65 * step as f64 / 11.0));
    let mut map = Map::new();
    for (index, x) in centres.enumerate() {
        let pose = Pose3d::new(Mat3F64::IDENTITY, -Vec3F64::new(x, 0.0, 0.0));
        map.insert_keyframe(Keyframe::from_frame(frame(index, pose, &[], Vec::new())))
            .unwrap();
    }
    let query_kf_idx = map.keyframes().last().unwrap().frame.idx;
    let edge = edge_placing_query_at(&map, query_kf_idx, Vec3F64::ZERO);
    (map, edge)
}

/// Theory: the gate's 3 sigma at 13.3 m is 3 * (0.019 * 13.3 + 0.10) = 1.06 m, far below 6 m.
/// With the gate off, Cauchy bounds the damage but does not remove it: the random-walk chain over
/// 13.3 m is sqrt(0.0145 * 13.3) = 0.44 m, and the stationary point of
/// `(6 - r) / 0.44^2 = (r / 0.1^2) / (1 + (r / 0.1)^2 / 9)` leaves the loop at r = 5.7 m, so the far
/// end moves about 0.3 m. Least squares at `w * I` drags it most of the 6 m.
#[test]
fn false_loop_is_gated_and_cauchy_bounds_the_map_when_the_gate_is_off() {
    let (map, false_edge) = false_loop_fixture();
    let query = map.keyframes().last().unwrap().frame.pose_world_to_cam;
    let candidate = map.get_keyframe(0).unwrap().frame.pose_world_to_cam;
    let path = map.keyframes().iter().map(|kf| kf.frame.pose_world_to_cam);
    let correction = LoopCorrection::measure(candidate, query, path, &false_edge, None);
    assert!((correction.path_m - 13.3).abs() < 1e-9);
    assert!((correction.translation_m() - 6.0).abs() < 1e-9);
    let proposal = LoopProposal {
        edge: &false_edge,
        correction,
        query_order: map.keyframes().len() - 1,
        candidate_order: 0,
    };
    let mut gate = OdometryConsistencyGate(LoopOdometryGate::sim_fitted());
    assert!(matches!(
        gate.decide(&proposal, &mut Vec::new()),
        GateDecision::Reject(_)
    ));

    let largest_shift = |information| {
        let result = optimize_through_graph(
            &map,
            std::slice::from_ref(&false_edge),
            &PgoConfig::default(),
            information,
            None,
        )
        .unwrap();
        result
            .original_poses
            .iter()
            .zip(&result.optimized_poses)
            .map(|(before, after)| {
                (before.inverse().translation - after.inverse().translation).length()
            })
            .fold(0.0, f64::max)
    };
    let cauchy = largest_shift(machine_hall_drift());
    let least_squares = largest_shift(LoopGraphInformation::ScalarWeights);
    assert!((0.2..0.4).contains(&cauchy), "Cauchy shift {cauchy} m");
    assert!(least_squares > 3.0, "least-squares shift {least_squares} m");
}

/// The fixture's loop, strong enough to correct the drift and fuse.
fn background_config() -> LoopClosingConfig {
    let mut config = closing_config();
    config.optimizer.loop_edge_weight = 100.0;
    config.graph.information = LoopGraphInformation::ScalarWeights;
    config
}

/// A solve that cannot improve the map is not written back, and says why: an unusable result is
/// never a silent `applied: false`. The loop measures the map's own poses, so the solve can only
/// trade rounding noise: the cost does not fall, or the loop residual grows.
#[test]
fn an_unusable_solve_reports_why() {
    let (mut closer, mut map, context) = lap_closer(23);
    let pose = |kf: usize| map.get_keyframe(kf).unwrap().frame.pose_world_to_cam;
    let consistent = VerifiedLoopEdge {
        candidate_to_query: Pose3d::between(&pose(1), &pose(23)),
        ..verified_edge(23, 1, 40, 0.875, 1.0, 8)
    };

    let inline = closer.handle_accepted_for_test(&mut map, &camera(), consistent, context);

    assert!(
        matches!(inline.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.starts_with("unusable solve")
        && (reason.contains("cost did not fall") || reason.contains("loop residual grew"))),
        "{:?}",
        inline.events
    );
}

/// The synchronous closure of the fixture's loop: the map and the tracking correction.
fn synchronous_closure() -> (Map, (Pose3d, Vec3F64)) {
    let (mut closer, mut map) = closing_fixture(background_config(), false);
    let context = closing_context(&map);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, context);
    (map, outcome.tracking_correction.unwrap())
}

/// Frame boundaries until a background outcome reports events, at most `limit` of them.
fn frames_until_reported(
    closer: &mut LoopCloser,
    map: &mut Map,
    context: LoopClosingContext,
    limit: usize,
) -> (usize, LoopClosingOutcome) {
    for frame in 1..=limit {
        let outcome = closer.on_frame(map, &camera(), context);
        if !outcome.events.is_empty() {
            return (frame, outcome);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("no background outcome within {limit} frames");
}

/// Replayed after three frames, the loop is queued at the keyframe and written back at the third
/// frame boundary, onto an unchanged map exactly as the synchronous path writes it.
#[test]
fn replayed_writeback_matches_the_synchronous_closure() {
    let (expected_map, expected_tracking) = synchronous_closure();
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(3));
    let context = closing_context(&map);

    let queued = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(queued.queued && queued.events.is_empty() && !queued.pgo_applied);
    let (frames, outcome) = frames_until_reported(&mut closer, &mut map, context, 10);

    assert_eq!(frames, 3);
    assert!(matches!(
        outcome.events.as_slice(),
        [LoopClosureEvent::Accepted { applied: true, .. }]
    ));
    assert_eq!(outcome.tracking_correction, Some(expected_tracking));
    assert_eq!(
        map.state_fingerprint_for_test(),
        expected_map.state_fingerprint_for_test()
    );
}

/// On the worker thread the same closure arrives and writes the same map.
#[test]
fn asynchronous_writeback_matches_the_synchronous_closure() {
    let (expected_map, _) = synchronous_closure();
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::asynchronous().unwrap());
    let context = closing_context(&map);

    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let (_, outcome) = frames_until_reported(&mut closer, &mut map, context, 30_000);

    assert!(outcome.pgo_applied && outcome.written_back.is_some());
    assert_eq!(
        map.state_fingerprint_for_test(),
        expected_map.state_fingerprint_for_test()
    );
}

/// A world change during the solve discards the result and solves again; after three in a row
/// the loop is reported unapplied and the map keeps its pose.
#[test]
fn a_world_change_during_the_solve_discards_and_retries() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    let drifted = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;

    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    for _ in 0..2 {
        map.advance_world_epoch_for_test();
        let outcome = closer.on_frame(&mut map, &camera(), context);
        assert!(outcome.events.is_empty() && outcome.written_back.is_some());
    }
    map.advance_world_epoch_for_test();
    let outcome = closer.on_frame(&mut map, &camera(), context);

    assert!(matches!(outcome.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("changed world")));
    assert_eq!(
        map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        drifted
    );
    assert!(
        closer
            .on_frame(&mut map, &camera(), context)
            .events
            .is_empty()
    );
}

/// Three solves submitted and discarded, then the loop reported failed and unapplied.
#[test]
fn loop_counters_count_discarded_background_solves() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    closer.on_keyframe(&mut map, &camera(), 10, context);
    for _ in 0..3 {
        map.advance_world_epoch_for_test();
        closer.on_frame(&mut map, &camera(), context);
    }
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 1,
            loop_episodes_ready: 1,
            loop_solves_submitted: 3,
            loop_solves_discarded: 3,
            loop_events_unapplied: 1,
            loop_pgo_failures: 1,
            ..Default::default()
        }
    );
}

/// A single discarded result is followed by a fresh solve that is applied.
#[test]
fn a_discarded_solve_is_resubmitted_and_applied() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);

    closer.on_keyframe(&mut map, &camera(), 10, context);
    map.advance_world_epoch_for_test();
    assert!(
        closer
            .on_frame(&mut map, &camera(), context)
            .events
            .is_empty()
    );
    let outcome = closer.on_frame(&mut map, &camera(), context);

    assert!(outcome.pgo_applied);
    assert!(matches!(
        outcome.events.as_slice(),
        [LoopClosureEvent::Accepted { applied: true, .. }]
    ));
}

/// A worker that died turns loop correction off with an event; the map is left as it was.
#[test]
fn a_stopped_worker_turns_loop_correction_off() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::panicking_for_test());
    let context = closing_context(&map);
    let drifted = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;

    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let (_, outcome) = frames_until_reported(&mut closer, &mut map, context, 30_000);

    assert!(matches!(outcome.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("worker stopped")));
    assert!(!outcome.pgo_applied && outcome.tracking_correction.is_none());
    assert_eq!(
        map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
        drifted
    );
}

/// A loop accepted after the worker stopped is reported at once as not applied, and nothing is
/// queued for a solve that will never run.
#[test]
fn a_loop_accepted_after_the_worker_stopped_is_reported_unapplied() {
    let config = background_config();
    let (closer, mut map) = closing_fixture(config.clone(), false);
    let mut closer = closer.with_solver(LoopSolver::panicking_for_test());
    let context = closing_context(&map);
    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    frames_until_reported(&mut closer, &mut map, context, 30_000);
    let edge = verify_loop_candidate(&map, &camera(), 10, 0, &config.verification).unwrap();

    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), edge, context);

    assert!(!outcome.queued);
    assert!(matches!(
        outcome.events.as_slice(),
        [LoopClosureEvent::Accepted { applied: false, .. }]
    ));
    assert_eq!(closer.queued_for_test(), 0);
}

/// The fixture with the query keyframe holding its own drifted duplicates of the first 18
/// landmarks, so fusing the loop merges them as well as linking the rest.
fn duplicated_fixture(config: LoopClosingConfig) -> (LoopCloser, Map) {
    let (closer, mut map) = closing_fixture(config, false);
    let query = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let true_query = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.15, -0.05, 0.1));
    for feature in 0..18 {
        let landmark = map.get_keyframe(0).unwrap().map_point(feature).unwrap();
        let point = map.map_points()[landmark].position;
        map.insert_landmark(LandmarkSeed {
            position: query.untransform_point(&true_query.transform_point(&point)),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 10,
                feature_idx: feature,
            },
        })
        .unwrap();
    }
    (closer, map)
}

fn merged_landmarks(map: &Map) -> usize {
    map.map_points().iter().filter(|point| point.culled).count()
}

/// Planned on the worker's snapshot and applied at the writeback, fusion of an unchanged map
/// links and merges exactly what the synchronous closure's `fuse_verified_loop` does.
#[test]
fn planned_fusion_matches_the_synchronous_fusion() {
    let (mut closer, mut expected) = duplicated_fixture(background_config());
    let context = closing_context(&expected);
    assert!(
        closer
            .on_keyframe(&mut expected, &camera(), 10, context)
            .pgo_applied
    );
    assert_eq!(merged_landmarks(&expected), 18);

    let (closer, mut map) = duplicated_fixture(background_config());
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let outcome = closer.on_frame(&mut map, &camera(), context);

    assert!(outcome.pgo_applied);
    assert_eq!(outcome.timing.fusion_ops, 36);
    assert_eq!(outcome.timing.fusion_stale, 0);
    crate::mapping::map::tests::assert_map_consistent(&map);
    assert_eq!(
        map.state_fingerprint_for_test(),
        expected.state_fingerprint_for_test()
    );
}

/// On a rig whose earlier visit sees features 18.. through a second camera, the planned
/// search skips those sources as the synchronous `fuse_verified_loop` does, so planning on the
/// snapshot and fusing synchronously leave the same map.
#[test]
fn the_planned_search_skips_secondary_camera_sources() {
    let config = background_config();
    let rig_map = || {
        let (_, mut map) = duplicated_fixture(config.clone());
        let edge = verify_loop_candidate(&map, &camera(), 10, 0, &config.verification).unwrap();
        let solved = optimize_through_graph(
            &map,
            std::slice::from_ref(&edge),
            &config.optimizer,
            config.graph.information,
            None,
        )
        .unwrap();
        map.edit_keyframes_for_test(|_, keyframe| {
            if keyframe.frame.idx != 10 {
                let n = keyframe.frame.features.descriptors.len();
                keyframe.frame.rig.camera_ranges = vec![0..18.min(n), 18.min(n)..n];
            }
        });
        (map, edge, solved)
    };
    let correct = |map: &mut Map, solved: &PgoResult| {
        map.apply_graph_correction(
            map.world_epoch(),
            &solved.keyframe_indices,
            &solved.original_poses,
            &solved.optimized_poses,
        )
        .unwrap();
    };

    let (mut expected, edge, solved) = rig_map();
    correct(&mut expected, &solved);
    fuse_verified_loop(&mut expected, &camera(), &edge, &config.fusion);

    let (mut map, edge, solved) = rig_map();
    let ops = FusionSnapshot::capture(&map, &camera(), &[edge], &config.fusion).plan(&solved);
    correct(&mut map, &solved);
    apply_fusion(&mut map, &camera(), &ops, &config.fusion);

    assert!(!ops.is_empty());
    assert!(ops.len() < 36, "{} ops", ops.len());
    crate::mapping::map::tests::assert_map_consistent(&map);
    assert_eq!(
        map.state_fingerprint_for_test(),
        expected.state_fingerprint_for_test()
    );
}

/// The planned operations, and the map with the solve written back but not yet fused.
fn planned_fusion() -> (Map, Vec<FusionOp>, LoopFusionConfig) {
    let config = background_config();
    let (_, mut map) = duplicated_fixture(config.clone());
    let edge = verify_loop_candidate(&map, &camera(), 10, 0, &config.verification).unwrap();
    let solved = optimize_through_graph(
        &map,
        std::slice::from_ref(&edge),
        &config.optimizer,
        config.graph.information,
        None,
    )
    .unwrap();
    let ops = FusionSnapshot::capture(&map, &camera(), &[edge], &config.fusion).plan(&solved);
    map.apply_graph_correction(
        map.world_epoch(),
        &solved.keyframe_indices,
        &solved.original_poses,
        &solved.optimized_poses,
    )
    .unwrap();
    (map, ops, config.fusion)
}

/// A landmark culled meanwhile, or a slot that changed hands, leaves its operation stale and
/// skipped; the others still apply and the map stays consistent.
#[test]
fn stale_fusion_operations_are_skipped() {
    let (mut map, ops, config) = planned_fusion();
    let link = ops
        .iter()
        .find_map(|op| match *op {
            FusionOp::Link { landmark, .. } => Some(landmark),
            FusionOp::Merge { .. } => None,
        })
        .unwrap();
    let (keyframe, feature) = ops
        .iter()
        .find_map(|op| match *op {
            FusionOp::Merge {
                target_keyframe,
                target_feature,
                ..
            } => Some((target_keyframe, target_feature)),
            FusionOp::Link { .. } => None,
        })
        .unwrap();
    map.remove_landmark(link).unwrap();
    map.unlink_observation(keyframe, feature).unwrap();

    let applied = apply_fusion(&mut map, &camera(), &ops, &config);

    assert_eq!(applied.stale, 2);
    assert_eq!(applied.linked + applied.merged, ops.len() - 2);
    crate::mapping::map::tests::assert_map_consistent(&map);
}

/// A keyframe bundle adjustment moved away after the snapshot no longer puts the planned
/// landmarks on its features, so nothing is fused into it.
#[test]
fn fusion_into_a_keyframe_that_moved_is_skipped() {
    let (mut map, ops, config) = planned_fusion();
    let mut moved = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    moved.translation.x += 0.3;
    map.set_keyframe_pose_for_test(10, moved);

    let applied = apply_fusion(&mut map, &camera(), &ops, &config);

    assert_eq!((applied.linked, applied.merged), (0, 0));
    assert_eq!(applied.stale, ops.len());
}

/// After an earlier loop's fusion the camera's local map is mostly landmarks of the earlier
/// visit. A later solve moves the reference keyframe but not them, so tracking stays on them;
/// the tracking correction must follow them too, not the reference keyframe, or the tracked
/// pose jumps by the reference's correction.
#[test]
fn a_background_correction_follows_the_landmarks_the_camera_sees() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    let reference_before = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    // Meanwhile local mapping fuses the query keyframe onto the earlier visit's landmarks.
    for feature in 0..36 {
        let landmark = map.get_keyframe(0).unwrap().map_point(feature).unwrap();
        map.link_observation(10, feature, landmark).unwrap();
    }

    let outcome = closer.on_frame(&mut map, &camera(), context);

    assert!(outcome.pgo_applied);
    let reference_after = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    let reference_moved =
        (reference_after.inverse().translation - reference_before.inverse().translation).length();
    assert!(reference_moved > 0.3, "reference moved {reference_moved} m");
    let (tracked, _) = outcome.tracking_correction.unwrap();
    let camera_moved =
        (tracked.inverse().translation - context.pose_world_to_cam.inverse().translation).length();
    assert!(camera_moved < 1e-6, "camera moved {camera_moved} m");
}

/// The planned fusion is generic over the descriptor: on a float descriptor with no orientations
/// it links the one landmark within `max_distance`, and the writeback applies it.
#[test]
fn fusion_plan_runs_on_a_scalar_descriptor_map() {
    use crate::features::{ScalePyramid, scalar::Scalar};

    let frame = |idx: usize, descriptors: Vec<Scalar>| {
        let n = descriptors.len();
        Frame {
            idx,
            features: Features {
                keypoints_xy: vec![[320.0, 240.0]; n],
                orientations: None,
                descriptors,
                octaves: vec![0; n],
            },
            pose_world_to_cam: Pose3d::IDENTITY,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            keypoint_colors: vec![[0; 3]; n],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: Vec::new(),
            keypoints_raw: Vec::new(),
            rig: Default::default(),
        }
    };
    let mut map = Map::with_scale_pyramid(ScalePyramid {
        factor: 1.0,
        n_levels: 1,
    });
    map.insert_keyframe(Keyframe::from_frame(frame(
        10,
        vec![Scalar(0.9), Scalar(0.1), Scalar(9.0)],
    )))
    .unwrap();
    map.insert_keyframe(Keyframe::from_frame(frame(20, vec![Scalar(0.0)])))
        .unwrap();
    let landmarks: Vec<usize> = (0..3)
        .map(|feature_idx| {
            map.insert_landmark(LandmarkSeed {
                position: Vec3F64::new(0.0, 0.0, 5.0),
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 10,
                    feature_idx,
                },
            })
            .unwrap()
        })
        .collect();
    let config = LoopFusionConfig {
        min_covisibility_weight: 15,
        max_neighbors_per_side: 5,
        search_radius_px: 7.0,
        max_distance: 0.5,
        max_reprojection_error_px: 3.0,
    };
    let edge = VerifiedLoopEdge {
        candidate_to_query: Pose3d::IDENTITY,
        ..verified_edge(20, 10, 40, 0.875, 1.0, 8)
    };
    let unmoved = PgoResult {
        keyframe_indices: vec![10, 20],
        original_poses: vec![Pose3d::IDENTITY; 2],
        optimized_poses: vec![Pose3d::IDENTITY; 2],
        iterations: 1,
        usable: true,
        unusable_reason: None,
        capped: false,
    };

    let ops = FusionSnapshot::capture(&map, &camera(), &[edge], &config).plan(&unmoved);
    let applied = apply_fusion(&mut map, &camera(), &ops, &config);

    assert_eq!(
        ops,
        vec![FusionOp::Link {
            keyframe: 20,
            feature: 0,
            landmark: landmarks[1],
        }]
    );
    assert_eq!((applied.linked, applied.stale), (1, 0));
    assert_eq!(
        map.get_keyframe(20).unwrap().map_point(0),
        Some(landmarks[1])
    );
}

/// A background solve that finishes while tracking has no reference keyframe is not lost: its
/// loops go back to the queue, wait for a reference keyframe, and are solved and applied then.
#[test]
fn a_writeback_without_a_reference_keyframe_is_requeued_and_applied() {
    let (expected_map, _) = synchronous_closure();
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    let between_keyframes = LoopClosingContext {
        current_keyframe_idx: None,
        ..context
    };

    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let waiting = closer.on_frame(&mut map, &camera(), between_keyframes);
    assert!(waiting.events.is_empty(), "{:?}", waiting.events);
    assert!(!waiting.pgo_applied);
    assert_eq!(closer.queued_for_test(), 1);
    assert!(
        closer
            .on_frame(&mut map, &camera(), between_keyframes)
            .events
            .is_empty()
    );
    let (frames, outcome) = frames_until_reported(&mut closer, &mut map, context, 3);

    assert_eq!(frames, 2);
    assert!(matches!(
        outcome.events.as_slice(),
        [LoopClosureEvent::Accepted { applied: true, .. }]
    ));
    assert_eq!(
        map.state_fingerprint_for_test(),
        expected_map.state_fingerprint_for_test()
    );
}

/// A loop accepted in the last frames of a run is written back by `finish`, with no further frame
/// boundary, onto the map the synchronous closure leaves.
#[test]
fn finish_writes_back_a_solve_with_no_further_frame() {
    let (expected_map, expected_tracking) = synchronous_closure();
    for solver in [LoopSolver::replay(3), LoopSolver::asynchronous().unwrap()] {
        let (closer, mut map) = closing_fixture(background_config(), false);
        let mut closer = closer.with_solver(solver);
        let context = closing_context(&map);
        let drifted = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;

        assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
        assert!(closer.solve_in_flight());
        assert_eq!(
            map.get_keyframe(10).unwrap().frame.pose_world_to_cam,
            drifted
        );
        let outcome = closer.finish(&mut map, &camera(), context);

        assert!(!closer.solve_in_flight());
        assert!(matches!(
            outcome.events.as_slice(),
            [LoopClosureEvent::Accepted { applied: true, .. }]
        ));
        assert_eq!(outcome.tracking_correction, Some(expected_tracking));
        assert_eq!(
            map.state_fingerprint_for_test(),
            expected_map.state_fingerprint_for_test()
        );
    }
}

/// Loops still waiting for a reference keyframe when the run ends are reported unapplied, once.
#[test]
fn finish_reports_loops_left_without_a_reference_keyframe() {
    let (closer, mut map) = closing_fixture(background_config(), false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    let between_keyframes = LoopClosingContext {
        current_keyframe_idx: None,
        ..context
    };

    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let outcome = closer.finish(&mut map, &camera(), between_keyframes);

    assert!(matches!(outcome.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("no reference keyframe")));
    assert_eq!(closer.queued_for_test(), 0);
    assert!(!outcome.pgo_applied);
}

/// A closer with the fixture's vocabulary, the drifting lap as its map, and a context whose
/// reference keyframe is `reference`.
fn lap_closer(reference: usize) -> (LoopCloser, Map, LoopClosingContext) {
    let (closer, _) = closing_fixture(closing_config(), false);
    let (map, _) = drifting_lap_map(Vec3F64::new(0.0, -1.0, 0.0));
    let context = LoopClosingContext {
        pose_world_to_cam: map.get_keyframe(reference).unwrap().frame.pose_world_to_cam,
        current_keyframe_idx: Some(reference),
        ..closing_context(&map)
    };
    (closer, map, context)
}

/// A loop that puts `query_kf_idx` 0.2 m from where the map has it, as drift would.
fn lap_loop(candidate_kf_idx: usize, query_kf_idx: usize, map: &Map) -> VerifiedLoopEdge {
    let pose = |kf: usize| map.get_keyframe(kf).unwrap().frame.pose_world_to_cam;
    let drift = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.2, 0.0, 0.0));
    VerifiedLoopEdge {
        candidate_to_query: drift.compose(&Pose3d::between(
            &pose(candidate_kf_idx),
            &pose(query_kf_idx),
        )),
        ..verified_edge(query_kf_idx, candidate_kf_idx, 40, 0.875, 1.0, 8)
    }
}

fn applied_alone(events: &[LoopClosureEvent]) -> bool {
    matches!(events, [LoopClosureEvent::Accepted { applied: true, .. }])
}

/// A loop whose keyframe left the map is dropped before the next solve, so it cannot make every
/// later solve fail with `MissingLoopKeyframe`.
#[test]
fn a_removed_loop_keyframe_does_not_block_later_loops() {
    let (mut closer, mut map, context) = lap_closer(23);
    let first = lap_loop(1, 23, &map);
    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), first, context);
    assert!(applied_alone(&outcome.events), "{:?}", outcome.events);
    map.remove_keyframe(1).unwrap();

    let context = LoopClosingContext {
        pose_world_to_cam: map.get_keyframe(22).unwrap().frame.pose_world_to_cam,
        current_keyframe_idx: Some(22),
        ..context
    };
    let second = lap_loop(2, 22, &map);
    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), second, context);

    assert!(applied_alone(&outcome.events), "{:?}", outcome.events);
    assert_eq!(closer.verified_loop_count(), 1);
}

/// While lost, the last tracked pose moves with the keyframe it was tracked against (here 20),
/// not the reference (23): the closer reports that keyframe's correction as written to the map,
/// inline and through the background writeback.
#[test]
fn the_closer_reports_the_loss_anchor_correction() {
    for background in [false, true] {
        let (closer, _) = closing_fixture(background_config(), false);
        let mut closer = if background {
            closer.with_solver(LoopSolver::replay(1))
        } else {
            closer
        };
        let (mut map, _) = drifting_lap_map(Vec3F64::new(0.0, -1.0, 0.0));
        let pose = |map: &Map, kf: usize| map.get_keyframe(kf).unwrap().frame.pose_world_to_cam;
        let context = LoopClosingContext {
            pose_world_to_cam: pose(&map, 23),
            current_keyframe_idx: Some(23),
            loss_anchor_kf: Some(20),
            ..closing_context(&map)
        };
        let anchor_before = pose(&map, 20);
        let edge = lap_loop(1, 23, &map);
        let mut outcome = closer.handle_accepted_for_test(&mut map, &camera(), edge, context);
        if background {
            outcome = closer.on_frame(&mut map, &camera(), context);
        }
        assert!(outcome.pgo_applied, "background {background}");
        let anchor_after = pose(&map, 20);
        assert_ne!(anchor_before, anchor_after);
        assert_eq!(
            outcome.loss_anchor_corrections,
            vec![(anchor_before, anchor_after)],
            "background {background}"
        );
    }
}

/// After a map reset every earlier loop names keyframes the new map never held; a loop in the
/// new map still closes.
#[test]
fn a_map_reset_does_not_block_later_loops() {
    let (mut closer, mut map, context) = lap_closer(23);
    let first = lap_loop(1, 23, &map);
    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), first, context);
    assert!(applied_alone(&outcome.events), "{:?}", outcome.events);

    let (lap, _) = drifting_lap_map(Vec3F64::new(0.0, -1.0, 0.0));
    map.clear_active();
    for keyframe in lap.keyframes() {
        let pose = keyframe.frame.pose_world_to_cam;
        map.insert_keyframe(Keyframe::from_frame(frame(
            100 + keyframe.frame.idx,
            pose,
            &[],
            Vec::new(),
        )))
        .unwrap();
    }
    let context = LoopClosingContext {
        pose_world_to_cam: map.get_keyframe(122).unwrap().frame.pose_world_to_cam,
        current_keyframe_idx: Some(122),
        ..context
    };
    let second = lap_loop(100, 122, &map);
    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), second, context);

    assert!(applied_alone(&outcome.events), "{:?}", outcome.events);
    assert_eq!(closer.verified_loop_count(), 1);
}

/// Under `ScalarWeights`, a solve stopped at the iteration cap with its cost and its new loop's
/// residual both fallen is written back, inline and through the replayed background path, and
/// says it was capped.
#[test]
fn a_capped_solve_that_improved_is_applied() {
    let mut config = background_config();
    config.optimizer.max_iterations = 1;

    let (mut closer, mut map) = closing_fixture(config.clone(), false);
    let context = closing_context(&map);
    let inline = closer.on_keyframe(&mut map, &camera(), 10, context);
    assert!(applied_alone(&inline.events), "{:?}", inline.events);
    assert!(inline.pgo_capped);

    let (closer, mut map) = closing_fixture(config, false);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    assert!(closer.on_keyframe(&mut map, &camera(), 10, context).queued);
    let background = closer.on_frame(&mut map, &camera(), context);
    assert!(applied_alone(&background.events), "{:?}", background.events);
    assert!(background.pgo_applied && background.pgo_capped);
}

/// The cap counts only for a capped solve that improved: one whose cost or loop residual did not
/// fall, or one that stopped short of the cap, stays unusable.
#[test]
fn capped_solves_are_usable_only_when_improved() {
    let reason = |(converged, iterations), cost, residual| {
        pose_graph::unusable_reason(converged, iterations, 30, cost, residual, None)
    };
    let capped = (false, 30);
    let (fell, residual_fell) = ((8.9e-2, 1.6e-3), (0.30, 0.01));

    assert_eq!(reason(capped, fell, residual_fell), None);
    let diverged = reason(capped, (1.6e-3, 8.9e-2), (0.01, 0.30)).unwrap();
    assert!(diverged.contains("not converged"), "{diverged}");
    assert!(diverged.contains("cost did not fall"), "{diverged}");
    assert!(reason(capped, fell, (0.30, 0.30)).is_some_and(|r| r.contains("not converged")));
    assert!(
        reason((false, 12), fell, residual_fell)
            .is_some_and(|r| r.contains("not converged after 12 iterations"))
    );
    assert_eq!(reason((true, 6), fell, residual_fell), None);
}

/// A queued loop waits for inertial initialization, as a new loop does: after a loss reset the
/// closer holds loops accepted before it until the new map is initialized again.
#[test]
fn a_queued_loop_waits_for_inertial_initialization() {
    let config = background_config();
    let (closer, mut map) = closing_fixture(config.clone(), true);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let uninitialized = closing_context(&map);
    let edge = verify_loop_candidate(&map, &camera(), 10, 0, &config.verification).unwrap();

    let queued = closer.handle_accepted_for_test(&mut map, &camera(), edge, uninitialized);
    assert!(queued.queued);
    assert!(!closer.solve_in_flight());
    let waiting = closer.on_frame(&mut map, &camera(), uninitialized);
    assert!(waiting.events.is_empty(), "{:?}", waiting.events);
    assert!(!closer.solve_in_flight());
    assert_eq!(closer.queued_for_test(), 1);

    let initialized = LoopClosingContext {
        imu_initialized: true,
        gravity_world: Vec3F64::new(0.0, -9.81, 0.0),
        ..uninitialized
    };
    closer.on_frame(&mut map, &camera(), initialized);
    assert!(closer.solve_in_flight());
    assert_eq!(closer.queued_for_test(), 0);
}

/// Loops still waiting for inertial initialization when the run ends are reported unapplied,
/// with that reason.
#[test]
fn finish_reports_loops_left_without_inertial_initialization() {
    let config = background_config();
    let (closer, mut map) = closing_fixture(config.clone(), true);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let context = closing_context(&map);
    let edge = verify_loop_candidate(&map, &camera(), 10, 0, &config.verification).unwrap();
    closer.handle_accepted_for_test(&mut map, &camera(), edge, context);

    let outcome = closer.finish(&mut map, &camera(), context);

    assert!(matches!(outcome.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("inertial initialization pending")));
    assert!(!outcome.pgo_applied);
}

/// A queued loop whose keyframe leaves the map before its solve is reported unapplied, not
/// carried through a solve that no longer holds its edge.
#[test]
fn a_queued_loop_whose_keyframe_departed_is_reported_unapplied() {
    let (closer, mut map, context) = lap_closer(23);
    let mut closer = closer.with_solver(LoopSolver::replay(1));
    let first = lap_loop(1, 23, &map);
    assert!(
        closer
            .handle_accepted_for_test(&mut map, &camera(), first, context)
            .queued
    );
    let applied = closer.on_frame(&mut map, &camera(), context);
    assert!(applied_alone(&applied.events), "{:?}", applied.events);

    let between_keyframes = LoopClosingContext {
        current_keyframe_idx: None,
        ..context
    };
    let second = lap_loop(2, 22, &map);
    closer.handle_accepted_for_test(&mut map, &camera(), second, between_keyframes);
    assert_eq!(closer.queued_for_test(), 1);
    map.remove_keyframe(2).unwrap();
    let mut events = closer.on_frame(&mut map, &camera(), context).events;
    events.extend(closer.on_frame(&mut map, &camera(), context).events);

    assert!(
        matches!(events.as_slice(), [
        LoopClosureEvent::PgoFailed { candidate_kf_idx: 2, reason, .. },
        LoopClosureEvent::Accepted { applied: false, edge }
    ] if reason.contains("left the map") && edge.candidate_kf_idx == 2),
        "{events:?}"
    );
    assert!(!closer.solve_in_flight());
    assert_eq!(closer.queued_for_test(), 0);
}

/// Under the default `ScalarWeights`, a solve capped after one iteration is refused when its new
/// loop's residual grew: the second loop agrees with the corrected map, and the solve trades it
/// for the first loop's remaining residual.
#[test]
fn a_capped_scalar_weight_solve_that_did_not_improve_is_refused() {
    let mut config = closing_config();
    config.optimizer.max_iterations = 1;
    assert_eq!(
        config.graph.information,
        LoopGraphInformation::ScalarWeights
    );
    let (mut closer, _) = closing_fixture(config, false);
    let (mut map, _) = drifting_lap_map(Vec3F64::new(0.0, -1.0, 0.0));
    let pose = |map: &Map, kf: usize| map.get_keyframe(kf).unwrap().frame.pose_world_to_cam;
    let context = LoopClosingContext {
        pose_world_to_cam: pose(&map, 23),
        current_keyframe_idx: Some(23),
        ..closing_context(&map)
    };
    let first = lap_loop(1, 23, &map);
    let applied = closer.handle_accepted_for_test(&mut map, &camera(), first, context);
    assert!(applied_alone(&applied.events), "{:?}", applied.events);
    assert!(applied.pgo_capped);

    let context = LoopClosingContext {
        pose_world_to_cam: pose(&map, 22),
        current_keyframe_idx: Some(22),
        ..context
    };
    let agreeing = VerifiedLoopEdge {
        candidate_to_query: Pose3d::between(&pose(&map, 2), &pose(&map, 22)),
        ..verified_edge(22, 2, 40, 0.875, 1.0, 8)
    };
    let refused = closer.handle_accepted_for_test(&mut map, &camera(), agreeing, context);

    assert!(
        matches!(refused.events.as_slice(), [
        LoopClosureEvent::PgoFailed { reason, .. },
        LoopClosureEvent::Accepted { applied: false, .. }
    ] if reason.contains("not converged after 1 iterations")
        && reason.contains("loop residual grew")),
        "{:?}",
        refused.events
    );
    assert!(!refused.pgo_applied && !refused.pgo_capped);
}

/// An accepted loop exempts its region from temporal consistency only while both its keyframes
/// are in the map, as the next solve, which drops a departed loop, sees it.
#[test]
fn a_loop_whose_query_keyframe_departed_no_longer_exempts_its_region() {
    let (mut closer, mut map, context) = lap_closer(23);
    let first = lap_loop(1, 23, &map);
    let outcome = closer.handle_accepted_for_test(&mut map, &camera(), first, context);
    assert!(applied_alone(&outcome.events), "{:?}", outcome.events);
    assert!(closer.region_has_loop_for_test(&map, 1));

    map.remove_keyframe(23).unwrap();

    assert!(!closer.region_has_loop_for_test(&map, 1));
}

/// Writeback holds a planned match to the search radius as well as the reprojection limit, as
/// synchronous fusion does: with a 1 px radius, a keyframe that moved by about 2 px since the plan
/// takes no fusion, though every match is still within the 3 px reprojection limit.
#[test]
fn fusion_writeback_holds_matches_to_the_search_radius() {
    let (map, ops, config) = planned_fusion();
    let mut moved = map.clone();
    let mut pose = moved.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    // About 2 px at the landmarks' 4-4.4 m depth and fx = 400.
    pose.translation.x += 0.021;
    moved.set_keyframe_pose_for_test(10, pose);
    let tight = LoopFusionConfig {
        search_radius_px: 1.0,
        ..config.clone()
    };

    let loose = apply_fusion(&mut moved.clone(), &camera(), &ops, &config);
    let held = apply_fusion(&mut moved, &camera(), &ops, &tight);

    assert_eq!(loose.stale, 0, "{loose:?}");
    assert_eq!(held.stale, ops.len(), "{held:?}");
}

/// A landmark whose representative descriptor local mapping re-selected since the plan, now far
/// from the planned feature, is neither linked nor merged.
#[test]
fn fusion_writeback_rechecks_the_live_descriptor() {
    let (mut map, ops, config) = planned_fusion();
    for op in &ops {
        let landmark = match *op {
            FusionOp::Link { landmark, .. } => landmark,
            FusionOp::Merge { source, .. } => source,
        };
        let mut far = map.map_points()[landmark].descriptor.0;
        far.iter_mut().for_each(|byte| *byte = !*byte);
        map.set_landmark_descriptor_for_test(landmark, RBrief(far));
    }

    let applied = apply_fusion(&mut map, &camera(), &ops, &config);

    assert_eq!((applied.linked, applied.merged), (0, 0));
    assert_eq!(applied.stale, ops.len());
}

/// Keyframes 0-14 one metre apart on the x axis, world-to-camera.
fn keyframes_on_a_line() -> Vec<(usize, Pose3d)> {
    (0..15)
        .map(|kf| {
            (
                kf,
                Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-(kf as f64), 0.0, 0.0)),
            )
        })
        .collect()
}

/// Loop sigmas of the graphs below, (m, rad).
const LOOP_SIGMAS: (f64, f64) = (0.05, 0.01);

/// The graph `solve_in_graph` builds from `keyframes` and `gaps`, before any loop.
fn graph_of(keyframes: &[(usize, Pose3d)], gaps: &HashMap<usize, KeyframeGap>) -> PoseGraph {
    let information = machine_hall_drift();
    let mut graph = PoseGraph::new(snapshot_graph_config(
        &PgoConfig::default(),
        information,
        None,
    ));
    for &(idx, pose) in keyframes {
        match gaps.get(&idx) {
            Some(gap) => {
                let link = gap_link(&graph, gap, &pose, LOOP_SIGMAS);
                graph.add_linked_keyframe(idx, pose, link)
            }
            None => graph.add_keyframe(idx, pose),
        }
        .unwrap();
    }
    graph
}

/// The edge into keyframe `kf` of the graph `solve_in_graph` builds from `keyframes` and `gaps`.
fn edge_into(keyframes: &[(usize, Pose3d)], gaps: &HashMap<usize, KeyframeGap>, kf: usize) -> Edge {
    let graph = graph_of(keyframes, gaps);
    let to = graph.node_of_keyframe(kf).unwrap();
    *graph.edges().find(|edge| edge.to == to).unwrap()
}

/// A re-seed carried across a loss keeps its odometry edge at the gap's sigmas, never below the
/// drift ones. Before, the edge had the drift sigmas of an ordinary keyframe step.
#[test]
fn a_reseeded_keyframe_edge_takes_the_gap_sigmas() {
    let keyframes = keyframes_on_a_line();
    let drift = edge_into(&keyframes, &HashMap::new(), 10);
    let gaps = HashMap::from([(
        10,
        KeyframeGap::Reseeded {
            sigma_m: 2.0,
            sigma_rad: 0.0,
        },
    )]);
    let edge = edge_into(&keyframes, &gaps, 10);
    assert_eq!(edge.kind, EdgeKind::Odometry);
    assert_eq!(edge.measurement, drift.measurement);
    assert!(drift.sigma_m < 2.0);
    assert_eq!((edge.sigma_m, edge.sigma_rad), (2.0, drift.sigma_rad));
    assert_eq!(
        edge_into(&keyframes, &gaps, 11),
        edge_into(&keyframes, &HashMap::new(), 11),
        "only the gap's own edge changes"
    );
}

/// The gaps follow the map: a gap whose keyframe left it moves to the next live keyframe, whose
/// edge now spans it, keeping the larger of each sigma; past the last keyframe it is dropped.
#[test]
fn a_gap_of_a_removed_keyframe_moves_to_the_next_live_one() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    for kf in [11, 12] {
        map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
            .unwrap();
    }
    let gap = |sigma_m, sigma_rad| KeyframeGap::Reseeded { sigma_m, sigma_rad };
    closer.note_keyframe_gap(10, gap(1.0, 0.1));
    closer.note_keyframe_gap(11, gap(0.5, 0.3));
    closer.note_keyframe_gap(9_999, gap(1.0, 0.1));
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(10, gap(1.0, 0.1)), (11, gap(0.5, 0.3))])
    );

    map.remove_keyframe(10).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(11, gap(1.0, 0.3))])
    );

    map.remove_keyframe(11).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(12, gap(1.0, 0.3))])
    );

    map.remove_keyframe(12).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert!(closer.gaps_for_test().is_empty());
}

#[test]
fn two_reseeded_gaps_merge_as_before() {
    let gap = |sigma_m, sigma_rad| KeyframeGap::Reseeded { sigma_m, sigma_rad };
    // The values the former `widest` gave, in either order.
    assert_eq!(gap(1.0, 0.1).followed_by(gap(0.5, 0.3)), gap(1.0, 0.3));
    assert_eq!(gap(0.5, 0.3).followed_by(gap(1.0, 0.1)), gap(1.0, 0.3));
    let relocalized = |sigma_m, sigma_rad| KeyframeGap::Relocalized {
        found_kf: 3,
        sigma_m,
        sigma_rad,
    };
    // Neither input's uncertainty is lost: a later relocalization keeps its found keyframe, and
    // a later re-seed's pose is as uncertain as the re-seed.
    assert_eq!(
        gap(40.0, 0.1).followed_by(relocalized(30.0, 0.2)),
        relocalized(40.0, 0.2)
    );
    assert_eq!(
        relocalized(30.0, 0.1).followed_by(gap(1.0, 0.3)),
        gap(30.0, 0.3)
    );
}

/// A relocalized gap against `found_kf` after a 30 m jump.
fn relocalized_to(found_kf: usize) -> KeyframeGap {
    KeyframeGap::Relocalized {
        found_kf,
        sigma_m: 30.0,
        sigma_rad: 0.1,
    }
}

/// Keyframes 0-9 one metre apart, 10-14 a given-up segment drifted 10 m on, then 15 and 16 back
/// near keyframe 3. World-to-camera, camera centres on the x axis.
fn jumped_keyframes() -> Vec<(usize, Pose3d)> {
    let centred = |x: f64| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-x, 0.0, 0.0));
    (0..10)
        .map(|kf| (kf, kf as f64))
        .chain((10..15).map(|kf| (kf, 10.0 + kf as f64)))
        .chain([(15, 3.2), (16, 4.2)])
        .map(|(kf, x)| (kf, centred(x)))
        .collect()
}

/// A lost relocalization into an older segment joins the next keyframe to the keyframe it
/// relocalized against by a loop edge at the loop sigmas, and no odometry edge spans the jump.
/// The base gave that step an odometry edge that measured the accumulated drift as motion.
#[test]
fn a_lost_relocalization_joins_by_a_loop_edge_not_odometry() {
    let keyframes = jumped_keyframes();
    let gaps = HashMap::from([(15, relocalized_to(3))]);
    let graph = graph_of(&keyframes, &gaps);
    let node = |kf| graph.node_of_keyframe(kf).unwrap();
    let into_15: Vec<_> = graph.edges().filter(|edge| edge.to == node(15)).collect();
    assert_eq!(into_15.len(), 1, "{into_15:?}");
    let edge = into_15[0];
    assert_eq!((edge.from, edge.kind), (node(3), EdgeKind::Loop));
    let expected = Pose3d::between(&keyframes[3].1, &keyframes[15].1);
    assert!((edge.measurement.translation - expected.translation).length() < 1e-12);
    assert_eq!((edge.sigma_m, edge.sigma_rad), LOOP_SIGMAS);
    assert!(
        graph.edges().any(|edge| edge.from == node(15)
            && edge.to == node(16)
            && edge.kind == EdgeKind::Odometry),
        "tracking after the jump chains from the relocalized keyframe"
    );
}

/// How far a loop that puts the given-up segment of [`jumped_keyframes`] back by 10 m moves the
/// centre of keyframe 15 relative to keyframe 3, and keyframe 12, with `gaps` (m).
fn moved_by_a_loop_on_the_given_up_segment(gaps: &HashMap<usize, KeyframeGap>) -> (f64, f64) {
    let keyframes = jumped_keyframes();
    let centred = |x: f64| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-x, 0.0, 0.0));
    let information = LoopGraphInformation::Drift {
        odometry: OdometryRandomWalk {
            translation_m2_per_m: 0.0145,
            rotation_rad2_per_m: 2.7e-6,
            floor_m: 0.001,
            floor_rad: 1e-4,
        },
        loop_sigma_m: 0.05,
        loop_sigma_rad: 1.0_f64.to_radians(),
        loop_cauchy_scale: 3.0,
    };
    let mut lap = verified_edge(12, 5, 40, 0.8, 1.0, 10);
    lap.candidate_to_query = Pose3d::between(&keyframes[5].1, &centred(12.0));
    let result = solve_in_graph(
        &keyframes,
        gaps,
        &[lap],
        &PgoConfig::default(),
        LoopGraphSettings { information },
        None,
    )
    .unwrap();
    let centre = |poses: &[Pose3d], kf: usize| {
        let at = result
            .keyframe_indices
            .iter()
            .position(|&idx| idx == kf)
            .unwrap();
        poses[at].camera_centre()
    };
    let relative = |poses: &[Pose3d]| centre(poses, 15) - centre(poses, 3);
    let moved_15 = (relative(&result.optimized_poses) - relative(&result.original_poses)).length();
    let moved_12 =
        (centre(&result.optimized_poses, 12) - centre(&result.original_poses, 12)).length();
    (moved_15, moved_12)
}

/// The jump link keeps a loop on the given-up segment from dragging the keyframes relocalized
/// into the older one: under 3 loop sigmas (0.15 m), against more than 1 m with the odometry
/// edge across the jump.
#[test]
fn a_loop_on_the_given_up_segment_leaves_the_relocalized_keyframes() {
    let reseeded = KeyframeGap::Reseeded {
        sigma_m: 20.0,
        sigma_rad: 0.1,
    };
    let odometry = HashMap::from([(10, reseeded)]);
    let jump = HashMap::from([(10, reseeded), (15, relocalized_to(3))]);
    let (odometry_15, odometry_12) = moved_by_a_loop_on_the_given_up_segment(&odometry);
    let (jump_15, jump_12) = moved_by_a_loop_on_the_given_up_segment(&jump);
    println!(
        "keyframe 15 relative to 3 moved {jump_15:.4} m with the jump link, \
         {odometry_15:.4} m with odometry; keyframe 12 moved {jump_12:.3} m / {odometry_12:.3} m"
    );
    assert!(
        jump_12 > 5.0 && odometry_12 > 5.0,
        "the loop moves the segment"
    );
    assert!(jump_15 < 0.15, "{jump_15}");
    assert!(odometry_15 > 1.0, "{odometry_15}");
}

/// A relocalized gap's measurement is rebuilt from map poses at each solve, so when its found
/// keyframe leaves the map it points at the nearest live keyframe of the found keyframe's own
/// chain, newer first; with none it becomes a re-seed at the jump's sigmas.
#[test]
fn a_relocalized_gap_follows_its_found_keyframe_out_of_the_map() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    for kf in [11, 12, 13] {
        map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
            .unwrap();
    }
    let relocalized = relocalized_to;
    closer.note_keyframe_gap(13, relocalized(11));
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(13, relocalized(11))])
    );

    map.remove_keyframe(11).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(13, relocalized(12))]),
        "newer first"
    );

    closer.note_keyframe_gap(13, relocalized(1));
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(13, relocalized(10))])
    );

    let degraded = KeyframeGap::Reseeded {
        sigma_m: 30.0,
        sigma_rad: 0.1,
    };
    closer.note_keyframe_gap(12, relocalized(5));
    closer.note_keyframe_gap(13, relocalized(12));
    map.remove_keyframe(12).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(13, degraded)]),
        "the departed gap moves to 13, where the newer relocalization wins; keyframe 12's own \
         chain ended at 13"
    );

    closer.note_keyframe_gap(10, relocalized(0));
    closer.note_keyframe_gap(13, relocalized(0));
    map.remove_keyframe(0).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(10, degraded), (13, degraded)]),
        "keyframe 0's chain ended at 10, and nothing of it is left"
    );
}

/// A relocalized gap whose found keyframe has no node makes an odometry edge from the keyframe
/// before at no less than the jump's sigmas: at walk sigmas it would hold the jump rigid.
#[test]
fn a_relocalized_gap_without_its_found_keyframe_bridges_at_the_jump_sigmas() {
    let keyframes = jumped_keyframes();
    let gaps = HashMap::from([(15, relocalized_to(99))]);
    let graph = graph_of(&keyframes, &gaps);
    let into_15 = graph.node_of_keyframe(15).unwrap();
    let spanning: Vec<_> = graph.edges().filter(|edge| edge.to == into_15).collect();
    assert_eq!(spanning.len(), 1, "{spanning:?}");
    assert_eq!(spanning[0].kind, EdgeKind::Odometry);
    assert!(
        spanning[0].sigma_m >= 30.0 && spanning[0].sigma_rad >= 0.1,
        "{:?}",
        spanning[0]
    );
}

/// Two culled relocalized keyframes move their gaps to the same live keyframe, and the newer
/// relocalization measured the pose after both, whichever order the gaps were noted or are
/// iterated in. A `HashMap` iterates in a random order per instance, so each order is built
/// afresh several times.
#[test]
fn two_departed_relocalized_gaps_keep_the_newer_one() {
    let relocalized = relocalized_to;
    for newer_first in [false, true] {
        for _ in 0..16 {
            let (mut closer, mut map) = closing_fixture(closing_config(), false);
            let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
            for kf in [11, 12, 13] {
                map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
                    .unwrap();
            }
            let noted = [(11, relocalized(0)), (12, relocalized(10))];
            let order: Vec<_> = if newer_first {
                noted.iter().rev().collect()
            } else {
                noted.iter().collect()
            };
            for &(kf, gap) in order {
                closer.note_keyframe_gap(kf, gap);
            }
            map.remove_keyframe(11).unwrap();
            map.remove_keyframe(12).unwrap();
            closer.forget_departed_loops_for_test(&map);
            assert_eq!(
                closer.gaps_for_test(),
                &HashMap::from([(13, relocalized(10))]),
                "noted newer first: {newer_first}"
            );
        }
    }
}

/// A departed found keyframe is re-pointed only within its own odometry chain, which runs from
/// the gap key at or below it to just before the next one. Keyframe 11 starts a segment (a
/// re-seed's gap) and keyframe 14 relocalized against 12; with 11 and 12 culled the link must
/// stay in that segment, never on keyframe 10 of the earlier one, and with the whole segment
/// culled it becomes a re-seed at the jump's sigmas.
#[test]
fn a_relocalized_gap_stays_in_its_found_keyframes_segment() {
    let reseed = KeyframeGap::Reseeded {
        sigma_m: 2.0,
        sigma_rad: 0.05,
    };
    let degraded = KeyframeGap::Reseeded {
        sigma_m: 30.0,
        sigma_rad: 0.1,
    };
    for (culled, expected) in [
        (&[11, 12][..], relocalized_to(13)),
        (&[11, 12, 13][..], degraded),
    ] {
        let (mut closer, mut map) = closing_fixture(closing_config(), false);
        let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
        for kf in [11, 12, 13, 14] {
            map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
                .unwrap();
        }
        closer.note_keyframe_gap(11, reseed);
        closer.note_keyframe_gap(14, relocalized_to(12));
        for &kf in culled {
            map.remove_keyframe(kf).unwrap();
        }
        closer.forget_departed_loops_for_test(&map);
        assert_eq!(
            closer.gaps_for_test().get(&14),
            Some(&expected),
            "culled {culled:?}: {:?}",
            closer.gaps_for_test()
        );
    }
}

/// An earlier wider gap merged into a later relocalization keeps its sigmas when that
/// relocalization's chain is culled and the gap degrades: keyframe 11 relocalized after a 40 m
/// jump, 13 after a 0.5 m one against 12, and 11 and 12 leave the map.
#[test]
fn a_degraded_merge_keeps_the_earlier_wider_jump() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    for kf in [11, 12, 13] {
        map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
            .unwrap();
    }
    let relocalized = |found_kf, sigma_m, sigma_rad| KeyframeGap::Relocalized {
        found_kf,
        sigma_m,
        sigma_rad,
    };
    closer.note_keyframe_gap(11, relocalized(10, 40.0, 0.4));
    closer.note_keyframe_gap(13, relocalized(12, 0.5, 0.01));
    map.remove_keyframe(11).unwrap();
    map.remove_keyframe(12).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(
            13,
            KeyframeGap::Reseeded {
                sigma_m: 40.0,
                sigma_rad: 0.4
            }
        )])
    );
}

/// A culled relocalized keyframe followed by a culled re-seed: the next live keyframe's pose is
/// as uncertain as the re-seed, so it takes an edge from the keyframe before at the wider of
/// each sigma, not a loop edge to the old found keyframe.
#[test]
fn a_relocalization_then_a_reseed_both_culled_keep_the_reseed() {
    let (mut closer, mut map) = closing_fixture(closing_config(), false);
    let pose = map.get_keyframe(10).unwrap().frame.pose_world_to_cam;
    for kf in [11, 12, 13] {
        map.insert_keyframe(Keyframe::from_frame(frame(kf, pose, &[], Vec::new())))
            .unwrap();
    }
    closer.note_keyframe_gap(
        11,
        KeyframeGap::Relocalized {
            found_kf: 0,
            sigma_m: 5.0,
            sigma_rad: 0.3,
        },
    );
    closer.note_keyframe_gap(
        12,
        KeyframeGap::Reseeded {
            sigma_m: 20.0,
            sigma_rad: 0.2,
        },
    );
    map.remove_keyframe(11).unwrap();
    map.remove_keyframe(12).unwrap();
    closer.forget_departed_loops_for_test(&map);
    assert_eq!(
        closer.gaps_for_test(),
        &HashMap::from([(
            13,
            KeyframeGap::Reseeded {
                sigma_m: 20.0,
                sigma_rad: 0.3
            }
        )])
    );
}

fn revisit_loop_fixture(
    min_consistent_edges: usize,
) -> (LoopCloser, Map, Pose3d, Vec<[f32; 2]>, Vec<[u8; 32]>) {
    let (mut map, query_pose) = synthetic_loop_map();
    let query_frame = map.get_keyframe(10).unwrap().frame.clone();
    let query_pixels = query_frame.features.keypoints_xy;
    let query_descriptors: Vec<[u8; 32]> = query_frame
        .features
        .descriptors
        .iter()
        .map(|d| d.0)
        .collect();
    map.remove_keyframe(10).unwrap();

    for (idx, x) in [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0]
        .into_iter()
        .enumerate()
    {
        let pose = Pose3d::new(Mat3F64::IDENTITY, -Vec3F64::new(x, 0.0, 0.0));
        map.insert_keyframe(Keyframe::from_frame(frame(idx + 1, pose, &[], Vec::new())))
            .unwrap();
    }

    let local_descriptors: Vec<[u8; 32]> = (100..140).map(descriptor).collect();
    let local_pixels = vec![[320.0_f32, 240.0_f32]; local_descriptors.len()];
    let kf9_pose = Pose3d::new(Mat3F64::IDENTITY, -Vec3F64::new(1.0, 0.0, 0.0));
    map.insert_keyframe(Keyframe::from_frame(frame(
        9,
        kf9_pose,
        &local_pixels,
        local_descriptors.clone(),
    )))
    .unwrap();
    for feature_idx in 0..16 {
        map.insert_landmark(LandmarkSeed {
            position: Vec3F64::new(1.0, 0.0, 4.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 9,
                feature_idx,
            },
        })
        .unwrap();
    }

    let training: Vec<_> = map
        .get_keyframe(0)
        .unwrap()
        .frame
        .features
        .descriptors
        .iter()
        .chain(
            map.get_keyframe(9)
                .unwrap()
                .frame
                .features
                .descriptors
                .iter(),
        )
        .map(|d| kornia_bow::orb_slam3::pack_orb_descriptor(&d.0))
        .collect();
    let vocabulary =
        crate::loop_closure::place_recognition::Vocabulary::train(&training, 2).unwrap();

    let mut config = closing_config();
    config.episode.min_consistent_edges = min_consistent_edges;
    config.odometry_gate = LoopOdometryGate::sim_fitted();
    config.optimizer.loop_edge_weight = 100.0;
    let mut closer = LoopCloser::new(vocabulary, config, false);

    let ctx0 = context_at(&map, 0);
    assert!(
        closer
            .on_keyframe(&mut map, &camera(), 0, ctx0)
            .events
            .is_empty()
    );
    let ctx9 = context_at(&map, 9);
    assert!(
        closer
            .on_keyframe(&mut map, &camera(), 9, ctx9)
            .events
            .is_empty()
    );
    assert_eq!(closer.counters(), LoopCounters::default());

    (closer, map, query_pose, query_pixels, query_descriptors)
}

fn insert_revisit_query_keyframe(
    map: &mut Map,
    kf_idx: usize,
    pose: Pose3d,
    query_pixels: &[[f32; 2]],
    query_descriptors: &[[u8; 32]],
    matched_features: usize,
) {
    let mut points = query_pixels[..matched_features].to_vec();
    let mut descriptors = query_descriptors[..matched_features].to_vec();
    let local_base = points.len();
    points.extend(std::iter::repeat_n([320.0_f32, 240.0_f32], 16));
    descriptors.extend((100..116).map(descriptor));
    map.insert_keyframe(Keyframe::from_frame(frame(
        kf_idx,
        pose,
        &points,
        descriptors,
    )))
    .unwrap();
    for offset in 0..16 {
        map.link_observation(kf_idx, local_base + offset, 36 + offset)
            .unwrap();
    }
}

fn context_at(map: &Map, kf_idx: usize) -> LoopClosingContext {
    LoopClosingContext {
        pose_world_to_cam: map.get_keyframe(kf_idx).unwrap().frame.pose_world_to_cam,
        velocity_world: Vec3F64::ZERO,
        current_keyframe_idx: Some(kf_idx),
        loss_anchor_kf: None,
        imu_initialized: false,
        gravity_world: Vec3F64::ZERO,
    }
}

#[test]
fn loop_closer_rejects_stale_ready_representative_and_retries() {
    let (mut closer, mut map, query_pose, query_pixels, query_descriptors) =
        revisit_loop_fixture(2);

    insert_revisit_query_keyframe(
        &mut map,
        10,
        query_pose,
        &query_pixels,
        &query_descriptors,
        36,
    );
    let mut drifted_query = query_pose;
    drifted_query.translation.x += 0.5;
    map.set_keyframe_pose_for_test(10, drifted_query);

    let ctx10 = context_at(&map, 10);
    let first = closer.on_keyframe(&mut map, &camera(), 10, ctx10);
    assert!(first.events.is_empty());
    assert!(first.tracking_correction.is_none());
    assert_eq!(closer.verified_loop_count(), 0);
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 1,
            loop_episode_holds: 1,
            ..Default::default()
        }
    );

    let mut moved_candidate = map.get_keyframe(0).unwrap().frame.pose_world_to_cam;
    moved_candidate.translation.x += 2.0;
    map.set_keyframe_pose_for_test(0, moved_candidate);

    insert_revisit_query_keyframe(
        &mut map,
        11,
        drifted_query,
        &query_pixels,
        &query_descriptors,
        35,
    );
    let ctx11 = context_at(&map, 11);
    let second = closer.on_keyframe(&mut map, &camera(), 11, ctx11);
    assert!(second.events.is_empty(), "{:?}", second.events);
    assert!(second.tracking_correction.is_none());
    assert_eq!(closer.verified_loop_count(), 0);
    assert!(
        second.gate_messages.iter().any(|line| {
            line.starts_with("[loop-reject]")
                && line.contains("stage=odometry_gate")
                && line.contains("representative")
        }),
        "{:?}",
        second.gate_messages
    );
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 2,
            loop_odometry_rejects: 1,
            loop_episode_holds: 1,
            loop_episodes_ready: 0,
            ..Default::default()
        }
    );

    insert_revisit_query_keyframe(
        &mut map,
        12,
        drifted_query,
        &query_pixels,
        &query_descriptors,
        35,
    );
    let ctx12 = context_at(&map, 12);
    let third = closer.on_keyframe(&mut map, &camera(), 12, ctx12);
    assert!(third.events.is_empty(), "{:?}", third.events);
    assert_eq!(closer.verified_loop_count(), 0);
    assert_eq!(
        closer.counters(),
        LoopCounters {
            loop_candidate_keyframes: 3,
            loop_odometry_rejects: 1,
            loop_episode_holds: 2,
            loop_episodes_ready: 0,
            ..Default::default()
        }
    );

    insert_revisit_query_keyframe(
        &mut map,
        13,
        drifted_query,
        &query_pixels,
        &query_descriptors,
        35,
    );
    let ctx13 = context_at(&map, 13);
    let fourth = closer.on_keyframe(&mut map, &camera(), 13, ctx13);
    assert!(
        matches!(
            fourth.events.as_slice(),
            [LoopClosureEvent::Accepted { .. }]
        ),
        "{:?}",
        fourth.events
    );
    assert_eq!(closer.verified_loop_count(), 1);
    let counters = closer.counters();
    assert_eq!(counters.loop_candidate_keyframes, 4);
    assert_eq!(counters.loop_odometry_rejects, 1);
    assert_eq!(counters.loop_episode_holds, 2);
    assert_eq!(counters.loop_episodes_ready, 1);
    assert_eq!(
        counters.loop_events_applied + counters.loop_events_unapplied,
        1
    );
}

#[test]
fn loop_closer_current_representative_gated_once() {
    let (mut closer, mut map, query_pose, query_pixels, query_descriptors) =
        revisit_loop_fixture(1);

    insert_revisit_query_keyframe(
        &mut map,
        10,
        query_pose,
        &query_pixels,
        &query_descriptors,
        36,
    );
    let mut drifted_query = query_pose;
    drifted_query.translation.x += 0.5;
    map.set_keyframe_pose_for_test(10, drifted_query);

    let ctx10 = context_at(&map, 10);
    let outcome = closer.on_keyframe(&mut map, &camera(), 10, ctx10);
    let gate_lines: Vec<_> = outcome
        .gate_messages
        .iter()
        .filter(|line| line.starts_with("[loop-gate]"))
        .collect();
    assert_eq!(
        gate_lines.len(),
        1,
        "expected one [loop-gate] line, got {:?}",
        outcome.gate_messages
    );
    assert!(
        matches!(
            outcome.events.as_slice(),
            [LoopClosureEvent::Accepted { .. }]
        ),
        "{:?}",
        outcome.events
    );
    assert_eq!(closer.verified_loop_count(), 1);
    let counters = closer.counters();
    assert_eq!(counters.loop_candidate_keyframes, 1);
    assert_eq!(counters.loop_episodes_ready, 1);
    assert_eq!(counters.loop_odometry_rejects, 0);
    assert_eq!(
        counters.loop_events_applied + counters.loop_events_unapplied,
        1
    );
}
