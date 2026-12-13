use super::*;
use crate::mapping::map::tests::test_frame;
use crate::mapping::map::{
    ImuFactor, KeyframeBaCorrection, LandmarkSeed, MapInsertion, ObservationKey,
};
use kornia_algebra::{Mat3F64, SO3F64};
use kornia_sensors::imu::{ImuBias, ImuMeasurement, ImuNoise, PreintegratedImu};

const KF_IDS: [usize; 5] = [80, 10, 90, 30, 120];

fn camera() -> PinholeCamera {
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

/// Noncontiguous, unsorted frame IDs, a retired landmark slot, and an older
/// landmark outside the active window make index/selection mistakes observable.
fn fixture() -> Map {
    fixture_of(&KF_IDS)
}

/// [`fixture`] over keyframes `ids`, inserted in that order.
fn fixture_of(ids: &[usize]) -> Map {
    let points: Vec<_> = (0..12)
        .map(|i| {
            Vec3F64::new(
                (i % 4) as f64 * 0.4 - 0.6,
                (i / 4) as f64 * 0.3 - 0.3,
                4.0 + (i % 3) as f64 * 0.5,
            )
        })
        .collect();
    let mut map = Map::new();
    for (slot, &id) in ids.iter().enumerate() {
        let mut frame = test_frame(id, vec![[0; 32]; 14]);
        let tx = -0.2 * slot as f64;
        for (feature, point) in points.iter().enumerate() {
            frame.features.keypoints_xy[feature] = [
                (200.0 * (point.x + tx) / point.z + 320.0) as f32,
                (200.0 * point.y / point.z + 240.0) as f32,
            ];
        }
        frame.pose_world_to_cam.translation.x = tx;
        if slot >= 2 {
            frame.pose_world_to_cam.translation.y = 0.03;
        }
        map.insert_keyframe(Keyframe::from_frame(frame)).unwrap();
    }
    let seed = |feature_idx, position| LandmarkSeed {
        position,
        color: [0; 3],
        reference: ObservationKey {
            keyframe_idx: ids[0],
            feature_idx,
        },
    };
    let retired = map
        .insert_landmark(seed(13, Vec3F64::new(0.0, 0.0, 5.0)))
        .unwrap();
    map.remove_landmark(retired).unwrap();
    for (feature, point) in points.into_iter().enumerate() {
        let id = map
            .insert_landmark(seed(feature, point + Vec3F64::new(0.02, -0.01, 0.04)))
            .unwrap();
        for kf in &ids[1..] {
            map.link_observation(*kf, feature, id).unwrap();
        }
    }
    map.insert_landmark(seed(12, Vec3F64::new(1.0, 1.0, 7.0)))
        .unwrap();
    map
}

#[test]
fn local_visual_ba_preserves_fixed_entities_and_solves_outside_the_live_map() {
    let mut map = fixture();
    let before = map.clone();
    let update = run_local_ba(map.ba_snapshot(&local_window(&map)), &camera());
    assert_eq!(
        map.state_fingerprint_for_test(),
        before.state_fingerprint_for_test()
    );
    let result = map.apply_ba_update(update).unwrap();
    assert!(
        !result.keyframe_corrections.is_empty(),
        "the solver actually moved poses"
    );
    assert!(result.map_points_updated > 0);
    for id in &KF_IDS[..2] {
        assert_eq!(
            map.get_keyframe(*id).unwrap().frame.pose_world_to_cam,
            before.get_keyframe(*id).unwrap().frame.pose_world_to_cam
        );
    }
    assert!(
        result
            .keyframe_corrections
            .iter()
            .all(|c| KF_IDS[2..].contains(&c.kf_idx))
    );
    assert_eq!(
        map.map_points()[0].position,
        before.map_points()[0].position
    );
    assert!(map.map_points()[0].culled);
    assert_eq!(
        map.map_points().last().unwrap().position,
        before.map_points().last().unwrap().position
    );
}

#[test]
fn local_window_holds_active_keyframes_their_landmarks_and_fixed_context() {
    let mut map = Map::new();
    for id in [50, 40, 30, 20, 10] {
        map.insert_keyframe(Keyframe::from_frame(test_frame(id, vec![[0; 32]; 2])))
            .unwrap();
    }
    let seed = |keyframe_idx| LandmarkSeed {
        position: Vec3F64::new(0.0, 0.0, 5.0),
        color: [0; 3],
        reference: ObservationKey {
            keyframe_idx,
            feature_idx: 0,
        },
    };
    map.insert_landmark(seed(50)).unwrap();
    let retired = map.insert_landmark(seed(20)).unwrap();
    map.remove_landmark(retired).unwrap();
    let active = map.insert_landmark(seed(30)).unwrap();
    map.link_observation(10, 1, active).unwrap();
    map.apply_insertion(MapInsertion {
        imu_factors: vec![imu_edge(40, 30), imu_edge(50, 40)],
        ..Default::default()
    })
    .unwrap();

    let window = local_window(&map);

    // Slot 0 observes only an older landmark and its IMU edge has no active
    // endpoint; slot 1 is in only as the IMU neighbour of the oldest active one.
    assert_eq!(window.keyframe_slots, vec![1, 2, 3, 4]);
    assert_eq!(window.landmark_ids, vec![active]);
    let snapshot = map.ba_snapshot(&window);
    assert_eq!(snapshot.landmark_ids(), &[active]);
    assert_eq!(snapshot.imu_factors().len(), 1);
}

/// Behaviour-preserving: solving the local window must give exactly what
/// solving a capture of the whole map gave before the window existed.
#[test]
fn local_window_solves_match_a_full_map_capture() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|_, kf| kf.imu_bias.accel.x = 0.05);
    map.apply_insertion(MapInsertion {
        imu_factors: vec![
            imu_edge(KF_IDS[0], KF_IDS[1]),
            imu_edge(KF_IDS[2], KF_IDS[3]),
        ],
        ..Default::default()
    })
    .unwrap();

    let merged = |update| {
        let mut map = map.clone();
        map.apply_ba_update(update).unwrap();
        map.state_fingerprint_for_test()
    };
    assert_eq!(
        merged(run_local_ba(
            map.ba_snapshot(&local_window(&map)),
            &camera()
        )),
        merged(run_local_ba(map.full_ba_snapshot(), &camera())),
    );
    let inertial =
        |snapshot| run_local_inertial_ba(snapshot, &camera(), None, Vec3F64::ZERO, &[], &[], false);
    assert_eq!(
        merged(inertial(map.ba_snapshot(&local_window(&map)))),
        merged(inertial(map.full_ba_snapshot())),
    );
}

#[test]
fn initial_ba_uses_the_last_inserted_pair_and_keeps_the_older_pose_fixed() {
    let mut map = fixture();
    let before = map.clone();
    assert_eq!(
        run_initial_ba(&mut map, &camera()).unwrap(),
        InitialBaOutcome::Refined
    );
    for id in &KF_IDS[..4] {
        assert_eq!(
            map.get_keyframe(*id).unwrap().frame.pose_world_to_cam,
            before.get_keyframe(*id).unwrap().frame.pose_world_to_cam
        );
    }
    assert_ne!(
        map.get_keyframe(KF_IDS[4]).unwrap().frame.pose_world_to_cam,
        before
            .get_keyframe(KF_IDS[4])
            .unwrap()
            .frame
            .pose_world_to_cam
    );
    assert_eq!(
        map.map_points().last().unwrap().position,
        before.map_points().last().unwrap().position
    );
}

#[test]
fn skipped_visual_and_inertial_solves_leave_the_map_unchanged() {
    let mut map = Map::new();
    map.insert_keyframe(Keyframe::from_frame(test_frame(19, vec![[0; 32]])))
        .unwrap();
    let before = map.state_fingerprint_for_test();
    assert_eq!(
        run_initial_ba(&mut map, &camera()).unwrap(),
        InitialBaOutcome::Skipped
    );
    let visual = run_local_ba(map.ba_snapshot(&local_window(&map)), &camera());
    assert_eq!(map.apply_ba_update(visual).unwrap().map_points_updated, 0);
    let inertial = run_local_inertial_ba(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        false,
    );
    assert_eq!(map.apply_ba_update(inertial).unwrap().map_points_updated, 0);
    assert_eq!(map.state_fingerprint_for_test(), before);
}

#[test]
fn refused_initial_ba_writeback_is_an_error_and_leaves_the_map_unchanged() {
    let mut map = fixture();
    // Visual BA carries velocity through unchanged, so a corrupt one in the
    // bootstrap pair reaches writeback and makes the whole update unpublishable.
    map.edit_keyframes_for_test(|slot, kf| {
        if slot == KF_IDS.len() - 1 {
            kf.velocity_world.x = f64::NAN;
        }
    });
    let before = map.state_fingerprint_for_test();
    let error = run_initial_ba(&mut map, &camera()).unwrap_err();
    assert!(
        matches!(
            error,
            InitialBaError::Writeback(BaUpdateError::NonFiniteKeyframe { .. })
        ),
        "{error:?}"
    );
    assert_eq!(map.state_fingerprint_for_test(), before);
}

fn imu_edge(prev: usize, curr: usize) -> ImuFactor {
    let calib = ImuNoise {
        gyro_noise: 1e-4,
        accel_noise: 1e-3,
        gyro_bias_noise: 1e-5,
        accel_bias_noise: 1e-3,
    };
    let samples = vec![
        ImuMeasurement {
            timestamp: 0.0,
            gyro: Vec3F64::ZERO,
            accel: Vec3F64::ZERO,
        },
        ImuMeasurement {
            timestamp: 0.1,
            gyro: Vec3F64::ZERO,
            accel: Vec3F64::ZERO,
        },
    ];
    ImuFactor {
        prev_kf_idx: prev,
        curr_kf_idx: curr,
        preintegrated: PreintegratedImu::from_measurements(
            ImuBias::default(),
            calib,
            &samples,
            0.0,
            0.1,
        ),
        raw_samples: samples,
        t0: 0.0,
        t1: 0.1,
        bias_walk_extra_s: 0.0,
    }
}

#[test]
fn inertial_ba_repropagates_active_edges_and_preserves_new_live_edges() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|_, kf| kf.imu_bias.accel.x = 0.05);
    map.apply_insertion(MapInsertion {
        imu_factors: vec![
            imu_edge(KF_IDS[0], KF_IDS[1]),
            imu_edge(KF_IDS[1], KF_IDS[2]),
        ],
        ..Default::default()
    })
    .unwrap();
    let before = map.state_fingerprint_for_test();
    let update = run_local_inertial_ba(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        false,
    );
    assert_eq!(map.state_fingerprint_for_test(), before);
    // A boundary edge has one fixed endpoint and must still be repropagated.
    assert_eq!(update.imu_preintegrations[0].bias.accel.x, 0.0);
    assert_eq!(update.imu_preintegrations[1].bias.accel.x, 0.05);
    map.apply_insertion(MapInsertion {
        imu_factors: vec![imu_edge(KF_IDS[3], KF_IDS[4])],
        ..Default::default()
    })
    .unwrap();
    let newer = format!("{:?}", map.imu_factors()[2]);
    map.apply_ba_update(update).unwrap();
    assert_eq!(map.imu_factors()[1].preintegrated.bias.accel.x, 0.05);
    assert_eq!(format!("{:?}", map.imu_factors()[2]), newer);
}

#[test]
fn failed_inertial_solve_still_returns_repropagated_measurements() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|_, kf| {
        kf.imu_bias.accel.x = 0.05;
        kf.frame.ensure_undistorted(&camera());
    });
    map.apply_insertion(MapInsertion {
        imu_factors: vec![imu_edge(KF_IDS[1], KF_IDS[2])],
        ..Default::default()
    })
    .unwrap();
    let before = map.clone();
    // Keep the normal observation count but make the numerical system invalid.
    // The failure occurs after repropagation, so discarding the whole update
    // on solver error would lose the refreshed measurement.
    let mut invalid_camera = camera();
    invalid_camera.fx = f64::NAN;
    let update = run_local_inertial_ba(
        map.ba_snapshot(&local_window(&map)),
        &invalid_camera,
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        false,
    );
    assert_eq!(update.imu_preintegrations[0].bias.accel.x, 0.05);
    let result = map.apply_ba_update(update).unwrap();
    assert!(result.keyframe_corrections.is_empty());
    assert_eq!(result.map_points_updated, 0);
    for (live, old) in map.keyframes().iter().zip(before.keyframes()) {
        assert_eq!(live.frame.pose_world_to_cam, old.frame.pose_world_to_cam);
        assert_eq!(live.velocity_world, old.velocity_world);
        assert_eq!(live.imu_bias.accel, old.imu_bias.accel);
        assert_eq!(live.imu_bias.gyro, old.imu_bias.gyro);
    }
    assert_eq!(map.imu_factors()[0].preintegrated.bias.accel.x, 0.05);
}
#[test]
fn stereo_depth_uses_proportional_sigma_with_floor() {
    let stereo_depth_obs = |kf: &Keyframe, desc_idx: usize| {
        let fixed = (StereoDepthSigma::Fixed, None);
        let observation = with_stereo_depth(BaObservation::default(), kf, desc_idx, fixed);
        (observation.depth_meas, observation.depth_sigma)
    };
    let mut frame = test_frame(0, vec![[0u8; 32], [1u8; 32]]);
    frame.depth = vec![10.0, -1.0];
    frame.u_right = vec![5.0, -1.0];
    let kf = Keyframe::from_frame(frame);

    // Valid depth: sigma = 0.05 * 10 = 0.5.
    let (d, s) = stereo_depth_obs(&kf, 0);
    assert_eq!(d, Some(10.0));
    assert!((s - 0.5).abs() < 1e-6);

    // Sentinel depth: no measurement.
    let (d1, s1) = stereo_depth_obs(&kf, 1);
    assert_eq!(d1, None);
    assert!((s1 - 1.0).abs() < 1e-9);

    // Very near depth clamps to the sigma floor.
    let mut near = test_frame(1, vec![[0u8; 32]]);
    near.depth = vec![0.1]; // 0.05 * 0.1 = 0.005 < floor
    let kf_near = Keyframe::from_frame(near);
    let (_, s2) = stereo_depth_obs(&kf_near, 0);
    assert!((s2 - STEREO_DEPTH_MIN_SIGMA).abs() < 1e-9);
}

/// `Disparity` weights the depth row by `z²·σ_d/(f·b)`, and falls back to
/// the fixed weight without a stereo pair.
#[test]
fn stereo_depth_disparity_sigma_grows_with_depth_squared() {
    let mut frame = test_frame(0, vec![[0u8; 32]]);
    frame.depth = vec![10.0];
    frame.u_right = vec![5.0];
    let kf = Keyframe::from_frame(frame);
    let disparity = StereoDepthSigma::Disparity { sigma_px: 1.0 };

    // 10² · 1 / 50 = 2 m, where the fixed weight gives 0.5 m.
    let observation = with_stereo_depth(BaObservation::default(), &kf, 0, (disparity, Some(50.0)));
    assert_eq!(observation.depth_meas, Some(10.0));
    assert!((observation.depth_sigma - 2.0).abs() < 1e-6);

    let observation = with_stereo_depth(BaObservation::default(), &kf, 0, (disparity, None));
    assert!((observation.depth_sigma - 0.5).abs() < 1e-6);
}

#[test]
fn inertial_ba_maps_wheel_factors_by_frame_id_and_drops_inactive_ones() {
    use kornia_factors::wheel_odometry::{self, WheelOdomFactor, WheelOdomMeasurement};
    use kornia_sensors::wheel::PlanarMotion;
    let map = fixture();
    let solve = |wheel: &[WheelOdomFactor]| {
        let update = run_local_inertial_ba(
            map.ba_snapshot(&local_window(&map)),
            &camera(),
            None,
            Vec3F64::ZERO,
            wheel,
            &[],
            false,
        );
        let mut map = map.clone();
        map.apply_ba_update(update).unwrap();
        map
    };
    let pose = |map: &Map, id| map.get_keyframe(id).unwrap().frame.pose_world_to_cam;
    // Identity extrinsic: the camera is the base. The fixture moves 0.2 m
    // per keyframe along camera -x; the wheels claim 0.1 m more.
    let measurement = WheelOdomMeasurement::new(PlanarMotion {
        delta: [-0.3, 0.0, 0.0],
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-4, 1e-4, 1e-4)),
    });
    let factor = |from_idx, to_idx| {
        WheelOdomFactor::new(
            from_idx,
            to_idx,
            measurement,
            Pose3d::IDENTITY,
            Pose3d::IDENTITY,
            None,
        )
    };
    let baseline = solve(&[]).state_fingerprint_for_test();
    assert_eq!(
        solve(&[factor(999, KF_IDS[4]), factor(KF_IDS[0], KF_IDS[1])]).state_fingerprint_for_test(),
        baseline
    );

    let edge = factor(KF_IDS[3], KF_IDS[4]);
    let residual = |map: &Map| {
        let (r, _) = wheel_odometry::residual_and_jacobian(
            &pose(map, KF_IDS[3]),
            &pose(map, KF_IDS[4]),
            &edge,
        );
        r.iter().map(|x| x * x).sum::<f64>().sqrt()
    };
    let fused = solve(&[edge]);
    let visual = solve(&[]);
    assert!(
        residual(&fused) < 0.5 * residual(&visual),
        "{} vs {}",
        residual(&fused),
        residual(&visual)
    );
}

/// A keyframe linked to the active window only by a caller-held factor
/// (a stationary edge) and seeing none of its landmarks enters as fixed
/// context through `local_window_with_neighbors`; `local_window` is unchanged.
#[test]
fn caller_held_links_pull_their_neighbour_into_the_window() {
    let mut map = Map::new();
    for id in [50, 40, 30, 20, 10] {
        map.insert_keyframe(Keyframe::from_frame(test_frame(id, vec![[0; 32]; 2])))
            .unwrap();
    }
    let active = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.0, 0.0, 5.0),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 30,
                feature_idx: 0,
            },
        })
        .unwrap();
    map.link_observation(10, 1, active).unwrap();
    let plain = local_window(&map);
    assert_eq!(plain.keyframe_slots, vec![2, 3, 4]);
    assert_eq!(
        local_window_with_neighbors(&map, []).keyframe_slots,
        plain.keyframe_slots
    );
    // 40 → 30 links the oldest active keyframe back; 50 → 40 has no
    // active endpoint and pulls nothing.
    let linked = local_window_with_neighbors(&map, [(40, 30), (50, 40)]);
    assert_eq!(linked.keyframe_slots, vec![1, 2, 3, 4]);
    assert_eq!(linked.landmark_ids, plain.landmark_ids);
}

/// Repropagating an edge whose bias link also spans elided still time keeps
/// that walk: the samples alone would give back the walk over 0.1 s.
///
/// Mutation: rebuilding with `from_measurements` instead of `repreintegrate`
/// turned the widened-covariance assert red.
#[test]
fn inertial_ba_repropagation_keeps_the_elided_bias_walk() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|_, kf| kf.imu_bias.accel.x = 0.05);
    let mut edge = imu_edge(KF_IDS[1], KF_IDS[2]);
    edge.bias_walk_extra_s = 3600.0;
    edge.preintegrated.widen_bias_walk(3600.0);
    map.apply_insertion(MapInsertion {
        imu_factors: vec![edge],
        ..Default::default()
    })
    .unwrap();
    let update = run_local_inertial_ba(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        false,
    );
    let repropagated = &update.imu_preintegrations[0];
    assert_eq!(repropagated.bias.accel.x, 0.05, "repropagated at all");
    let walk = |density: f64| density * density * (3600.0 + 0.1);
    let calib = repropagated.calib;
    for i in 0..3 {
        let g = repropagated.bias_covariance[(i, i)];
        let a = repropagated.bias_covariance[(i + 3, i + 3)];
        assert!((g - walk(calib.gyro_bias_noise)).abs() < 1e-3 * g, "{g}");
        assert!((a - walk(calib.accel_bias_noise)).abs() < 1e-3 * a, "{a}");
    }
}

/// The write-back guard keeps a landmark the solve left behind an observer,
/// or flung (more than tenfold farther from its nearest observer, and beyond
/// 50 m), at its old position; ordinary refinements, near or far, pass.
///
/// Mutations (2026-10-13, each in place): dropping the `> WRITE_BACK_FAR_M`
/// half refused the 5 cm → 2 m refinement; dropping the tenfold-growth half
/// refused the 300 m → 400 m one; dropping the behind check wrote back the
/// landmark at z = −1 m. Dropping `is_finite` stays green: a NaN position
/// gives no finite distance (`f64::min` skips NaN, leaving ∞), which the
/// flung test already refuses; the check is kept as a second line.
#[test]
fn write_back_guard_refuses_landmarks_behind_or_flung() {
    let kf = |x: f64| ViBaKeyframe {
        pose: Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-x, 0.0, 0.0)),
        velocity: Vec3F64::ZERO,
        bias: ImuBias::default(),
        fixed: false,
    };
    let keyframes = [kf(0.0), kf(0.5)];
    let at = |z: f64| Vec3F64::new(0.1, 0.0, z);
    // (before, after, written back?)
    let cases = [
        (at(2.0), at(2.1), true),
        (at(0.05), at(2.0), true),      // ~18× but within 50 m
        (at(300.0), at(400.0), true),   // beyond 50 m but not 10×
        (at(2.0), at(1e7), false),      // flung along the ray
        (at(2.0), at(-1.0), false),     // behind both observers
        (at(2.0), at(f64::NAN), false), // not finite
    ];
    let before: Vec<Vec3F64> = cases.iter().map(|c| c.0).collect();
    let after: Vec<Vec3F64> = cases.iter().map(|c| c.1).collect();
    let mut observations: Vec<BaObservation> = (0..cases.len())
        .flat_map(|j| {
            (0..2).map(move |k| BaObservation {
                pose_idx: k,
                point_idx: j,
                pixel: [0.0, 0.0],
                fixed_pose: false,
                fixed_point: false,
                depth_meas: None,
                depth_sigma: 1.0,
            })
        })
        .collect();
    let keep = landmarks_to_write_back(
        &observations,
        |_| None,
        (&keyframes, &before),
        (&keyframes, &after),
    );
    let want: Vec<bool> = cases.iter().map(|c| c.2).collect();
    assert_eq!(keep, want);

    // Behind only one observer is enough; unobserved landmarks pass.
    let mut moved = keyframes.clone();
    moved[1].pose = Pose3d::new(
        SO3F64::exp(Vec3F64::new(0.0, std::f64::consts::PI, 0.0)).matrix(),
        Vec3F64::ZERO,
    );
    observations.retain(|o| o.point_idx == 0);
    let keep = landmarks_to_write_back(
        &observations,
        |_| None,
        (&keyframes, &before),
        (&moved, &before),
    );
    assert_eq!(keep, [false, true, true, true, true, true]);
}

/// `run_local_inertial_ba` reports what its solve did.
#[test]
fn local_inertial_ba_reports_its_solve() {
    let map = fixture();
    let update = run_local_inertial_ba(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        false,
    );
    let stats = update.solve_stats().expect("the solver ran");
    assert!(stats.iterations > 0);
    assert!(stats.initial_cost.is_finite() && stats.final_cost <= stats.initial_cost);
    assert_eq!(stats.points_rejected, 0);
    assert!(
        run_local_ba(map.ba_snapshot(&local_window(&map)), &camera())
            .solve_stats()
            .is_none()
    );
}

/// FNV-1a over `bytes`.
fn fnv1a(hash: u64, bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The merged map state (`Debug` of `f64` round-trips, so the text holds
/// every bit) and the bits of the newest marginal, hashed.
fn merged_fingerprint(map: &Map, update: BaUpdate) -> u64 {
    let mut map = map.clone();
    let merged = map.apply_ba_update(update).unwrap();
    let hash = fnv1a(
        0xcbf2_9ce4_8422_2325,
        map.state_fingerprint_for_test().into_bytes(),
    );
    match merged.newest_marginal {
        Some((kf_idx, marginal)) => fnv1a(
            hash,
            (kf_idx as u64).to_le_bytes().into_iter().chain(
                (0..15)
                    .flat_map(|r| (0..15).map(move |c| (r, c)))
                    .flat_map(|(r, c)| marginal[(r, c)].to_bits().to_le_bytes()),
            ),
        ),
        None => hash,
    }
}

/// A 0.1 s IMU edge of 20 still samples, at a consumer MEMS's noise. The
/// two-sample [`imu_edge`] is so stiff that the undamped system at the
/// solution is not positive definite, which leaves no newest marginal.
fn sampled_imu_edge(prev: usize, curr: usize) -> ImuFactor {
    let calib = ImuNoise {
        gyro_noise: 1.2e-4,
        accel_noise: 1.9e-3,
        gyro_bias_noise: 2e-6,
        accel_bias_noise: 4e-5,
    };
    let samples: Vec<ImuMeasurement> = (0..=20)
        .map(|k| ImuMeasurement {
            timestamp: k as f64 * 0.005,
            gyro: Vec3F64::ZERO,
            accel: Vec3F64::ZERO,
        })
        .collect();
    ImuFactor {
        prev_kf_idx: prev,
        curr_kf_idx: curr,
        preintegrated: PreintegratedImu::from_measurements(
            ImuBias::default(),
            calib,
            &samples,
            0.0,
            0.1,
        ),
        raw_samples: samples,
        t0: 0.0,
        t1: 0.1,
        bias_walk_extra_s: 0.0,
    }
}

/// Six keyframes on an IMU chain, with deterministic pose, velocity and
/// bias noise: the local window holds three active keyframes and fixed
/// context.
fn noisy_inertial_fixture() -> Map {
    noisy_inertial_fixture_of(&[80, 10, 90, 30, 120, 60])
}

/// [`noisy_inertial_fixture`] over keyframes `ids`.
fn noisy_inertial_fixture_of(ids: &[usize]) -> Map {
    let mut map = fixture_of(ids);
    map.edit_keyframes_for_test(|slot, kf| {
        let s = slot as f64;
        kf.frame.pose_world_to_cam.translation.x += 0.01 * ((slot * 7 % 5) as f64 - 2.0);
        kf.frame.pose_world_to_cam.translation.z += 0.004 * ((slot * 3 % 4) as f64 - 1.5);
        kf.velocity_world = Vec3F64::new(2.0 + 0.05 * s, 0.03 * s, -0.01);
        kf.imu_bias.accel.x = 0.05;
        kf.imu_bias.gyro.z = 0.001 * s;
    });
    map.apply_insertion(MapInsertion {
        imu_factors: ids
            .windows(2)
            .map(|w| sampled_imu_edge(w[0], w[1]))
            .collect(),
        ..Default::default()
    })
    .unwrap();
    map
}

/// The default local solves, pinned on the base before any local-BA setting
/// existed: a settings refactor, a factor swap or a new opt-in weight that
/// changes one bit of the default path fails here.
#[test]
fn default_local_solves_match_their_golden_fingerprints() {
    let visual = fixture();
    let visual_update = run_local_ba(visual.ba_snapshot(&local_window(&visual)), &camera());
    let inertial = noisy_inertial_fixture();
    let solve = |newest_marginal| {
        run_local_inertial_ba(
            inertial.ba_snapshot(&local_window(&inertial)),
            &camera(),
            None,
            Vec3F64::ZERO,
            &[],
            &[],
            newest_marginal,
        )
    };
    // Fixed context in both windows: a solve with every keyframe free is
    // not on this path.
    assert_eq!(
        visual.ba_snapshot(&local_window(&visual)).keyframes().len(),
        5
    );
    assert_eq!(
        inertial
            .ba_snapshot(&local_window(&inertial))
            .keyframes()
            .len(),
        6
    );
    let (plain, marginal) = (solve(false), solve(true));
    assert!(plain.solve_stats().is_some_and(|s| s.iterations > 0));
    assert!(marginal.newest_marginal.is_some());
    assert_eq!(
        (
            merged_fingerprint(&visual, visual_update),
            merged_fingerprint(&inertial, plain),
            merged_fingerprint(&inertial, marginal),
        ),
        (
            0xf7c9_a221_57ea_e496,
            0x6e56_9e3d_3e79_ff23,
            0x3665_f99d_e8fc_da1f
        )
    );
}

/// A VI window holding every keyframe has a 4-DOF gauge (translation, yaw)
/// that only damping would hold: the oldest keyframe stays fixed (ORB-SLAM3
/// `Nd = min(KFs - 2, maxOpt)`), and the others still move.
#[test]
fn a_window_of_every_keyframe_keeps_its_oldest_pose() {
    let map = noisy_inertial_fixture_of(&[80, 10, 90]);
    let snapshot = map.ba_snapshot(&local_window(&map));
    assert_eq!(snapshot.keyframes().len(), 3, "no fixed context");
    let update = run_local_inertial_ba(snapshot, &camera(), None, Vec3F64::ZERO, &[], &[], false);
    assert!(update.solve_stats().is_some_and(|s| s.iterations > 0));
    let mut solved = map.clone();
    solved.apply_ba_update(update).unwrap();
    let state = |map: &Map, id| {
        let kf = map.get_keyframe(id).unwrap();
        format!(
            "{:?} {:?} {:?}",
            kf.frame.pose_world_to_cam, kf.velocity_world, kf.imu_bias
        )
    };
    assert_eq!(state(&solved, 80), state(&map, 80));
    for id in [10, 90] {
        assert_ne!(
            solved.get_keyframe(id).unwrap().frame.pose_world_to_cam,
            map.get_keyframe(id).unwrap().frame.pose_world_to_cam
        );
    }
}

/// `OctaveScaled` reaches the VI-BA rows through the window: octave 0
/// everywhere gives the unit solve's bits (sigma 1 px), coarse octaves
/// another solve.
#[test]
fn octave_scaled_information_weights_the_inertial_window() {
    let solve = |map: &Map, visual_information| {
        let update = run_local_inertial_ba_with(
            map.ba_snapshot(&local_window(map)),
            &camera(),
            None,
            Vec3F64::ZERO,
            &[],
            &[],
            &LocalBaParams {
                visual_information,
                ..LocalBaParams::default()
            },
        );
        merged_fingerprint(map, update)
    };
    let mut map = noisy_inertial_fixture();
    map.edit_keyframes_for_test(|_, kf| {
        kf.frame.features.octaves = vec![0; kf.frame.features.keypoints_xy.len()];
    });
    let unit = solve(&map, VisualInformation::Unit);
    assert_eq!(solve(&map, VisualInformation::OctaveScaled), unit);
    map.edit_keyframes_for_test(|_, kf| {
        for (i, octave) in kf.frame.features.octaves.iter_mut().enumerate() {
            *octave = (i % 4) as u8;
        }
    });
    // The map state, octaves included, is in the fingerprint: compare
    // within the coarse map.
    let coarse_unit = solve(&map, VisualInformation::Unit);
    assert_ne!(solve(&map, VisualInformation::OctaveScaled), coarse_unit);
}

/// [`noisy_inertial_fixture`] with feature 5 of the newest keyframe (60)
/// displaced down by `displace_px` and found at `octave`. Returns the map
/// and the landmark that feature holds.
fn displaced_inertial_fixture(displace_px: f32, octave: u8) -> (Map, usize) {
    let mut map = noisy_inertial_fixture();
    map.edit_keyframes_for_test(|_, kf| {
        if kf.frame.idx == 60 {
            kf.frame.features.keypoints_xy[5][1] += displace_px;
            kf.frame.features.octaves[5] = octave;
        }
    });
    let landmark = map.get_keyframe(60).unwrap().map_point(5).unwrap();
    (map, landmark)
}

fn erase_solve(
    map: &Map,
    visual_information: VisualInformation,
    outlier_erase: OutlierErase,
) -> BaUpdate {
    let params = LocalBaParams {
        visual_information,
        outlier_erase,
        ..LocalBaParams::default()
    };
    run_local_inertial_ba_with(
        map.ba_snapshot(&local_window_of(map, params.active_keyframes, [])),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &params,
    )
}

fn chi_square_erase() -> OutlierErase {
    OutlierErase::ChiSquare(Default::default())
}

/// The displaced observation is the only one listed, under its own keyframe
/// feature; every window row is tested.
#[test]
fn the_erase_lists_exactly_the_displaced_observation() {
    let (map, landmark) = displaced_inertial_fixture(20.0, 0);
    let update = erase_solve(&map, VisualInformation::Unit, chi_square_erase());
    assert!(update.solve_stats().is_some_and(|s| s.iterations > 0));
    assert_eq!(
        update.outlier_links,
        [OutlierLink {
            key: ObservationKey {
                keyframe_idx: 60,
                feature_idx: 5,
            },
            landmark,
            newest: true,
        }]
    );
    // The 12 landmarks of the active window, each seen by all 6 keyframes.
    assert_eq!(update.erase_tested.tested, 72);
    assert_eq!(update.erase_tested.tested_newest, 12);
}

/// Off, the solve lists and tests nothing and keeps the plain bits; on, the
/// residual report changes no solved value either.
#[test]
fn outlier_erase_off_unlinks_nothing() {
    let map = noisy_inertial_fixture();
    let off = erase_solve(&map, VisualInformation::Unit, OutlierErase::Off);
    assert!(off.outlier_links.is_empty());
    assert_eq!(off.erase_tested, Default::default());
    assert_eq!(merged_fingerprint(&map, off), 0x6e56_9e3d_3e79_ff23);
    let on = erase_solve(&map, VisualInformation::Unit, chi_square_erase());
    assert!(on.erase_tested.tested > 0);
    assert_eq!(merged_fingerprint(&map, on), 0x6e56_9e3d_3e79_ff23);
}

/// At the window: 6 px at octave 7 (sigma 1.2^7 = 3.58 px) is an inlier
/// of the whitened test after either solve; the raw test of a unit solve
/// would erase it. At octave 0 the same 6 px is an outlier.
#[test]
fn a_coarse_octave_observation_is_tested_whitened_after_a_unit_solve() {
    let (coarse, _) = displaced_inertial_fixture(6.0, 7);
    for information in [VisualInformation::Unit, VisualInformation::OctaveScaled] {
        let update = erase_solve(&coarse, information, chi_square_erase());
        assert!(update.erase_tested.tested > 0);
        assert!(
            update.outlier_links.is_empty(),
            "{information:?}: {:?}",
            update.outlier_links
        );
    }
    let (fine, _) = displaced_inertial_fixture(6.0, 0);
    let update = erase_solve(&fine, VisualInformation::Unit, chi_square_erase());
    assert_eq!(update.outlier_links.len(), 1, "{:?}", update.outlier_links);
}

/// After an `OctaveScaled` solve the residual is whitened once, by the solve:
/// 6 px at octave 2 (sigma² 2.07) is an outlier after either solve. Whitened
/// twice (sigma² 4.30, as octave 4 once) it would be kept.
#[test]
fn an_octave_scaled_solve_is_not_whitened_again_by_the_erase() {
    let (map, landmark) = displaced_inertial_fixture(6.0, 2);
    for information in [VisualInformation::Unit, VisualInformation::OctaveScaled] {
        let update = erase_solve(&map, information, chi_square_erase());
        assert_eq!(
            update
                .outlier_links
                .iter()
                .map(|link| (link.key.keyframe_idx, link.key.feature_idx, link.landmark))
                .collect::<Vec<_>>(),
            [(60, 5, landmark)],
            "{information:?}"
        );
    }
}

/// The prior the update would store.
fn next_prior(update: &BaUpdate) -> Option<&MarginalPrior> {
    match &update.prior_update {
        PriorUpdate::Set(prior) => Some(prior.as_ref()),
        PriorUpdate::Keep | PriorUpdate::Clear => None,
    }
}

fn marginal_params(active_keyframes: usize) -> LocalBaParams {
    LocalBaParams {
        active_keyframes,
        boundary: BoundaryPrior::Marginal(FrozenPoseSigma::default()),
        ..LocalBaParams::default()
    }
}

/// One `Marginal` solve of `map`'s window for `params`.
fn marginal_solve(map: &Map, params: &LocalBaParams) -> BaUpdate {
    run_local_inertial_ba_with(
        map.ba_snapshot(&local_window_for(map, params, [])),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        params,
    )
}

/// `Marginal` with no stored prior solves exactly as the default, then
/// starts a chain on the boundary's active keyframe at its merged state.
#[test]
fn scaled_edge_without_a_prior_is_the_default_solve() {
    let map = noisy_inertial_fixture();
    let update = marginal_solve(&map, &marginal_params(3));
    let prior = next_prior(&update)
        .cloned()
        .expect("a prior at the boundary");
    assert_eq!(
        (prior.frame_idx, prior.world_epoch),
        (30, map.world_epoch())
    );
    let mut merged = map.clone();
    merged
        .apply_ba_update(marginal_solve(&map, &marginal_params(3)))
        .unwrap();
    assert_eq!(merged_fingerprint(&map, update), 0x6e56_9e3d_3e79_ff23);
    let stored = merged.full_ba_snapshot();
    let stored = stored.marginal_prior().expect("the merge stores it");
    let kf = merged.get_keyframe(30).unwrap();
    assert_eq!(
        format!("{:?}", stored.lin_point),
        format!(
            "{:?}",
            ViBaKeyframe {
                pose: kf.frame.pose_world_to_cam,
                velocity: kf.velocity_world,
                bias: kf.imu_bias,
                fixed: false,
            }
        )
    );
}

/// A prior on the boundary's active keyframe enters the solve in place of
/// the scaled edge, and is carried on as it was built.
#[test]
fn a_prior_on_the_boundary_keyframe_replaces_the_scaled_edge() {
    let mut map = noisy_inertial_fixture();
    map.apply_ba_update(marginal_solve(&map, &marginal_params(3)))
        .unwrap();
    let stored = map.full_ba_snapshot().marginal_prior().cloned().unwrap();
    let with_prior = marginal_solve(&map, &marginal_params(3));
    let carried = next_prior(&with_prior).cloned().expect("the carried prior");
    assert_eq!(format!("{carried:?}"), format!("{stored:?}"));
    let scaled = run_local_inertial_ba_with(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &LocalBaParams::default(),
    );
    assert_ne!(
        merged_fingerprint(&map, with_prior),
        merged_fingerprint(&map, scaled)
    );
}

/// A stored prior older than the window's boundary (a job skipped, or a
/// smaller window after a large one) is chained onto it over the fixed
/// keyframes between: the carried prior is linearized at the captured
/// state, not the solved one a fallback would start from.
#[test]
fn an_older_prior_is_chained_onto_the_boundary() {
    let mut map = noisy_inertial_fixture_of(&[80, 10, 90, 30, 120, 60, 70]);
    // Active 90..=70: the prior lands on keyframe 90.
    map.apply_ba_update(marginal_solve(&map, &marginal_params(5)))
        .unwrap();
    let stored = map.full_ba_snapshot();
    assert_eq!(stored.marginal_prior().map(|p| p.frame_idx), Some(90));
    // Active 120..=70: boundary 30 -> 120, two keyframes past the prior.
    let captured = map.get_keyframe(120).unwrap().frame.pose_world_to_cam;
    let update = marginal_solve(&map, &marginal_params(3));
    let carried = next_prior(&update).expect("the chained prior");
    assert_eq!(carried.frame_idx, 120);
    assert_eq!(carried.lin_point.pose, captured);
    let slot = update
        .snapshot
        .keyframes()
        .iter()
        .position(|kf| kf.frame.idx == 120)
        .unwrap();
    assert_ne!(update.keyframes[slot].pose_world_to_cam, captured);
}

/// A large solve frees the keyframe the stored prior sits on, and the
/// frozen states it was linearized at, and moves them: it solves with the
/// scaled edge and starts a new chain at its own boundary, at the state the
/// merge writes, rather than keep a prior on states that no longer exist.
#[test]
fn a_large_solve_replaces_the_prior_on_a_keyframe_it_freed() {
    let mut map = noisy_inertial_fixture_of(&[80, 10, 90, 30, 120, 60, 70]);
    let params = LocalBaParams {
        active_keyframes: 3,
        large_window: LargeWindow::Enabled {
            min_tracked_inliers: 100,
            active_keyframes: 5,
            max_iterations: 50,
            initial_lambda: 1.0,
        },
        ..marginal_params(3)
    };
    // Active 120..=70: the prior lands on keyframe 120.
    map.apply_ba_update(marginal_solve(&map, &params)).unwrap();
    let stored = map.full_ba_snapshot();
    assert_eq!(stored.marginal_prior().map(|p| p.frame_idx), Some(120));
    // Active 90..=70: boundary 10 -> 90, the prior's keyframe inside the set.
    let large = marginal_solve(&map, &params.large());
    assert!(large.solve_stats().is_some_and(|s| s.iterations > 0));
    map.apply_ba_update(large).unwrap();
    let stored = map.full_ba_snapshot();
    let prior = stored
        .marginal_prior()
        .expect("a prior at the large boundary");
    assert_eq!(prior.frame_idx, 90);
    let kf = map.get_keyframe(90).unwrap();
    assert_eq!(
        format!("{:?}", prior.lin_point),
        format!(
            "{:?}",
            ViBaKeyframe {
                pose: kf.frame.pose_world_to_cam,
                velocity: kf.velocity_world,
                bias: kf.imu_bias,
                fixed: false,
            }
        )
    );
    // The next small window walks the new chain forward over 90 and 30,
    // which the large solve froze.
    let captured = map.get_keyframe(120).unwrap().frame.pose_world_to_cam;
    let small = marginal_solve(&map, &params);
    let carried = next_prior(&small).expect("the chained prior");
    assert_eq!(carried.frame_idx, 120);
    assert_eq!(carried.lin_point.pose, captured);
}

fn large_window_params() -> LocalBaParams {
    LocalBaParams {
        active_keyframes: 10,
        large_window: LargeWindow::Enabled {
            min_tracked_inliers: 100,
            active_keyframes: 25,
            max_iterations: 4,
            initial_lambda: 1e-2,
        },
        ..LocalBaParams::default()
    }
}

/// ORB-SLAM3's `bLarge` is strict (`inliers > 100`), and only the window's
/// size, iteration cap and initial damping change with it.
#[test]
fn the_large_window_applies_above_its_inlier_threshold() {
    let params = large_window_params();
    assert!(!params.large_window_applies(100));
    assert!(params.large_window_applies(101));
    assert!(!LocalBaParams::default().large_window_applies(10_000));

    let large = params.large();
    assert_eq!(
        (
            large.active_keyframes,
            large.max_iterations,
            large.initial_lambda
        ),
        (25, 4, 1e-2)
    );
    assert_eq!(
        LocalBaParams {
            active_keyframes: 10,
            max_iterations: params.max_iterations,
            initial_lambda: params.initial_lambda,
            ..large
        },
        params
    );
    assert_eq!(LocalBaParams::default().large(), LocalBaParams::default());
}

/// Beside the boundary edge 90 -> 30, a second IMU edge runs from a fixed
/// keyframe into the window (10 -> 120). The prior stands in for the
/// boundary edge only, so the second edge still enters the solve.
#[test]
fn the_prior_replaces_only_its_own_boundary_edge() {
    let mut map = noisy_inertial_fixture();
    map.apply_ba_update(marginal_solve(&map, &marginal_params(3)))
        .unwrap();
    assert_eq!(
        map.full_ba_snapshot().marginal_prior().map(|p| p.frame_idx),
        Some(30)
    );
    let mut bridged = map.clone();
    bridged
        .apply_insertion(MapInsertion {
            imu_factors: vec![sampled_imu_edge(10, 120)],
            ..Default::default()
        })
        .unwrap();
    let plain = marginal_solve(&map, &marginal_params(3));
    let with_edge = marginal_solve(&bridged, &marginal_params(3));
    assert!(matches!(next_prior(&plain), Some(p) if p.frame_idx == 30));
    assert!(matches!(next_prior(&with_edge), Some(p) if p.frame_idx == 30));
    assert_ne!(
        format!("{:?}", plain.keyframes),
        format!("{:?}", with_edge.keyframes)
    );
}

/// The prior's constant is the cost of every factor it eliminated, and it
/// grows over a run. It has no gradient, so the solve and its convergence
/// test must not see it: a stored prior with its constant raised by 1e9
/// solves the next window bit for bit as the original.
#[test]
fn the_prior_constant_does_not_enter_the_solve() {
    let map = noisy_inertial_fixture();
    let first = marginal_solve(&map, &marginal_params(3));
    let mut raised = marginal_solve(&map, &marginal_params(3));
    if let PriorUpdate::Set(prior) = &mut raised.prior_update {
        prior.constant += 1e9;
    }
    let (mut plain, mut heavy) = (map.clone(), map.clone());
    plain.apply_ba_update(first).unwrap();
    heavy.apply_ba_update(raised).unwrap();
    let constant = |map: &Map| map.full_ba_snapshot().marginal_prior().unwrap().constant;
    assert!(constant(&heavy) - constant(&plain) > 9e8);
    let (a, b) = (
        marginal_solve(&plain, &marginal_params(3)),
        marginal_solve(&heavy, &marginal_params(3)),
    );
    let stats = |u: &BaUpdate| u.solve_stats().map(|s| (s.iterations, s.converged));
    assert_eq!(stats(&a), stats(&b));
    assert_eq!(format!("{:?}", a.keyframes), format!("{:?}", b.keyframes));
    assert_eq!(format!("{:?}", a.map_points), format!("{:?}", b.map_points));
}

/// [`noisy_inertial_fixture_of`] without the IMU edge `missing`.
fn noisy_inertial_fixture_without(ids: &[usize], missing: (usize, usize)) -> Map {
    noisy_inertial_fixture_with(
        ids,
        ids.windows(2)
            .filter(|w| (w[0], w[1]) != missing)
            .map(|w| sampled_imu_edge(w[0], w[1]))
            .collect(),
    )
}

/// [`noisy_inertial_fixture_of`]'s keyframes with the IMU edges `edges`.
fn noisy_inertial_fixture_with(ids: &[usize], edges: Vec<ImuFactor>) -> Map {
    let mut map = fixture_of(ids);
    map.edit_keyframes_for_test(|slot, kf| {
        let s = slot as f64;
        kf.frame.pose_world_to_cam.translation.x += 0.01 * ((slot * 7 % 5) as f64 - 2.0);
        kf.frame.pose_world_to_cam.translation.z += 0.004 * ((slot * 3 % 4) as f64 - 1.5);
        kf.velocity_world = Vec3F64::new(2.0 + 0.05 * s, 0.03 * s, -0.01);
        kf.imu_bias.accel.x = 0.05;
        kf.imu_bias.gyro.z = 0.001 * s;
    });
    map.apply_insertion(MapInsertion {
        imu_factors: edges,
        ..Default::default()
    })
    .unwrap();
    map
}

/// A `Marginal` window with no boundary edge (no IMU edge into its oldest
/// active keyframe) builds no prior; the stored one sits on a keyframe this
/// window frees and moves, so the merge clears it rather than keep it.
#[test]
fn a_window_without_a_boundary_edge_clears_a_prior_it_freed() {
    let mut map = noisy_inertial_fixture_without(&[80, 10, 90, 30, 120, 60, 70], (10, 90));
    // Active 120..=70: the prior lands on keyframe 120.
    map.apply_ba_update(marginal_solve(&map, &marginal_params(3)))
        .unwrap();
    let stored = map.full_ba_snapshot();
    assert_eq!(stored.marginal_prior().map(|p| p.frame_idx), Some(120));
    // Active 90..=70: no edge 10 -> 90.
    let update = marginal_solve(&map, &marginal_params(5));
    assert!(update.solve_stats().is_some_and(|s| s.iterations > 0));
    map.apply_ba_update(update).unwrap();
    assert!(map.full_ba_snapshot().marginal_prior().is_none());
}

/// `map` with keyframe `id`'s observations all unlinked: it stays on the IMU
/// chain but is covisible with nothing.
fn without_observations(mut map: Map, id: usize) -> Map {
    for feature in 0..12 {
        map.unlink_observation(id, feature).unwrap();
    }
    map
}

/// After a large solve the stored prior is several keyframes behind the
/// next small window, across keyframe 30, which no window keyframe sees.
/// The window captures the keyframes between as fixed context, so the
/// chain walks forward onto the boundary instead of restarting.
#[test]
fn the_chain_walks_across_keyframes_the_window_does_not_see() {
    let mut map = without_observations(
        noisy_inertial_fixture_of(&[80, 10, 90, 30, 120, 60, 70]),
        30,
    );
    // Active 90..=70: the prior lands on keyframe 90.
    map.apply_ba_update(marginal_solve(&map, &marginal_params(5)))
        .unwrap();
    let stored = map.full_ba_snapshot();
    assert_eq!(stored.marginal_prior().map(|p| p.frame_idx), Some(90));
    // Active 60..=70: boundary 120 -> 60, the chain runs 90 -> 30 -> 120 -> 60.
    let captured = map.get_keyframe(60).unwrap().frame.pose_world_to_cam;
    let update = marginal_solve(&map, &marginal_params(2));
    let carried = next_prior(&update).expect("the chained prior");
    assert_eq!(carried.frame_idx, 60);
    assert_eq!(carried.lin_point.pose, captured);
}

/// The window captures a chain of at most [`MAX_PRIOR_CHAIN_KEYFRAMES`]
/// keyframes, none for a prior inside the window, and nothing at all
/// without `Marginal`.
#[test]
fn the_chain_capture_stops_at_its_cap() {
    let ids: Vec<usize> = (0..MAX_PRIOR_CHAIN_KEYFRAMES + 3).collect();
    let active = 2;
    let active_start = ids.len() - active;
    let with_prior_on = |slot: usize| {
        let mut map = fixture_of(&ids);
        let kf = &map.keyframes()[slot];
        let prior = MarginalPrior {
            frame_idx: kf.frame.idx,
            world_epoch: map.world_epoch(),
            lin_point: ViBaKeyframe {
                pose: kf.frame.pose_world_to_cam,
                velocity: kf.velocity_world,
                bias: kf.imu_bias,
                fixed: false,
            },
            info: [0.0; 225],
            rhs: [0.0; 15],
            constant: 0.0,
            calibration: Default::default(),
        };
        let mut update = map.full_ba_snapshot().into_update();
        update.prior_update = PriorUpdate::Set(Box::new(prior));
        map.apply_ba_update(update).unwrap();
        map
    };
    let at_cap = with_prior_on(active_start - MAX_PRIOR_CHAIN_KEYFRAMES);
    assert_eq!(
        prior_chain_slots(&at_cap, active),
        active_start - MAX_PRIOR_CHAIN_KEYFRAMES..active_start
    );
    assert!(
        prior_chain_slots(
            &with_prior_on(active_start - MAX_PRIOR_CHAIN_KEYFRAMES - 1),
            active
        )
        .is_empty()
    );
    assert!(prior_chain_slots(&with_prior_on(active_start), active).is_empty());
    let scaled = LocalBaParams {
        active_keyframes: active,
        ..LocalBaParams::default()
    };
    assert_eq!(
        local_window_for(&at_cap, &scaled, []).keyframe_slots,
        local_window_of(&at_cap, active, []).keyframe_slots
    );
}

/// `map` after a first `Marginal` solve of 3 active keyframes merged with
/// `edit` applied to the prior it stores (on keyframe 30).
fn with_stored_prior(edit: impl FnOnce(&mut MarginalPrior)) -> Map {
    let mut map = noisy_inertial_fixture();
    let mut update = marginal_solve(&map, &marginal_params(3));
    if let PriorUpdate::Set(prior) = &mut update.prior_update {
        edit(prior);
    }
    map.apply_ba_update(update).unwrap();
    map
}

/// A stored prior already on the boundary keyframe is re-checked before it
/// is reused: a non-finite one is not, and the solve starts a new chain.
#[test]
fn a_non_finite_stored_prior_is_not_reused() {
    let map = with_stored_prior(|prior| prior.info[0] = f64::NAN);
    let update = marginal_solve(&map, &marginal_params(3));
    let next = next_prior(&update).expect("a new chain");
    assert!(next.info.iter().chain(&next.rhs).all(|v| v.is_finite()));
}

/// A reused prior was eliminated over the boundary edge's preintegration.
/// When this solve repropagates that edge (the from-keyframe's bias moved
/// past 0.02), the prior's edge is gone: the solve starts a new chain.
#[test]
fn a_repropagated_boundary_edge_is_not_reused_through_the_old_prior() {
    let mut map = with_stored_prior(|_| {});
    let stored = map.full_ba_snapshot().marginal_prior().cloned().unwrap();
    map.edit_keyframes_for_test(|_, kf| {
        if kf.frame.idx == 90 {
            kf.imu_bias.accel.y += 0.05;
        }
    });
    let update = marginal_solve(&map, &marginal_params(3));
    let next = next_prior(&update).expect("a new chain");
    assert_eq!(next.frame_idx, 30);
    assert_ne!(
        format!("{:?}", next.lin_point),
        format!("{:?}", stored.lin_point)
    );
}

/// A solve that fails after repropagating the boundary edge returns the
/// refreshed preintegration (the documented default), so the stored prior
/// on the boundary keyframe, which absorbed the old one, is cleared: the
/// next solve no longer repropagates that edge and would reuse it.
#[test]
fn a_failed_solve_clears_a_prior_whose_boundary_edge_it_repropagated() {
    let mut map = with_stored_prior(|_| {});
    assert_eq!(
        map.full_ba_snapshot().marginal_prior().map(|p| p.frame_idx),
        Some(30)
    );
    map.edit_keyframes_for_test(|_, kf| {
        kf.frame.ensure_undistorted(&camera());
        if kf.frame.idx == 90 {
            kf.imu_bias.accel.y += 0.05;
        }
    });
    let mut invalid_camera = camera();
    invalid_camera.fx = f64::NAN;
    let params = marginal_params(3);
    let update = run_local_inertial_ba_with(
        map.ba_snapshot(&local_window_for(&map, &params, [])),
        &invalid_camera,
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &params,
    );
    assert!(update.solve_stats().is_none(), "the solve must fail");
    let edge = update
        .snapshot
        .imu_factors()
        .iter()
        .position(|f| (f.prev_kf_idx, f.curr_kf_idx) == (90, 30))
        .unwrap();
    assert_eq!(update.imu_preintegrations[edge].bias.accel.y, 0.05);
    map.apply_ba_update(update).unwrap();
    assert!(map.full_ba_snapshot().marginal_prior().is_none());
}

/// [`sampled_imu_edge`] over `[t0, t0 + 0.1]`, so a chain of them is
/// contiguous in time and a keyframe between two can be removed.
fn timed_imu_edge(prev: usize, curr: usize, t0: f64) -> ImuFactor {
    let mut edge = sampled_imu_edge(prev, curr);
    for sample in &mut edge.raw_samples {
        sample.timestamp += t0;
    }
    (edge.t0, edge.t1) = (t0, t0 + 0.1);
    edge
}

/// A keyframe removed between a solve's capture and its merge may be one the
/// captured prior was eliminated over: here the removal clears the stored
/// prior on 30 (the edge 90 -> 30 into it is merged away), and the merge must
/// not write the captured prior back.
#[test]
fn a_merge_does_not_restore_a_prior_a_removal_cleared() {
    let ids = [80, 10, 90, 30, 120, 60];
    let timed = ids
        .windows(2)
        .enumerate()
        .map(|(k, w)| timed_imu_edge(w[0], w[1], 0.1 * k as f64))
        .collect();
    let mut map = noisy_inertial_fixture_with(&ids, timed);
    map.apply_ba_update(marginal_solve(&map, &marginal_params(3)))
        .unwrap();
    assert_eq!(
        map.full_ba_snapshot().marginal_prior().map(|p| p.frame_idx),
        Some(30)
    );
    let update = marginal_solve(&map, &marginal_params(3));
    assert!(matches!(next_prior(&update), Some(p) if p.frame_idx == 30));
    map.remove_keyframe(90).unwrap();
    assert!(map.full_ba_snapshot().marginal_prior().is_none());
    map.apply_ba_update(update).unwrap();
    assert!(map.full_ba_snapshot().marginal_prior().is_none());
}

pub(crate) fn rotation_state() -> OnlineCalibrationConfig {
    OnlineCalibrationConfig {
        camera_rotation: Some(crate::mapping::ba::online_calibration::RotationSlicePrior {
            step_sigma_deg: 0.05,
            value_sigma_deg: 1.0,
        }),
        ..OnlineCalibrationConfig::default()
    }
}

/// An estimate carried from one solve, as the worker holds it.
fn carried_rotation(config: &OnlineCalibrationConfig, theta: Vec3F64) -> OnlineCalibrationState {
    use crate::mapping::ba::calibration_states::{Calibration, Layout};
    OnlineCalibrationState::default().advanced(
        config,
        &Layout::online(config, 1),
        &Calibration {
            values: theta.to_array().to_vec(),
        },
        false,
    )
}

/// With every state off the calibrated entry is the plain one: it never
/// reaches the bordered solver, carries no estimate, and merges to the plain
/// solver's fingerprint whatever estimate it is handed.
#[test]
fn no_calibration_state_takes_the_plain_solver() {
    use crate::mapping::ba::schur::CALIBRATED_SOLVES;
    let inertial = noisy_inertial_fixture();
    let carried = carried_rotation(&rotation_state(), Vec3F64::new(0.01, 0.0, 0.0));
    let before = CALIBRATED_SOLVES.with(|count| count.get());
    let update = run_local_inertial_ba_calibrated(
        inertial.ba_snapshot(&local_window(&inertial)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &LocalBaParams::default(),
        &carried,
    );
    assert_eq!(CALIBRATED_SOLVES.with(|count| count.get()), before);
    assert!(update.online_calibration.is_none());
    let stats = update.solve_stats().unwrap();
    assert_eq!(
        (stats.calibration_gated, stats.calibration_columns),
        (false, 0)
    );
    assert_eq!(merged_fingerprint(&inertial, update), 0x6e56_9e3d_3e79_ff23);

    // And a state on does reach it.
    let params = LocalBaParams {
        online_calibration: rotation_state(),
        ..LocalBaParams::default()
    };
    let update = run_local_inertial_ba_calibrated(
        inertial.ba_snapshot(&local_window(&inertial)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &params,
        &carried,
    );
    assert_eq!(CALIBRATED_SOLVES.with(|count| count.get()), before + 1);
    assert!(update.online_calibration.is_some());
}

const CRUISE_EDGE_SEC: f64 = 0.1;
const CRUISE_SPEED: f64 = 2.0;

/// Cruise keyframe `id` imaging `points` exactly on its first features.
fn cruise_keyframe(id: usize, points: &[Vec3F64]) -> Keyframe {
    cruise_keyframe_of(id, points, points.len())
}

/// [`cruise_keyframe`] with `features` features in all.
fn cruise_keyframe_of(id: usize, points: &[Vec3F64], features: usize) -> Keyframe {
    let mut frame = test_frame(id, vec![[0; 32]; features]);
    let x = CRUISE_SPEED * CRUISE_EDGE_SEC * id as f64;
    for (feature, point) in points.iter().enumerate() {
        frame.features.keypoints_xy[feature] = [
            (200.0 * (point.x - x) / point.z + 320.0) as f32,
            (200.0 * point.y / point.z + 240.0) as f32,
        ];
    }
    frame.pose_world_to_cam.translation.x = -x;
    let mut keyframe = Keyframe::from_frame(frame);
    keyframe.velocity_world = Vec3F64::new(CRUISE_SPEED, 0.0, 0.0);
    keyframe
}

/// The IMU edge from cruise keyframe `k` to `k + 1`, measured by a body
/// whose true extrinsic is the factory one (identity) turned by the primary
/// rotation offset `theta`: `T_bc = Exp(−θ)`.
fn cruise_edge(k: usize, gravity: Vec3F64, theta: Vec3F64) -> ImuFactor {
    let calib = ImuNoise {
        gyro_noise: 1.7e-4,
        accel_noise: 2e-3,
        gyro_bias_noise: 2e-5,
        accel_bias_noise: 3e-3,
    };
    let accel = SO3F64::exp(theta * -1.0) * (gravity * -1.0);
    let t0 = CRUISE_EDGE_SEC * k as f64;
    let samples: Vec<ImuMeasurement> = (0..=20)
        .map(|s| ImuMeasurement {
            timestamp: t0 + CRUISE_EDGE_SEC * s as f64 / 20.0,
            gyro: Vec3F64::ZERO,
            accel,
        })
        .collect();
    ImuFactor {
        prev_kf_idx: k,
        curr_kf_idx: k + 1,
        preintegrated: PreintegratedImu::from_measurements(
            ImuBias::default(),
            calib,
            &samples,
            t0,
            t0 + CRUISE_EDGE_SEC,
        ),
        raw_samples: samples,
        t0,
        t1: t0 + CRUISE_EDGE_SEC,
        bias_walk_extra_s: 0.0,
    }
}

/// `count` level keyframes cruising along x at 2 m/s, 0.1 s apart, twelve
/// landmarks imaged exactly, and IMU edges of a body turned by `theta`.
pub(crate) fn cruise_map(gravity: Vec3F64, theta: Vec3F64, count: usize) -> Map {
    cruise_map_biased(gravity, theta, count, ImuBias::default())
}

/// [`cruise_map`] with every keyframe at `bias`; the edges stay integrated
/// at the zero bias.
fn cruise_map_biased(gravity: Vec3F64, theta: Vec3F64, count: usize, bias: ImuBias) -> Map {
    let points: Vec<Vec3F64> = (0..12)
        .map(|i| {
            Vec3F64::new(
                (i % 4) as f64 * 0.4 - 0.6,
                (i / 4) as f64 * 0.3 - 0.3,
                4.0 + (i % 3) as f64 * 0.5,
            )
        })
        .collect();
    let mut map = Map::new();
    for id in 0..count {
        let mut keyframe = cruise_keyframe(id, &points);
        keyframe.imu_bias = bias;
        map.insert_keyframe(keyframe).unwrap();
    }
    for (feature, point) in points.into_iter().enumerate() {
        let id = map
            .insert_landmark(LandmarkSeed {
                position: point,
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: feature,
                },
            })
            .unwrap();
        for kf in 1..count {
            map.link_observation(kf, feature, id).unwrap();
        }
    }
    map.apply_insertion(MapInsertion {
        imu_factors: (0..count - 1)
            .map(|k| cruise_edge(k, gravity, theta))
            .collect(),
        ..Default::default()
    })
    .unwrap();
    map
}

/// With the primary rotation state on, the solve reads the extrinsic
/// `T_bc · Exp(−θ)`, so the boundary prior must be formed there too. The
/// data are exact at θ = 0.2°, so that prior's gradient at the solved state
/// is small; formed at the factory extrinsic (the same data solved without
/// the state), the velocity residual `g·θ·dt` makes it far larger.
#[test]
fn the_boundary_prior_is_formed_at_the_calibrated_extrinsic() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let theta = Vec3F64::new(0.2f64.to_radians(), 0.0, 0.0);
    let map = cruise_map(gravity, theta, 5);
    let config = rotation_state();
    let params = LocalBaParams {
        boundary: BoundaryPrior::Marginal(FrozenPoseSigma::default()),
        online_calibration: config,
        ..LocalBaParams::default()
    };
    let update = run_local_inertial_ba_calibrated(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        gravity,
        &[],
        &[],
        &params,
        &carried_rotation(&config, theta),
    );
    let gradient = |update: &BaUpdate| {
        let prior = next_prior(update).expect("the fallback prior");
        prior.rhs.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    };
    let worst = gradient(&update);
    assert!(worst < 1.0, "prior gradient {worst:.3e}");

    // The same data without the state: the prior is formed at the factory
    // extrinsic (1.1 against 9.5e-3 when written).
    let factory = run_local_inertial_ba_with(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        gravity,
        &[],
        &[],
        &LocalBaParams {
            online_calibration: OnlineCalibrationConfig::default(),
            ..params
        },
    );
    let at_factory = gradient(&factory);
    assert!(
        at_factory > 50.0 * worst,
        "prior gradient {at_factory:.3e} at the factory extrinsic, {worst:.3e} calibrated"
    );
}

/// One calibrated solve of `map`'s local window from `carried`, with the
/// marginal boundary.
fn calibrated_marginal_solve(
    map: &Map,
    gravity: Vec3F64,
    config: OnlineCalibrationConfig,
    carried: &OnlineCalibrationState,
) -> BaUpdate {
    let params = LocalBaParams {
        boundary: BoundaryPrior::Marginal(FrozenPoseSigma::default()),
        online_calibration: config,
        ..LocalBaParams::default()
    };
    run_local_inertial_ba_calibrated(
        map.ba_snapshot(&local_window(map)),
        &camera(),
        None,
        gravity,
        &[],
        &[],
        &params,
        carried,
    )
}

/// A stored prior on the boundary keyframe absorbed the boundary edge under
/// the calibration of the solve that formed it. Under another calibration
/// that edge reads differently, so the prior is not reused; under the same
/// one it is.
#[test]
fn a_prior_formed_under_another_calibration_is_not_reused() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let theta = Vec3F64::new(0.2f64.to_radians(), 0.0, 0.0);
    let mut map = cruise_map(gravity, theta, 5);
    let config = rotation_state();
    let first = calibrated_marginal_solve(&map, gravity, config, &carried_rotation(&config, theta));
    let solved = first.online_calibration.clone().unwrap();
    let stored = next_prior(&first).expect("the fallback prior").clone();
    map.apply_ba_update(first).unwrap();

    let same = calibrated_marginal_solve(&map, gravity, config, &solved);
    assert_eq!(next_prior(&same).map(|p| p.rhs), Some(stored.rhs));

    let moved = carried_rotation(&config, theta * 1.25);
    let other = calibrated_marginal_solve(&map, gravity, config, &moved);
    let formed = next_prior(&other).expect("the fallback prior");
    assert_ne!(formed.rhs, stored.rhs);
}

/// `map` with a stored prior of unit information on keyframe `slot`, at its
/// state.
fn with_unit_prior(mut map: Map, slot: usize) -> Map {
    let kf = &map.keyframes()[slot];
    let mut info = [0.0; 225];
    for d in 0..15 {
        info[d * 16] = 1.0;
    }
    let prior = MarginalPrior {
        frame_idx: kf.frame.idx,
        world_epoch: map.world_epoch(),
        lin_point: ViBaKeyframe {
            pose: kf.frame.pose_world_to_cam,
            velocity: kf.velocity_world,
            bias: kf.imu_bias,
            fixed: false,
        },
        info,
        rhs: [0.0; 15],
        constant: 0.0,
        calibration: Default::default(),
    };
    let mut update = map.full_ba_snapshot().into_update();
    update.prior_update = PriorUpdate::Set(Box::new(prior));
    map.apply_ba_update(update).unwrap();
    map
}

/// A prior two keyframes behind the boundary is walked forward over the
/// snapshot's interior edges, which are not gyro-corrected: with the gyro
/// state on that walk would mix the two models, so it is refused and the
/// solve falls back as it does with no prior. The rotation state alone
/// still walks.
#[test]
fn the_prior_chain_is_not_walked_with_the_gyro_state_on() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let start = OnlineCalibrationState::default();
    let gyro = OnlineCalibrationConfig {
        gyro_intrinsics: Some(
            crate::mapping::ba::online_calibration::GyroIntrinsicsPrior { sigma: 0.005 },
        ),
        ..OnlineCalibrationConfig::default()
    };
    for (config, walks) in [(gyro, false), (rotation_state(), true)] {
        let map = cruise_map(gravity, Vec3F64::ZERO, 5);
        let fallback = calibrated_marginal_solve(&map, gravity, config, &start);
        // Exact data: every prior's gradient is zero, its information is not.
        let fallback = next_prior(&fallback).expect("the fallback prior").info;
        let map = with_unit_prior(map, 0);
        let carried = calibrated_marginal_solve(&map, gravity, config, &start);
        let carried = next_prior(&carried).expect("a prior").info;
        assert_eq!(carried != fallback, walks, "{config:?}");
    }
}

/// The public entry does not carry an estimate, so it does not solve a
/// window with a calibration state on rather than solve it without one.
#[test]
fn the_public_entry_refuses_online_calibration() {
    let inertial = noisy_inertial_fixture();
    let params = LocalBaParams {
        online_calibration: rotation_state(),
        ..LocalBaParams::default()
    };
    let update = run_local_inertial_ba_with(
        inertial.ba_snapshot(&local_window(&inertial)),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &params,
    );
    assert!(update.solve_stats().is_none());
    assert!(update.online_calibration.is_none());
}

/// A stored prior on the boundary edge's frozen keyframe, formed under the
/// factory calibration: one elimination step would join it with the edge
/// read under the carried one and stamp the mix as carried. It falls back,
/// as with no prior.
#[test]
fn an_adjacent_prior_under_another_calibration_falls_back() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let config = rotation_state();
    let carried = carried_rotation(&config, Vec3F64::new(0.2f64.to_radians(), 0.0, 0.0));
    let map = cruise_map(gravity, Vec3F64::ZERO, 5);
    let fallback = calibrated_marginal_solve(&map, gravity, config, &carried);
    let fallback = next_prior(&fallback).expect("the fallback prior").info;
    let map = with_unit_prior(map, 1);
    let adjacent = calibrated_marginal_solve(&map, gravity, config, &carried);
    let adjacent = next_prior(&adjacent).expect("a prior").info;
    assert_eq!(adjacent, fallback);
}

/// A gated solve at a zero carried gyro correction needs no gyro derivative,
/// so it keeps each edge's stored preintegration with its first-order bias
/// correction, as the plain solve: its result and its boundary prior are
/// the plain solve's, bit for bit. Here the keyframes' gyro bias is 1e-3 off
/// the edges', and two free keyframes of three hold the gate closed.
#[test]
fn a_gated_zero_gyro_solve_keeps_the_stored_preintegrations() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let bias = ImuBias {
        gyro: Vec3F64::new(1e-3, -1e-3, 5e-4),
        accel: Vec3F64::ZERO,
    };
    let map = cruise_map_biased(gravity, Vec3F64::ZERO, 3, bias);
    let gyro = OnlineCalibrationConfig {
        gyro_intrinsics: Some(
            crate::mapping::ba::online_calibration::GyroIntrinsicsPrior { sigma: 0.005 },
        ),
        ..OnlineCalibrationConfig::default()
    };
    let calibrated =
        calibrated_marginal_solve(&map, gravity, gyro, &OnlineCalibrationState::default());
    assert!(calibrated.solve_stats().unwrap().calibration_gated);
    let plain = run_local_inertial_ba_with(
        map.ba_snapshot(&local_window(&map)),
        &camera(),
        None,
        gravity,
        &[],
        &[],
        &marginal_params(LocalBaParams::default().active_keyframes),
    );
    for (a, b) in calibrated.keyframes.iter().zip(&plain.keyframes) {
        assert_eq!(a.pose_world_to_cam.rotation, b.pose_world_to_cam.rotation);
        assert_eq!(
            a.pose_world_to_cam.translation,
            b.pose_world_to_cam.translation
        );
        assert_eq!(a.velocity_world, b.velocity_world);
    }
    let prior = |update: &BaUpdate| next_prior(update).map(|p| (p.info, p.rhs));
    assert_eq!(prior(&calibrated), prior(&plain));
}

#[test]
fn active_start_without_anchors_is_len_minus_active() {
    for len in 0..12 {
        let ids: Vec<usize> = (0..len).map(|i| 10 * i + 1).collect();
        let mut map = Map::new();
        for &id in &ids {
            map.insert_keyframe(Keyframe::from_frame(test_frame(id, vec![[0; 32]; 1])))
                .unwrap();
        }
        for active in 0..12 {
            assert_eq!(
                active_start(map.keyframes(), active),
                len.saturating_sub(active),
                "len {len}, active {active}"
            );
        }
    }
}

#[test]
fn an_anchor_does_not_count_toward_active_keyframes() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|slot, kf| kf.anchor = slot >= 3);
    assert_eq!(active_start(map.keyframes(), 1), 2);
    assert_eq!(active_start(map.keyframes(), 3), 0);
    map.edit_keyframes_for_test(|slot, kf| kf.anchor = slot == 2);
    assert_eq!(active_start(map.keyframes(), 2), 3);
    assert_eq!(active_start(map.keyframes(), 3), 1);
}

/// An anchor is never active: it enters the window only as fixed context of
/// the landmarks the active keyframes observe, and its own landmarks stay out.
#[test]
fn an_anchor_enters_the_local_window_only_as_context() {
    let mut map = Map::new();
    for id in [50, 40, 30, 20, 10] {
        map.insert_keyframe(Keyframe::from_frame(test_frame(id, vec![[0; 32]; 2])))
            .unwrap();
    }
    map.edit_keyframes_for_test(|_, kf| kf.anchor = [30, 10].contains(&kf.frame.idx));
    let seed = |keyframe_idx| LandmarkSeed {
        position: Vec3F64::new(0.0, 0.0, 5.0),
        color: [0; 3],
        reference: ObservationKey {
            keyframe_idx,
            feature_idx: 0,
        },
    };
    let shared = map.insert_landmark(seed(30)).unwrap();
    map.link_observation(20, 1, shared).unwrap();
    map.insert_landmark(seed(10)).unwrap();

    let window = local_window(&map);
    // Active: 20, 40, 50 (the three newest non-anchors). 30 shares a landmark
    // with 20; 10 observes only its own.
    assert_eq!(window.keyframe_slots, vec![0, 1, 2, 3]);
    assert_eq!(window.landmark_ids, vec![shared]);
}

/// A window [tracked, anchor, anchor, tracked] behind fixed context, the
/// tracked pair bridged by one IMU edge, solves and leaves both anchors bit
/// for bit as they were.
#[test]
fn an_anchor_in_the_window_keeps_its_pose_bit_equal() {
    let mut map = fixture();
    map.edit_keyframes_for_test(|slot, kf| {
        kf.anchor = slot == 2 || slot == 3;
        kf.velocity_world = Vec3F64::new(0.1 * slot as f64, 0.0, 0.0);
        kf.imu_bias.accel.x = 0.01 * slot as f64;
    });
    map.apply_insertion(MapInsertion {
        imu_factors: vec![imu_edge(KF_IDS[1], KF_IDS[4])],
        ..Default::default()
    })
    .unwrap();
    let params = LocalBaParams {
        active_keyframes: 2,
        ..LocalBaParams::default()
    };
    let window = local_window_of(&map, params.active_keyframes, []);
    assert_eq!(window.keyframe_slots, vec![0, 1, 2, 3, 4]);
    let anchors = |map: &Map| {
        KF_IDS[2..4]
            .iter()
            .map(|id| format!("{:?}", map.get_keyframe(*id)))
            .collect::<Vec<_>>()
    };
    let only_tracked_moved = |corrections: &[KeyframeBaCorrection]| {
        !corrections.is_empty()
            && corrections
                .iter()
                .all(|c| [KF_IDS[1], KF_IDS[4]].contains(&c.kf_idx))
    };
    let before = anchors(&map);

    let visual = run_local_ba_with(map.ba_snapshot(&window), &camera(), &params);
    let mut solved = map.clone();
    let result = solved.apply_ba_update(visual).unwrap();
    assert!(only_tracked_moved(&result.keyframe_corrections));
    assert_eq!(anchors(&solved), before);

    let inertial = run_local_inertial_ba_with(
        map.ba_snapshot(&window),
        &camera(),
        None,
        Vec3F64::ZERO,
        &[],
        &[],
        &params,
    );
    let result = map.apply_ba_update(inertial).unwrap();
    assert!(only_tracked_moved(&result.keyframe_corrections));
    assert_eq!(anchors(&map), before);
}

/// A cruise map solved over keyframes 0..=4, its newest 2 cm off in y so the
/// solve moves it, and keyframes 5 and 6 inserted during that solve tracked
/// from it, at a seed 0.3 m/s fast, with one landmark of their own
/// (referenced by 5). Keyframe 5 is an anchor or a re-seeded segment's first
/// keyframe (the 4 -> 5 edge then its bridge) as asked. Returns the live
/// map, the solve, and that landmark.
fn stale_cruise(
    merge: LocalBaMerge,
    anchor_five: bool,
    segment_start_five: bool,
) -> (Map, BaUpdate, usize) {
    let params = LocalBaParams {
        merge,
        ..LocalBaParams::default()
    };
    stale_cruise_with(&params, anchor_five, segment_start_five)
}

/// [`stale_cruise`] solved with `params`.
fn stale_cruise_with(
    params: &LocalBaParams,
    anchor_five: bool,
    segment_start_five: bool,
) -> (Map, BaUpdate, usize) {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let mut map = cruise_map(gravity, Vec3F64::ZERO, 5);
    map.edit_keyframes_for_test(|_, kf| {
        if kf.frame.idx == 4 {
            kf.frame.pose_world_to_cam.translation.y += 0.02;
        }
    });
    let update = run_local_inertial_ba_with(
        map.ba_snapshot(&local_window_of(&map, params.active_keyframes, [])),
        &camera(),
        None,
        gravity,
        &[],
        &[],
        params,
    );
    let points: Vec<Vec3F64> = (0..12)
        .map(|i| {
            Vec3F64::new(
                (i % 4) as f64 * 0.4 - 0.6,
                (i / 4) as f64 * 0.3 - 0.3,
                4.0 + (i % 3) as f64 * 0.5,
            )
        })
        .collect();
    let landmarks = map.map_points().len();
    for id in [5, 6] {
        let mut kf = cruise_keyframe_of(id, &points, 13);
        kf.frame.pose_world_to_cam.translation.y += 0.02;
        kf.velocity_world = Vec3F64::new(CRUISE_SPEED + 0.3, 0.0, 0.0);
        kf.anchor = anchor_five && id == 5;
        kf.segment_start = segment_start_five && id == 5;
        map.insert_keyframe(kf).unwrap();
        for landmark in 0..landmarks {
            map.link_observation(id, landmark, landmark).unwrap();
        }
    }
    let own = map
        .insert_landmark(LandmarkSeed {
            position: Vec3F64::new(0.9, 0.05, 4.2),
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 5,
                feature_idx: 12,
            },
        })
        .unwrap();
    map.link_observation(6, 12, own).unwrap();
    map.apply_insertion(MapInsertion {
        imu_factors: vec![
            cruise_edge(4, gravity, Vec3F64::ZERO),
            cruise_edge(5, gravity, Vec3F64::ZERO),
        ],
        ..Default::default()
    })
    .unwrap();
    (map, update, own)
}

/// Pose, velocity and bias `[b_g b_a]` of live keyframe `idx`.
fn live_state(map: &Map, idx: usize) -> Option<(Pose3d, Vec3F64, [Vec3F64; 2])> {
    let kf = map.get_keyframe(idx)?;
    let bias = [kf.imu_bias.gyro, kf.imu_bias.accel];
    Some((kf.frame.pose_world_to_cam, kf.velocity_world, bias))
}

fn carried(result: &crate::mapping::map::LocalBaMergeResult) -> Vec<usize> {
    result
        .keyframe_corrections
        .iter()
        .filter(|c| c.propagated)
        .map(|c| c.kf_idx)
        .collect()
}

/// Knob off, the keyframes inserted during the solve are left exactly as
/// they were, and so is the map's state but for the solved window.
#[test]
fn a_snapshot_only_merge_leaves_newer_keyframes_untouched() {
    assert_eq!(LocalBaParams::default().merge, LocalBaMerge::SnapshotOnly);
    let (mut map, update, own) = stale_cruise(LocalBaMerge::SnapshotOnly, false, false);
    let before = [live_state(&map, 5), live_state(&map, 6)];
    let landmark = map.map_points()[own].position;
    let result = map.apply_ba_update(update).unwrap();
    assert!(!result.keyframe_corrections.is_empty());
    assert!(carried(&result).is_empty());
    assert_eq!([live_state(&map, 5), live_state(&map, 6)], before);
    assert_eq!(map.map_points()[own].position, landmark);
}

/// Knob on, the correction of keyframe 4 is carried to 5 and 6: their
/// tracked pose relative to 4 is kept, the crossing edge starts with no
/// velocity residual, the bias is 4's, and 5's own landmark moves with it.
#[test]
fn a_propagating_merge_carries_the_correction_to_newer_keyframes() {
    let gravity = Vec3F64::new(0.0, 9.81, 0.0);
    let (mut map, update, own) = stale_cruise(LocalBaMerge::PropagateToNewer, false, false);
    let (four_before, ..) = live_state(&map, 4).unwrap();
    let (five_before, ..) = live_state(&map, 5).unwrap();
    let landmark_in_five = five_before.transform_point(&map.map_points()[own].position);
    let result = map.apply_ba_update(update).unwrap();

    let (four, v4, b4) = live_state(&map, 4).unwrap();
    let (five, v5, b5) = live_state(&map, 5).unwrap();
    assert!((four.translation - four_before.translation).length() > 1e-4);
    let relative = |a: &Pose3d, b: &Pose3d| Pose3d::between(a, b);
    let (after, before) = (relative(&four, &five), relative(&four_before, &five_before));
    assert!((after.translation - before.translation).length() < 1e-12);
    let rotation_gap = after
        .rotation
        .to_cols_array()
        .iter()
        .zip(before.rotation.to_cols_array())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(rotation_gap < 1e-12, "{rotation_gap:.3e}");
    let edge = &map
        .imu_factors()
        .iter()
        .find(|f| f.prev_kf_idx == 4 && f.curr_kf_idx == 5)
        .unwrap()
        .preintegrated;
    let nav = |pose_cw, velocity, bias: [Vec3F64; 2]| kornia_factors::inertial::NavState {
        pose_cw,
        velocity,
        bias: ImuBias {
            gyro: bias[0],
            accel: bias[1],
        },
    };
    let (res, _, _) = preintegration::residual_and_jacobians(
        nav(&four, v4, b4),
        nav(&five, v5, b5),
        edge,
        &gravity,
        None,
    );
    let r_v = res.fixed_rows::<3>(3).norm();
    assert!(r_v < 1e-9, "crossing r_v {r_v:.3e} m/s");
    assert_eq!(b5, b4);
    assert_eq!(live_state(&map, 6).unwrap().2, b4);
    let moved = five.transform_point(&map.map_points()[own].position);
    assert!((moved - landmark_in_five).length() < 1e-9);
    assert_eq!(carried(&result), [5, 6]);
}

/// An anchor among the newer keyframes stops the propagation before it.
#[test]
fn a_propagating_merge_does_not_cross_an_anchor() {
    let (mut map, update, _) = stale_cruise(LocalBaMerge::PropagateToNewer, true, false);
    let before = [live_state(&map, 5), live_state(&map, 6)];
    let result = map.apply_ba_update(update).unwrap();
    assert!(carried(&result).is_empty());
    assert_eq!([live_state(&map, 5), live_state(&map, 6)], before);
}

/// A bridged re-seed's first keyframe stops the propagation, so neither it
/// nor anything after it takes the old window's correction.
#[test]
fn a_propagating_merge_stops_at_a_bridged_segment_start() {
    let (mut map, update, _) = stale_cruise(LocalBaMerge::PropagateToNewer, false, true);
    assert!(
        map.imu_factors()
            .iter()
            .any(|f| f.prev_kf_idx == 4 && f.curr_kf_idx == 5),
        "the bridge edge reaches 5"
    );
    let before = [live_state(&map, 5), live_state(&map, 6)];
    let result = map.apply_ba_update(update).unwrap();
    assert!(carried(&result).is_empty());
    assert_eq!([live_state(&map, 5), live_state(&map, 6)], before);
}

/// A snapshot from another world frame is still refused wholesale.
#[test]
fn a_propagating_merge_still_rejects_another_world_epoch() {
    let (mut map, update, _) = stale_cruise(LocalBaMerge::PropagateToNewer, false, false);
    map.advance_world_epoch_for_test();
    let before = map.state_fingerprint_for_test();
    assert!(matches!(
        map.apply_ba_update(update),
        Err(BaUpdateError::ObsoleteWorldFrame)
    ));
    assert_eq!(map.state_fingerprint_for_test(), before);
}

/// With a marginal boundary the prior lands on the window's oldest active
/// keyframe, older than any carried one: propagating stores the prior the
/// snapshot-only merge stores, bit for bit.
#[test]
fn a_propagating_merge_leaves_the_stored_prior_bit_equal() {
    use crate::mapping::ba::marginalization::{BoundaryPrior, FrozenPoseSigma};
    let stored = |merge| {
        let params = LocalBaParams {
            merge,
            boundary: BoundaryPrior::Marginal(FrozenPoseSigma::default()),
            ..LocalBaParams::default()
        };
        let (mut map, update, _) = stale_cruise_with(&params, false, false);
        let result = map.apply_ba_update(update).unwrap();
        (format!("{:?}", map.marginal_prior()), carried(&result))
    };
    let (snapshot_only, none) = stored(LocalBaMerge::SnapshotOnly);
    let (propagating, carried_ids) = stored(LocalBaMerge::PropagateToNewer);
    assert!(snapshot_only.starts_with("Some("), "{snapshot_only}");
    assert!(none.is_empty());
    assert_eq!(carried_ids, [5, 6]);
    assert_eq!(propagating, snapshot_only);
}

/// Ids need not grow with insertion: after a snapshot of the fixture's
/// `[80, 10, 90, 30, 120]`, a keyframe 70 inserted during the solve is the
/// newer one, and 120, inserted last, is the correction it takes.
#[test]
fn a_propagating_merge_follows_insertion_order_not_ids() {
    let mut map = fixture();
    let params = LocalBaParams {
        merge: LocalBaMerge::PropagateToNewer,
        ..LocalBaParams::default()
    };
    let update = run_local_ba_with(map.ba_snapshot(&local_window(&map)), &camera(), &params);
    map.insert_keyframe(Keyframe::from_frame(test_frame(70, vec![[0; 32]; 14])))
        .unwrap();
    map.apply_insertion(MapInsertion {
        imu_factors: vec![imu_edge(KF_IDS[4], 70)],
        ..Default::default()
    })
    .unwrap();
    let result = map.apply_ba_update(update).unwrap();
    let solved: Vec<usize> = result
        .keyframe_corrections
        .iter()
        .filter(|c| !c.propagated)
        .map(|c| c.kf_idx)
        .collect();
    assert!(solved.contains(&KF_IDS[4]), "{solved:?}");
    assert_eq!(carried(&result), [70]);
}
