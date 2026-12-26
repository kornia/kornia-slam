use std::path::PathBuf;

use kornia_3d::camera::PinholeCamera;
use kornia_algebra::Vec3F64;
use kornia_image::ImageSize;

use super::*;
use crate::frontend::OrbFrontend;
use crate::frontend::tests::synthetic_pair;
use crate::loop_closure::LoopGraphSettings;
use crate::loop_closure::place_recognition::{Vocabulary, VocabularyLoadError};
use crate::mapping::LocalMappingMode;

#[test]
fn formats_compact_imu_init_gate() {
    assert_eq!(
        format_imu_init_gate(12, Some(12), Some(32), 7, 10, 1.05, 1.0),
        "[imu_init_gate] start_idx=12 first_idx=Some(12) last_idx=Some(32) kfs=7/10 imu_time=1.05/1.0s"
    );
}

fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 435.0,
        fy: 435.0,
        cx: 188.0,
        cy: 120.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

/// Size of the [`synthetic_pair`] images the tests feed.
const IMAGE_SIZE: ImageSize = ImageSize {
    width: 376,
    height: 240,
};

fn mono_rig() -> SensorRig {
    SensorRig::mono(camera(), IMAGE_SIZE)
}

fn stereo_imu_rig() -> SensorRig {
    SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11).with_imu(Pose3d::IDENTITY)
}

fn config(cameras: CameraSelection, imu: bool, loop_closing: LoopClosingMode) -> SystemConfig {
    let mut config = SystemConfig {
        sensors: SensorSelection { cameras, imu },
        ..SystemConfig::default()
    };
    let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
        unreachable!()
    };
    orb.mapping.execution = LocalMappingMode::Synchronous;
    orb.loop_closing = loop_closing;
    config
}

#[test]
fn slam_system_refuses_a_vio_pipeline() {
    let config = SystemConfig {
        sensors: SensorSelection {
            cameras: CameraSelection::Stereo,
            imu: true,
        },
        pipeline: PipelineDefinition::Vio(Default::default()),
        ..SystemConfig::default()
    };
    assert!(matches!(
        SlamSystem::build(config, stereo_imu_rig()),
        Err(BuildError::Config(ConfigError::PipelineNotOrbSlam))
    ));
}

fn mono() -> SystemConfig {
    config(CameraSelection::Mono, false, LoopClosingMode::Disabled)
}

/// Deterministic texture of 4x4 blocks of noise, shifted left by `shift` pixels.
fn textured(shift: usize) -> Image<u8, 1> {
    synthetic_pair(376, 240, shift).1
}

/// Capture time of the `idx`-th frame, at 20 Hz.
fn stamp(idx: usize) -> f64 {
    idx as f64 * 0.05
}

fn imu_samples() -> Vec<ImuMeasurement> {
    (0..10)
        .map(|i| ImuMeasurement {
            timestamp: i as f64 * 0.005,
            gyro: Vec3F64::ZERO,
            accel: Vec3F64::new(0.0, 0.0, 9.81),
        })
        .collect()
}

/// A vocabulary file, removed on drop.
struct SavedVocabulary(PathBuf);

impl Drop for SavedVocabulary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A vocabulary trained on the texture's descriptors, saved where a
/// configuration can name it.
fn saved_vocabulary(name: &str) -> SavedVocabulary {
    let features = OrbFrontend::new(mono().orb_detector(), &mono_rig(), None, false)
        .prepare_image(0, &textured(0))
        .unwrap()
        .features;
    let descriptors: Vec<_> = features
        .descriptors
        .iter()
        .map(|d| kornia_bow::orb_slam3::pack_orb_descriptor(&d.0))
        .collect();
    let path = std::env::temp_dir().join(format!(
        "kornia-slam-system-{}-{name}.bin",
        std::process::id()
    ));
    Vocabulary::train(&descriptors, 1)
        .unwrap()
        .save(path.to_str().unwrap())
        .unwrap();
    SavedVocabulary(path)
}

#[test]
fn build_validates_programmatic_configs() {
    let config = SystemConfig {
        version: 2,
        ..mono()
    };
    assert!(matches!(
        SlamSystem::build(config, stereo_imu_rig()),
        Err(BuildError::Config(ConfigError::UnsupportedVersion { .. }))
    ));
}

#[test]
fn build_rejects_sensors_the_rig_lacks() {
    let stereo = config(CameraSelection::Stereo, false, LoopClosingMode::Disabled);
    assert!(matches!(
        SlamSystem::build(stereo, mono_rig()),
        Err(BuildError::Config(ConfigError::MissingSensor(
            "stereo cameras"
        )))
    ));
}

#[test]
fn build_restricts_the_rig_to_selected_sensors() {
    let system = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    assert_eq!(system.rig().cameras().len(), 1);
    assert!(system.rig().imu.is_none());
}

#[test]
fn build_reports_a_missing_vocabulary() {
    let missing = PathBuf::from("/nonexistent/ORBvoc.bin");
    let enabled = config(
        CameraSelection::Stereo,
        false,
        LoopClosingMode::Enabled {
            vocabulary: missing.clone(),
            graph: LoopGraphSettings::default(),
            execution: LoopClosingExecution::default(),
        },
    );
    match SlamSystem::build(enabled, stereo_imu_rig()) {
        Err(BuildError::Vocabulary(VocabularyLoadError { path, .. })) => {
            assert_eq!(path, missing)
        }
        other => panic!("expected a vocabulary error, got {:?}", other.err()),
    }
}

#[test]
fn loop_closing_constructs_only_when_enabled() {
    let disabled = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    assert!(disabled.loop_closer.is_none());

    let vocabulary = saved_vocabulary("loop-closing");
    let enabled = |imu| {
        let config = config(
            CameraSelection::Stereo,
            imu,
            LoopClosingMode::Enabled {
                vocabulary: vocabulary.0.clone(),
                graph: LoopGraphSettings::default(),
                execution: LoopClosingExecution::default(),
            },
        );
        SlamSystem::build(config, stereo_imu_rig()).unwrap()
    };
    let stereo = enabled(false).loop_closer.unwrap();
    assert!(!stereo.correction_requires_imu());
    assert!(enabled(true).loop_closer.unwrap().correction_requires_imu());
}

#[test]
fn disabled_imu_input_is_ignored() {
    let samples = imu_samples();
    let image = textured(0);

    let mut visual = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    visual.process_imu(&samples);
    visual.process_image(stamp(0), &image).unwrap();
    assert_eq!(visual.inertial.pending_sample_count(), 0);

    let inertial = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
    let mut inertial = SlamSystem::build(inertial, stereo_imu_rig()).unwrap();
    inertial.process_imu(&samples);
    inertial.process_image(stamp(0), &image).unwrap();
    assert_eq!(inertial.inertial.pending_sample_count(), samples.len());
}

#[test]
fn wheel_input_is_ignored_without_wheels() {
    use kornia_sensors::wheel::{DifferentialDrive, WheelMeasurement};
    let samples = [
        WheelMeasurement::ticks(0.0, [0, 0]),
        WheelMeasurement::ticks(0.01, [1, 1]),
    ];
    let mut plain = SlamSystem::build(mono(), mono_rig()).unwrap();
    plain.process_wheel(&samples);
    assert!(plain.wheel.is_none());
    assert!(plain.keyframe_job(true, 0).wheel_factors.is_empty());

    let drive = DifferentialDrive {
        wheel_radius: 0.05,
        track_width: 0.3,
        ticks_per_revolution: 1000.0,
    };
    let wheeled = SlamSystem::build(mono(), mono_rig().with_wheels(Pose3d::IDENTITY, drive));
    assert!(wheeled.unwrap().wheel.is_some());
}

#[test]
fn the_initializing_frame_is_reported_in_the_aligned_world() {
    let settings = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(settings, stereo_imu_rig()).unwrap();
    // Solve on the third stereo keyframe. The image drifts at constant speed
    // while gravity along the optical axis forces a change of world frame.
    system.keyframe_policy.min_frames_between = 1;
    system.keyframe_policy.max_frames_between = 1;
    let init = &mut system.inertial.initializer.config;
    init.min_keyframes = 3;
    init.min_time_sec = 0.08;
    for i in 0..3 {
        if i > 0 {
            let mut samples = imu_samples();
            for sample in &mut samples {
                sample.timestamp += stamp(i - 1);
            }
            system.process_imu(&samples);
        }
        let (left, right) = (textured(4 * i), textured(4 * i + 8));
        let frame = system.process_stereo(stamp(i), &left, &right).unwrap();
        assert_eq!(frame.status, TrackingStatus::KeyframeAccepted);
        assert!(frame.skip.is_none());
        assert_eq!(system.state.imu_initialized, i == 2);
        if system.state.imu_initialized {
            let pose = system.keyframe_poses_of(&[i]).get(i).unwrap();
            let delta = (pose.rotation - frame.pose_world_to_cam.rotation).to_cols_array();
            assert!(delta.iter().all(|v| v.abs() < 1e-9));
            assert!((pose.translation - frame.pose_world_to_cam.translation).length() < 1e-9);
        }
    }
}

#[test]
fn a_trajectory_anchor_keeps_the_reference_from_tracking() {
    let mut config = config(CameraSelection::Stereo, false, LoopClosingMode::Disabled);
    let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
        unreachable!()
    };
    orb.mapping.execution = LocalMappingMode::Asynchronous;
    let rig = SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11);
    let mut system = SlamSystem::build(config, rig).unwrap();
    let mut trajectory = KeyframeAnchoredTrajectory::default();

    let left = textured(0);
    let right = textured(8);
    let input = Capture::Stereo(&left, &right);
    let (tracked, anchor) = system
        .process_with_trajectory(stamp(0), input, &trajectory)
        .unwrap();
    assert_eq!(tracked.status, TrackingStatus::KeyframeAccepted);
    let reference = system.current_keyframe_idx().unwrap();
    let original = system
        .keyframe_poses_of(&[reference])
        .get(reference)
        .unwrap();
    assert_eq!(tracked.pose_world_to_cam, original);

    // Publish a keyframe correction after tracking, before the caller writes.
    let corrected = Pose3d::new(
        original.rotation,
        original.translation + Vec3F64::new(1.0, 0.0, 0.0),
    );
    {
        let _publication = system
            .map_publication_gate
            .as_ref()
            .unwrap()
            .lock()
            .unwrap();
        system
            .map
            .lock()
            .unwrap()
            .set_keyframe_pose_for_test(reference, corrected);
    }

    let live = system.keyframe_poses_of(&[reference]);
    let mut late_read = KeyframeAnchoredTrajectory::default();
    late_read.record(0, &tracked.pose_world_to_cam, Some(reference), &live);
    assert_eq!(late_read.final_poses(&live), (vec![(0, original)], 0));

    trajectory.record_anchor(0, anchor);
    assert_eq!(trajectory.final_poses(&live), (vec![(0, corrected)], 0));
    assert!(
        system
            .process_with_trajectory(stamp(0), input, &trajectory)
            .is_err()
    );
    assert_eq!(trajectory.frame_count(), 1);
}

#[test]
fn the_async_mapper_cannot_publish_during_trajectory_capture() {
    let mut config = mono();
    let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
        unreachable!()
    };
    orb.mapping.execution = LocalMappingMode::Asynchronous;
    let mut system = SlamSystem::build(config, mono_rig()).unwrap();
    let gate = Arc::clone(system.map_publication_gate.as_ref().unwrap());
    let image = textured(0);
    let (_, held) = system
        .process_capture(stamp(0), Capture::Mono(&image), |_, _| {
            matches!(gate.try_lock(), Err(std::sync::TryLockError::WouldBlock))
        })
        .unwrap();
    assert!(held);
    assert!(gate.try_lock().is_ok());
}

#[test]
fn a_rig_trajectory_without_a_reference_keeps_the_tracked_pose() {
    let rig = config(CameraSelection::Rig, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(rig.clone(), stereo_imu_rig()).unwrap();
    let mut plain = SlamSystem::build(rig, stereo_imu_rig()).unwrap();
    let mut trajectory = KeyframeAnchoredTrajectory::default();
    let dark = Image::from_size_val(IMAGE_SIZE, 0u8).unwrap();
    let images = [&dark, &dark];
    let expected = plain.process_rig(stamp(0), &images).unwrap();
    let (tracked, anchor) = system
        .process_with_trajectory(stamp(0), Capture::Rig(&images), &trajectory)
        .unwrap();
    assert_eq!(tracked.status, expected.status);
    assert_eq!(tracked.skip, expected.skip);
    assert_eq!(tracked.pose_world_to_cam, expected.pose_world_to_cam);
    assert_eq!(system.current_keyframe_idx(), None);
    trajectory.record_anchor(0, anchor);
    assert_eq!(trajectory.unreferenced(), 1);
    assert_eq!(
        trajectory.final_poses(&system.keyframe_poses()),
        (vec![(0, expected.pose_world_to_cam)], 1)
    );
}

#[test]
fn stereo_input_without_a_right_image_changes_nothing() {
    let stereo = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(stereo, stereo_imu_rig()).unwrap();
    let samples = imu_samples();
    let image = textured(0);
    system.process_imu(&samples);
    let err = system.process_image(stamp(0), &image).unwrap_err();
    assert!(matches!(err, ProcessError::StereoRequired));
    assert!(system.previous_image.is_none());
    assert!(system.frontend_observation().keypoints_xy.is_empty());

    let right = textured(8);
    assert!(system.process_stereo(stamp(0), &image, &right).is_ok());
    assert!(system.frontend_observation().stereo_matched.unwrap() > 0);
}

#[test]
fn a_mono_pipeline_rejects_a_stereo_pair() {
    let mut system = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    let (left, right) = (textured(0), textured(8));
    let err = system.process_stereo(stamp(0), &left, &right).unwrap_err();
    assert!(matches!(err, ProcessError::MonoPipeline));
    assert!(system.previous_image.is_none());
    assert!(system.frontend_observation().keypoints_xy.is_empty());
}

/// The selection, not the rig, decides the layout: a rectified pair opened
/// as a rig takes rig captures only, and a stereo pipeline refuses them.
#[test]
fn a_rectified_pair_selected_as_a_rig_needs_rig_captures() {
    let rig = config(CameraSelection::Rig, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(rig, stereo_imu_rig()).unwrap();
    let (left, right) = (textured(0), textured(8));
    let err = system.process_stereo(stamp(0), &left, &right).unwrap_err();
    assert!(matches!(err, ProcessError::RigRequired));
    let err = system.process_image(stamp(0), &left).unwrap_err();
    assert!(matches!(err, ProcessError::RigRequired));
    assert!(system.previous_image.is_none());

    let stereo = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(stereo, stereo_imu_rig()).unwrap();
    let err = system.process_rig(stamp(0), &[&left, &right]).unwrap_err();
    assert!(matches!(err, ProcessError::NotARig));
}

/// A rig that never bootstraps (a dark room) inserts no keyframe, yet must
/// not buffer IMU samples for as long as that lasts.
#[test]
fn imu_buffer_stays_bounded_while_bootstrap_keeps_failing() {
    let dark = Image::from_size_val(
        ImageSize {
            width: 376,
            height: 240,
        },
        0u8,
    )
    .unwrap();
    let frame_samples = |idx: usize| -> Vec<ImuMeasurement> {
        // 10 samples at 200 Hz ending at the frame's stamp.
        (0..10)
            .map(|k| ImuMeasurement {
                timestamp: idx as f64 * 0.05 - 0.045 + k as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect()
    };
    // Stereo: keypoints on the left, none matched on the right, so the
    // single-frame stereo bootstrap fails on too few stereo points. Mono:
    // no keypoints at all, so no bootstrap reference is ever held.
    let left = textured(0);
    for cameras in [CameraSelection::Stereo, CameraSelection::Mono] {
        let stereo = matches!(cameras, CameraSelection::Stereo);
        let config = config(cameras, true, LoopClosingMode::Disabled);
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        for idx in 0..400 {
            system.process_imu(&frame_samples(idx));
            let result = if stereo {
                system.process_stereo(stamp(idx), &left, &dark)
            } else {
                system.process_image(stamp(idx), &dark)
            }
            .unwrap();
            assert_eq!(result.status, TrackingStatus::Skipped);
            assert!(
                system.inertial.pending_sample_count() <= 10,
                "{cameras:?} frame {idx}: {} samples buffered",
                system.inertial.pending_sample_count()
            );
        }
    }
}

#[test]
fn a_frame_before_the_map_is_a_bootstrap_skip() {
    let mut system = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    let result = system.process_image(stamp(0), &textured(0)).unwrap();
    assert_eq!(result.status, TrackingStatus::Skipped);
    assert_eq!(result.skip, Some(SkipKind::Bootstrap));
}

#[test]
fn image_history_follows_successful_frames_only() {
    let mut system = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    let (first, second, third) = (textured(0), textured(2), textured(4));

    let result = system.process_image(stamp(0), &first).unwrap();
    // The first frame only becomes the bootstrap reference, yet still
    // becomes the previous image.
    assert_eq!(result.status, TrackingStatus::Skipped);
    assert_eq!(
        system.previous_image.as_ref().unwrap().as_slice(),
        first.as_slice()
    );

    assert!(system.process_image(f64::NAN, &second).is_err());
    assert_eq!(
        system.previous_image.as_ref().unwrap().as_slice(),
        first.as_slice()
    );

    system.process_image(stamp(2), &third).unwrap();
    assert_eq!(
        system.previous_image.as_ref().unwrap().as_slice(),
        third.as_slice()
    );
}

#[test]
fn frames_are_numbered_in_call_order_and_failures_keep_the_number() {
    let mut system = SlamSystem::build(mono(), stereo_imu_rig()).unwrap();
    let image = textured(0);
    assert!(system.process_image(f64::NAN, &image).is_err());
    assert_eq!(system.next_frame_idx, 0);
    for expected in 1..=3 {
        system.process_image(stamp(expected), &image).unwrap();
        assert_eq!(system.next_frame_idx, expected);
    }
}

#[test]
fn a_timestamp_that_does_not_advance_changes_nothing() {
    let config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
    let mut system = SlamSystem::build(config, mono_rig().with_imu(Pose3d::IDENTITY)).unwrap();
    let (first, second) = (textured(0), textured(1));
    system.process_imu(&imu_samples());
    system.process_image(stamp(2), &first).unwrap();
    // The first capture pruned the samples before it; these wait for the next.
    let later: Vec<ImuMeasurement> = imu_samples()
        .into_iter()
        .map(|sample| ImuMeasurement {
            timestamp: stamp(2) + 0.005 + sample.timestamp,
            ..sample
        })
        .collect();
    system.process_imu(&later);
    let buffered = system.inertial.pending_sample_count();
    assert!(buffered > 0);

    for repeated in [stamp(2), stamp(1)] {
        assert!(matches!(
            system.process_image(repeated, &second),
            Err(ProcessError::NonMonotonicTimestamp { .. })
        ));
        assert_eq!(system.next_frame_idx, 1);
        assert_eq!(
            system.previous_image.as_ref().unwrap().as_slice(),
            first.as_slice()
        );
        assert_eq!(system.inertial.latest_image_timestamp_sec, Some(stamp(2)));
        assert_eq!(system.inertial.pending_sample_count(), buffered);
    }

    system.process_image(stamp(3), &second).unwrap();
    assert_eq!(system.next_frame_idx, 2);
}

mod keyframe_evidence {
    use super::*;
    use crate::tracking::parallax::tests::{
        all_matches, camera, frame_seeing_points, map_with_keyframe_at,
    };
    use kornia_algebra::{Mat3F64, SO3F64};

    /// A system whose map holds keyframe 0 at the identity and keyframe 1, the
    /// tracking reference, at `ref_pose` observing nothing, with the camera
    /// tracked at `tracked` after the last keyframe 0.
    fn system_tracked_at(min_parallax_px: Option<f64>, tracked: Pose3d) -> SlamSystem {
        let mut config = mono();
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.keyframes.min_parallax_px = min_parallax_px;
        let mut system = SlamSystem::build(config, SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        let mut map = map_with_keyframe_at(Pose3d::IDENTITY);
        let ref_pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0));
        map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(1, ref_pose, &[])))
            .unwrap();
        *system.map.lock().unwrap() = map;
        system.state.last_keyframe_idx = Some(0);
        system.state.current_keyframe_idx = Some(1);
        system.state.pose_world_to_cam = tracked;
        system
    }

    #[test]
    fn measures_parallax_against_the_last_keyframe_at_the_tracked_pose() {
        // The head yawed 0.08 rad without moving: about 32 px of raw pixel
        // motion, zero parallax once the rotation is compensated.
        let yaw = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.08, 0.0)).matrix(),
            Vec3F64::ZERO,
        );
        let points = map_with_keyframe_at(Pose3d::IDENTITY)
            .map_points()
            .iter()
            .map(|mp| mp.position)
            .collect::<Vec<_>>();
        // The frame's own pose is the pre-tracking one, still at the keyframe;
        // the keypoints are where the tracked (yawed) camera sees the points.
        let mut frame = frame_seeing_points(7, yaw, &points);
        frame.pose_world_to_cam = Pose3d::IDENTITY;

        let system = system_tracked_at(Some(10.0), yaw);
        let evidence = system.keyframe_evidence(&frame, &yaw, 9, &all_matches());
        assert_eq!(evidence.curr_idx, 7);
        assert_eq!(evidence.last_keyframe_idx, Some(0));
        assert_eq!(evidence.tracked_inliers, 9);
        assert_eq!(evidence.n_ref_map_points, 0, "the reference is keyframe 1");
        let parallax = evidence
            .median_parallax_px
            .expect("measured against keyframe 0, which observes the matches");
        assert!(parallax < 1e-3, "{parallax}");

        let off = system_tracked_at(None, yaw);
        assert_eq!(
            off.keyframe_evidence(&frame, &yaw, 9, &all_matches())
                .median_parallax_px,
            None,
            "not measured unless the policy reads it"
        );
    }
    /// A flow frame tracked at a pure 0.08 rad yaw while the state still holds
    /// the previous frame's pose: measured at the tracked pose there is no
    /// parallax; at the state pose it would read about 32 px.
    #[test]
    fn flow_evidence_measures_parallax_at_the_tracked_pose() {
        let yaw = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.08, 0.0)).matrix(),
            Vec3F64::ZERO,
        );
        let points = map_with_keyframe_at(Pose3d::IDENTITY)
            .map_points()
            .iter()
            .map(|mp| mp.position)
            .collect::<Vec<_>>();
        let mut frame = frame_seeing_points(7, yaw, &points);
        frame.pose_world_to_cam = Pose3d::IDENTITY;
        let system = system_tracked_at(Some(10.0), Pose3d::IDENTITY);

        let parallax = |pose: &Pose3d| {
            system
                .flow_keyframe_evidence(&frame, pose, 9, &all_matches())
                .median_parallax_px
                .unwrap()
        };
        assert!(parallax(&yaw) < 1e-3, "{}", parallax(&yaw));
        let at_state = parallax(&system.state.pose_world_to_cam);
        assert!((25.0..40.0).contains(&at_state), "{at_state}");
    }

    /// The reference keyframe holds 200 landmarks, 100 of which the tracks
    /// followed after the last ORB frame, and the flow frame finds 90: it
    /// is not due, since it could only ever find the 100. Against the 200,
    /// the ref-ratio rule would ask for a keyframe.
    #[test]
    fn flow_keyframe_evidence_counts_followed_landmarks() {
        let mut system = SlamSystem::build(mono(), SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        let mut map = map_with_keyframe_at(Pose3d::IDENTITY);
        let landmarks: Vec<Vec3F64> = (0..200)
            .map(|i| {
                Vec3F64::new(
                    (i % 20) as f64 * 0.1 - 1.0,
                    (i / 20) as f64 * 0.1 - 0.5,
                    4.0,
                )
            })
            .collect();
        map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
            1,
            Pose3d::IDENTITY,
            &landmarks,
        )))
        .unwrap();
        for (i, position) in landmarks.into_iter().enumerate() {
            map.insert_landmark(crate::mapping::map::LandmarkSeed {
                position,
                color: [0; 3],
                reference: crate::mapping::map::ObservationKey {
                    keyframe_idx: 1,
                    feature_idx: i,
                },
            })
            .unwrap();
        }
        *system.map.lock().unwrap() = map;
        system.state.last_keyframe_idx = Some(0);
        system.state.current_keyframe_idx = Some(1);
        system.tracker.set_followed_baseline(100);
        let frame = frame_seeing_points(4, Pose3d::IDENTITY, &[]);
        let pose = Pose3d::IDENTITY;

        let flow = system.flow_keyframe_evidence(&frame, &pose, 90, &[]);
        assert_eq!(flow.n_ref_map_points, 100);
        assert!(!system.keyframe_due(&flow, None, 0.2));
        let orb = system.keyframe_evidence(&frame, &pose, 90, &[]);
        assert_eq!(orb.n_ref_map_points, 200);
        assert!(system.keyframe_due(&orb, None, 0.2));
    }

    /// ORB-SLAM3 counts a stereo observation twice (`MapPoint.cc:162-165`),
    /// so a landmark seen by two stereo keyframes passes the 3-observation
    /// floor of a map with more than two keyframes.
    #[test]
    fn a_stereo_observation_counts_twice_toward_the_reference_points() {
        use crate::mapping::map::{LandmarkSeed, ObservationKey};
        use crate::tracking::KeyframeRules;
        let points: Vec<Vec3F64> = (0..9)
            .map(|i| Vec3F64::new((i % 3) as f64 * 0.5 - 0.5, (i / 3) as f64 * 0.4 - 0.4, 4.0))
            .collect();
        let stereo = |idx: usize| {
            let mut frame = frame_seeing_points(idx, Pose3d::IDENTITY, &points);
            frame.depth = vec![4.0; points.len()];
            frame
        };
        let mut map = Map::new();
        map.insert_keyframe(Keyframe::from_frame(stereo(0)))
            .unwrap();
        for (i, &position) in points.iter().enumerate() {
            map.insert_landmark(LandmarkSeed {
                position,
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: i,
                },
            })
            .unwrap();
        }
        map.insert_keyframe(Keyframe::from_frame(stereo(1)))
            .unwrap();
        for i in 0..points.len() {
            map.link_observation(1, i, i).unwrap();
        }
        map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
            2,
            Pose3d::IDENTITY,
            &[],
        )))
        .unwrap();

        let mut system = SlamSystem::build(mono(), SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        let frame = frame_seeing_points(3, Pose3d::IDENTITY, &[]);
        let unchanged = KeyframeEvidence::default();
        *system.map.lock().unwrap() = map;
        system.state.current_keyframe_idx = Some(0);
        assert_eq!(
            system.with_orb_slam3_evidence(unchanged, &frame, Some(&[])),
            unchanged,
            "the default rules read nothing"
        );
        system.keyframe_policy.rules = KeyframeRules::OrbSlam3 { max_frames: 20 };
        let evidence = system.with_orb_slam3_evidence(unchanged, &frame, Some(&[]));
        assert_eq!(evidence.ref_points_min_obs, 9);
        assert_eq!(evidence.map_keyframes, 3);
    }

    /// `mono_inertial` comes from the capture: a stereo-inertial system shown
    /// a depth-free frame (a flow stand-in) is still not monocular.
    #[test]
    fn a_stereo_inertial_capture_is_not_mono_inertial_on_a_depth_free_frame() {
        let config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        system.keyframe_policy.rules = crate::tracking::KeyframeRules::OrbSlam3 { max_frames: 20 };
        let frame = frame_seeing_points(3, Pose3d::IDENTITY, &[]);
        let evidence = system.with_orb_slam3_evidence(KeyframeEvidence::default(), &frame, None);
        assert!(!evidence.mono_inertial);
    }

    /// The relocalization cooldown counts from the evidence's capture index:
    /// a windowed flow stand-in keeps a stale `idx`.
    #[test]
    fn the_relocalization_cooldown_counts_from_the_capture_index() {
        let mut system = SlamSystem::build(mono(), SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        system.keyframe_policy.rules = crate::tracking::KeyframeRules::OrbSlam3 { max_frames: 20 };
        system.estimator.last_relocalization_frame = Some(10);
        let stand_in = frame_seeing_points(0, Pose3d::IDENTITY, &[]);
        let evidence = KeyframeEvidence {
            curr_idx: 30,
            ..KeyframeEvidence::default()
        };
        let evidence = system.with_orb_slam3_evidence(evidence, &stand_in, None);
        assert_eq!(evidence.frames_since_reloc, Some(20));
    }

    /// Close stereo points (`Tracking.cc:3106-3127`): six of nine keypoints
    /// lie closer than the close depth; matches on two of them, one far one
    /// and one outside the frame count two tracked and four not.
    #[test]
    fn the_close_point_counts_split_tracked_from_untracked() {
        let points: Vec<Vec3F64> = (0..9)
            .map(|i| Vec3F64::new((i % 3) as f64 * 0.5 - 0.5, (i / 3) as f64 * 0.4 - 0.4, 4.0))
            .collect();
        let mut frame = frame_seeing_points(3, Pose3d::IDENTITY, &points);
        frame.depth = vec![4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 10.0, 10.0, 10.0];
        let mut system = SlamSystem::build(mono(), SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        system.stereo_close_depth = Some(5.0);
        let matches = [(0, 0), (1, 1), (2, 7), (3, 99)];
        assert_eq!(system.close_point_counts(&frame, &matches), (2, 4));
    }

    /// A parked camera earns no keyframe from the motion policy; the time
    /// bound still forces one, measured from the last keyframe's timestamp.
    #[test]
    fn the_time_bound_forces_a_keyframe_on_a_parked_camera() {
        let mut config = mono();
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.keyframes.max_frames_between = usize::MAX;
        orb.keyframes.min_parallax_px = Some(10.0);
        orb.keyframes.max_interval_sec = Some(0.5);
        let mut system = SlamSystem::build(config, SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        system.state.last_keyframe_idx = Some(100);
        system.inertial.last_keyframe_timestamp_sec = Some(10.0);
        let parked = KeyframeEvidence {
            curr_idx: 1100,
            last_keyframe_idx: Some(100),
            tracked_inliers: 80,
            n_ref_map_points: 100,
            median_parallax_px: Some(0.3),
            ..KeyframeEvidence::default()
        };
        assert!(!system.keyframe_policy.should_insert_with(&parked));
        assert!(!system.keyframe_due(&parked, None, 10.49));
        assert!(system.keyframe_due(&parked, None, 10.5));
        system.keyframe_policy.max_interval_sec = None;
        assert!(
            !system.keyframe_due(&parked, None, 1e6),
            "no bound unless set"
        );
    }
}

mod klt_first {
    use super::*;
    use crate::system::config::{FlowOnlyFrames, KltFirst};

    /// A synchronous stereo system tracking by optical flow first.
    fn stereo_klt_first(min_tracks: usize) -> SlamSystem {
        stereo_klt_first_with(min_tracks, crate::tracking::Stillness::Off)
    }

    fn stereo_klt_first_with(
        min_tracks: usize,
        stillness: crate::tracking::Stillness,
    ) -> SlamSystem {
        let mut config = config(CameraSelection::Stereo, false, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow.first = KltFirst::Enabled(FlowOnlyFrames {
            min_tracks,
            pose: FlowPose::RansacPnp,
        });
        orb.keyframes.stillness = stillness;
        SlamSystem::build(
            config,
            SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11),
        )
        .unwrap()
    }

    /// Frame `k` of a camera sliding sideways one pixel a frame over a
    /// textured plane 8 px of disparity away.
    fn sliding_pair(k: usize) -> (Image<u8, 1>, Image<u8, 1>) {
        (textured(k), textured(k + 8))
    }

    /// Runs `frames` sliding frames, returning each frame's status.
    fn run(system: &mut SlamSystem, frames: std::ops::Range<usize>) -> Vec<TrackingStatus> {
        frames
            .map(|k| {
                let (left, right) = sliding_pair(k);
                system
                    .process_stereo(stamp(k), &left, &right)
                    .unwrap()
                    .status
            })
            .collect()
    }

    /// Frames between keyframes are tracked by flow, and every keyframe is
    /// an ORB frame with stereo depth: a due flow frame runs ORB and is
    /// inserted on its first verdict, so every due frame either became a
    /// keyframe or saw its ORB estimate rejected.
    #[test]
    fn flow_frames_never_become_keyframes() {
        let mut system = stereo_klt_first(30);
        let statuses = run(&mut system, 0..40);
        let counters = system.flow_counters();
        assert!(counters.flow_frames > 20, "{counters:?}");
        let map = system.map.lock().unwrap();
        for keyframe in map.keyframes() {
            assert!(
                keyframe.frame.depth.iter().any(|&d| d > 0.0),
                "keyframe {} has no stereo depth",
                keyframe.frame.idx
            );
        }
        let due_keyframes = statuses[1..]
            .iter()
            .filter(|&&s| s == TrackingStatus::KeyframeAccepted)
            .count() as u64;
        assert!(counters.flow_keyframe_due > 0);
        assert_eq!(
            counters.flow_keyframe_due,
            due_keyframes + counters.flow_due_orb_rejected,
            "{counters:?}"
        );
    }

    /// The shallow search needs the IMU to have predicted the pose: a
    /// trusted IMU whose window held no samples left the visual model's guess.
    #[test]
    fn the_predicted_search_needs_an_inertial_prediction() {
        let mut config = mono();
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow.prediction = crate::system::config::KltPrediction::Enabled {
            max_level: 1,
            max_iter: 10,
        };
        let system = SlamSystem::build(config, SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        assert_eq!(system.predicted_flow_search(true, true), Some((1, 10)));
        assert_eq!(system.predicted_flow_search(true, false), None);
        assert_eq!(system.predicted_flow_search(false, true), None);
    }

    /// A lost frame is a coast whose prediction error grows with the coast:
    /// its flow search keeps the full pyramid.
    #[test]
    fn the_flow_pyramid_is_not_capped_while_lost() {
        let mut config = mono();
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow.prediction = crate::system::config::KltPrediction::Enabled {
            max_level: 1,
            max_iter: 10,
        };
        let mut system = SlamSystem::build(config, SensorRig::mono(camera(), IMAGE_SIZE)).unwrap();
        assert_eq!(system.predicted_flow_search(true, true), Some((1, 10)));
        system.state.lost_since_sec = Some(1.0);
        assert_eq!(system.predicted_flow_search(true, true), None);
    }

    fn visibility(system: &SlamSystem) -> Vec<u32> {
        system.with_map_points(|points| points.iter().map(|mp| mp.n_visible).collect())
    }

    #[test]
    fn a_flow_frame_leaves_observation_counts_untouched() {
        let mut system = stereo_klt_first(30);
        run(&mut system, 0..3);
        let before = visibility(&system);
        let flow_frames = system.flow_counters().flow_frames;
        assert_eq!(run(&mut system, 3..4), vec![TrackingStatus::Tracked]);
        assert_eq!(system.flow_counters().flow_frames, flow_frames + 1);
        assert_eq!(visibility(&system), before);

        // Frame 8 is due as a keyframe, so it runs ORB and counts visibility.
        run(&mut system, 4..8);
        let before = visibility(&system);
        run(&mut system, 8..9);
        let after = visibility(&system);
        assert!(
            before.iter().zip(&after).any(|(b, a)| a > b),
            "an ORB frame counts the landmarks it sees"
        );
    }

    #[test]
    fn orb_frame_extracts_for_a_flow_tracked_frame() {
        let mut system = stereo_klt_first(30);
        run(&mut system, 0..3);
        let (left, right) = sliding_pair(3);
        let pending = PendingFrame {
            idx: 3,
            capture: Capture::Stereo(&left, &right),
        };
        let frame = system
            .orb_frame(TrackedFrame::Flow(FrameSource::Deferred(pending)))
            .unwrap();
        assert_eq!(frame.idx, 3);
        assert!(frame.features.descriptors.iter().any(|d| d.0 != [0; 32]));
        assert_eq!(frame.depth.len(), frame.features.len());
        assert!(frame.depth.iter().any(|&d| d > 0.0));
        assert_eq!(frame.keypoints_undist.len(), frame.features.len());
    }

    /// Frame 8 is due as a keyframe, so its deferred ORB extraction runs;
    /// when it fails the system is as before the call, and the retry tracks
    /// as a twin system that never failed.
    #[test]
    fn a_deferred_extraction_failure_changes_nothing() {
        let mut system = stereo_klt_first(30);
        let mut twin = stereo_klt_first(30);
        run(&mut system, 0..8);
        run(&mut twin, 0..8);
        let next_frame_idx = system.next_frame_idx;
        let previous = system.previous_image.as_ref().unwrap().as_slice().to_vec();
        let velocity_world = system.state.velocity_world;
        let tracks = system.tracker.tracks().to_vec();
        let latest = system.inertial.latest_image_timestamp_sec;

        let (left, right) = sliding_pair(8);
        system.frontend.fail_next_extraction();
        assert!(system.process_stereo(stamp(8), &left, &right).is_err());
        assert_eq!(system.next_frame_idx, next_frame_idx);
        assert_eq!(
            system.previous_image.as_ref().unwrap().as_slice(),
            &previous[..]
        );
        assert_eq!(system.state.velocity_world, velocity_world);
        assert_eq!(system.tracker.tracks(), &tracks[..]);
        assert_eq!(system.inertial.latest_image_timestamp_sec, latest);

        let retried = system.process_stereo(stamp(8), &left, &right).unwrap();
        let expected = twin.process_stereo(stamp(8), &left, &right).unwrap();
        assert_eq!(retried.status, TrackingStatus::KeyframeAccepted);
        assert_eq!(retried.status, expected.status);
        // Debug prints every f64 in full, so equal text is equal bits.
        assert_eq!(
            format!("{:?}", retried.pose_world_to_cam),
            format!("{:?}", expected.pose_world_to_cam)
        );
        assert_eq!(system.flow_counters(), twin.flow_counters());
    }

    /// Frame 8 is judged by the still-device detector on the flow path
    /// before its deferred extraction fails: the retry judges it afresh, as
    /// a twin that never failed does.
    #[test]
    fn a_deferred_extraction_failure_leaves_the_still_detector_as_before() {
        use crate::tracking::Stillness;
        let mut system = stereo_klt_first_with(30, Stillness::Observe);
        let mut twin = stereo_klt_first_with(30, Stillness::Observe);
        run(&mut system, 0..8);
        run(&mut twin, 0..8);
        let still_lines = |system: &mut SlamSystem| -> Vec<String> {
            system
                .drain_debug_messages()
                .into_iter()
                .filter(|m| m.starts_with("[still]"))
                .collect()
        };
        let (left, right) = sliding_pair(8);
        system.set_debug(true);
        twin.set_debug(true);
        system.frontend.fail_next_extraction();
        assert!(system.process_stereo(stamp(8), &left, &right).is_err());
        assert!(
            still_lines(&mut system)
                .iter()
                .any(|m| m.starts_with("[still] frame=8 ")),
            "judged before the extraction"
        );
        system.process_stereo(stamp(8), &left, &right).unwrap();
        twin.process_stereo(stamp(8), &left, &right).unwrap();
        assert_eq!(still_lines(&mut system), still_lines(&mut twin));
        assert_eq!(
            system.run_counters().stillness,
            twin.run_counters().stillness
        );
    }
}

mod windowed_flow {
    use super::*;
    use crate::system::config::{FlowConfig, FlowKernel, FlowOnlyFrames, KltFirst, WindowedFlow};
    use crate::tracking::parallax::tests::{frame_seeing_points, map_with_keyframe_at};

    /// `flow` on `WindowedU8` with an 11 px window, its other kernel knobs
    /// kept.
    fn windowed(flow: FlowConfig) -> SystemConfig {
        windowed_with(CameraSelection::Stereo, flow)
    }

    fn windowed_with(cameras: CameraSelection, flow: FlowConfig) -> SystemConfig {
        let mut config = config(cameras, false, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        let kernel = flow.kernel.windowed().unwrap_or_default();
        orb.flow = FlowConfig {
            kernel: FlowKernel::WindowedU8(WindowedFlow {
                window: 11,
                ..kernel
            }),
            ..flow
        };
        config
    }

    fn adopting() -> FlowConfig {
        FlowConfig {
            adopt_landmarks: true,
            ..FlowConfig::default()
        }
    }

    fn stereo_rig() -> SensorRig {
        SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11)
    }

    /// A stereo system on `WindowedU8` whose tracks follow the 9 landmarks
    /// of keyframe 0.
    fn system() -> SlamSystem {
        let mut system = SlamSystem::build(windowed(FlowConfig::default()), stereo_rig()).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(0);
        adopt_all(&mut system);
        system
    }

    fn adopt_all(system: &mut SlamSystem) {
        let landmarks: Vec<Vec3F64> =
            system.with_map_points(|mps| mps.iter().map(|mp| mp.position).collect());
        for (i, position) in landmarks.into_iter().enumerate() {
            system
                .tracker
                .adopt([10.0 * i as f32 + 20.0, 20.0], 0, i, position);
        }
    }

    fn positions(system: &SlamSystem) -> Vec<Option<Vec3F64>> {
        system
            .tracker
            .tracks()
            .iter()
            .map(|t| t.position())
            .collect()
    }

    /// A keyframe's pixels start tracks only when the flow's previous frame
    /// is that keyframe: after a failed prepare on it, the next capture's
    /// cold pair holds another image.
    #[test]
    fn adoption_needs_the_keyframe_as_the_previous_flow_frame() {
        let adopting = |captures: &[u64]| {
            let mut system = SlamSystem::build(windowed(adopting()), stereo_rig()).unwrap();
            *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
            system.state.last_keyframe_idx = Some(0);
            system.next_frame_idx = 2;
            let image = Image::from_size_val(IMAGE_SIZE, 128u8).unwrap();
            let mut timings = crate::tracking::timings::TrackingTimings::default();
            let flow = system.rig_flow.as_mut().unwrap();
            for &capture in captures {
                flow.prepare(&[&image], capture, &mut timings).unwrap();
            }
            system.adopt_landmarks();
            system.tracker.tracks().len()
        };
        assert_eq!(adopting(&[0, 1]), 9);
        assert_eq!(adopting(&[1]), 0);
    }

    /// A system on `keyframe_growth: Mapping` whose flow would adopt keyframe
    /// 0's 9 landmarks, and the growth plan of keyframe 0.
    fn growing_on_the_worker() -> (
        SlamSystem,
        crate::mapping::keyframe_mapping::KeyframeGrowthPlan,
    ) {
        let mut config = windowed(adopting());
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.mapping.keyframe_growth = KeyframeGrowth::Mapping;
        // On a worker: a synchronous one grows on this thread, under the lock
        // the test holds.
        orb.mapping.execution = LocalMappingMode::Asynchronous;
        let mut system = SlamSystem::build(config, stereo_rig()).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.last_keyframe_idx = Some(0);
        system.next_frame_idx = 2;
        let image = Image::from_size_val(IMAGE_SIZE, 128u8).unwrap();
        let mut timings = crate::tracking::timings::TrackingTimings::default();
        let flow = system.rig_flow.as_mut().unwrap();
        for capture in [0, 1] {
            flow.prepare(&[&image], capture, &mut timings).unwrap();
        }
        let plan = crate::mapping::keyframe_mapping::prepare_keyframe_growth(
            &system.map.lock().unwrap(),
            0,
            crate::mapping::GrowthNeighbours::RecentTen,
        );
        (system, plan)
    }

    /// A keyframe's landmarks are adopted only once its queued growth is
    /// back; `finish` waits for it.
    #[test]
    fn adoption_waits_for_queued_growth_and_finish_waits_for_it() {
        let (mut system, plan) = growing_on_the_worker();
        let map = Arc::clone(&system.map);
        {
            let _held = map.lock().unwrap();
            system.grow_keyframe(0, plan);
            assert_eq!(system.growth_done_through, None);
        }
        system.adopt_landmarks();
        assert!(system.tracker.tracks().is_empty());

        system.finish();

        assert_eq!(system.growth_done_through, Some(0));
        system.adopt_landmarks();
        assert_eq!(system.tracker.tracks().len(), 9);
    }

    /// One job queued while the worker waits on the map, back after frame 1:
    /// one frame after its keyframe 0.
    #[test]
    fn growth_queue_counters_count_a_queued_job_and_its_lag() {
        let (mut system, plan) = growing_on_the_worker();
        let map = Arc::clone(&system.map);
        {
            let _held = map.lock().unwrap();
            system.grow_keyframe(0, plan);
        }
        system.finish();
        let expected = crate::mapping::GrowthQueueCounters {
            growth_queued: 1,
            growth_queue_max: 1,
            growth_lag_frames_max: 1,
            ..Default::default()
        };
        assert_eq!(system.growth_queue, expected);
    }

    /// Off `WindowedU8` a landmark cannot be carried past the frame after its
    /// keyframe, so growth landing later would never be adopted.
    #[test]
    fn worker_growth_with_adoption_needs_the_windowed_kernel() {
        let mut config = windowed(FlowConfig::default());
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow = adopting();
        orb.mapping.keyframe_growth = KeyframeGrowth::Mapping;
        assert!(matches!(
            SlamSystem::build(config, stereo_rig()),
            Err(BuildError::Config(ConfigError::FlowKnobNeeds {
                knob: "adopt_landmarks",
                ..
            }))
        ));
    }

    /// A bootstrap keyframe queues no growth: its seed landmarks are adopted
    /// on the next frame.
    #[test]
    fn a_bootstrap_keyframe_is_adopted_without_queued_growth() {
        let (mut system, _plan) = growing_on_the_worker();
        system.finish_bootstrap(0, 0, 0.0);
        system.adopt_landmarks();
        assert_eq!(system.tracker.tracks().len(), 9);
    }

    /// A stopped worker would hold adoption forever: growth falls back to
    /// the tracking thread instead.
    #[test]
    fn a_stopped_worker_falls_back_to_growth_on_the_tracking_thread() {
        let (mut system, plan) = growing_on_the_worker();
        system.local_mapping.stop_worker_for_test();

        system.grow_keyframe(0, plan);

        assert_eq!(system.keyframe_growth, KeyframeGrowth::Tracking);
        system.adopt_landmarks();
        assert_eq!(system.tracker.tracks().len(), 9);
    }

    /// A frame without tracks runs no flow step, so it reports none: the
    /// output still holds the last step's counts.
    #[test]
    fn a_frame_without_tracks_reports_no_flow_step() {
        let mut system = SlamSystem::build(windowed(FlowConfig::default()), stereo_rig()).unwrap();
        system.set_debug(true);
        system.next_frame_idx = 1;
        assert!(system.tracker.tracks().is_empty());
        assert!(system.flow_windowed(&Pose3d::IDENTITY, false).is_none());
        let messages = system.drain_debug_messages();
        assert!(
            messages.iter().all(|m| !m.starts_with("[flow]")),
            "{messages:?}"
        );
    }

    /// The default frontend builds no window-only flow, so tracking runs the
    /// full-pyramid path it ran before.
    #[test]
    fn the_default_frontend_builds_no_window_only_flow() {
        let system = SlamSystem::build(mono(), mono_rig()).unwrap();
        assert!(system.rig_flow.is_none());
        assert!(!system.tracker.flows_rig());
        assert_eq!(system.flow.gyro_guess, GyroGuess::Off);
        assert!(!system.flow.adopt_landmarks);
        assert_eq!(system.flow.pose, FlowPose::RansacPnp);
    }

    /// A keyframe insertion that moved the map (here the whole map shifted,
    /// as an inertial alignment rescales and rotates it) leaves the tracks'
    /// stored positions on the new landmarks, not the old ones.
    #[test]
    fn a_keyframe_insertion_refreshes_the_track_positions() {
        let mut system = system();
        let shifted = Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            Vec3F64::new(0.3, 0.0, 0.0),
        );
        *system.map.lock().unwrap() = map_with_keyframe_at(shifted);
        let moved: Vec<Option<Vec3F64>> =
            system.with_map_points(|mps| mps.iter().map(|mp| Some(mp.position)).collect());
        assert_ne!(
            positions(&system),
            moved,
            "the tracks hold the old positions"
        );
        let frame = frame_seeing_points(4, Pose3d::IDENTITY, &[]);
        assert!(system.insert_keyframe(&frame, 0.2, 0, &[]));
        // Mapping ran too, so the landmarks are where the map now holds them.
        let in_map: Vec<Option<Vec3F64>> = system.with_map_points(|mps| {
            mps.iter()
                .map(|mp| (!mp.culled).then_some(mp.position))
                .collect()
        });
        assert_eq!(positions(&system), in_map);
    }

    /// A failed prepare clears the tracks, and so does the next prepare,
    /// whose previous frame is then a copy of its own capture; consecutive
    /// prepares keep them.
    #[test]
    fn a_failed_prepare_clears_the_tracks() {
        let image = textured(0);
        let size = ImageSize {
            width: 4,
            height: 4,
        };
        let too_small = Image::<u8, 1>::new(size, vec![0; 16]).unwrap();
        let mut system = system();
        system.prepare_flow(&[&image], 3);
        adopt_all(&mut system);
        system.prepare_flow(&[&image], 4);
        assert_eq!(system.tracker.tracks().len(), 9, "consecutive captures");

        system.prepare_flow(&[&too_small], 5);
        assert!(system.tracker.tracks().is_empty(), "the prepare failed");

        adopt_all(&mut system);
        system.prepare_flow(&[&image], 6);
        assert!(
            system.tracker.tracks().is_empty(),
            "capture 5 was never prepared"
        );
        adopt_all(&mut system);
        system.prepare_flow(&[&image], 7);
        assert_eq!(system.tracker.tracks().len(), 9, "back to consecutive");
    }

    /// The landmarks a keyframe created are adopted on the next frame, from
    /// its keypoints, once.
    #[test]
    fn a_keyframes_landmarks_are_adopted_on_the_next_frame() {
        let mut system = SlamSystem::build(windowed(adopting()), stereo_rig()).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.last_keyframe_idx = Some(0);
        // Frame 1 is being processed, so tracks refer to keyframe 0's frame.
        system.next_frame_idx = 2;
        let image = Image::from_size_val(IMAGE_SIZE, 128u8).unwrap();
        system.prepare_flow(&[&image], 0);
        system.prepare_flow(&[&image], 1);

        system.adopt_landmarks();

        let landmarks = system.num_active_map_points();
        let tracks = system.tracker.tracks().to_vec();
        assert!(landmarks > 0);
        assert_eq!(tracks.len(), landmarks);
        assert!(tracks.iter().all(|track| track.position().is_some()));
        assert_eq!(system.tracker.followed_baseline(), landmarks);
        system.adopt_landmarks();
        assert_eq!(system.tracker.tracks(), &tracks[..], "adopted once");
    }

    /// A keyframe on a raw fisheye primary keeps a raw pixel for the feature
    /// whose virtual-pinhole pixel differs from it. Adoption must seed the
    /// track at the raw pixel so it matches the flow tracker's pixel space.
    #[test]
    fn adoption_seeds_raw_pixels_on_a_fisheye_primary() {
        use crate::mapping::map::{Keyframe, LandmarkSeed, Map, ObservationKey};

        let rig = SensorRig::from_cameras(vec![kornia_sensors::RigCamera::primary(
            crate::rig::tests::aria_lens(),
            IMAGE_SIZE,
        )])
        .unwrap();
        let mut system =
            SlamSystem::build(windowed_with(CameraSelection::Mono, adopting()), rig).unwrap();
        let point = Vec3F64::new(0.0, 0.0, 5.0);
        let mut keyframe = frame_seeing_points(0, Pose3d::IDENTITY, &[point]);
        let virtual_pixel = keyframe.features.keypoints_xy[0];
        let raw_pixel = [virtual_pixel[0] + 40.0, virtual_pixel[1] + 25.0];
        keyframe.keypoints_raw = vec![raw_pixel];
        let mut map = Map::new();
        map.insert_keyframe(Keyframe::from_frame(keyframe)).unwrap();
        map.insert_landmark(LandmarkSeed {
            position: point,
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();
        *system.map.lock().unwrap() = map;
        system.state.last_keyframe_idx = Some(0);
        system.next_frame_idx = 2;

        let image = Image::from_size_val(IMAGE_SIZE, 128u8).unwrap();
        system.prepare_flow(&[&image], 0);
        system.prepare_flow(&[&image], 1);
        system.adopt_landmarks();

        let tracks = system.tracker.tracks();
        assert_eq!(tracks.len(), 1, "the keyframe landmark is adopted once");
        assert_eq!(
            tracks[0].pixel(),
            raw_pixel,
            "adoption must seed the raw pixel, not the virtual-pinhole pixel {virtual_pixel:?}"
        );
    }

    /// A landmark carried from an older keyframe starts in raw fisheye pixels,
    /// not at the virtual-pinhole projection of the same world point. The point
    /// sits 50 degrees off axis, where the two projections are far apart.
    #[test]
    fn carried_landmarks_start_at_raw_fisheye_pixels() {
        let size = ImageSize {
            width: 640,
            height: 480,
        };
        let rig = SensorRig::from_cameras(vec![kornia_sensors::RigCamera::primary(
            crate::rig::tests::aria_lens(),
            size,
        )])
        .unwrap();
        let system = SlamSystem::build(
            windowed_with(CameraSelection::Mono, FlowConfig::default()),
            rig,
        )
        .unwrap();
        let point = Vec3F64::new(
            5.0 * 50f64.to_radians().sin(),
            0.0,
            5.0 * 50f64.to_radians().cos(),
        );
        let raw = system.rig.primary().model.project(&point).unwrap();
        let pinhole = system.camera.project_to_pixel(&point, 1e-6).unwrap();
        let start = system
            .landmark_start_pixel(
                0,
                &Pose3d::IDENTITY,
                &point,
                [pinhole.x as f32, pinhole.y as f32],
            )
            .expect("the primary camera has a start pixel");

        let separation = ((raw.x - pinhole.x).powi(2) + (raw.y - pinhole.y).powi(2)).sqrt();
        assert!(
            separation > 10.0,
            "raw ({:.1}, {:.1}) and pinhole ({:.1}, {:.1}) projections must be far apart",
            raw.x,
            raw.y,
            pinhole.x,
            pinhole.y
        );
        let error = ((start[0] - raw.x as f32).powi(2) + (start[1] - raw.y as f32).powi(2)).sqrt();
        assert!(
            error < 0.01,
            "carried start {start:?} must be the raw pixel ({:.1}, {:.1}), not the pinhole pixel ({:.1}, {:.1})",
            raw.x,
            raw.y,
            pinhole.x,
            pinhole.y
        );
    }

    /// A landmark of an older kept keyframe is adopted through the carried
    /// branch, not at its own keyframe's frame, and lands at the raw pixel.
    /// The point sits 50 degrees off axis, where the raw and virtual-pinhole
    /// projections are far apart, so tracking from the pinhole pixel cannot
    /// land on the raw template.
    #[test]
    fn carried_adoption_from_an_older_keyframe_tracks_the_raw_pixel() {
        use crate::mapping::map::{Keyframe, LandmarkSeed, Map, ObservationKey};

        let size = ImageSize {
            width: 640,
            height: 480,
        };
        let rig = SensorRig::from_cameras(vec![kornia_sensors::RigCamera::primary(
            crate::rig::tests::aria_lens(),
            size,
        )])
        .unwrap();
        let mut system =
            SlamSystem::build(windowed_with(CameraSelection::Mono, adopting()), rig).unwrap();
        let point = Vec3F64::new(
            5.0 * 50f64.to_radians().sin(),
            0.0,
            5.0 * 50f64.to_radians().cos(),
        );
        let raw = system.rig.primary().model.project(&point).unwrap();
        let pinhole = system.camera.project_to_pixel(&point, 1e-6).unwrap();
        let separation = ((raw.x - pinhole.x).powi(2) + (raw.y - pinhole.y).powi(2)).sqrt();
        assert!(
            separation > 10.0,
            "raw ({:.1}, {:.1}) and pinhole ({:.1}, {:.1}) projections must be far apart",
            raw.x,
            raw.y,
            pinhole.x,
            pinhole.y
        );
        let raw_pixel = [raw.x as f32, raw.y as f32];
        let mut keyframe = frame_seeing_points(0, Pose3d::IDENTITY, &[point]);
        keyframe.keypoints_raw = vec![raw_pixel];
        let mut map = Map::new();
        map.insert_keyframe(Keyframe::from_frame(keyframe)).unwrap();
        map.insert_landmark(LandmarkSeed {
            position: point,
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();
        *system.map.lock().unwrap() = map;
        system.state.last_keyframe_idx = Some(0);
        system.state.pose_world_to_cam = Pose3d::IDENTITY;
        system.next_frame_idx = 3;

        let image = synthetic_pair(640, 480, 0).1;
        system.prepare_flow(&[&image], 0);
        system.rig_flow.as_mut().unwrap().keep_keyframe().unwrap();
        system.prepare_flow(&[&image], 1);
        system.prepare_flow(&[&image], 2);
        system.adopt_landmarks();

        let tracks = system.tracker.tracks();
        assert_eq!(tracks.len(), 1, "the older keyframe landmark is adopted");
        let error = ((tracks[0].pixel()[0] - raw_pixel[0]).powi(2)
            + (tracks[0].pixel()[1] - raw_pixel[1]).powi(2))
        .sqrt();
        assert!(
            error < 0.5,
            "carried track {:?} must land at the raw pixel {raw_pixel:?} (error {error})",
            tracks[0].pixel()
        );
    }

    /// A carried landmark of a secondary camera with no rig view has no
    /// start pixel to project to, so nothing is adopted from it.
    #[test]
    fn carried_landmark_without_rig_view_adopts_nothing() {
        use crate::tracking::flow_config::{ForwardBackward, GyroGuess, KltRetry, TrackRefill};

        let mut system =
            SlamSystem::build(windowed_with(CameraSelection::Mono, adopting()), mono_rig())
                .unwrap();
        let settings = RigFlowSettings {
            threads: 1,
            window: 11,
            predicted: (0, 8),
            unpredicted: (0, 8),
            epsilon: 0.01,
            retry: KltRetry::Off,
            forward_backward: ForwardBackward::Off,
            refill: TrackRefill::Enabled {
                per_camera: 48,
                min_spacing_px: 23.0,
                refill_below: 0.8,
                border_px: 9,
            },
            gyro_guess: GyroGuess::Off,
            refill_cameras: RefillCameras::RoundRobin,
        };
        let camera = RigFlowCamera {
            camera: camera(),
            camera_from_primary: None,
        };
        let mut flow = RigFlow::new(settings, vec![camera.clone(), camera]).unwrap();
        let image = textured(0);
        let mut timings = crate::tracking::timings::TrackingTimings::default();
        flow.prepare(&[&image, &image], 0, &mut timings).unwrap();
        flow.keep_keyframe().unwrap();
        flow.prepare(&[&image, &image], 1, &mut timings).unwrap();
        system.rig_flow = Some(flow);

        let carried = system.carry_landmark(
            0,
            1,
            [100.0, 100.0],
            &Pose3d::IDENTITY,
            &Vec3F64::new(0.0, 0.0, 5.0),
        );
        assert_eq!(
            carried, None,
            "without a rig view for camera 1 no start pixel exists"
        );
    }

    /// Frame `k` of a camera sliding sideways one pixel a frame over a
    /// textured plane 8 px of disparity away.
    fn sliding_pair(k: usize) -> (Image<u8, 1>, Image<u8, 1>) {
        (textured(k), textured(k + 8))
    }

    fn run(system: &mut SlamSystem, frames: std::ops::Range<usize>) {
        for k in frames {
            let (left, right) = sliding_pair(k);
            system.process_stereo(stamp(k), &left, &right).unwrap();
        }
    }

    /// Optical-flow-first tracking on the window-only kernel, with refill,
    /// adoption and the analytic pose, tracks frames between keyframes from
    /// flow alone, and every keyframe is an ORB frame with stereo depth.
    #[test]
    fn window_only_flow_tracks_frames_between_keyframes() {
        for flow_pose in [FlowPose::RansacPnp, FlowPose::AnalyticGn { max_iter: 3 }] {
            let mut system = SlamSystem::build(
                windowed(FlowConfig {
                    first: KltFirst::Enabled(FlowOnlyFrames {
                        min_tracks: 30,
                        pose: flow_pose,
                    }),
                    kernel: FlowKernel::WindowedU8(WindowedFlow {
                        refill: TrackRefill::Enabled {
                            per_camera: 120,
                            min_spacing_px: 15.0,
                            refill_below: 0.8,
                            border_px: 9,
                        },
                        forward_backward: ForwardBackward::Enabled {
                            max_round_trip_px: 0.6,
                            max_iter: 4,
                            every_n_frames: 1,
                        },
                        ..WindowedFlow::default()
                    }),
                    ..adopting()
                }),
                stereo_rig(),
            )
            .unwrap();
            system.set_debug(true);
            run(&mut system, 0..40);
            let counters = system.flow_counters();
            assert!(counters.flow_frames > 20, "{flow_pose:?}: {counters:?}");
            assert_eq!(counters.klt_errors, 0, "{flow_pose:?}");
            // The analytic run must accept analytic poses, not only fall back.
            let analytic = system
                .drain_debug_messages()
                .iter()
                .filter(|m| m.starts_with("[klt-first]") && m.ends_with("analytic=1"))
                .count();
            let expected_analytic = matches!(flow_pose, FlowPose::AnalyticGn { .. });
            assert_eq!(analytic > 0, expected_analytic, "{flow_pose:?}: {analytic}");
            let map = system.map.lock().unwrap();
            for keyframe in map.keyframes() {
                assert!(
                    keyframe.frame.depth.iter().any(|&d| d > 0.0),
                    "{flow_pose:?}: keyframe {} has no stereo depth",
                    keyframe.frame.idx
                );
            }
        }
    }
}

mod pose_inertial_guards {
    use super::*;
    use crate::tracking::parallax::tests::{
        camera as parallax_camera, frame_seeing_points, map_with_keyframe_at,
        map_with_keyframe_seeing,
    };
    use crate::tracking::pose_estimation::Estimate;
    use crate::tracking::pose_estimation::map_projection::KeyframeObservations;

    /// A monocular-inertial system solving every tracked frame from its last
    /// keyframe 0 (t = 0), with 2 s of IMU at rest and the debug log on.
    fn system() -> SlamSystem {
        system_from(config(
            CameraSelection::Mono,
            true,
            LoopClosingMode::Disabled,
        ))
    }

    fn system_from(config: SystemConfig) -> SlamSystem {
        let rig = mono_rig().with_imu(Pose3d::IDENTITY);
        let mut system = SlamSystem::build(config, rig).unwrap();
        system.tracking_config.pose_inertial = PoseInertial::LastKeyframe;
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(0);
        system.state.imu_initialized = true;
        system.inertial.last_keyframe_timestamp_sec = Some(0.0);
        let samples: Vec<ImuMeasurement> = (0..=400)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::ZERO,
            })
            .collect();
        system.process_imu(&samples);
        system.set_debug(true);
        system
    }

    /// Whether frame `idx` at `t` ran the pose-inertial solve.
    fn solved(system: &mut SlamSystem, idx: usize, t: f64) -> bool {
        refine(system, idx, t).0
    }

    /// Whether frame `idx` at `t` ran the solve, and whether it was kept.
    fn refine(system: &mut SlamSystem, idx: usize, t: f64) -> (bool, bool) {
        let (ran, kept, _) = refine_logged(system, idx, t);
        (ran, kept)
    }

    /// [`refine`], plus the solve's debug line.
    fn refine_logged(system: &mut SlamSystem, idx: usize, t: f64) -> (bool, bool, Option<String>) {
        let points: Vec<Vec3F64> =
            system.with_map_points(|mps| mps.iter().map(|mp| mp.position).collect());
        let frame = frame_seeing_points(idx, Pose3d::IDENTITY, &points);
        let mut estimate = Estimate {
            pose: Pose3d::IDENTITY,
            matches: (0..points.len()).map(|i| (i, i)).collect(),
            inliers: points.len(),
            most_voted_keyframe: None,
            withheld: Vec::new(),
        };
        system.drain_debug_messages();
        let kept = match system.refine_pose_inertial(&frame, &mut estimate, t - 0.05, t) {
            Ok(commit) => {
                system.apply_pose_inertial(commit);
                true
            }
            Err(_) => false,
        };
        let line = system
            .drain_debug_messages()
            .into_iter()
            .find(|m| m.starts_with("[pose_inertial]"));
        (line.is_some(), kept, line)
    }

    /// [`system`] with `pose_inertial: Off` and `snapback_fix` set or not.
    fn snapback(fix: SnapbackFix) -> SlamSystem {
        let mut system = system();
        system.tracking_config.pose_inertial = PoseInertial::Off;
        system.tracking_config.snapback_fix = fix;
        system
    }

    /// A local-BA write-back that corrected keyframe 0.
    fn write_back(system: &mut SlamSystem) {
        let result = crate::mapping::map::LocalBaMergeResult {
            keyframe_corrections: vec![crate::mapping::map::KeyframeBaCorrection {
                kf_idx: 0,
                pose_before: Pose3d::IDENTITY,
                pose_after: Pose3d::IDENTITY,
                velocity_world: Vec3F64::ZERO,
                imu_bias: Default::default(),
                propagated: false,
            }],
            ..Default::default()
        };
        system.apply_local_mapping_result(0, &result);
    }

    #[test]
    fn snapback_fix_off_never_runs_a_pose_inertial_solve() {
        let mut system = snapback(SnapbackFix::Off);
        write_back(&mut system);
        assert!(!system.estimator.anchor_next_frame);
        assert_eq!(system.pose_inertial_mode(), PoseInertial::Off);
        assert!(!solved(&mut system, 10, 0.5));
    }

    /// `Tracking.cc:2982-2991`: the first frame after a write-back is solved
    /// from the corrected keyframe held fixed.
    #[test]
    fn the_first_tracked_frame_after_a_write_back_is_solved_from_the_keyframe() {
        let mut system = snapback(SnapbackFix::AnchorNextFrame);
        assert!(!solved(&mut system, 10, 0.5), "no write-back yet");
        write_back(&mut system);
        assert_eq!(system.pose_inertial_mode(), PoseInertial::LastKeyframe);
        let (ran, _, line) = refine_logged(&mut system, 11, 0.55);
        assert!(ran);
        assert!(line.is_some_and(|l| l.contains("anchor=kf")));
    }

    /// [`snapback`] over 40 well-spread points, so the solve keeps the frame.
    fn snapback_tracking(fix: SnapbackFix) -> SlamSystem {
        let points: Vec<Vec3F64> = (0..40)
            .map(|i| {
                Vec3F64::new(
                    (i % 8) as f64 * 0.3 - 1.05,
                    (i / 8) as f64 * 0.25 - 0.5,
                    4.0,
                )
            })
            .collect();
        let mut system = snapback(fix);
        system.camera = parallax_camera();
        *system.map.lock().unwrap() = map_with_keyframe_seeing(Pose3d::IDENTITY, points);
        system.inertial.gravity_world = Vec3F64::ZERO;
        system
    }

    #[test]
    fn the_flag_clears_after_one_solve() {
        let mut system = snapback_tracking(SnapbackFix::AnchorNextFrame);
        write_back(&mut system);
        assert_eq!(refine(&mut system, 10, 0.5), (true, true));
        assert!(!system.estimator.anchor_next_frame);
        assert_eq!(system.pose_inertial_mode(), PoseInertial::Off);
        assert!(!solved(&mut system, 11, 0.55));
    }

    /// A rejected candidate is not a tracked frame: it leaves the anchor to
    /// the next frame.
    #[test]
    fn a_rejected_solve_keeps_the_pending_anchor() {
        let mut system = snapback(SnapbackFix::AnchorNextFrame);
        write_back(&mut system);
        assert_eq!(refine(&mut system, 10, 0.5), (true, false));
        assert!(system.estimator.anchor_next_frame);
        assert_eq!(system.pose_inertial_mode(), PoseInertial::LastKeyframe);
    }

    /// A write-back of the old map is not the new map's: a reset drops the
    /// pending anchor before any frame of the next map is solved.
    #[test]
    fn a_reset_clears_the_pending_anchor() {
        let mut system = snapback(SnapbackFix::AnchorNextFrame);
        write_back(&mut system);
        system.reset_tracking();
        assert!(!system.estimator.anchor_next_frame);
        assert_eq!(system.pose_inertial_mode(), PoseInertial::Off);
    }

    /// A solve that keeps fewer than `min_inliers` fails the frame, as
    /// ORB-SLAM3 does, and is counted; it does not keep the visual pose
    /// silently.
    #[test]
    fn a_solve_with_too_few_inliers_rejects_the_frame() {
        let mut system = system();
        assert_eq!(refine(&mut system, 10, 0.5), (true, false));
        assert_eq!(system.counters.pose_inertial_rejects, 1);
        assert_eq!(system.counters.pose_inertial_solves, 0);
        system.tracking_config.pose_inertial = PoseInertial::Off;
        assert_eq!(
            refine(&mut system, 11, 0.55),
            (false, true),
            "no solve, kept"
        );
    }

    /// A 29-inlier solve fails the visual bar (30) and passes ORB-SLAM3's
    /// inertial bar (15).
    #[test]
    fn the_with_prediction_bar_keeps_a_29_inlier_solve() {
        let points: Vec<Vec3F64> = (0..29)
            .map(|i| {
                Vec3F64::new(
                    (i % 6) as f64 * 0.3 - 0.75,
                    (i / 6) as f64 * 0.25 - 0.5,
                    4.0,
                )
            })
            .collect();
        let with = |bar: PoseInertialMinInliers| {
            let mut system = system();
            // The camera the frame's keypoints are projected with.
            system.camera = parallax_camera();
            *system.map.lock().unwrap() =
                map_with_keyframe_seeing(Pose3d::IDENTITY, points.clone());
            // The IMU samples read zero: without gravity the frame is at rest.
            system.inertial.gravity_world = Vec3F64::ZERO;
            system.tracking_config.pose_inertial_min_inliers = bar;
            let (ran, kept, line) = refine_logged(&mut system, 10, 0.5);
            assert!(ran && line.is_some_and(|l| l.contains(" inliers=29 ")));
            (kept, system.counters.pose_inertial_rejects)
        };
        assert_eq!(with(PoseInertialMinInliers::Visual), (false, 1));
        assert_eq!(with(PoseInertialMinInliers::WithPrediction), (true, 0));
    }

    /// [`an_accepted_solve_keeps_only_its_inlier_matches`] under `observations`:
    /// what the solve leaves in `withheld`.
    fn withheld_after_a_solve(observations: KeyframeObservations) -> Vec<(usize, usize)> {
        let points: Vec<Vec3F64> = (0..40)
            .map(|i| {
                Vec3F64::new(
                    (i % 8) as f64 * 0.3 - 1.05,
                    (i / 8) as f64 * 0.25 - 0.5,
                    4.0,
                )
            })
            .collect();
        let mut config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.mapping.keyframe_observations = observations;
        let mut system = system_from(config);
        system.camera = parallax_camera();
        *system.map.lock().unwrap() = map_with_keyframe_seeing(Pose3d::IDENTITY, points.clone());
        system.inertial.gravity_world = Vec3F64::ZERO;
        let frame = frame_seeing_points(10, Pose3d::IDENTITY, &points);
        let mut matches: Vec<(usize, usize)> = (0..points.len()).map(|i| (i, i)).collect();
        matches[0] = (0, 1);
        matches[1] = (1, 0);
        let mut estimate = Estimate {
            pose: Pose3d::IDENTITY,
            matches,
            inliers: points.len(),
            most_voted_keyframe: None,
            withheld: Vec::new(),
        };
        let commit = system
            .refine_pose_inertial(&frame, &mut estimate, 0.45, 0.5)
            .unwrap();
        assert!(commit.is_some());
        assert_eq!(estimate.matches.len(), 38);
        estimate.withheld
    }

    /// Under `PnpInliersClaimed` the solve's outliers stay claimed, as the
    /// PnP gate's do, so stereo seeding does not duplicate their landmarks.
    #[test]
    fn a_pose_inertial_outlier_stays_claimed_under_pnp_inliers_claimed() {
        assert_eq!(
            withheld_after_a_solve(KeyframeObservations::PnpInliersClaimed),
            vec![(0, 1), (1, 0)]
        );
        assert!(withheld_after_a_solve(KeyframeObservations::AllMatches).is_empty());
    }

    /// The solve's outliers leave the frame's matches, as ORB-SLAM3 drops
    /// them: two swapped matches are not kept as associations.
    #[test]
    fn an_accepted_solve_keeps_only_its_inlier_matches() {
        let points: Vec<Vec3F64> = (0..40)
            .map(|i| {
                Vec3F64::new(
                    (i % 8) as f64 * 0.3 - 1.05,
                    (i / 8) as f64 * 0.25 - 0.5,
                    4.0,
                )
            })
            .collect();
        let mut system = system();
        system.camera = parallax_camera();
        *system.map.lock().unwrap() = map_with_keyframe_seeing(Pose3d::IDENTITY, points.clone());
        system.inertial.gravity_world = Vec3F64::ZERO;
        let frame = frame_seeing_points(10, Pose3d::IDENTITY, &points);
        let mut matches: Vec<(usize, usize)> = (0..points.len()).map(|i| (i, i)).collect();
        matches[0] = (0, 1);
        matches[1] = (1, 0);
        let mut estimate = Estimate {
            pose: Pose3d::IDENTITY,
            matches,
            inliers: points.len(),
            most_voted_keyframe: None,
            withheld: Vec::new(),
        };
        let commit = system
            .refine_pose_inertial(&frame, &mut estimate, 0.45, 0.5)
            .unwrap();
        assert!(commit.is_some());
        assert_eq!(estimate.inliers, 38);
        assert_eq!(estimate.matches.len(), estimate.inliers);
        assert!(!estimate.matches.contains(&(0, 1)) && !estimate.matches.contains(&(1, 0)));
    }

    /// ORB-SLAM3 stays visual after a relocalization (`Tracking.cc:2973`),
    /// and a keyframe held exact over a window past a second is
    /// overconfident.
    #[test]
    fn the_solve_waits_after_a_relocalization_and_skips_a_long_fixed_window() {
        let mut system = system();
        assert!(solved(&mut system, 10, 0.5), "a short window solves");
        assert!(!solved(&mut system, 30, 1.5), "1.5 s held exact");

        system.estimator.last_relocalization_sec = Some(0.2);
        assert!(
            !solved(&mut system, 40, 0.5),
            "0.3 s after a relocalization"
        );
        system.estimator.last_relocalization_sec = Some(-0.6);
        assert!(solved(&mut system, 41, 0.5), "past a second");
    }
}

mod pose_gate {
    use super::*;
    use crate::tracking::pose_gate::{InnovationGate, InnovationMode, PoseGate};
    use kornia_algebra::Mat15F64;

    /// 10 samples at 200 Hz at rest, ending at frame `idx`'s stamp.
    fn frame_samples(idx: usize) -> Vec<ImuMeasurement> {
        (0..10)
            .map(|k| ImuMeasurement {
                timestamp: stamp(idx) - 0.045 + k as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect()
    }

    /// A synchronous stereo-inertial system under a rejecting innovation
    /// gate, over frames of a camera sliding sideways one pixel a frame.
    fn sliding_stereo_inertial(min_inliers_with_prediction: usize) -> SlamSystem {
        let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.tracking_loss.pose_gate = PoseGate::Innovation(InnovationGate {
            mode: InnovationMode::Reject,
        });
        orb.tuning.map_projection.min_inliers_with_prediction = min_inliers_with_prediction;
        // A young map coasts instead of resetting at the first reject.
        orb.tracking_loss.grace.min_keyframes_for_grace = 0;
        SlamSystem::build(config, stereo_imu_rig()).unwrap()
    }

    fn process(system: &mut SlamSystem, idx: usize) -> TrackingResult {
        system.process_imu(&frame_samples(idx));
        system
            .process_stereo(stamp(idx), &textured(idx), &textured(idx + 8))
            .unwrap()
    }

    /// The IMU initialized and trusted, a marginal of 1e-12 at the last
    /// keyframe so any visual step is far past the bound, and a consistency
    /// scale already read from 50 frames.
    fn trust_a_tiny_covariance(system: &mut SlamSystem) {
        system.state.imu_initialized = true;
        system.state.imu_init_timestamp_sec = Some(-10.0);
        let last_kf = system.state.last_keyframe_idx.unwrap();
        let epoch = system.map.lock().unwrap().world_epoch();
        system.estimator.newest_marginal = Some((last_kf, epoch, Mat15F64::identity() * 1e-12));
        for _ in 0..50 {
            system.estimator.innovation_scale.push(5.348);
        }
    }

    /// What a frame leaves for the next one to start from.
    fn carried_state(system: &SlamSystem) -> String {
        format!(
            "{:?} {:?} {:?} {:?} {:?} {}",
            system.state.pose_world_to_cam,
            system.state.velocity_world,
            system.inertial.bias,
            system.estimator.frame_prior,
            system.tracker.tracks(),
            system.tracker.followed_baseline(),
        )
    }

    /// A refused frame coasts on the IMU and says so; a tracked one has no skip.
    #[test]
    fn tracking_result_skip_is_none_on_tracked_frames() {
        let mut system = sliding_stereo_inertial(15);
        for idx in 0..5 {
            process(&mut system, idx);
        }
        let tracked = process(&mut system, 5);
        trust_a_tiny_covariance(&mut system);
        let refused = process(&mut system, 6);

        assert_ne!(tracked.status, TrackingStatus::Skipped);
        assert_eq!(tracked.skip, None);
        assert_eq!(refused.status, TrackingStatus::Skipped);
        assert!(
            matches!(
                refused.skip,
                Some(SkipKind::Coasting { inertial: true, .. })
            ),
            "{:?}",
            refused.skip
        );
    }

    /// The scale needs 50 accepted frames: with 49 the frame a tiny
    /// covariance would refuse is taken and feeds the scale, and the next one
    /// is refused.
    #[test]
    fn nothing_is_refused_before_50_accepted_frames() {
        let mut system = sliding_stereo_inertial(15);
        for idx in 0..6 {
            process(&mut system, idx);
        }
        trust_a_tiny_covariance(&mut system);
        system.estimator.innovation_scale = Default::default();
        for _ in 0..49 {
            system.estimator.innovation_scale.push(5.348);
        }
        assert_ne!(process(&mut system, 6).status, TrackingStatus::Skipped);
        let counters = system.run_counters();
        assert_eq!(counters.pose_innovation_rejects, 0);
        assert_eq!(counters.pose_innovation_unavailable, 1);

        let last_kf = system.state.last_keyframe_idx.unwrap();
        let epoch = system.map.lock().unwrap().world_epoch();
        system.estimator.newest_marginal = Some((last_kf, epoch, Mat15F64::identity() * 1e-12));
        process(&mut system, 7);
        assert_eq!(system.run_counters().pose_innovation_rejects, 1);
    }

    /// Without an IMU there is no inertial prediction to judge against: the
    /// default gate and `Disabled` track the stereo slide bit for bit.
    #[test]
    fn the_default_gate_changes_nothing_without_an_imu() {
        let build = |gate: PoseGate| {
            let mut config = config(CameraSelection::Stereo, false, LoopClosingMode::Disabled);
            let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
                unreachable!()
            };
            orb.tracking_loss.pose_gate = gate;
            SlamSystem::build(
                config,
                SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11),
            )
            .unwrap()
        };
        let (mut gated, mut disabled) = (build(PoseGate::default()), build(PoseGate::Disabled));
        for idx in 0..40 {
            let (left, right) = (textured(idx), textured(idx + 8));
            let a = gated.process_stereo(stamp(idx), &left, &right).unwrap();
            let b = disabled.process_stereo(stamp(idx), &left, &right).unwrap();
            // Debug prints every f64 in full, so equal text is equal bits.
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "frame {idx}");
        }
        assert_eq!(gated.run_counters(), RunCounters::default());
    }

    /// The gate tests the pose `S` describes, the visual one: with the
    /// pose-inertial solve on, frame 6 is judged exactly as with it off.
    /// Frames 0-5 run before IMU initialization, so no solve runs and both
    /// systems reach frame 6 in the same state.
    #[test]
    fn the_gate_judges_the_visual_pose_before_the_solve() {
        let judged_line = |pose_inertial: PoseInertial| {
            let mut system = sliding_stereo_inertial(15);
            system.tracking_config.pose_inertial = pose_inertial;
            for idx in 0..6 {
                process(&mut system, idx);
            }
            trust_a_tiny_covariance(&mut system);
            system.set_debug(true);
            process(&mut system, 6);
            system
                .drain_debug_messages()
                .into_iter()
                .find(|m| m.starts_with("[nis]"))
        };
        let visual = judged_line(PoseInertial::Off);
        assert!(visual.is_some());
        assert_eq!(judged_line(PoseInertial::LastKeyframe), visual);
    }

    /// A lock-free flow frame's matches index the flow seeds, not the
    /// stand-in frame's keypoints, so the gate cannot read its pixels and
    /// does not judge it; its ORB frames are still judged.
    #[test]
    fn the_gate_skips_a_lock_free_flow_frame() {
        use crate::system::config::{
            FlowConfig, FlowKernel, FlowOnlyFrames, KltFirst, WindowedFlow,
        };
        let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow = FlowConfig {
            first: KltFirst::Enabled(FlowOnlyFrames {
                min_tracks: 30,
                pose: FlowPose::AnalyticGn { max_iter: 3 },
            }),
            adopt_landmarks: true,
            kernel: FlowKernel::WindowedU8(WindowedFlow {
                window: 11,
                ..WindowedFlow::default()
            }),
            ..FlowConfig::default()
        };
        orb.tracking_loss.pose_gate = PoseGate::Innovation(InnovationGate {
            mode: InnovationMode::Observe,
        });
        orb.tracking_loss.grace.min_keyframes_for_grace = 0;
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        for idx in 0..6 {
            process(&mut system, idx);
        }
        trust_a_tiny_covariance(&mut system);
        let looked_at = |system: &SlamSystem| {
            let c = system.run_counters();
            c.pose_innovation_judged + c.pose_innovation_unavailable
        };
        let (mut flow_frames, mut judged_orb) = (0, 0);
        for idx in 6..30 {
            let (flow_before, gate_before) =
                (system.flow_counters().flow_frames, looked_at(&system));
            process(&mut system, idx);
            let gate_moved = looked_at(&system) - gate_before;
            if system.flow_counters().flow_frames > flow_before {
                flow_frames += 1;
                assert_eq!(gate_moved, 0, "flow frame {idx} was judged");
            } else {
                judged_orb += gate_moved;
            }
        }
        assert!(
            flow_frames > 0 && judged_orb > 0,
            "{flow_frames} {judged_orb}"
        );
    }

    /// Every deferred frame is counted once, a flow frame the gate refuses
    /// as `flow_refused`.
    #[test]
    fn every_deferred_frame_lands_in_one_flow_bucket() {
        let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.flow.first =
            crate::system::config::KltFirst::Enabled(crate::system::config::FlowOnlyFrames {
                min_tracks: 30,
                pose: FlowPose::RansacPnp,
            });
        orb.tracking_loss.grace.min_keyframes_for_grace = 0;
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        let buckets = |system: &SlamSystem| {
            let c = system.flow_counters();
            c.flow_frames + c.flow_keyframe_due + c.flow_refused + c.flow_unavailable
        };
        let rejects_before = system.run_counters().pose_innovation_rejects;
        for idx in 0..20 {
            if idx == 6 {
                trust_a_tiny_covariance(&mut system);
            }
            let deferred =
                system.state.mode != SystemMode::Bootstrap && system.previous_image.is_some();
            let before = buckets(&system);
            process(&mut system, idx);
            assert_eq!(
                buckets(&system) - before,
                u64::from(deferred),
                "frame {idx}"
            );
        }
        assert!(system.run_counters().pose_innovation_rejects > rejects_before);
    }

    /// Frame 6's window after frame 5 holds no IMU sample, so its pose is the
    /// visual model's guess: the covariance rule does not trust it, whatever
    /// the keyframe window says.
    #[test]
    fn the_covariance_trust_needs_an_inertial_prediction() {
        use crate::inertial::trust::ImuTrustMode;
        let mut system = sliding_stereo_inertial(15);
        system.tracking_config.imu_trust = ImuTrustMode::Covariance { search_sigmas: 3.0 };
        for idx in 0..5 {
            process(&mut system, idx);
        }
        let early: Vec<ImuMeasurement> = frame_samples(5)
            .into_iter()
            .map(|sample| ImuMeasurement {
                timestamp: sample.timestamp - 0.01,
                ..sample
            })
            .collect();
        system.process_imu(&early);
        system
            .process_stereo(stamp(5), &textured(5), &textured(13))
            .unwrap();
        trust_a_tiny_covariance(&mut system);
        system
            .process_stereo(stamp(6), &textured(6), &textured(14))
            .unwrap();
        let (t, trust) = system.estimator.trust.unwrap();
        assert_eq!(t, stamp(6));
        assert!(!trust.trusted && trust.search_scale.is_none(), "{trust:?}");
    }

    /// Frame 6 is flow-tracked, refused by the gate, and its ORB extraction
    /// for the coast fails: the call changes none of the estimators' tallies
    /// or trust, and the retry counts as in a twin that never failed.
    #[test]
    fn a_failed_extraction_after_a_refusal_counts_the_retry_once() {
        use crate::inertial::trust::ImuTrustMode;
        let build = || {
            let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
            let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
                unreachable!()
            };
            orb.flow.first =
                crate::system::config::KltFirst::Enabled(crate::system::config::FlowOnlyFrames {
                    min_tracks: 30,
                    pose: FlowPose::RansacPnp,
                });
            orb.tracking.imu_trust = ImuTrustMode::Covariance { search_sigmas: 3.0 };
            orb.tracking_loss.grace.min_keyframes_for_grace = 0;
            SlamSystem::build(config, stereo_imu_rig()).unwrap()
        };
        let (mut system, mut twin) = (build(), build());
        for idx in 0..6 {
            process(&mut system, idx);
            process(&mut twin, idx);
        }
        trust_a_tiny_covariance(&mut system);
        trust_a_tiny_covariance(&mut twin);
        let estimators = |system: &SlamSystem| {
            format!(
                "{:?} {:?} {} {:?}",
                system.run_counters(),
                system.estimator.trust,
                system.estimator.trusted_before,
                system.tracker.search_scale_override(),
            )
        };
        let before = estimators(&system);
        system.process_imu(&frame_samples(6));
        system.set_debug(true);
        system.frontend.fail_next_extraction();
        assert!(
            system
                .process_stereo(stamp(6), &textured(6), &textured(14))
                .is_err()
        );
        // The gate ran and refused before the extraction failed.
        let messages = system.drain_debug_messages();
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("[nis] frame=6 ") && m.ends_with("verdict=reject")),
            "{messages:?}"
        );
        system.set_debug(false);
        assert_eq!(estimators(&system), before);

        system
            .process_stereo(stamp(6), &textured(6), &textured(14))
            .unwrap();
        process(&mut twin, 6);
        assert_eq!(twin.run_counters().pose_innovation_rejects, 1);
        assert_eq!(estimators(&system), estimators(&twin));
    }

    /// A map change of world (here an identity pose-graph writeback, which
    /// advances the epoch as a loop correction does) leaves the marginal in
    /// the old world: it is no longer propagated, until VI-BA reports anew.
    #[test]
    fn a_marginal_from_another_world_is_not_propagated() {
        let mut system = sliding_stereo_inertial(15);
        for idx in 0..6 {
            process(&mut system, idx);
        }
        trust_a_tiny_covariance(&mut system);
        let pose = system.state.pose_world_to_cam;
        assert!(system.predicted_covariance(stamp(6), &pose).is_some());
        {
            let mut map = system.map.lock().unwrap();
            let (indices, poses): (Vec<usize>, Vec<Pose3d>) = map
                .keyframes()
                .iter()
                .map(|kf| (kf.frame.idx, kf.frame.pose_world_to_cam))
                .unzip();
            map.apply_pose_graph_correction(&indices, &poses, &poses)
                .unwrap();
        }
        assert!(system.predicted_covariance(stamp(6), &pose).is_none());
        trust_a_tiny_covariance(&mut system);
        assert!(system.predicted_covariance(stamp(6), &pose).is_some());
    }

    /// Keyframe 0 has two IMU edges, a 0 → 2 skip edge listed first and the
    /// edge to keyframe 1: the marginal at 0 follows 0 → 1 → 2, the live
    /// keyframe chain.
    #[test]
    fn the_marginal_follows_the_edge_to_the_next_live_keyframe() {
        use crate::mapping::Keyframe;
        use crate::mapping::map::{ImuFactor, MapInsertion};
        use crate::tracking::parallax::tests::frame_seeing_points;
        use kornia_factors::inertial::NavState;
        use kornia_factors::inertial::preintegration::propagate_state_covariance;
        use kornia_sensors::imu::{ImuBias, ImuNoise, PreintegratedImu};

        let calib = |scale: f64| ImuNoise {
            gyro_noise: 1.7e-4 * scale,
            accel_noise: 2e-3 * scale,
            gyro_bias_noise: 1.9e-5,
            accel_bias_noise: 3e-3,
        };
        let edge = |prev: usize, curr: usize, noise: f64| {
            let (t0, t1) = (0.25 * prev as f64, 0.25 * curr as f64);
            let raw: Vec<ImuMeasurement> = (0..=(50 * (curr - prev)))
                .map(|i| ImuMeasurement {
                    timestamp: t0 + i as f64 * 0.005,
                    gyro: Vec3F64::ZERO,
                    accel: Vec3F64::new(0.0, 0.0, 9.81),
                })
                .collect();
            ImuFactor {
                prev_kf_idx: prev,
                curr_kf_idx: curr,
                preintegrated: PreintegratedImu::from_measurements(
                    ImuBias::default(),
                    calib(noise),
                    &raw,
                    t0,
                    t1,
                ),
                raw_samples: raw,
                t0,
                t1,
                bias_walk_extra_s: 0.0,
            }
        };
        let mut system = sliding_stereo_inertial(15);
        let (edge_01, edge_12) = (edge(0, 1, 1.0), edge(1, 2, 1.0));
        {
            let mut map = system.map.lock().unwrap();
            for idx in 0..3 {
                map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                    idx,
                    Pose3d::IDENTITY,
                    &[],
                )))
                .unwrap();
            }
            map.apply_insertion(MapInsertion {
                imu_factors: vec![edge(0, 2, 10.0), edge_01.clone(), edge_12.clone()],
                ..MapInsertion::default()
            })
            .unwrap();
        }
        system.state.last_keyframe_idx = Some(2);
        system.inertial.last_keyframe_timestamp_sec = Some(0.5);
        let epoch = system.map.lock().unwrap().world_epoch();
        let marginal = Mat15F64::identity() * 1e-6;
        system.estimator.newest_marginal = Some((0, epoch, marginal));

        let pose = Pose3d::IDENTITY;
        let at_rest = || NavState {
            pose_cw: &pose,
            velocity: Vec3F64::ZERO,
            bias: ImuBias::default(),
        };
        let gravity = system.inertial.gravity_world;
        let t_bc = system.rig.camera_to_body();
        let step = |covariance: &Mat15F64, edge: &ImuFactor| {
            propagate_state_covariance(
                at_rest(),
                covariance,
                at_rest(),
                &edge.preintegrated,
                &gravity,
                t_bc.as_ref(),
            )
            .unwrap()
        };
        let chained = step(&step(&marginal, &edge_01), &edge_12);
        assert_eq!(system.predicted_covariance(0.5, &pose), Some(chained));
    }

    /// `P_pred` is propagated from the last keyframe, so the mean is too: a
    /// tracking pose moved 1 cm before frame 6, which the tracker still
    /// tracks to the same visual pose, leaves the judged NIS where it was.
    #[test]
    fn the_gate_judges_against_the_keyframe_not_the_previous_frame() {
        let nis6 = |moved_m: f64| {
            let mut system = sliding_stereo_inertial(15);
            system.pose_gate = PoseGate::Innovation(InnovationGate {
                mode: InnovationMode::Observe,
            });
            for idx in 0..6 {
                process(&mut system, idx);
            }
            trust_a_tiny_covariance(&mut system);
            system.state.pose_world_to_cam.translation.x += moved_m;
            system.set_debug(true);
            process(&mut system, 6);
            let line = system
                .drain_debug_messages()
                .into_iter()
                .find(|m| m.starts_with("[nis]"))
                .unwrap();
            let value = line
                .split("nis6=")
                .nth(1)
                .unwrap()
                .split(' ')
                .next()
                .unwrap();
            value.parse::<f64>().unwrap()
        };
        let (still, moved) = (nis6(0.0), nis6(0.01));
        assert!(
            (moved - still).abs() <= 0.01 * still,
            "{still} against {moved}"
        );
    }

    /// Frame 6 of A fails in the tracker (its with-prediction inlier bar is
    /// out of reach); frame 6 of B is tracked, then refused by the gate. B
    /// must leave what A leaves: the refused frame is a coasted frame.
    #[test]
    fn a_frame_the_gate_refuses_leaves_the_state_a_coasted_frame_leaves() {
        let mut coasted = sliding_stereo_inertial(usize::MAX);
        let mut refused = sliding_stereo_inertial(15);
        for idx in 0..6 {
            let (a, b) = (process(&mut coasted, idx), process(&mut refused, idx));
            assert_eq!(a.status, b.status, "frame {idx}");
            assert_eq!(carried_state(&coasted), carried_state(&refused));
        }
        trust_a_tiny_covariance(&mut coasted);
        trust_a_tiny_covariance(&mut refused);
        let rejects = refused.run_counters().pose_innovation_rejects;

        // A coasted frame may still be a keyframe extending the map while lost.
        let a = process(&mut coasted, 6);
        let b = process(&mut refused, 6);
        assert_eq!(a.status, b.status);
        assert!(coasted.state.lost_since_sec.is_some() && refused.state.lost_since_sec.is_some());
        assert_eq!(refused.run_counters().pose_innovation_rejects, rejects + 1);
        assert_eq!(coasted.run_counters().pose_innovation_rejects, 0);
        assert_eq!(carried_state(&coasted), carried_state(&refused));
    }
}

mod corrections_while_lost {
    use super::*;
    use crate::mapping::map::{KeyframeBaCorrection, LocalBaMergeResult};
    use crate::pose_conversion::apply_reference_pose_correction;
    use crate::tracking::parallax::tests::map_with_keyframe_at;
    use kornia_algebra::SO3F64;
    use kornia_sensors::imu::ImuBias;

    fn pose(rotation: [f64; 3], translation: [f64; 3]) -> Pose3d {
        Pose3d::new(
            SO3F64::exp(Vec3F64::new(rotation[0], rotation[1], rotation[2])).matrix(),
            Vec3F64::new(translation[0], translation[1], translation[2]),
        )
    }

    /// A system lost since t = 1 s after tracking last at `last_tracked`,
    /// coasted to `coasted`, against reference keyframe 0.
    fn lost_system(last_tracked: Pose3d, coasted: Pose3d) -> SlamSystem {
        let mut system = SlamSystem::build(mono(), mono_rig()).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.current_keyframe_idx = Some(0);
        system.state.mode = SystemMode::Tracking;
        system.state.mark_lost(1.0, last_tracked, 0.95);
        system.state.pose_world_to_cam = coasted;
        system
    }

    fn correction() -> (Pose3d, Pose3d) {
        (
            Pose3d::IDENTITY,
            pose([0.01, -0.02, 0.03], [0.1, -0.05, 0.2]),
        )
    }

    #[test]
    fn a_local_ba_correction_while_lost_moves_the_last_tracked_pose() {
        let last_tracked = pose([0.0, 0.1, 0.0], [0.3, 0.0, 0.0]);
        let mut system = lost_system(last_tracked, pose([0.0, 0.2, 0.0], [0.6, 0.0, 0.0]));
        let (before, after) = correction();
        system
            .local_mapping
            .push_result_for_test(LocalBaMergeResult {
                keyframe_corrections: vec![KeyframeBaCorrection {
                    kf_idx: 0,
                    pose_before: before,
                    pose_after: after,
                    velocity_world: Vec3F64::ZERO,
                    imu_bias: ImuBias::default(),
                    propagated: false,
                }],
                ..LocalBaMergeResult::default()
            });
        system.apply_local_mapping_results();
        assert_eq!(
            system.state.pose_before_loss,
            Some(apply_reference_pose_correction(last_tracked, before, after))
        );
    }

    /// Lost against keyframe 0, the system coasts with keyframe 1 as its
    /// reference: the last tracked pose moves with 0, not with 1.
    #[test]
    fn the_last_tracked_pose_follows_its_anchor_not_the_coast_keyframe() {
        let last_tracked = pose([0.0, 0.1, 0.0], [0.3, 0.0, 0.0]);
        let mut system = lost_system(last_tracked, pose([0.0, 0.2, 0.0], [0.6, 0.0, 0.0]));
        system.state.current_keyframe_idx = Some(1);
        let (before, after) = correction();
        let corrected = |kf_idx| LocalBaMergeResult {
            keyframe_corrections: vec![KeyframeBaCorrection {
                kf_idx,
                pose_before: before,
                pose_after: after,
                velocity_world: Vec3F64::ZERO,
                imu_bias: ImuBias::default(),
                propagated: false,
            }],
            ..LocalBaMergeResult::default()
        };
        system.local_mapping.push_result_for_test(corrected(1));
        system.apply_local_mapping_results();
        assert_eq!(system.state.pose_before_loss, Some(last_tracked));
        system.local_mapping.push_result_for_test(corrected(0));
        system.apply_local_mapping_results();
        assert_eq!(
            system.state.pose_before_loss,
            Some(apply_reference_pose_correction(last_tracked, before, after))
        );
    }

    #[test]
    fn a_loop_correction_while_lost_moves_the_last_tracked_pose() {
        let last_tracked = pose([0.0, 0.1, 0.0], [0.3, 0.0, 0.0]);
        let coasted = pose([0.0, 0.2, 0.0], [0.6, 0.0, 0.0]);
        let mut system = lost_system(last_tracked, coasted);
        let (before, after) = correction();
        let (second_before, second_after) = (after, pose([0.0, 0.0, 0.01], [0.0, 0.1, 0.0]));
        system.adopt_loop_outcome(LoopClosingOutcome {
            tracking_correction: Some((
                apply_reference_pose_correction(coasted, before, after),
                Vec3F64::ZERO,
            )),
            loss_anchor_corrections: vec![(before, after), (second_before, second_after)],
            ..LoopClosingOutcome::default()
        });
        let once = apply_reference_pose_correction(last_tracked, before, after);
        assert_eq!(
            system.state.pose_before_loss,
            Some(apply_reference_pose_correction(
                once,
                second_before,
                second_after
            ))
        );
    }
}

mod recovery_after_loss {
    use super::*;
    use crate::tracking::parallax::tests::frame_seeing_points;

    /// World-to-camera pose of a camera centred at `(x, 0, 0)`.
    fn centred_at(x: f64) -> Pose3d {
        Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            Vec3F64::new(-x, 0.0, 0.0),
        )
    }

    /// A stereo-inertial system tracked to keyframe 40 at t = 10 s, lost from
    /// t = 10 s at `centred_at(1.0)` and coasted to `centred_at(coast_x)`.
    fn lost_metric_system(
        coast_x: f64,
        configure: impl FnOnce(&mut OrbSlamPipeline),
    ) -> SlamSystem {
        lost_system(CameraSelection::Stereo, coast_x, configure)
    }

    /// [`lost_metric_system`] with the given cameras.
    fn lost_system(
        cameras: CameraSelection,
        coast_x: f64,
        configure: impl FnOnce(&mut OrbSlamPipeline),
    ) -> SlamSystem {
        let mut config = config(cameras, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        configure(orb);
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        system.state.mode = SystemMode::Tracking;
        system.state.imu_initialized = true;
        system.state.imu_init_timestamp_sec = Some(2.0);
        system.state.last_keyframe_idx = Some(40);
        system.state.current_keyframe_idx = Some(40);
        system.inertial.last_keyframe_timestamp_sec = Some(10.0);
        system.state.mark_lost(10.0, centred_at(1.0), 9.95);
        system.state.pose_world_to_cam = centred_at(coast_x);
        system.state.velocity_world = Vec3F64::new(1.2, 0.0, 0.0);
        system
    }

    /// A stereo frame with no keypoints: bootstrap refuses it, so the state a
    /// give-up leaves stays observable.
    fn stereo_frame(idx: usize) -> Frame {
        let mut frame = frame_seeing_points(idx, Pose3d::IDENTITY, &[]);
        frame.depth = vec![2.0; frame.features.keypoints_xy.len().max(1)];
        frame
    }

    /// The base's give-up and the cold map after it. The expected values are
    /// frozen from 4baeacf, where the same scenario ran before the re-seed
    /// existed: a give-up resets, and the next 60-point stereo frame starts a
    /// map that waits for inertial initialization, with no pose-graph gap.
    #[test]
    fn a_give_up_with_the_default_policy_resets_as_the_base() {
        let vocabulary = saved_vocabulary("default-give-up");
        let mut system = lost_metric_system(7.0, |orb| {
            orb.loop_closing = LoopClosingMode::Enabled {
                vocabulary: vocabulary.0.clone(),
                graph: LoopGraphSettings::default(),
                execution: LoopClosingExecution::default(),
            };
        });
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        let (bias, gravity) = (system.inertial.bias, system.inertial.gravity_world);
        let mut status = TrackingStatus::Skipped;

        let result = system
            .recover_or_coast(&mut status, stereo_frame(140), centred_at(7.0), 15.0)
            .expect("an empty map gives up at once");

        assert_eq!(result.status, TrackingStatus::Skipped);
        assert_eq!(result.pose_world_to_cam, centred_at(7.0));
        assert!(!system.state.imu_initialized);
        assert_eq!(
            (system.inertial.bias.accel, system.inertial.bias.gyro),
            (bias.accel, bias.gyro)
        );
        assert_eq!(system.inertial.gravity_world, gravity);

        let pose = system.state.pose_world_to_cam;
        let points: Vec<Vec3F64> = (0..60)
            .map(|i| {
                pose.untransform_point(&Vec3F64::new(
                    (i % 10) as f64 * 0.1 - 0.45,
                    (i / 10) as f64 * 0.1 - 0.25,
                    2.0,
                ))
            })
            .collect();
        let mut seed = frame_seeing_points(141, pose, &points);
        seed.depth = vec![2.0; points.len()];
        let booted = system.bootstrap_step(seed, 15.05);

        // Frozen from 4baeacf.
        assert_eq!(booted.status, TrackingStatus::KeyframeAccepted);
        assert_eq!(system.state.mode, SystemMode::ImuInit);
        assert!(!system.state.imu_initialized);
        assert_eq!(system.state.pose_world_to_cam, centred_at(7.0));
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
        assert_eq!(system.state.velocity, None);
        assert_eq!(system.state.current_keyframe_idx, Some(141));
        assert_eq!(system.state.last_keyframe_idx, Some(141));
        assert_eq!(system.inertial.first_sample_sec(), Some(15.05));
        assert_eq!(system.inertial.pending_sample_count(), 191);
        assert_eq!(system.inertial.schedule.start_kf_idx(), Some(141));
        let map = system.map.lock().unwrap();
        assert_eq!((map.keyframes().len(), map.map_points().len()), (1, 60));
        drop(map);
        let closer = system.loop_closer.as_ref().expect("loop closing is on");
        assert!(closer.gaps_for_test().is_empty());
    }

    /// The lost system with the inertial state kept across a give-up.
    fn kept(coast_x: f64) -> SlamSystem {
        lost_metric_system(coast_x, |orb| {
            orb.tracking_loss.reseed.keep_inertial = true;
            orb.tracking_loss.reseed.min_seed_points = 10;
        })
    }

    fn held(coast_x: f64) -> SlamSystem {
        lost_metric_system(coast_x, |orb| {
            orb.tracking_loss.reseed.keep_inertial = true;
            orb.tracking_loss.reseed.seed = SeedPlacement::Held;
        })
    }

    /// `n` samples at 200 Hz from `t0`, turning at `gyro` and reading level.
    fn level_samples(t0: f64, n: usize, gyro: Vec3F64) -> Vec<ImuMeasurement> {
        (0..=n)
            .map(|i| ImuMeasurement {
                timestamp: t0 + i as f64 * 0.005,
                gyro,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect()
    }

    /// A held re-seed starts its map at the seed keyframe, at velocity zero,
    /// with no IMU edge and no landmark shared with an older keyframe. Its
    /// first local windows hold every keyframe of the new map: the seed
    /// keyframe stays fixed as the gauge anchor (ORB-SLAM3 keeps one fixed),
    /// and the two keyframes after it are solved.
    #[test]
    fn a_held_reseed_keeps_its_seed_keyframe_fixed() {
        let mut system = held(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        assert!(system.give_up(&stereo_frame(140), 5.0));
        let seed_pose = system.state.pose_world_to_cam;
        let booted = system.bootstrap_step(seeding_frame(141, seed_pose), 15.05);
        assert_eq!(booted.status, TrackingStatus::KeyframeAccepted);

        let state = |system: &SlamSystem, idx| {
            let map = system.map.lock().unwrap();
            let kf = map.get_keyframe(idx).expect("keyframe");
            format!(
                "{:?} {:?} {:?}",
                kf.frame.pose_world_to_cam, kf.velocity_world, kf.imu_bias
            )
        };
        let (landmarks, positions): (Vec<usize>, Vec<Vec3F64>) = {
            let map = system.map.lock().unwrap();
            let seed = map.get_keyframe(141).expect("seed keyframe");
            assert_eq!(seed.velocity_world, Vec3F64::ZERO, "held seeds rest");
            seed.map_point_by_desc_idx
                .iter()
                .flatten()
                .map(|&id| (id, map.map_points()[id].position))
                .unzip()
        };
        assert!(landmarks.len() >= 10, "{} landmarks", landmarks.len());
        let seeded = state(&system, 141);

        for (k, idx) in [(1.0, 142), (2.0, 143)] {
            let truth = Pose3d::new(
                seed_pose.rotation,
                seed_pose.translation - Vec3F64::new(0.02 * k, 0.0, 0.0),
            );
            let mut frame = frame_seeing_points(idx, truth, &positions);
            frame.depth = positions
                .iter()
                .map(|p| truth.transform_point(p).z as f32)
                .collect();
            // Start off the truth, so the solve has something to move.
            system.state.pose_world_to_cam = Pose3d::new(
                truth.rotation,
                truth.translation + Vec3F64::new(0.0, 0.01, 0.0),
            );
            let matches: Vec<(usize, usize)> = landmarks
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i))
                .collect();
            assert!(system.insert_keyframe(&frame, 15.05 + 0.05 * k, 0, &matches));
        }

        let map = system.map.lock().unwrap();
        assert_eq!(map.keyframes().len(), 3, "a new map of three keyframes");
        assert_eq!(map.imu_factors().len(), 2, "no edge into the seed");
        drop(map);
        assert_eq!(state(&system, 141), seeded);
        let newest = system
            .map
            .lock()
            .unwrap()
            .get_keyframe(143)
            .unwrap()
            .frame
            .pose_world_to_cam;
        assert_ne!(
            newest.translation.y,
            seed_pose.translation.y + 0.01,
            "solved"
        );
    }

    #[test]
    fn a_carried_give_up_frame_keeps_its_reseed_reason() {
        let mut system = kept(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        let mut status = TrackingStatus::Skipped;

        let result = system
            .recover_or_coast(&mut status, stereo_frame(140), centred_at(7.0), 15.0)
            .expect("an empty map gives up at once");

        assert_eq!(result.status, TrackingStatus::Skipped);
        assert!(system.state.reseeding());
        assert!(!system.reseed_held, "the coast was plausible");
        assert_eq!(system.last_skip, Some(SkipKind::Reseeding));
    }

    /// The loss was already running, so no new lost run; the give-up keeps
    /// the inertial state and its frame stalls the re-seed.
    #[test]
    fn reseed_counters_count_a_kept_give_up_and_its_stalled_frame() {
        let mut system = kept(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        let mut status = TrackingStatus::Skipped;
        system.recover_or_coast(&mut status, stereo_frame(140), centred_at(7.0), 15.0);

        let stage = system.stage_counters();
        assert_eq!((stage.coast.lost_runs, stage.coast.give_ups), (0, 1));
        let reseed = stage.reseed;
        assert_eq!(
            (
                reseed.reseeds_kept,
                reseed.reseeds_cold,
                reseed.reseeds_held,
                reseed.reseed_stall_frames
            ),
            (1, 0, 0, 1)
        );
    }

    #[test]
    fn reseed_counters_count_a_held_seed() {
        let mut system = held(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        assert!(system.give_up(&stereo_frame(140), 5.0));
        let reseed = system.stage_counters().reseed;
        assert_eq!((reseed.reseeds_kept, reseed.reseeds_held), (1, 1));
    }

    /// A new loss on an empty map: one lost run, given up at once and cold.
    #[test]
    fn coast_counters_count_a_lost_run_and_a_cold_give_up() {
        let mut system = lost_metric_system(7.0, |_| {});
        system.state.mark_tracked();
        let mut status = TrackingStatus::Skipped;
        system.recover_or_coast(&mut status, stereo_frame(140), centred_at(7.0), 15.0);

        let stage = system.stage_counters();
        assert_eq!((stage.coast.lost_runs, stage.coast.give_ups), (1, 1));
        assert_eq!(
            (stage.reseed.reseeds_cold, stage.reseed.reseeds_kept),
            (1, 0)
        );
    }

    /// A re-seed with `own_window_keyframes: 2` opens its window with the
    /// seed keyframe and fills it with the next.
    #[test]
    fn reseed_counters_count_an_own_window_opened_and_filled() {
        let mut system = lost_metric_system(7.0, |orb| {
            orb.tracking_loss.reseed.keep_inertial = true;
            orb.tracking_loss.reseed.min_seed_points = 10;
            orb.tracking_loss.reseed.own_window_keyframes = 2;
        });
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(14.0, 400, Vec3F64::ZERO));
        assert!(system.give_up(&stereo_frame(140), 5.0));
        let pose = system.state.pose_world_to_cam;
        let booted = system.bootstrap_step(seeding_frame(141, pose), 15.05);
        assert_eq!(booted.status, TrackingStatus::KeyframeAccepted);
        assert_eq!(system.stage_counters().reseed.own_windows_opened, 1);

        system.count_own_window_keyframe();

        assert_eq!(system.stage_counters().reseed.own_windows_filled, 1);
    }

    /// A re-seed frame through the public entry point reports `Reseeding` on
    /// its result, where the trajectory writer reads it.
    #[test]
    fn a_reseed_frame_reports_reseeding_on_its_result() {
        let mut system = reseeding_system();
        let dark = Image::from_size_val(
            ImageSize {
                width: 376,
                height: 240,
            },
            0u8,
        )
        .unwrap();

        let result = system.process_stereo(15.05, &dark, &dark).unwrap();

        assert_eq!(result.status, TrackingStatus::Skipped);
        assert_eq!(result.skip, Some(SkipKind::Reseeding));
    }

    #[test]
    fn a_plausible_coast_seeds_the_next_map_there_and_keeps_the_inertial_state() {
        let mut system = kept(7.0);

        assert!(system.give_up(&stereo_frame(140), 5.0));

        let state = &system.state;
        assert!(state.reseeding(), "the IMU stays initialized");
        assert_eq!(state.imu_init_timestamp_sec, Some(2.0));
        assert_eq!(state.pose_world_to_cam, centred_at(7.0));
        assert_eq!(state.velocity_world, Vec3F64::new(1.2, 0.0, 0.0));
        assert_eq!(
            state.bridge_anchor,
            Some(BridgeAnchor {
                kf_idx: 40,
                timestamp_sec: 10.0
            })
        );
    }

    /// The last tracked pose is one frame (50 ms) before the loss, so a 2.1 m
    /// coast given up 0.5 s into the loss spans 0.55 s: 3.8 m/s, under the
    /// 4 m/s limit, not the 4.2 m/s of the loss time alone.
    #[test]
    fn the_coast_speed_spans_the_gap_from_the_last_tracked_frame() {
        let mut system = kept(3.1);
        system.give_up(&stereo_frame(140), 0.5);
        assert_eq!(system.state.pose_world_to_cam, centred_at(3.1), "plausible");
        assert!(system.state.bridge_anchor.is_some());
    }

    /// A 3.3 m coast over the same 0.55 s is 6 m/s: past the walking default,
    /// within a platform's configured cap, for the gap and the runaway window.
    #[test]
    fn the_coast_speed_cap_is_the_configured_one() {
        let capped = |max_coast_speed_mps| {
            let mut system = lost_metric_system(4.3, |orb| {
                orb.tracking_loss.reseed.keep_inertial = true;
                orb.tracking_loss.reseed.min_seed_points = 10;
                orb.tracking_loss.reseed.max_coast_speed_mps = max_coast_speed_mps;
            });
            system.runaway.record(3.0, Vec3F64::ZERO);
            system.runaway.record(13.0, Vec3F64::new(60.0, 0.0, 0.0));
            let runaway = system.runaway.runaway();
            system.runaway.clear();
            system.give_up(&stereo_frame(140), 0.5);
            (runaway, system.state.pose_world_to_cam)
        };
        assert_eq!(capped(4.0), (true, centred_at(1.0)));
        assert_eq!(capped(8.0), (false, centred_at(4.3)));
    }

    #[test]
    fn a_runaway_coast_seeds_at_the_last_tracked_pose_at_rest_without_a_bridge() {
        let mut system = kept(-8.1e57);

        system.give_up(&stereo_frame(140), 5.0);

        let state = &system.state;
        assert!(state.reseeding());
        assert_eq!(state.pose_world_to_cam, centred_at(1.0));
        assert_eq!(state.velocity_world, Vec3F64::ZERO);
        assert_eq!(state.bridge_anchor, None);
    }

    /// A coast whose average over the gap looks like walking but whose last
    /// 10 s ran away is no seed either.
    #[test]
    fn a_runaway_over_the_window_overrides_a_plausible_gap_average() {
        let mut system = kept(7.0);
        system.runaway.record(3.0, Vec3F64::ZERO);
        system.runaway.record(13.0, Vec3F64::new(60.0, 0.0, 0.0));

        system.give_up(&stereo_frame(140), 5.0);

        assert_eq!(system.state.pose_world_to_cam, centred_at(1.0));
        assert_eq!(system.state.bridge_anchor, None);
        assert!(!system.runaway.runaway(), "the runaway history is dropped");
    }

    /// A frame without keypoints has no depth and reads monocular, but the
    /// map behind it is stereo: the inertial state is kept.
    #[test]
    fn a_featureless_frame_of_a_stereo_pipeline_keeps_the_inertial_state() {
        let mut system = kept(7.0);
        let featureless = frame_seeing_points(140, Pose3d::IDENTITY, &[]);
        assert!(!featureless.is_metric());

        assert!(system.give_up(&featureless, 5.0));

        assert!(system.state.reseeding());
        assert_eq!(system.state.pose_world_to_cam, centred_at(7.0));
    }

    /// A monocular pipeline starts over as the default does: the coasted pose
    /// kept, the inertial state reset.
    #[test]
    fn a_monocular_pipeline_starts_over_as_the_default_does() {
        let mut system = lost_system(CameraSelection::Mono, 7.0, |orb| {
            orb.tracking_loss.reseed.keep_inertial = true;
        });
        assert!(!system.give_up(&frame_seeing_points(140, Pose3d::IDENTITY, &[]), 5.0));
        assert!(!system.state.imu_initialized);
        assert_eq!(system.state.pose_world_to_cam, centred_at(7.0));
    }

    #[test]
    fn only_a_kept_inertial_state_feeds_the_runaway_check() {
        let mut default = lost_metric_system(7.0, |_| {});
        default.record_frame_pose(9.95, 10.0);
        default.state.pose_world_to_cam = centred_at(f64::NAN);
        default.record_frame_pose(10.0, 10.05);
        assert_eq!(default.runaway.speed_mps(), None);

        let mut kept = kept(7.0);
        kept.record_frame_pose(9.95, 10.0);
        kept.state.pose_world_to_cam = centred_at(f64::NAN);
        kept.record_frame_pose(10.0, 10.05);
        assert!(kept.runaway.runaway(), "a non-finite coast");
    }

    /// A loop or VIBA correction moves the recorded centres and the world the
    /// specific force was rotated into: the history is dropped, not read as
    /// a 60 m jump.
    #[test]
    fn a_world_correction_clears_the_runaway_and_tilt_history() {
        let mut kept = kept(7.0);
        kept.record_frame_pose(5.05, 5.1);
        kept.state.pose_world_to_cam = centred_at(60.0);
        kept.record_frame_pose(14.95, 15.0);
        let level =
            crate::inertial::ImuWindowStats::from_samples(&level_samples(14.0, 200, Vec3F64::ZERO))
                .unwrap();
        kept.tilt.record(
            15.0,
            &level,
            Vec3F64::ZERO,
            &kornia_algebra::Mat3F64::IDENTITY,
        );
        assert!(kept.runaway.runaway(), "53 m in 10 s in one world");
        assert!(kept.tilt.measured_up().is_some());

        kept.map.lock().unwrap().advance_world_epoch_for_test();
        kept.record_frame_pose(15.0, 15.05);

        assert!(!kept.runaway.runaway());
        assert_eq!(kept.runaway.speed_mps(), None, "one centre since the move");
        assert!(kept.tilt.measured_up().is_none());
    }

    /// The tilt history holds force rotated by the attitude before the jump;
    /// a relocalization drops it, as it drops the runaway window.
    #[test]
    fn a_relocalization_clears_the_tilt_history() {
        let mut kept = kept(7.0);
        let level =
            crate::inertial::ImuWindowStats::from_samples(&level_samples(14.0, 200, Vec3F64::ZERO))
                .unwrap();
        kept.tilt.record(
            15.0,
            &level,
            Vec3F64::ZERO,
            &kornia_algebra::Mat3F64::IDENTITY,
        );
        assert!(kept.tilt.measured_up().is_some());

        kept.adopt_relocalized_pose(centred_at(7.2), 40, 15.0, false);

        assert!(kept.tilt.measured_up().is_none());
    }

    /// The kept system with keyframe 40 at t = 10 s in its map, 2 s of IMU
    /// samples, and loop closing on: it notes pose-graph gaps.
    fn with_imu_and_closer(name: &str) -> (SlamSystem, SavedVocabulary) {
        let vocabulary = saved_vocabulary(name);
        let mut system = lost_metric_system(1.0, |orb| {
            orb.loop_closing = LoopClosingMode::Enabled {
                vocabulary: vocabulary.0.clone(),
                graph: LoopGraphSettings::default(),
                execution: LoopClosingExecution::default(),
            };
        });
        system.state.mark_tracked();
        system.state.pose_world_to_cam = centred_at(1.0);
        system.inertial.latest_image_timestamp_sec = Some(12.0);
        system.process_imu(&level_samples(10.0, 400, Vec3F64::ZERO));
        system
            .map
            .lock()
            .unwrap()
            .insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                40,
                centred_at(1.0),
                &[],
            )))
            .unwrap();
        (system, vocabulary)
    }

    /// The first keyframe after a `while_lost` jump starts a fresh IMU edge
    /// and joins the keyframe before it in the pose graph at no less than
    /// `max_jump_m`; without the knob the edge stays and no gap is noted.
    #[test]
    fn the_first_keyframe_after_a_relocalization_jump_has_no_imu_edge_across_it() {
        for while_lost in [false, true] {
            let (mut system, _vocabulary) = with_imu_and_closer("jump-edge");
            system.relocalization.while_lost = while_lost;
            system.adopt_relocalized_pose(centred_at(1.4), 40, 11.9, false);

            assert!(system.insert_keyframe(&stereo_frame(141), 12.0, 0, &[]));

            let edges = system.map.lock().unwrap().imu_factors().len();
            let gaps = system.loop_closer.as_ref().unwrap().gaps_for_test().clone();
            if !while_lost {
                assert_eq!(edges, 1, "the default keeps the edge 40 -> 141");
                assert!(gaps.is_empty());
                continue;
            }
            assert_eq!(edges, 0);
            let Some(&KeyframeGap::Reseeded { sigma_m, .. }) = gaps.get(&141) else {
                panic!("a gap at 141, got {gaps:?}");
            };
            assert!(sigma_m >= system.relocalization.max_jump_m, "{sigma_m}");
        }
    }

    /// A stereo frame at `pose` seeing 60 points 2 m ahead: enough to seed a map.
    fn seeding_frame(idx: usize, pose: Pose3d) -> Frame {
        let points: Vec<Vec3F64> = (0..60)
            .map(|i| {
                pose.untransform_point(&Vec3F64::new(
                    (i % 10) as f64 * 0.1 - 0.45,
                    (i / 10) as f64 * 0.1 - 0.25,
                    2.0,
                ))
            })
            .collect();
        let mut frame = frame_seeing_points(idx, pose, &points);
        frame.depth = vec![2.0; points.len()];
        frame
    }

    /// [`with_imu_and_closer`] given up at frame 140 with the inertial state
    /// kept and `relocalize_when_lost` as given; keyframe 40 lies in segment 0
    /// and the map just lost began at keyframe 100 as segment 1.
    fn given_up_with_closer(
        name: &str,
        relocalize_when_lost: bool,
    ) -> (SlamSystem, SavedVocabulary) {
        let (mut system, vocabulary) = with_imu_and_closer(name);
        system.recovery.keep_inertial = true;
        system.recovery.min_seed_points = 10;
        system.recovery.relocalize_when_lost = relocalize_when_lost;
        if relocalize_when_lost {
            system.segments.begin(0);
            system.segments.begin(100);
        }
        system.state.mark_lost(11.0, centred_at(1.0), 10.95);
        assert!(system.give_up(&stereo_frame(140), 0.5));
        assert!(system.state.reseeding());
        (system, vocabulary)
    }

    /// The relocalization the seam stands in for: against keyframe 40, 30 m
    /// from the coast.
    fn relocalized_far(system: &mut SlamSystem, _: &Frame, timestamp_sec: f64) -> bool {
        system.adopt_relocalized_pose(centred_at(31.0), 40, timestamp_sec, true);
        true
    }

    #[test]
    fn a_kept_reseed_never_relocalizes_by_default() {
        let (mut system, _vocabulary) = given_up_with_closer("no-lost-reloc", false);
        let pose = system.state.pose_world_to_cam;

        let result = system.bootstrap_step_with(seeding_frame(141, pose), 11.6, |_, _, _| {
            panic!("relocalization tried without the knob")
        });

        assert_eq!(result.status, TrackingStatus::KeyframeAccepted);
        assert!(system.segments.is_empty());
        assert_eq!(system.run_counters().relocalizations_after_give_up, 0);
    }

    /// The relocalized frame tracks on at once: no seed keyframe, `Tracking`
    /// against the found keyframe, no keyframe for an IMU edge to start from.
    #[test]
    fn a_reseeding_frame_that_relocalizes_tracks_on_without_a_seed() {
        let (mut system, _vocabulary) = given_up_with_closer("lost-reloc-tracks", true);
        let pose = system.state.pose_world_to_cam;
        let keyframes = system.map.lock().unwrap().keyframes().len();

        let result = system.bootstrap_step_with(seeding_frame(141, pose), 11.6, relocalized_far);

        assert_eq!(result.status, TrackingStatus::Tracked);
        assert_eq!(result.pose_world_to_cam, centred_at(31.0));
        assert_eq!(system.state.mode, SystemMode::Tracking);
        assert_eq!(system.state.current_keyframe_idx, Some(40));
        assert_eq!(system.state.last_keyframe_idx, None);
        assert_eq!(system.state.bridge_anchor, None);
        assert_eq!(system.inertial.last_keyframe_timestamp_sec, Some(11.6));
        assert_eq!(system.map.lock().unwrap().keyframes().len(), keyframes);
        assert_eq!(system.run_counters().relocalizations_after_give_up, 1);
    }

    /// A try against the closer's database that finds nothing, then an
    /// adoption through the seam.
    #[test]
    fn relocalization_counters_count_attempts_and_adoptions() {
        let (mut system, _vocabulary) = given_up_with_closer("reloc-counters", true);
        assert!(!system.relocalize_with(&stereo_frame(141), 11.6, true));
        let counters = system.stage_counters().relocalization;
        assert_eq!(
            (
                counters.relocalization_attempts,
                counters.relocalization_refused_jump,
                counters.relocalizations_adopted
            ),
            (1, 0, 0)
        );

        let pose = system.state.pose_world_to_cam;
        system.bootstrap_step_with(seeding_frame(142, pose), 11.65, relocalized_far);

        assert_eq!(
            system
                .stage_counters()
                .relocalization
                .relocalizations_adopted,
            1
        );
    }

    /// The next keyframe has no IMU edge across the jump, joins keyframe 40
    /// in the pose graph, and rejoins its segment.
    #[test]
    fn the_keyframe_after_a_lost_relocalization_joins_the_found_keyframe() {
        let (mut system, _vocabulary) = given_up_with_closer("lost-reloc-joins", true);
        let pose = system.state.pose_world_to_cam;
        system.bootstrap_step_with(seeding_frame(141, pose), 11.6, relocalized_far);
        let edges = system.map.lock().unwrap().imu_factors().len();

        assert!(system.insert_keyframe(&stereo_frame(142), 11.65, 0, &[]));

        assert_eq!(system.map.lock().unwrap().imu_factors().len(), edges);
        let gaps = system.loop_closer.as_ref().unwrap().gaps_for_test();
        assert!(
            matches!(
                gaps.get(&142),
                Some(&KeyframeGap::Relocalized { found_kf: 40, sigma_m, .. }) if sigma_m >= 29.0
            ),
            "{gaps:?}"
        );
        assert_eq!(system.segments.of(142), system.segments.of(40));
        assert_eq!(system.segments.latest(), 0);
        assert_eq!(system.state.relocalization_jump, None);
    }

    /// A later relocalization while lost measured the pose against its own
    /// keyframe: the kept gap follows it there, with the wider sigmas, and
    /// the next keyframe stays in that keyframe's segment.
    #[test]
    fn a_later_relocalization_replaces_the_found_keyframe() {
        let (mut system, _vocabulary) = given_up_with_closer("lost-reloc-later", true);
        let pose = system.state.pose_world_to_cam;
        system.bootstrap_step_with(seeding_frame(141, pose), 11.6, relocalized_far);
        system.relocalization.while_lost = true;
        system
            .map
            .lock()
            .unwrap()
            .insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                120,
                centred_at(31.0),
                &[],
            )))
            .unwrap();

        system.adopt_relocalized_pose(centred_at(31.2), 120, 11.62, false);

        let jump = system.state.relocalization_jump;
        assert!(
            matches!(
                jump,
                Some(KeyframeGap::Relocalized { found_kf: 120, sigma_m, .. }) if sigma_m >= 29.0
            ),
            "{jump:?}"
        );
        assert!(system.insert_keyframe(&stereo_frame(142), 11.65, 0, &[]));
        assert_eq!(system.segments.of(142), 1);
        assert_eq!(system.segments.latest(), 1);
    }

    /// The rejoin is recorded at the first keyframe after the jump: a loss
    /// before it leaves the just-lost segment the latest, so the older one is
    /// still older.
    #[test]
    fn a_lost_relocalization_that_dies_before_a_keyframe_leaves_the_segments() {
        let (mut system, _vocabulary) = given_up_with_closer("lost-reloc-dies", true);
        let pose = system.state.pose_world_to_cam;
        system.bootstrap_step_with(seeding_frame(141, pose), 11.6, relocalized_far);

        assert_eq!(system.segments.latest(), 1);
        assert_eq!(system.segments.of(141), 1);
        assert_ne!(system.segments.of(40), system.segments.latest());
    }

    /// The recording follows a lost relocalization back into the older
    /// segment from the first keyframe after the jump, as the online
    /// segments do.
    #[test]
    fn the_recording_follows_a_lost_relocalization_into_the_older_segment() {
        let (mut system, _vocabulary) = given_up_with_closer("session-rejoin", true);
        system.set_session_recording(true);
        let log = system.session.as_mut().unwrap();
        log.begin_segment(0, true);
        log.begin_segment(100, true);
        let pose = system.state.pose_world_to_cam;
        system.bootstrap_step_with(seeding_frame(141, pose), 11.6, relocalized_far);

        assert!(system.insert_keyframe(&stereo_frame(142), 11.65, 0, &[]));

        let log = system.session.as_ref().unwrap();
        assert_eq!(log.segment_of(142), (0, true));
        assert_eq!(log.segment_of(120), (1, true));
    }

    /// A relocalization jump inside one segment restarts the online IMU
    /// chain: the recording marks the first keyframe after it.
    #[test]
    fn the_recording_marks_the_imu_chain_restart_after_a_jump() {
        let (mut system, _vocabulary) = with_imu_and_closer("session-chain");
        system.relocalization.while_lost = true;
        system.set_session_recording(true);
        system.session.as_mut().unwrap().begin_segment(0, true);
        system.adopt_relocalized_pose(centred_at(1.4), 40, 11.9, false);

        assert!(system.insert_keyframe(&stereo_frame(141), 12.0, 0, &[]));

        assert_eq!(system.map.lock().unwrap().imu_factors().len(), 0);
        let log = system.session.as_ref().unwrap();
        assert!(log.starts_chain(141));
        assert!(!log.starts_chain(40));
    }

    /// Gravity, biases and scale are kept, so the camera-frame velocity
    /// survives a lost relocalization even with `while_lost` off.
    #[test]
    fn a_lost_relocalization_keeps_the_camera_frame_velocity() {
        let mut system = kept(7.0);
        assert!(!system.relocalization.while_lost);
        let before = system.state.pose_world_to_cam;
        let velocity = system.state.velocity_world;
        let after = Pose3d::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 90f64.to_radians())).matrix(),
            Vec3F64::new(0.3, -0.2, 0.1),
        );

        system.adopt_relocalized_pose(after, 40, 15.0, true);

        let in_camera_before: Vec3F64 = before.rotation * velocity;
        let in_camera_after: Vec3F64 = after.rotation * system.state.velocity_world;
        assert!(
            (in_camera_after - in_camera_before).length() < 1e-12,
            "{in_camera_before:?} became {in_camera_after:?}"
        );
        assert!(
            matches!(
                system.state.relocalization_jump,
                Some(KeyframeGap::Relocalized { found_kf: 40, .. })
            ),
            "{:?}",
            system.state.relocalization_jump
        );
    }

    /// A relocalization moves the pose without moving the world, and a loop
    /// tracking correction need not arrive with a new epoch: either restarts
    /// the runaway window instead of reading the jump as speed.
    #[test]
    fn a_relocalized_or_loop_corrected_pose_restarts_the_runaway_window() {
        let corrections: [fn(&mut SlamSystem); 2] = [
            |system| system.adopt_relocalized_pose(centred_at(61.0), 40, 15.0, false),
            |system| {
                system.adopt_loop_outcome(LoopClosingOutcome {
                    tracking_correction: Some((centred_at(61.0), Vec3F64::ZERO)),
                    ..Default::default()
                })
            },
        ];
        for correct in corrections {
            let mut system = kept(7.0);
            system.record_frame_pose(5.05, 5.1);
            system.state.pose_world_to_cam = centred_at(60.0);
            system.record_frame_pose(14.95, 15.0);
            assert!(system.runaway.runaway());

            correct(&mut system);
            system.record_frame_pose(15.0, 15.05);

            assert!(!system.runaway.runaway());
            assert_eq!(system.runaway.speed_mps(), None);
        }
    }

    /// The bridge is the IMU edge from the anchor to the new keyframe with
    /// its covariance scaled by `BRIDGE_COVARIANCE_SCALE`.
    #[test]
    fn the_bridge_edge_spans_the_gap_with_an_inflated_covariance() {
        let mut system = kept(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(10.0, 1000, Vec3F64::new(0.0, 0.01, 0.0)));
        {
            let mut map = system.map.lock().unwrap();
            for (idx, x) in [(40, 1.0), (141, 7.0)] {
                map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                    idx,
                    centred_at(x),
                    &[],
                )))
                .unwrap();
            }
        }
        let anchor = BridgeAnchor {
            kf_idx: 40,
            timestamp_sec: 10.0,
        };

        let gap = system.publish_bridge(anchor, 141, 15.0);

        let plain = system
            .inertial
            .keyframe_edge(system.rig.imu_noise(), 40, 141, 10.0, 15.0)
            .unwrap();
        let map = system.map.lock().unwrap();
        let [bridge] = map.imu_factors() else {
            panic!("one bridge edge, got {}", map.imu_factors().len());
        };
        assert_eq!((bridge.prev_kf_idx, bridge.curr_kf_idx), (40, 141));
        recovery::tests::assert_scaled(
            plain.preintegrated.covariance.as_slice(),
            bridge.preintegrated.covariance.as_slice(),
            recovery::BRIDGE_COVARIANCE_SCALE,
        );
        let replayed = bridge.repreintegrate(bridge.preintegrated.bias);
        assert_eq!(replayed.covariance, bridge.preintegrated.covariance);
        // The graph gap is the largest one-sigma axis of the position and rotation blocks,
        // between the largest variance and the trace; the position adds the anchor velocity
        // and accel bias errors over the 5 s coast, 0.1 * 5 + 0.5 * 0.2 * 25 = 3 m.
        let covariance = &bridge.preintegrated.covariance;
        let bounds = |base: usize| {
            let diagonal = (base..base + 3).map(|i| covariance[(i, i)]);
            (
                diagonal.clone().fold(0.0, f64::max).sqrt(),
                diagonal.sum::<f64>().sqrt(),
            )
        };
        let Some(KeyframeGap::Reseeded { sigma_m, sigma_rad }) = gap else {
            panic!("a published bridge gives a re-seed gap, got {gap:?}");
        };
        let anchor_terms = recovery::BRIDGE_VELOCITY_SIGMA_MPS * 5.0
            + 0.5 * recovery::BRIDGE_ACCEL_BIAS_SIGMA * 25.0;
        assert!((anchor_terms - 3.0).abs() < 1e-12);
        // The rotation adds the gyro bias error over the coast, 0.08 * 5 = 0.4 rad.
        let gyro_bias_term = recovery::BRIDGE_GYRO_BIAS_SIGMA * 5.0;
        assert!((gyro_bias_term - 0.4).abs() < 1e-12);
        for (sigma, (low, high)) in [
            (sigma_m - anchor_terms, bounds(6)),
            (sigma_rad - gyro_bias_term, bounds(0)),
        ] {
            assert!(
                low - 1e-12 <= sigma && sigma <= high + 1e-12,
                "{sigma} outside [{low}, {high}]"
            );
        }
    }

    /// The gap's sigmas are the largest axis of each block: a correlated
    /// position block `[[4, 3, 0], [3, 4, 0], [0, 0, 1]]` has eigenvalue 7, not
    /// its largest diagonal 4; the diagonal rotation block `(4, 1, 1)` is the
    /// control. No time adds no anchor or bias terms.
    #[test]
    fn a_bridge_gap_takes_the_largest_eigenvalue_of_each_block() {
        let mut covariance = Mat9F64::zeros();
        for (i, v) in [4.0, 1.0, 1.0].into_iter().enumerate() {
            covariance[(i, i)] = v;
        }
        for (i, v) in [4.0, 4.0, 1.0].into_iter().enumerate() {
            covariance[(6 + i, 6 + i)] = v;
        }
        covariance[(6, 7)] = 3.0;
        covariance[(7, 6)] = 3.0;

        let KeyframeGap::Reseeded { sigma_m, sigma_rad } = bridge_gap(
            &covariance,
            0.0,
            recovery::BRIDGE_ACCEL_BIAS_SIGMA,
            recovery::BRIDGE_GYRO_BIAS_SIGMA,
        ) else {
            unreachable!("a re-seed gap")
        };

        assert!((sigma_m - 7f64.sqrt()).abs() < 1e-12, "{sigma_m}");
        assert!((sigma_rad - 2.0).abs() < 1e-12, "{sigma_rad}");
    }

    /// `Fixed` keeps the constants whatever the IMU; `ImuRandomWalk` reads the
    /// rig's bias random walk over the gap, sigma * sqrt(4 s) = 2 sigma.
    #[test]
    fn the_bridge_bias_follows_the_imu_only_under_the_random_walk() {
        use recovery::BridgeBias;
        let imu = |accel_bias_noise, gyro_bias_noise| kornia_sensors::imu::ImuNoise {
            gyro_noise: 1.6968e-4,
            accel_noise: 2.0e-3,
            gyro_bias_noise,
            accel_bias_noise,
        };
        let (quiet, noisy) = (imu(3.0e-3, 2.0e-5), imu(3.0e-2, 2.0e-4));
        let gap = |bias: BridgeBias, noise| {
            let (accel, gyro) = bias.sigmas(&noise, 4.0);
            let KeyframeGap::Reseeded { sigma_m, sigma_rad } =
                bridge_gap(&Mat9F64::zeros(), 4.0, accel, gyro)
            else {
                unreachable!("a re-seed gap")
            };
            (sigma_m, sigma_rad)
        };
        let close = |(m, r): (f64, f64), (em, er): (f64, f64)| {
            assert!((m - em).abs() < 1e-12 && (r - er).abs() < 1e-12, "{m} {r}");
        };
        let velocity = recovery::BRIDGE_VELOCITY_SIGMA_MPS * 4.0;
        for noise in [quiet, noisy] {
            close(
                gap(BridgeBias::Fixed, noise),
                (velocity + 0.5 * 0.2 * 16.0, 0.08 * 4.0),
            );
        }
        close(
            gap(BridgeBias::ImuRandomWalk, quiet),
            (velocity + 0.5 * 6.0e-3 * 16.0, 4.0e-5 * 4.0),
        );
        close(
            gap(BridgeBias::ImuRandomWalk, noisy),
            (velocity + 0.5 * 6.0e-2 * 16.0, 4.0e-4 * 4.0),
        );
    }

    /// An unbridged re-seed is placed to within the coast speed over the time
    /// since the last keyframe, and turned to within the gyro noise and the
    /// largest kept gyro bias over it.
    #[test]
    fn an_unbridged_reseed_gap_grows_with_the_time_since_the_last_keyframe() {
        let system = kept(7.0);
        let gyro_noise = system.rig.imu_noise().gyro_noise;
        assert_eq!(gyro_noise, 1.6968e-4);
        let KeyframeGap::Reseeded { sigma_m, sigma_rad } = system.unbridged_reseed_gap(12.5) else {
            unreachable!("a re-seed gap")
        };
        assert_eq!(
            sigma_m,
            recovery::RecoveryConfig::default().max_coast_speed_mps * 2.5
        );
        let expected =
            gyro_noise * 2.5f64.sqrt() + kornia_sensors::ImuBiasLimits::default().gyro * 2.5;
        assert!(
            (sigma_rad - expected).abs() < 1e-12,
            "{sigma_rad} {expected}"
        );
        assert!((sigma_rad - 0.750268).abs() < 1e-6, "{sigma_rad}");
    }

    /// The same gap reads the configured coast cap and the rig's gyro limit:
    /// 8 m/s * 2.5 s and 0.1 rad/s * 2.5 s.
    #[test]
    fn an_unbridged_reseed_gap_reads_the_configured_cap_and_the_rigs_gyro_limit() {
        let mut system = lost_metric_system(7.0, |orb| {
            orb.tracking_loss.reseed.keep_inertial = true;
            orb.tracking_loss.reseed.min_seed_points = 10;
            orb.tracking_loss.reseed.max_coast_speed_mps = 8.0;
        });
        if let Some(imu) = system.rig.imu.as_mut() {
            imu.bias_limits.gyro = 0.1;
        }
        let gyro_noise = system.rig.imu_noise().gyro_noise;
        let KeyframeGap::Reseeded { sigma_m, sigma_rad } = system.unbridged_reseed_gap(12.5) else {
            unreachable!("a re-seed gap")
        };
        assert_eq!(sigma_m, 8.0 * 2.5);
        let expected = gyro_noise * 2.5f64.sqrt() + 0.1 * 2.5;
        assert!(
            (sigma_rad - expected).abs() < 1e-12,
            "{sigma_rad} {expected}"
        );
    }

    /// A held seed sits where the camera was last tracked (9.95 s), so its gap
    /// spans from there, not from a coast keyframe inserted at 14 s.
    #[test]
    fn a_held_reseed_gap_spans_from_the_last_tracked_pose() {
        let mut system = held(3.1);
        assert!(system.give_up(&stereo_frame(140), 5.0));
        system.inertial.last_keyframe_timestamp_sec = Some(14.0);

        let KeyframeGap::Reseeded { sigma_m, sigma_rad } = system.unbridged_reseed_gap(15.0) else {
            unreachable!("a re-seed gap")
        };

        let gap_sec = 15.0 - 9.95;
        assert!(
            (sigma_m - recovery::RecoveryConfig::default().max_coast_speed_mps * gap_sec).abs()
                < 1e-9,
            "{sigma_m}"
        );
        assert!((sigma_m - 20.2).abs() < 1e-9);
        let gyro_noise = system.rig.imu_noise().gyro_noise;
        let rotation =
            gyro_noise * gap_sec.sqrt() + kornia_sensors::ImuBiasLimits::default().gyro * gap_sec;
        assert!((sigma_rad - rotation).abs() < 1e-12, "{sigma_rad}");
    }

    /// A levelled seed was turned by the levelling angle: the gap covers it
    /// even when the time since the last keyframe is short.
    #[test]
    fn a_levelled_reseed_gap_covers_the_levelling_angle() {
        let mut system = kept(7.0);
        let samples: Vec<ImuMeasurement> = (0..=200)
            .map(|i| ImuMeasurement {
                timestamp: 13.0 + i as f64 * 0.01,
                gyro: Vec3F64::ZERO,
                accel: -system.inertial.gravity_world,
            })
            .collect();
        let stats = crate::inertial::ImuWindowStats::from_samples(&samples).unwrap();
        let tilted = kornia_algebra::SO3F64::exp(Vec3F64::new(20f64.to_radians(), 0.0, 0.0));
        system
            .tilt
            .record(15.0, &stats, Vec3F64::ZERO, &tilted.matrix());
        assert!(system.give_up(&stereo_frame(140), 5.0));
        system.inertial.last_keyframe_timestamp_sec = Some(14.99);

        let KeyframeGap::Reseeded { sigma_rad, .. } = system.unbridged_reseed_gap(15.0) else {
            unreachable!("a re-seed gap")
        };

        assert!(sigma_rad >= 20f64.to_radians() - 1e-6, "{sigma_rad}");
    }

    /// A kept give-up's next map starts with the bridge edge from the last
    /// keyframe and tracks inertially at once.
    #[test]
    fn a_bridged_reseed_starts_tracking_with_the_bridge_edge() {
        let mut system = kept(7.0);
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(10.0, 1000, Vec3F64::ZERO));
        system
            .map
            .lock()
            .unwrap()
            .insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                40,
                centred_at(1.0),
                &[],
            )))
            .unwrap();
        system.give_up(&stereo_frame(140), 5.0);
        assert!(system.state.bridge_anchor.is_some());

        let pose = system.state.pose_world_to_cam;
        let points: Vec<Vec3F64> = (0..12)
            .map(|i| {
                pose.untransform_point(&Vec3F64::new(
                    (i % 4) as f64 * 0.3 - 0.45,
                    (i / 4) as f64 * 0.3 - 0.3,
                    2.0,
                ))
            })
            .collect();
        let mut seed = frame_seeing_points(141, pose, &points);
        seed.depth = vec![2.0; points.len()];
        let result = system.bootstrap_stereo(seed, 15.0);

        assert_eq!(result.status, TrackingStatus::KeyframeAccepted);
        assert_eq!(system.state.mode, SystemMode::Tracking);
        assert!(system.state.bridge_anchor.is_none());
        let map = system.map.lock().unwrap();
        assert_eq!(
            map.get_keyframe(141).unwrap().velocity_world,
            Vec3F64::new(1.2, 0.0, 0.0)
        );
        assert!(
            map.imu_factors()
                .iter()
                .any(|f| (f.prev_kf_idx, f.curr_kf_idx) == (40, 141)),
            "the bridge edge"
        );
    }

    /// A system re-seeding after a plausible give-up at t = 15 s, with level
    /// static IMU samples buffered to t = 16 s.
    fn reseeding_system() -> SlamSystem {
        let mut system = kept(7.0);
        system.give_up(&stereo_frame(140), 5.0);
        system.state.last_frame_timestamp_sec = 15.0;
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(15.0, 200, Vec3F64::ZERO));
        system
    }

    #[test]
    fn a_stalled_reseed_coasts_on_the_kept_inertial_state() {
        let mut system = reseeding_system();

        assert!(system.coast_while_reseeding(141, 15.05));

        let centre = system.state.pose_world_to_cam.camera_centre();
        assert!((centre.x - (7.0 + 1.2 * 0.05)).abs() < 1e-6, "{centre:?}");
        assert_eq!(system.state.last_frame_timestamp_sec, 15.05);
        assert!(system.state.bridge_anchor.is_some());
    }

    /// A frame without keypoints has no depth, so it is not metric; while
    /// re-seeding it still coasts and prunes no sample the bridge needs.
    #[test]
    fn a_frame_without_keypoints_while_reseeding_coasts_and_keeps_the_bridge_samples() {
        let mut system = reseeding_system();
        let empty = frame_seeing_points(141, Pose3d::IDENTITY, &[]);
        assert!(!empty.is_metric());

        let result = system.bootstrap_step(empty, 15.05);

        assert_eq!(result.status, TrackingStatus::Skipped);
        assert_eq!(system.last_skip, Some(SkipKind::Reseeding));
        assert_eq!(system.state.last_frame_timestamp_sec, 15.05);
        let centre = system.state.pose_world_to_cam.camera_centre();
        assert!((centre.x - (7.0 + 1.2 * 0.05)).abs() < 1e-6, "{centre:?}");
        assert_eq!(system.inertial.first_sample_sec(), Some(15.0));
        assert!(system.state.bridge_anchor.is_some());
    }

    #[test]
    fn a_runaway_while_reseeding_holds_the_pose_at_rest_and_drops_the_bridge() {
        let mut system = reseeding_system();
        system.runaway.record(14.0, Vec3F64::new(-100.0, 0.0, 0.0));

        assert!(!system.coast_while_reseeding(141, 15.05));
        assert!(!system.coast_while_reseeding(142, 15.1), "still held");

        assert_eq!(system.state.pose_world_to_cam, centred_at(7.0));
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
        assert_eq!(system.state.bridge_anchor, None);
    }

    #[test]
    fn a_bridge_older_than_max_bridge_sec_is_dropped() {
        let mut system = kept(7.0);
        system.give_up(&stereo_frame(140), 5.0);
        assert!(system.live_bridge_anchor(19.9).is_some());
        assert!(system.live_bridge_anchor(20.1).is_none());
        assert!(system.state.bridge_anchor.is_none());
    }

    /// World-to-camera pose with camera-to-world rotation `exp(axis_angle)`
    /// and centre `centre`.
    fn turned_at(axis_angle: Vec3F64, centre: Vec3F64) -> Pose3d {
        let cam_to_world = kornia_algebra::SO3F64::exp(axis_angle).matrix();
        Pose3d::new(
            cam_to_world.transpose(),
            -(cam_to_world.transpose() * centre),
        )
    }

    #[test]
    fn an_implausible_coast_seeds_the_last_tracked_position_with_the_propagated_attitude() {
        let mut system = kept(1.0);
        let coasted = turned_at(Vec3F64::new(0.0, 0.7, 0.1), Vec3F64::new(300.0, 0.0, 0.0));
        system.state.pose_world_to_cam = coasted;

        assert!(system.give_up(&stereo_frame(140), 5.0));

        let seed = system.state.pose_world_to_cam;
        assert!((seed.camera_centre() - Vec3F64::new(1.0, 0.0, 0.0)).length() < 1e-9);
        assert!(seed.rotation_defect() < 1e-9);
        let turn = (seed.rotation - coasted.rotation).to_cols_array();
        assert!(turn.iter().all(|d| d.abs() < 1e-12), "{turn:?}");
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
        assert_eq!(system.state.bridge_anchor, None);
        assert!(system.reseed_held);
    }

    #[test]
    fn a_held_reseed_keeps_integrating_the_attitude() {
        let mut system = kept(7.0);
        system.give_up(&stereo_frame(140), 5.0);
        system.state.last_frame_timestamp_sec = 15.0;
        system.inertial.latest_image_timestamp_sec = Some(15.0);
        system.process_imu(&level_samples(15.0, 400, Vec3F64::new(0.0, 0.5, 0.0)));
        system.runaway.record(14.0, Vec3F64::new(-100.0, 0.0, 0.0));

        system.coast_while_reseeding(141, 15.1);
        system.coast_while_reseeding(142, 15.5);

        let pose = system.state.pose_world_to_cam;
        let centre = pose.camera_centre();
        assert!(
            (centre - Vec3F64::new(7.0, 0.0, 0.0)).length() < 1e-9,
            "{centre:?}"
        );
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
        // 0.5 rad/s over 0.5 s about the body (and camera) y axis.
        let turned = kornia_algebra::SO3F64::from_matrix(&pose.rotation.transpose())
            .log()
            .length();
        assert!((turned - 0.25).abs() < 1e-3, "{turned}");
    }

    #[test]
    fn a_reseed_starved_past_the_bridge_holds_its_translation() {
        let mut system = reseeding_system();
        system.coast_while_reseeding(141, 15.05);
        assert!(!system.reseed_held);
        system.state.last_frame_timestamp_sec = 20.05;
        system.inertial.latest_image_timestamp_sec = Some(20.1);
        system.coast_while_reseeding(242, 20.1);
        assert!(system.reseed_held, "the bridge from t = 10 s outgrew 10 s");
        assert_eq!(system.state.bridge_anchor, None);
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
    }

    #[test]
    fn a_tilted_seed_is_levelled_about_its_centre_at_rest_without_a_bridge() {
        let mut system = kept(7.0);
        let gravity = system.inertial.gravity_world;
        let samples: Vec<ImuMeasurement> = (0..=200)
            .map(|i| ImuMeasurement {
                timestamp: 13.0 + i as f64 * 0.01,
                gyro: Vec3F64::ZERO,
                accel: -gravity,
            })
            .collect();
        let stats = crate::inertial::ImuWindowStats::from_samples(&samples).unwrap();
        // The body reads level, but the kept attitude (camera = body) is 20 deg
        // off, both in the tilt check and in the seed.
        let tilted =
            kornia_algebra::SO3F64::exp(Vec3F64::new(20f64.to_radians(), 0.0, 0.0)).matrix();
        system.tilt.record(15.0, &stats, Vec3F64::ZERO, &tilted);
        let centre = Vec3F64::new(7.0, 0.0, 0.0);
        system.state.pose_world_to_cam =
            Pose3d::new(tilted.transpose(), -(tilted.transpose() * centre));

        assert!(system.give_up(&stereo_frame(140), 5.0));

        let seed = system.state.pose_world_to_cam;
        assert!((seed.camera_centre() - centre).length() < 1e-9);
        // The levelled attitude carries the measured body force to world up.
        let force_world = seed.inverse().rotation * stats.mean_accel;
        let tilt = crate::inertial::divergence::tilt_deg(force_world, gravity);
        assert!(tilt.to_radians() < 1e-6, "{tilt} deg");
        assert_eq!(system.state.velocity_world, Vec3F64::ZERO);
        assert_eq!(system.state.bridge_anchor, None);
    }

    /// 1.9 m/s^2 of sustained lateral acceleration on a level attitude turns
    /// the mean specific force by 10.96 deg, but lengthens it to 9.99 m/s^2,
    /// outside the band of g: the seed is not levelled and keeps its bridge.
    #[test]
    fn a_sustained_acceleration_is_not_levelled() {
        let mut system = kept(7.0);
        let gravity = system.inertial.gravity_world;
        let samples: Vec<ImuMeasurement> = (0..=200)
            .map(|i| ImuMeasurement {
                timestamp: 13.0 + i as f64 * 0.01,
                gyro: Vec3F64::ZERO,
                accel: -gravity + Vec3F64::new(1.9, 0.0, 0.0),
            })
            .collect();
        let stats = crate::inertial::ImuWindowStats::from_samples(&samples).unwrap();
        system.tilt.record(
            15.0,
            &stats,
            Vec3F64::ZERO,
            &kornia_algebra::Mat3F64::IDENTITY,
        );
        let tilt =
            crate::inertial::divergence::tilt_deg(system.tilt.measured_up().unwrap(), gravity);
        assert!((tilt - 10.96).abs() < 0.01, "{tilt}");

        assert!(system.give_up(&stereo_frame(140), 5.0));

        assert_eq!(system.state.pose_world_to_cam, centred_at(7.0));
        assert!(system.state.bridge_anchor.is_some());
    }

    #[test]
    fn a_bias_outside_the_envelope_is_zeroed_at_a_reseed() {
        let mut system = kept(7.0);
        system.inertial.bias.accel = Vec3F64::new(0.8, 0.0, 0.0);
        system.inertial.bias.gyro = Vec3F64::new(0.01, 0.0, 0.0);

        system.give_up(&stereo_frame(140), 5.0);

        assert_eq!(system.inertial.bias.accel, Vec3F64::ZERO);
        assert_eq!(system.inertial.bias.gyro, Vec3F64::new(0.01, 0.0, 0.0));
    }

    /// The envelope is the IMU's, from the rig calibration: 0.4 m/s^2 is
    /// kept under the default 0.5 and zeroed under a rig limit of 0.3.
    #[test]
    fn the_bias_envelope_is_the_rigs() {
        let reseeded_accel = |limit: Option<f64>| {
            let mut system = kept(7.0);
            if let (Some(limit), Some(imu)) = (limit, system.rig.imu.as_mut()) {
                imu.bias_limits.accel = limit;
            }
            system.inertial.bias.accel = Vec3F64::new(0.4, 0.0, 0.0);
            system.give_up(&stereo_frame(140), 5.0);
            system.inertial.bias.accel
        };
        assert_eq!(reseeded_accel(None), Vec3F64::new(0.4, 0.0, 0.0));
        assert_eq!(reseeded_accel(Some(0.3)), Vec3F64::ZERO);
        // 0.2 rad/s is kept under the default 0.3 and zeroed under 0.1.
        let reseeded_gyro = |limit: Option<f64>| {
            let mut system = kept(7.0);
            if let (Some(limit), Some(imu)) = (limit, system.rig.imu.as_mut()) {
                imu.bias_limits.gyro = limit;
            }
            system.inertial.bias.gyro = Vec3F64::new(0.0, 0.0, 0.2);
            system.give_up(&stereo_frame(140), 5.0);
            system.inertial.bias.gyro
        };
        assert_eq!(reseeded_gyro(None), Vec3F64::new(0.0, 0.0, 0.2));
        assert_eq!(reseeded_gyro(Some(0.1)), Vec3F64::ZERO);
    }

    /// The coast was integrated with the bias a reset throws away, so its
    /// translation and the bridge preintegrated at the zeroed bias disagree by
    /// 1/2 * 0.8 * 5^2 = 10 m: the seed is held at the last tracked centre.
    #[test]
    fn a_bias_reset_holds_the_seed_without_a_bridge() {
        for (accel, gyro) in [(0.8, 0.0), (0.0, 0.4)] {
            let mut system = kept(7.0);
            system.inertial.bias.accel = Vec3F64::new(accel, 0.0, 0.0);
            system.inertial.bias.gyro = Vec3F64::new(gyro, 0.0, 0.0);

            assert!(system.give_up(&stereo_frame(140), 5.0));

            let state = &system.state;
            let centre = state.pose_world_to_cam.camera_centre();
            assert!(
                (centre - Vec3F64::new(1.0, 0.0, 0.0)).length() < 1e-9,
                "{centre:?}"
            );
            assert_eq!(state.velocity_world, Vec3F64::ZERO);
            assert_eq!(state.bridge_anchor, None);
            assert!(system.reseed_held);
        }
    }

    /// Once VIBA1 and VIBA2 ran (VIBA2 taken as accepted), a kept re-seed
    /// leaves no refinement due to re-align the world under it.
    #[test]
    fn a_kept_reseed_after_viba2_leaves_no_refinement_due() {
        let mut system = kept(7.0);
        system.inertial.schedule.start(0, 9.0);
        system.refine_inertial_init(14.5);
        system.refine_inertial_init(24.5);
        system
            .inertial
            .schedule
            .accept(crate::inertial::Refinement::Viba2);
        assert!(!system.inertial.schedule.recently_initialized());

        assert!(system.give_up(&stereo_frame(140), 5.0));

        for t in [15.0, 25.0, 40.0] {
            assert!(
                system.inertial.schedule.due_refinement(t).is_none(),
                "t={t}"
            );
        }
    }

    /// VIBA1 and VIBA2 are spent but rejected on the empty map: gravity was
    /// never refined, so the give-up still starts cold.
    #[test]
    fn a_rejected_viba2_leaves_the_keep_gate_closed() {
        let mut system = kept(7.0);
        system.inertial.schedule.start(0, 9.0);
        system.refine_inertial_init(14.5);
        system.refine_inertial_init(24.5);
        assert!(system.inertial.schedule.due_refinement(30.0).is_none());

        assert!(!system.give_up(&stereo_frame(140), 5.0));

        assert!(!system.state.imu_initialized);
    }

    /// Under `Held` a plausible coast is no seed; the attitude is the coasted
    /// (gyro) one at the last tracked centre, at rest, unbridged.
    #[test]
    fn a_held_reseed_takes_the_gyro_attitude_at_the_last_tracked_centre() {
        let mut system = held(3.1);
        let turned = kornia_algebra::Mat3F64::from_cols(
            Vec3F64::new(0.0, 0.0, -1.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
        );
        system.state.pose_world_to_cam =
            Pose3d::new(turned, -(turned * centred_at(3.1).camera_centre()));

        assert!(system.give_up(&stereo_frame(140), 0.5));

        let state = &system.state;
        assert!(state.reseeding());
        let centre = state.pose_world_to_cam.camera_centre();
        assert!(
            (centre - Vec3F64::new(1.0, 0.0, 0.0)).length() < 1e-9,
            "{centre:?}"
        );
        assert_eq!(state.pose_world_to_cam.rotation, turned);
        assert_eq!(state.velocity_world, Vec3F64::ZERO);
        assert_eq!(state.bridge_anchor, None);
    }

    #[test]
    fn a_held_give_up_before_viba2_starts_cold() {
        let mut system = held(3.1);
        system.inertial.schedule.start(40, 2.0);

        assert!(!system.give_up(&stereo_frame(140), 0.5));

        assert!(!system.state.imu_initialized);
    }

    /// A coasted seed before VIBA2 would keep the unrefined gravity for good:
    /// it starts cold too, the coasted pose kept as the default keeps it.
    #[test]
    fn a_coasted_give_up_before_viba2_starts_cold() {
        let mut system = kept(3.1);
        system.inertial.schedule.start(40, 2.0);

        assert!(!system.give_up(&stereo_frame(140), 0.5));

        assert!(!system.state.imu_initialized);
        assert_eq!(system.state.pose_world_to_cam, centred_at(3.1));
    }

    /// A held re-seed keeps gravity: the next map tracks at once and no
    /// refinement re-aligns the world under its first keyframes.
    #[test]
    fn a_held_reseed_leaves_the_world_epoch_alone_through_the_new_map() {
        let mut system = held(3.1);
        system.give_up(&stereo_frame(140), 0.5);
        let epoch = system.map.lock().unwrap().world_epoch();

        system.finish_bootstrap(141, 141, 15.0);
        for t in [20.5, 30.5, 45.0] {
            system.refine_inertial_init(t);
        }

        assert_eq!(system.state.mode, SystemMode::Tracking);
        assert_eq!(system.map.lock().unwrap().world_epoch(), epoch);
    }

    /// The kept system tracked at `centred_at(1.0)` on a trusted IMU, its map
    /// past `min_keyframes_for_grace`, relocalizing on every lost frame.
    fn relocalizing_while_lost() -> SlamSystem {
        let mut system = kept(1.0);
        system.state.mark_tracked();
        system.state.pose_world_to_cam = centred_at(1.0);
        system.relocalization.while_lost = true;
        let mut map = system.map.lock().unwrap();
        for idx in 29..41 {
            map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
                idx,
                centred_at(1.0),
                &[],
            )))
            .unwrap();
        }
        drop(map);
        assert!(system.imu_confident(10.0));
        system
    }

    /// A frame the gate refused, relocalized: as `tracking_step` hands it over.
    fn refused_then_relocalized(
        system: &mut SlamSystem,
        idx: usize,
        t: f64,
    ) -> Option<TrackingResult> {
        let mut status = TrackingStatus::Skipped;
        let pose_before = system.state.pose_world_to_cam;
        system.recover_or_coast_with(
            &mut status,
            stereo_frame(idx),
            pose_before,
            t,
            |system, _, t| {
                system.adopt_relocalized_pose(centred_at(1.2), 40, t, false);
                true
            },
        )
    }

    /// Every frame refused by the gate and relocalized: the lost clock keeps
    /// running from the first refusal, so the run gives up when the 5 s grace
    /// ends and the inertial state is kept for the re-seed.
    #[test]
    fn a_refused_frame_relocalized_on_every_frame_gives_up_after_the_grace() {
        let mut system = relocalizing_while_lost();
        let mut gave_up = None;
        for k in 0..140 {
            let t = 10.0 + 0.05 * k as f64;
            if refused_then_relocalized(&mut system, 141 + k, t).is_some() {
                gave_up = Some(t);
                break;
            }
            assert_eq!(system.state.lost_since_sec, Some(10.0), "at {t}");
        }
        let t = gave_up.expect("the run gives up within the grace period");
        assert!((t - 15.0).abs() < 1e-9, "gave up at {t}");
        assert!(system.state.reseeding(), "the inertial state is kept");
    }

    /// A tracked frame after the relocalization ends the lost run.
    #[test]
    fn a_tracked_frame_after_a_relocalization_ends_the_lost_run() {
        let mut system = relocalizing_while_lost();
        assert!(refused_then_relocalized(&mut system, 141, 10.0).is_none());
        assert_eq!(system.state.lost_since_sec, Some(10.0));
        system.state.mark_tracked();
        assert_eq!(system.state.lost_since_sec, None);
    }
}

/// `keyframes.stillness` on a stereo-inertial rig at rest: the keyframe
/// decisions of a sequence of identical frames. Insertion is emulated by
/// moving the last keyframe's stamp (which restarts the run) while the image
/// vote keeps measuring against map keyframe 0.
mod stillness {
    use super::*;
    use crate::tracking::Stillness;
    use crate::tracking::parallax::tests::{frame_seeing_points, grid, map_with_keyframe_seeing};

    fn system(stillness: Stillness) -> SlamSystem {
        let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.keyframes.stillness = stillness;
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_seeing(Pose3d::IDENTITY, grid());
        system.state.imu_initialized = true;
        system.inertial.schedule.close();
        system.state.last_keyframe_idx = Some(0);
        system.inertial.last_keyframe_timestamp_sec = Some(stamp(0));
        system
    }

    /// At-rest samples of frame `idx`'s 50 ms at 200 Hz.
    fn rest_samples(idx: usize) -> Vec<ImuMeasurement> {
        (0..10)
            .map(|i| ImuMeasurement {
                timestamp: stamp(idx) - 0.05 + (i + 1) as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(0.0, 0.0, 9.81),
            })
            .collect()
    }

    /// Steady tracking: the reference ratio holds, so only the frame bound asks.
    fn steady(idx: usize, last: usize) -> KeyframeEvidence {
        KeyframeEvidence::new(idx, Some(last), 80, 100)
    }

    fn grid_matches() -> Vec<(usize, usize)> {
        (0..grid().len()).map(|i| (i, i)).collect()
    }

    /// `insert_keyframe`'s bookkeeping for frame `idx` at `t`: the map gains
    /// the keyframe, observing the grid landmarks of `matches`, and it becomes
    /// the tracking reference and the last keyframe.
    fn insert_synthetic_keyframe(
        system: &mut SlamSystem,
        idx: usize,
        t: f64,
        matches: &[(usize, usize)],
    ) {
        let mut map = system.map.lock().unwrap();
        let frame = frame_seeing_points(idx, Pose3d::IDENTITY, &grid());
        map.insert_keyframe(Keyframe::from_frame(frame)).unwrap();
        for &(landmark, feature) in matches {
            map.link_observation(idx, feature, landmark).unwrap();
        }
        drop(map);
        system.inertial.last_keyframe_timestamp_sec = Some(t);
        system.state.current_keyframe_idx = Some(idx);
        system.state.last_keyframe_idx = Some(idx);
    }

    /// Runs `frames`, each seeing the grid where keyframe 0 saw it, and
    /// returns the frames a keyframe was due on; `last` is the last one.
    fn keyframes(
        system: &mut SlamSystem,
        frames: std::ops::Range<usize>,
        last: &mut usize,
    ) -> Vec<usize> {
        keyframes_voting(system, frames, last, true)
    }

    /// [`keyframes`], with the image vote taken only if `image_votes`.
    fn keyframes_voting(
        system: &mut SlamSystem,
        frames: std::ops::Range<usize>,
        last: &mut usize,
        image_votes: bool,
    ) -> Vec<usize> {
        let matches = grid_matches();
        let mut due = Vec::new();
        for idx in frames {
            let t = stamp(idx);
            system.inertial.latest_image_timestamp_sec = Some(t);
            system.process_imu(&rest_samples(idx));
            system.advance_stillness(t);
            let frame = frame_seeing_points(idx, Pose3d::IDENTITY, &grid());
            let image = image_votes
                .then(|| system.image_still_vote(&frame, &matches))
                .flatten();
            if system.keyframe_due(&steady(idx, *last), image, t) {
                due.push(idx);
                *last = idx;
                insert_synthetic_keyframe(system, idx, t, &matches);
            }
        }
        due
    }

    #[test]
    fn a_still_rig_keeps_one_keyframe_per_heartbeat_under_gate() {
        let mut gated = system(Stillness::Gate);
        let gate = keyframes(&mut gated, 1..200, &mut 0);
        assert_eq!(gate, vec![60, 120, 180]);
        let mut off = system(Stillness::Off);
        assert_eq!(keyframes(&mut off, 1..200, &mut 0).len(), 24);
        let c = gated.run_counters().stillness;
        assert!(c.keyframe_asks_withheld > 0);
        assert_eq!(c.heartbeat_keyframes, gate.len() as u64);
        assert!(c.vouched_image > 0);
        assert_eq!(off.run_counters().stillness, StillnessCounters::default());
    }

    #[test]
    fn a_bound_ask_waits_for_the_heartbeat_and_a_quality_ask_does_not() {
        let mut system = system(Stillness::Gate);
        let mut last = 0;
        assert!(
            keyframes(&mut system, 1..40, &mut last).is_empty(),
            "under 3 s"
        );
        // Frame 40's samples too: a missing 50 ms is a hole, which closes the run.
        system.process_imu(&rest_samples(40));
        system.advance_stillness(stamp(40));
        let frame = frame_seeing_points(40, Pose3d::IDENTITY, &grid());
        let image = system.image_still_vote(&frame, &grid_matches());
        let empty_reference = KeyframeEvidence::new(40, Some(0), 80, 0);
        assert!(system.keyframe_due(&empty_reference, image, stamp(40)));
        assert_eq!(system.run_counters().stillness.still_quality_keyframes, 1);
        let gate = keyframes(&mut system, 41..70, &mut last);
        assert_eq!(gate, vec![60]);
    }

    /// Runs `frames` on the lost path's keyframe decision, with insertion
    /// emulated as in [`keyframes`] and the buffer pruned as after every
    /// frame; returns the frames a lost keyframe was inserted on. Only every
    /// `every`-th frame arrives; the samples of every 50 ms do.
    fn lost_keyframes(
        system: &mut SlamSystem,
        frames: std::ops::Range<usize>,
        every: usize,
    ) -> Vec<usize> {
        let mut lost = Vec::new();
        for idx in frames {
            system.process_imu(&rest_samples(idx));
            if idx % every != 0 {
                continue;
            }
            let t = stamp(idx);
            system.inertial.latest_image_timestamp_sec = Some(t);
            system.advance_stillness(t);
            let due = system.keyframe_due_while_lost(t);
            // A lost keyframe is inserted at the coasted pose with no matches.
            if due && !system.withhold_lost_keyframe(idx, t, due) {
                lost.push(idx);
                insert_synthetic_keyframe(system, idx, t, &[]);
            }
            system.prune_imu_after_frame(t);
        }
        lost
    }

    /// A still rig that lost tracking at frame 21, with frames at 2 Hz on
    /// the 0.5 s chunk ends, so the IMU judged up to each frame.
    #[test]
    fn a_lost_still_rig_keeps_one_lost_keyframe_per_heartbeat() {
        let mut system = system(Stillness::Gate);
        assert!(keyframes(&mut system, 1..21, &mut 0).is_empty());
        let lost = lost_keyframes(&mut system, 21..141, 10);
        assert_eq!(lost, vec![60, 120]);
        let c = system.run_counters().stillness;
        assert_eq!(c.vouched_imu, 12, "{c:?}");
        assert_eq!(c.lost_keyframes_withheld, 10, "{c:?}");
        assert_eq!(c.runs_closed_imu, 0, "{c:?}");
        assert_eq!(c.runs_carried, 2, "{c:?}");
    }

    /// At 20 Hz most lost frames lie past the judged end, where the IMU does
    /// not vouch: the first lost keyframe is inserted and its run, not
    /// opened by the image, is never still.
    #[test]
    fn lost_frames_past_the_judged_end_are_not_vouched() {
        let mut gated = system(Stillness::Gate);
        let mut off = system(Stillness::Off);
        assert!(keyframes(&mut gated, 1..21, &mut 0).is_empty());
        keyframes(&mut off, 1..21, &mut 0);
        // Back to keyframe 0, where the gated run's last keyframe still is.
        off.inertial.last_keyframe_timestamp_sec = Some(stamp(0));
        off.state.last_keyframe_idx = Some(0);
        off.state.current_keyframe_idx = Some(0);
        let lost = lost_keyframes(&mut gated, 21..141, 1);
        assert_eq!(lost.first(), Some(&21));
        assert_eq!(lost, lost_keyframes(&mut off, 21..141, 1));
        let c = gated.run_counters().stillness;
        assert_eq!((c.vouched_imu, c.lost_keyframes_withheld), (0, 0), "{c:?}");
    }

    /// Samples buffered past a frame's stamp do not judge its run: a shove
    /// 0.1 s after frame 20 closes the run only once a frame reaches it.
    #[test]
    fn samples_after_the_frame_do_not_judge_its_run() {
        let mut system = system(Stillness::Gate);
        assert!(keyframes(&mut system, 1..20, &mut 0).is_empty());
        system.process_imu(&rest_samples(20));
        for idx in 21..33 {
            let shove = if idx > 22 { 0.5 } else { 0.0 };
            let samples: Vec<_> = rest_samples(idx)
                .into_iter()
                .map(|m| ImuMeasurement {
                    accel: m.accel + Vec3F64::new(shove, 0.0, 0.0),
                    ..m
                })
                .collect();
            system.process_imu(&samples);
        }
        system.advance_stillness(stamp(20));
        assert_eq!(system.run_counters().stillness.runs_closed_imu, 0);
        assert!(system.stillness.unjudged_from().is_some());
        system.advance_stillness(stamp(32));
        assert_eq!(system.run_counters().stillness.runs_closed_imu, 1);
    }

    /// At-rest samples are also those of a constant velocity: with no image
    /// vote in the run, a quiet IMU vouches for nothing. The frame bound is
    /// 1.5 s, so a run lasts long enough for the IMU to judge chunks.
    #[test]
    fn a_quiet_imu_without_an_image_vote_withholds_nothing() {
        let build = |stillness| {
            let mut system = system(stillness);
            system.keyframe_policy.max_frames_between = 30;
            system
        };
        let (mut gated, mut off) = (build(Stillness::Gate), build(Stillness::Off));
        assert_eq!(
            keyframes_voting(&mut gated, 1..200, &mut 0, false),
            keyframes_voting(&mut off, 1..200, &mut 0, false)
        );
        let (mut gated, mut off) = (build(Stillness::Gate), build(Stillness::Off));
        assert!(keyframes_voting(&mut gated, 1..21, &mut 0, false).is_empty());
        assert!(keyframes_voting(&mut off, 1..21, &mut 0, false).is_empty());
        assert_eq!(
            lost_keyframes(&mut gated, 21..141, 10),
            lost_keyframes(&mut off, 21..141, 10)
        );
        let c = gated.run_counters().stillness;
        assert_eq!((c.vouched_imu, c.lost_keyframes_withheld), (0, 0), "{c:?}");
    }

    /// The image opened the run, but without the inertial initialization
    /// the IMU votes nothing.
    #[test]
    fn the_imu_votes_nothing_before_the_inertial_initialization() {
        let mut system = system(Stillness::Gate);
        system.state.imu_initialized = false;
        keyframes(&mut system, 1..21, &mut 0);
        assert!(system.run_counters().stillness.vouched_image > 0);
        lost_keyframes(&mut system, 21..60, 10);
        let c = system.run_counters().stillness;
        assert_eq!((c.vouched_imu, c.lost_keyframes_withheld), (0, 0), "{c:?}");
    }

    #[test]
    fn off_and_observe_change_no_decision() {
        let mut off = system(Stillness::Off);
        let mut observe = system(Stillness::Observe);
        assert_eq!(
            keyframes(&mut off, 1..200, &mut 0),
            keyframes(&mut observe, 1..200, &mut 0)
        );
        let c = observe.run_counters().stillness;
        assert!(c.still_frames > 0);
        assert_eq!(c.keyframe_asks_withheld, 0);
        assert_eq!(c.heartbeat_keyframes, 0);
    }

    #[test]
    fn stillness_off_touches_no_state() {
        let mut off = system(Stillness::Off);
        let mut last = 0;
        assert!(!keyframes(&mut off, 1..21, &mut last).is_empty());
        let frame = frame_seeing_points(21, Pose3d::IDENTITY, &grid());
        assert_eq!(off.image_still_vote(&frame, &grid_matches()), None);
        assert!(!off.withhold_lost_keyframe(21, stamp(21), true));
        assert_eq!(off.run_counters(), RunCounters::default());
        assert_eq!(off.stillness.unjudged_from(), None);
    }
}

mod frame_velocity {
    use super::*;
    use crate::tracking::parallax::tests::map_with_keyframe_at;

    const ACCEL_X: f64 = 0.3;
    const V_KF_X: f64 = 1.0;

    fn v_kf() -> Vec3F64 {
        Vec3F64::new(V_KF_X, 0.0, 0.0)
    }

    /// A monocular-inertial system tracking against keyframe 0 (t = 0) at
    /// `v_kf()`, with an initialized IMU, no gravity and 2 s of
    /// constant-acceleration samples buffered.
    fn propagating(frame_velocity: FrameVelocity) -> SlamSystem {
        let config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
        let rig = SensorRig::mono(camera(), IMAGE_SIZE).with_imu(Pose3d::IDENTITY);
        let mut system = SlamSystem::build(config, rig).unwrap();
        system.tracking_config.frame_velocity = frame_velocity;
        let mut map = map_with_keyframe_at(Pose3d::IDENTITY);
        map.edit_keyframes_for_test(|_, kf| kf.velocity_world = v_kf());
        *system.map.lock().unwrap() = map;
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(0);
        system.state.imu_initialized = true;
        system.inertial.last_keyframe_timestamp_sec = Some(0.0);
        system.inertial.gravity_world = Vec3F64::ZERO;
        let samples: Vec<ImuMeasurement> = (0..=400)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(ACCEL_X, 0.0, 0.0),
            })
            .collect();
        system.process_imu(&samples);
        system
    }

    /// The velocity the refresh leaves before a prediction from `t_prev`; a
    /// prediction then overwrites it, as on a real frame.
    fn refreshed_velocity(system: &mut SlamSystem, t_prev: f64) -> Vec3F64 {
        system.state.last_frame_timestamp_sec = t_prev;
        system.refresh_reference_inertial_state();
        let v = system.state.velocity_world;
        system.predict_frame_pose(Pose3d::IDENTITY, t_prev, t_prev + 0.05);
        v
    }

    /// With the knob on, the frame velocity is the keyframe's propagated to
    /// the previous frame, `v_kf + a (t_prev - t_kf)`.
    #[test]
    fn the_frame_velocity_is_propagated_from_the_keyframe_to_the_previous_frame() {
        let mut system = propagating(FrameVelocity::PropagatedFromKeyframe);
        for k in 1..=6 {
            let t_prev = k as f64 * 0.05;
            let v = refreshed_velocity(&mut system, t_prev);
            let expected = V_KF_X + ACCEL_X * t_prev;
            assert!(
                (v.x - expected).abs() < 1e-9,
                "frame {k}: {v:?} vs {expected}"
            );
            assert!(v.y.abs() < 1e-12 && v.z.abs() < 1e-12);
        }
    }

    #[test]
    fn the_knob_off_resets_the_frame_velocity_to_the_keyframes() {
        let mut system = propagating(FrameVelocity::KeyframeVelocity);
        for k in 1..=6 {
            assert_eq!(refreshed_velocity(&mut system, k as f64 * 0.05), v_kf());
        }
    }

    /// The knob is read only with `pose_inertial: Off` and a reference that is
    /// the last keyframe; otherwise the result is the knob-off one, bit for bit.
    #[test]
    fn a_pose_inertial_mode_or_an_older_reference_keeps_the_keyframe_velocity() {
        let mut orbslam3 = propagating(FrameVelocity::PropagatedFromKeyframe);
        orbslam3.tracking_config.pose_inertial = PoseInertial::OrbSlam3;
        assert_eq!(refreshed_velocity(&mut orbslam3, 0.2), v_kf());

        let older_reference = |frame_velocity| {
            let mut system = propagating(frame_velocity);
            system.state.last_keyframe_idx = Some(8);
            refreshed_velocity(&mut system, 0.5)
        };
        let on = older_reference(FrameVelocity::PropagatedFromKeyframe);
        assert_eq!(on, older_reference(FrameVelocity::KeyframeVelocity));
        assert_eq!(on, v_kf());
    }

    /// Samples before the keyframe are pruned every frame; the window starts
    /// at the keyframe, so the result is unchanged.
    #[test]
    fn the_propagation_survives_pruning_before_the_keyframe() {
        let mut system = propagating(FrameVelocity::PropagatedFromKeyframe);
        let t_kf = 0.1;
        system.inertial.last_keyframe_timestamp_sec = Some(t_kf);
        system.prune_imu_before(t_kf);
        for k in 1..=6 {
            let t_prev = t_kf + k as f64 * 0.05;
            let v = refreshed_velocity(&mut system, t_prev);
            let expected = V_KF_X + ACCEL_X * (t_prev - t_kf);
            assert!(
                (v.x - expected).abs() < 1e-9,
                "frame {k}: {v:?} vs {expected}"
            );
        }
    }

    /// The propagation integrates with the keyframe's bias, not the one left
    /// in the inertial state.
    #[test]
    fn the_propagation_uses_the_keyframes_bias() {
        let mut system = propagating(FrameVelocity::PropagatedFromKeyframe);
        let accel_bias = 0.1;
        system.map.lock().unwrap().edit_keyframes_for_test(|_, kf| {
            kf.imu_bias.accel = Vec3F64::new(accel_bias, 0.0, 0.0)
        });
        system.inertial.bias.accel = Vec3F64::new(2.0, 0.0, 0.0);
        let t_prev = 0.3;
        let v = refreshed_velocity(&mut system, t_prev);
        let expected = V_KF_X + (ACCEL_X - accel_bias) * t_prev;
        assert!((v.x - expected).abs() < 1e-9, "{v:?} vs {expected}");
        assert_eq!(system.inertial.bias.accel.x, accel_bias);
    }
}

mod relocalization_while_lost {
    use super::*;
    use crate::tracking::parallax::tests::{frame_seeing_points, map_with_keyframe_at};
    use kornia_algebra::SO3F64;

    fn stale() -> Vec3F64 {
        Vec3F64::new(-5.0, 0.0, 0.0)
    }

    fn propagated() -> Vec3F64 {
        Vec3F64::new(1.0, 0.0, 0.0)
    }

    /// A monocular-inertial system whose last keyframe is 1 and whose
    /// tracking reference is the older keyframe 0, as after a relocalization,
    /// with a stale velocity and bias on keyframe 0. The knob is set after the
    /// build: relocalization needs a vocabulary.
    fn system(configure: impl FnOnce(&mut SlamSystem)) -> SlamSystem {
        let config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
        let rig = SensorRig::mono(camera(), IMAGE_SIZE).with_imu(Pose3d::IDENTITY);
        let mut system = SlamSystem::build(config, rig).unwrap();
        configure(&mut system);
        let mut map = map_with_keyframe_at(Pose3d::IDENTITY);
        map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
            1,
            Pose3d::IDENTITY,
            &[],
        )))
        .unwrap();
        map.edit_keyframes_for_test(|_, kf| {
            if kf.frame.idx == 0 {
                kf.velocity_world = stale();
                kf.imu_bias.accel = Vec3F64::new(1.0, 0.0, 0.0);
            } else {
                kf.velocity_world = Vec3F64::new(2.0, 0.0, 0.0);
                kf.imu_bias.accel = Vec3F64::new(0.5, 0.0, 0.0);
            }
        });
        *system.map.lock().unwrap() = map;
        system.state.imu_initialized = true;
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(1);
        system.state.velocity_world = propagated();
        system
    }

    /// The relocalization candidate is the reference; its velocity and bias
    /// can be minutes old, so the coasted velocity stays, with the last
    /// keyframe's bias.
    #[test]
    fn a_relocalized_reference_leaves_the_inertial_state_to_the_last_keyframe() {
        let mut system = system(|system| system.relocalization.while_lost = true);
        system.refresh_reference_inertial_state();
        assert_eq!(system.state.velocity_world, propagated());
        assert_eq!(system.inertial.bias.accel, Vec3F64::new(0.5, 0.0, 0.0));
    }

    /// ORB-SLAM3 predicts from `mpLastKeyFrame` whatever its reference: an
    /// older most-voted reference takes the last keyframe's velocity and
    /// bias, not its own stale ones nor the coasted velocity.
    #[test]
    fn a_most_voted_reference_takes_the_last_keyframes_velocity_and_bias() {
        let mut system = system(|system| {
            system.tracking_config.local_map = crate::tracking::LocalMapRules::OrbSlam3
        });
        system.refresh_reference_inertial_state();
        assert_eq!(system.state.velocity_world, Vec3F64::new(2.0, 0.0, 0.0));
        assert_eq!(system.inertial.bias.accel, Vec3F64::new(0.5, 0.0, 0.0));
    }

    /// A write-back correcting an older most-voted reference moves the pose
    /// only, as the relocalized reference's does.
    #[test]
    fn a_correction_of_a_most_voted_reference_leaves_the_coasted_velocity() {
        let bits = |v: Vec3F64| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let mut system = system(|system| {
            system.tracking_config.local_map = crate::tracking::LocalMapRules::OrbSlam3
        });
        let pose_before = system.state.pose_world_to_cam;
        system.apply_local_mapping_result(0, &stale_correction());
        assert_eq!(bits(system.state.velocity_world), bits(propagated()));
        assert_eq!(system.state.pose_world_to_cam, pose_before);
    }

    /// Without the knob the reference's state is copied, as before.
    #[test]
    fn without_the_knobs_the_reference_state_is_copied() {
        let mut system = system(|_| {});
        system.refresh_reference_inertial_state();
        assert_eq!(system.state.velocity_world, stale());
        assert_eq!(system.inertial.bias.accel, Vec3F64::new(1.0, 0.0, 0.0));
    }

    fn yawed(deg: f64) -> Pose3d {
        let rotation = SO3F64::exp(Vec3F64::new(0.0, 0.0, deg.to_radians())).matrix();
        Pose3d::new(rotation, Vec3F64::new(0.3, -0.2, 0.1))
    }

    fn jumped(configure: impl FnOnce(&mut SlamSystem)) -> (SlamSystem, Pose3d, Vec3F64) {
        let mut system = system(configure);
        let before = system.state.pose_world_to_cam;
        let velocity = Vec3F64::new(1.2, -0.4, 0.3);
        system.state.velocity_world = velocity;
        system.adopt_relocalized_pose(yawed(90.0), 0, 12.0, false);
        (system, before, velocity)
    }

    /// Relocalized against the last keyframe itself: its stored velocity is
    /// the one before the jump, so the rotated state velocity stays until the
    /// next keyframe.
    #[test]
    fn a_relocalization_against_the_last_keyframe_keeps_the_rotated_velocity() {
        let mut system = system(|system| system.relocalization.while_lost = true);
        system.state.current_keyframe_idx = Some(1);
        system.adopt_relocalized_pose(yawed(90.0), 1, 12.0, false);
        let rotated = system.state.velocity_world;
        assert_ne!(rotated, Vec3F64::new(2.0, 0.0, 0.0));

        system.refresh_reference_inertial_state();

        let bits = |v: Vec3F64| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        assert_eq!(bits(system.state.velocity_world), bits(rotated));
        assert_eq!(system.inertial.bias.accel, Vec3F64::new(0.5, 0.0, 0.0));
    }

    /// A local-BA correction of keyframe 0 carrying its stale velocity.
    fn stale_correction() -> crate::mapping::map::LocalBaMergeResult {
        crate::mapping::map::LocalBaMergeResult {
            keyframe_corrections: vec![crate::mapping::map::KeyframeBaCorrection {
                kf_idx: 0,
                pose_before: Pose3d::IDENTITY,
                pose_after: Pose3d::IDENTITY,
                velocity_world: stale(),
                imu_bias: Default::default(),
                propagated: false,
            }],
            ..Default::default()
        }
    }

    /// The correction of a decoupled reference moves the pose only: its
    /// velocity is the one the refresh keeps out.
    #[test]
    fn a_correction_of_a_relocalized_reference_leaves_the_coasted_velocity() {
        let bits = |v: Vec3F64| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        let mut knob = system(|system| system.relocalization.while_lost = true);
        knob.apply_local_mapping_result(0, &stale_correction());
        assert_eq!(bits(knob.state.velocity_world), bits(propagated()));

        let mut default = system(|_| {});
        default.apply_local_mapping_result(0, &stale_correction());
        assert_eq!(default.state.velocity_world, stale());
    }

    #[test]
    fn a_default_relocalization_leaves_the_world_velocity_alone() {
        let (system, _, velocity) = jumped(|_| {});
        let bits = |v: Vec3F64| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        assert_eq!(bits(system.state.velocity_world), bits(velocity));
        assert_eq!(system.estimator.last_relocalization_sec, Some(12.0));
        assert_eq!(system.state.current_keyframe_idx, Some(0));
    }

    /// `R_after v_after = R_before v_before`: the jump moves the world
    /// frame's estimate of the camera, not the camera's motion.
    #[test]
    fn the_camera_frame_velocity_survives_a_relocalization_jump() {
        let (system, before, velocity) = jumped(|system| system.relocalization.while_lost = true);
        let after = system.state.pose_world_to_cam;
        assert_eq!(after.rotation, yawed(90.0).rotation);
        let in_camera_before: Vec3F64 = before.rotation * velocity;
        let in_camera_after: Vec3F64 = after.rotation * system.state.velocity_world;
        assert!(
            (in_camera_after - in_camera_before).length() < 1e-12,
            "{in_camera_before:?} became {in_camera_after:?}"
        );
    }

    /// The base coasts on a trusted IMU instead of relocalizing.
    #[test]
    fn a_trusted_imu_skips_relocalization_by_default() {
        let trusted = |configure: fn(&mut SlamSystem)| {
            let mut system = system(configure);
            system.state.imu_init_timestamp_sec = Some(0.0);
            assert!(system.imu_confident(10.0));
            assert!(system.relocalization_due(0.5), "untrusted at 0.5 s");
            system.relocalization_due(10.0)
        };
        assert!(!trusted(|_| {}));
        assert!(trusted(|system| system.relocalization.while_lost = true));
    }

    #[test]
    fn relocalizations_while_lost_counts_nothing_by_default() {
        let system = system(|_| {});
        assert_eq!(system.run_counters().relocalizations_while_lost, 0);
        assert_eq!(system.run_counters(), RunCounters::default());
    }
}

mod session_recording {
    use super::*;

    /// A synchronous stereo system run over `frames` frames of a camera
    /// sliding sideways over a textured plane, recording when `record`.
    fn stereo_run(frames: usize, record: bool) -> SlamSystem {
        let config = config(CameraSelection::Stereo, false, LoopClosingMode::Disabled);
        let mut system = SlamSystem::build(
            config,
            SensorRig::rectified_stereo(camera(), IMAGE_SIZE, 0.11),
        )
        .unwrap();
        // The default run leaves the setting as `build` made it.
        if record {
            system.set_session_recording(true);
        }
        for k in 0..frames {
            system
                .process_stereo(stamp(k), &textured(k), &textured(k + 8))
                .unwrap();
        }
        system
    }

    #[test]
    fn a_default_run_records_nothing() {
        let system = stereo_run(12, false);
        assert!(system.session.is_none());
        assert!(system.session_dump(Vec::new(), |_| None).is_none());
    }

    /// Recording stamps every keyframe and leaves the map as a default run's.
    #[test]
    fn a_recorded_run_stamps_every_keyframe_and_moves_nothing() {
        let plain = stereo_run(12, false);
        let recorded = stereo_run(12, true);
        let dump = recorded.session_dump(Vec::new(), |_| None).unwrap();
        assert!(!dump.keyframes.is_empty());
        for kf in &dump.keyframes {
            assert_eq!(
                kf.timestamp_sec,
                stamp(kf.kf_idx as usize),
                "kf {}",
                kf.kf_idx
            );
            assert_eq!(
                kf.timestamp_ns,
                crate::mapping::session::nearest_ns(kf.timestamp_sec)
            );
            assert_eq!(kf.segment, 0);
            assert!(!kf.imu_initialized, "no IMU, so no alignment");
        }
        // The source's own stamp wins where the caller has one.
        let exact = recorded.session_dump(Vec::new(), |_| Some(42)).unwrap();
        assert!(exact.keyframes.iter().all(|kf| kf.timestamp_ns == Some(42)));
        assert!(dump.keyframes.iter().any(|kf| !kf.observations.is_empty()));
        assert_eq!(dump.version, crate::mapping::session::SESSION_DUMP_VERSION);
        assert_eq!(dump.rig.cameras.len(), 2);
        assert_eq!(dump.rig.camera_to_body, None, "a stereo rig without an IMU");
        let fingerprint =
            |system: &SlamSystem| system.map.lock().unwrap().state_fingerprint_for_test();
        assert_eq!(fingerprint(&recorded), fingerprint(&plain));
    }

    /// A mono run that seeds, is reset cold, and seeds again: both seed
    /// keyframes of the second map, the two-view reference included, belong
    /// to the second segment, in the recording and online.
    #[test]
    fn a_mono_reseed_tags_its_reference_keyframe_with_the_new_segment() {
        let mut system = SlamSystem::build(mono(), mono_rig()).unwrap();
        system.recovery.relocalize_when_lost = true;
        system.set_session_recording(true);
        let mut frame = 0;
        let mut run_until_seeded = |system: &mut SlamSystem| loop {
            let status = system
                .process_image(stamp(frame), &textured(3 * frame))
                .unwrap()
                .status;
            frame += 1;
            assert!(frame < 40, "no seed");
            if status == TrackingStatus::KeyframeAccepted {
                break;
            }
        };
        run_until_seeded(&mut system);
        let first_map = system.map.lock().unwrap().keyframes().len();
        system.reset_tracking();
        run_until_seeded(&mut system);
        let seeds: Vec<usize> = {
            let map = system.map.lock().unwrap();
            map.keyframes()[first_map..]
                .iter()
                .map(|kf| kf.frame.idx)
                .collect()
        };
        assert_eq!(seeds.len(), 2, "{seeds:?}");
        let log = system.session.as_ref().unwrap();
        for &kf in &seeds {
            assert_eq!(log.segment_of(kf).0, 1, "recorded segment of keyframe {kf}");
            assert_eq!(system.segments.of(kf), 1, "online segment of keyframe {kf}");
        }
    }

    /// End to end: a recorded stereo-inertial run, dumped and solved offline,
    /// gives one finite pose per dump keyframe, a solve over every stamped
    /// one, and a cost no higher than the start's.
    #[test]
    fn a_recorded_run_solves_offline() {
        use crate::mapping::ba::visual_information::VisualInformation;
        use crate::mapping::global_vi_ba::{OfflineBaConfig, offline_visual_inertial_ba};
        use crate::mapping::session::ImuSample;

        let config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        system.set_session_recording(true);
        let mut imu = Vec::new();
        for k in 0..12 {
            let samples: Vec<ImuMeasurement> = (0..10)
                .map(|i| ImuMeasurement {
                    timestamp: stamp(k) - 0.045 + i as f64 * 0.005,
                    gyro: Vec3F64::ZERO,
                    accel: Vec3F64::new(0.0, 0.0, 9.81),
                })
                .collect();
            system.process_imu(&samples);
            imu.extend(samples.iter().map(|s| ImuSample {
                t: s.timestamp,
                gyro: s.gyro.to_array(),
                accel: s.accel.to_array(),
            }));
            system
                .process_stereo(stamp(k), &textured(k), &textured(k + 8))
                .unwrap();
        }
        let dump = system.session_dump(imu, |_| None).unwrap();
        let stamped = dump
            .keyframes
            .iter()
            .filter(|kf| kf.timestamp_sec.is_finite())
            .count();
        assert!(stamped >= 2, "{stamped} stamped keyframes");

        let result =
            offline_visual_inertial_ba(&dump, VisualInformation::Unit, &OfflineBaConfig::default())
                .unwrap();
        assert_eq!(result.report.keyframes, stamped);
        assert_eq!(result.body_poses.len(), dump.keyframes.len());
        assert!(
            result
                .body_poses
                .iter()
                .all(|p| { p.translation.to_array().iter().all(|v| v.is_finite()) })
        );
        assert!(
            result.report.final_cost <= result.report.initial_cost,
            "{}",
            result.report
        );
    }

    /// Recording turned on after the seed of an IMU-initialised map: the
    /// keyframes stamped from then on carry the map's initialisation.
    #[test]
    fn recording_started_after_the_seed_carries_the_imu_state() {
        let config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        let run = |system: &mut SlamSystem, frames: std::ops::Range<usize>| {
            for k in frames {
                system
                    .process_stereo(stamp(k), &textured(k), &textured(k + 8))
                    .unwrap();
            }
        };
        run(&mut system, 0..4);
        assert!(system.state.current_keyframe_idx.is_some(), "no seed");
        system.state.imu_initialized = true;
        system.set_session_recording(true);
        run(&mut system, 4..16);
        let dump = system.session_dump(Vec::new(), |_| None).unwrap();
        let stamped: Vec<_> = dump
            .keyframes
            .iter()
            .filter(|kf| kf.timestamp_sec.is_finite())
            .collect();
        assert!(!stamped.is_empty());
        assert!(stamped.iter().all(|kf| kf.imu_initialized), "{stamped:?}");
    }
}

/// The pose-inertial solve weights a keypoint at octave `o` by `factor^(-2o)`
/// of the map's configured pyramid, not a fixed 1.2.
mod pose_inertial_information {
    use super::*;
    use crate::features::ScalePyramid;
    use crate::mapping::map::{Keyframe, LandmarkSeed, Map, ObservationKey};
    use crate::tracking::parallax::tests::frame_seeing_points;

    /// Information of one observation at octave 2 against a map built on `pyramid`.
    fn information_at_octave_2(pyramid: ScalePyramid) -> f64 {
        let system = SlamSystem::build(mono(), mono_rig()).unwrap();
        let point = [Vec3F64::new(0.1, -0.2, 4.0)];
        let mut map = Map::with_scale_pyramid(pyramid);
        map.insert_keyframe(Keyframe::from_frame(frame_seeing_points(
            0,
            Pose3d::IDENTITY,
            &point,
        )))
        .unwrap();
        map.insert_landmark(LandmarkSeed {
            position: point[0],
            color: [0; 3],
            reference: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
        })
        .unwrap();
        *system.map.lock().unwrap() = map;
        let mut frame = frame_seeing_points(5, Pose3d::IDENTITY, &point);
        frame.features.octaves = vec![2];
        let rows = system.pose_inertial_observations(&frame, &[(0, 0)]);
        assert_eq!(rows.len(), 1);
        rows[0].information
    }

    #[test]
    fn the_default_pyramid_keeps_the_orb_weight() {
        assert_eq!(
            information_at_octave_2(ScalePyramid::ORB).to_bits(),
            // `black_box`: a folded `powi` can differ from the runtime one by an ulp.
            std::hint::black_box(1.2f64)
                .powi(std::hint::black_box(-4))
                .to_bits()
        );
    }

    #[test]
    fn a_configured_scale_factor_sets_the_weight() {
        let pyramid = ScalePyramid {
            factor: 2.0,
            n_levels: 8,
        };
        assert_eq!(information_at_octave_2(pyramid), 0.0625);
    }
}

mod anchors {
    use super::*;
    use crate::tracking::KeyframesWhileLost;
    use crate::tracking::parallax::tests::{frame_seeing_points, map_with_keyframe_at};

    const ACCEL_X: f64 = 0.3;

    /// A monocular-inertial system tracking against keyframe 0 (inserted at
    /// t = 0), with an initialized IMU and 2 s of constant-acceleration
    /// samples buffered.
    fn system(keyframes_while_lost: KeyframesWhileLost) -> SlamSystem {
        let mut config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.tracking_loss.keyframes_while_lost = keyframes_while_lost;
        let rig = SensorRig::mono(camera(), IMAGE_SIZE).with_imu(Pose3d::IDENTITY);
        let mut system = SlamSystem::build(config, rig).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(0);
        system.state.imu_initialized = true;
        system.inertial.last_keyframe_timestamp_sec = Some(0.0);
        system.inertial.gravity_world = Vec3F64::ZERO;
        let samples: Vec<ImuMeasurement> = (0..=400)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::new(ACCEL_X, 0.0, 0.0),
            })
            .collect();
        system.process_imu(&samples);
        system
    }

    fn frame(idx: usize) -> Frame {
        frame_seeing_points(idx, Pose3d::IDENTITY, &[])
    }

    fn edges(system: &SlamSystem) -> Vec<(usize, usize, f64, f64)> {
        let map = system.map.lock().unwrap();
        map.imu_factors()
            .iter()
            .map(|f| (f.prev_kf_idx, f.curr_kf_idx, f.t0, f.t1))
            .collect()
    }

    #[test]
    fn the_config_selects_anchors_and_defaults_to_lost_keyframes() {
        assert_eq!(
            TrackingLossConfig::default().keyframes_while_lost,
            KeyframesWhileLost::Enabled
        );
        let system = system(KeyframesWhileLost::Anchor);
        assert_eq!(system.keyframes_while_lost, KeyframesWhileLost::Anchor);
    }

    #[test]
    fn a_lost_keyframe_under_the_default_gets_its_imu_edge_as_before() {
        let mut system = system(KeyframesWhileLost::Enabled);
        assert!(system.insert_keyframe(&frame(4), 0.2, 0, &[]));
        assert_eq!(edges(&system), vec![(0, 4, 0.0, 0.2)]);
        let anchor = system.map.lock().unwrap().get_keyframe(4).unwrap().anchor;
        assert!(!anchor);
        assert_eq!(system.state.last_keyframe_idx, Some(4));
        assert_eq!(system.inertial.last_keyframe_timestamp_sec, Some(0.2));
        assert_eq!(system.state.last_anchor_timestamp_sec, None);
    }

    #[test]
    fn an_anchor_gets_no_imu_edge_and_leaves_the_imu_chain_at_the_last_tracked_keyframe() {
        let mut system = system(KeyframesWhileLost::Anchor);
        assert!(system.insert_anchor(&frame(4), 0.2));
        let anchor = system.map.lock().unwrap().get_keyframe(4).unwrap().anchor;
        assert!(anchor);
        assert!(edges(&system).is_empty());
        assert_eq!(system.state.current_keyframe_idx, Some(4));
        assert_eq!(system.state.last_keyframe_idx, Some(0));
        assert_eq!(system.inertial.last_keyframe_timestamp_sec, Some(0.0));
        assert_eq!(system.state.last_anchor_timestamp_sec, Some(0.2));
    }

    #[test]
    fn the_next_tracked_keyframe_bridges_the_anchor_with_one_imu_edge() {
        let mut system = system(KeyframesWhileLost::Anchor);
        assert!(system.insert_anchor(&frame(4), 0.2));
        assert!(system.insert_keyframe(&frame(8), 0.4, 0, &[]));
        assert_eq!(edges(&system), vec![(0, 8, 0.0, 0.4)]);
        let anchor = system.map.lock().unwrap().get_keyframe(8).unwrap().anchor;
        assert!(!anchor);
        assert_eq!(system.state.last_keyframe_idx, Some(8));
    }

    /// Anchors keep the lost-keyframe interval (0.2 s) from the newest one,
    /// though the last keyframe timestamp stays at the tracked keyframe;
    /// tracking and a reset clear it.
    #[test]
    fn anchors_follow_the_lost_keyframe_interval() {
        let mut system = system(KeyframesWhileLost::Anchor);
        assert!(system.keyframe_due_while_lost(0.2));
        assert!(system.insert_anchor(&frame(4), 0.2));
        assert!(!system.keyframe_due_while_lost(0.3));
        assert!(system.keyframe_due_while_lost(0.4));
        system.state.mark_tracked();
        assert_eq!(system.state.last_anchor_timestamp_sec, None);
        system.state.last_anchor_timestamp_sec = Some(1.0);
        system.state.reset();
        assert_eq!(system.state.last_anchor_timestamp_sec, None);
    }

    /// Against an anchor the refresh keeps the coasted velocity and takes the
    /// last tracked keyframe's bias, whatever the anchor carries.
    #[test]
    fn an_anchor_reference_keeps_the_coasted_velocity_and_the_tracked_bias() {
        let mut system = system(KeyframesWhileLost::Anchor);
        system.state.velocity_world = Vec3F64::new(1.0, 0.0, 0.0);
        assert!(system.insert_anchor(&frame(4), 0.2));
        system.map.lock().unwrap().edit_keyframes_for_test(|_, kf| {
            if kf.frame.idx == 4 {
                kf.velocity_world = Vec3F64::new(-5.0, 0.0, 0.0);
                kf.imu_bias.accel = Vec3F64::new(1.0, 0.0, 0.0);
            }
        });
        system.inertial.bias.accel = Vec3F64::new(2.0, 0.0, 0.0);
        system.refresh_reference_inertial_state();
        assert_eq!(system.state.velocity_world, Vec3F64::new(1.0, 0.0, 0.0));
        assert_eq!(system.inertial.bias.accel, Vec3F64::ZERO);
    }
}

mod own_window {
    use super::*;
    use crate::tracking::parallax::tests::frame_seeing_points;

    /// A stereo-inertial system under a 3-keyframe own window over a map
    /// of keyframes 0, 2 and 100, the IMU initialized, still bootstrapping.
    fn system(own_window_keyframes: usize) -> SlamSystem {
        let mut config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.tracking_loss.reseed.keep_inertial = true;
        orb.tracking_loss.reseed.own_window_keyframes = own_window_keyframes;
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        let mut map = Map::new();
        for idx in [0, 2, 100] {
            map.insert_keyframe(Keyframe::from_frame(frame(idx)))
                .unwrap();
        }
        *system.map.lock().unwrap() = map;
        system.state.imu_initialized = true;
        system
    }

    fn frame(idx: usize) -> Frame {
        frame_seeing_points(idx, Pose3d::IDENTITY, &[])
    }

    fn window(system: &SlamSystem) -> Option<usize> {
        system.tracker.local_map_config().window_start_kf
    }

    #[test]
    fn a_cold_start_or_the_default_opens_no_window() {
        let mut cold = system(3);
        cold.state.imu_initialized = false;
        cold.finish_bootstrap(100, 100, 10.0);
        assert_eq!(window(&cold), None);
        let mut default = system(0);
        default.finish_bootstrap(100, 100, 10.0);
        assert_eq!(window(&default), None);
        assert_eq!(default.own_window, None);
    }

    /// The seed is the first of the window's keyframes; the third lifts it.
    #[test]
    fn the_window_lifts_at_n_keyframes() {
        let mut system = system(3);
        system.finish_bootstrap(100, 100, 10.0);
        assert_eq!(window(&system), Some(100));
        assert!(system.insert_keyframe(&frame(101), 10.1, 0, &[]));
        assert_eq!(window(&system), Some(100));
        assert!(system.insert_keyframe(&frame(102), 10.2, 0, &[]));
        assert_eq!(window(&system), None);
        assert_eq!(system.own_window, None);
    }

    /// The search lifts the window so a candidate from an older segment can
    /// be found; finding none puts it back.
    #[test]
    fn a_failed_relocalization_restores_the_own_window() {
        let vocabulary = saved_vocabulary("own-window");
        let mut config = config(
            CameraSelection::Stereo,
            true,
            LoopClosingMode::Enabled {
                vocabulary: vocabulary.0.clone(),
                graph: LoopGraphSettings::default(),
                execution: LoopClosingExecution::default(),
            },
        );
        let PipelineDefinition::OrbSlam(orb) = &mut config.pipeline else {
            unreachable!()
        };
        orb.tracking_loss.reseed.keep_inertial = true;
        orb.tracking_loss.reseed.own_window_keyframes = 3;
        let mut system = SlamSystem::build(config, stereo_imu_rig()).unwrap();
        let mut map = Map::new();
        for idx in [0, 2, 100] {
            map.insert_keyframe(Keyframe::from_frame(frame(idx)))
                .unwrap();
        }
        *system.map.lock().unwrap() = map;
        system.state.imu_initialized = true;
        system.finish_bootstrap(100, 100, 10.0);
        assert_eq!(window(&system), Some(100));
        assert!(!system.relocalize_with(&frame(105), 10.5, true));
        assert_eq!(window(&system), Some(100));
    }

    #[test]
    fn a_lost_relocalization_into_an_older_segment_lifts_the_own_window() {
        let mut system = system(3);
        system.finish_bootstrap(100, 100, 10.0);
        assert_eq!(window(&system), Some(100));
        system.adopt_relocalized_pose(Pose3d::IDENTITY, 2, 10.5, true);
        assert_eq!(window(&system), None);
        assert_eq!(system.own_window, None);
    }
}

mod wheel_chain {
    use super::*;
    use crate::loop_closure::KeyframeGap;
    use crate::tracking::parallax::tests::{frame_seeing_points, map_with_keyframe_at};
    use kornia_sensors::wheel::{DifferentialDrive, WheelMeasurement};

    const DRIVE: DifferentialDrive = DifferentialDrive {
        wheel_radius: 0.05,
        track_width: 0.3,
        ticks_per_revolution: 1000.0,
    };

    /// 2 s of wheel samples at 100 Hz driving 1 m/s straight ahead.
    fn wheel_samples() -> Vec<WheelMeasurement> {
        let rate = 1.0 / DRIVE.wheel_radius;
        (0..=200)
            .map(|i| WheelMeasurement::angular_velocity(i as f64 * 0.01, [rate, rate]))
            .collect()
    }

    /// A wheeled monocular-inertial system tracking against keyframe 0 at
    /// t = 0, which starts the wheel chain, with 2 s of IMU at rest and of
    /// wheel samples buffered.
    fn system() -> SlamSystem {
        let config = config(CameraSelection::Mono, true, LoopClosingMode::Disabled);
        let rig = SensorRig::mono(camera(), IMAGE_SIZE)
            .with_imu(Pose3d::IDENTITY)
            .with_wheels(Pose3d::IDENTITY, DRIVE);
        let mut system = SlamSystem::build(config, rig).unwrap();
        *system.map.lock().unwrap() = map_with_keyframe_at(Pose3d::IDENTITY);
        system.state.current_keyframe_idx = Some(0);
        system.state.last_keyframe_idx = Some(0);
        system.state.imu_initialized = true;
        system.inertial.last_keyframe_timestamp_sec = Some(0.0);
        system.inertial.gravity_world = Vec3F64::ZERO;
        let imu: Vec<ImuMeasurement> = (0..=400)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel: Vec3F64::ZERO,
            })
            .collect();
        system.process_imu(&imu);
        system.process_wheel(&wheel_samples());
        system.chain_wheel_keyframe(None, 0, 0.0);
        system
    }

    fn frame(idx: usize) -> Frame {
        frame_seeing_points(idx, Pose3d::IDENTITY, &[])
    }

    fn factors(system: &SlamSystem) -> Vec<(usize, usize)> {
        let job = system.keyframe_job(true, 0);
        job.wheel_factors
            .iter()
            .map(|f| (f.from_idx, f.to_idx))
            .collect()
    }

    #[test]
    fn two_tracked_keyframes_give_one_wheel_factor_and_a_reset_drops_it() {
        let mut system = system();
        assert!(system.insert_keyframe(&frame(4), 0.2, 0, &[]));
        assert_eq!(factors(&system), [(0, 4)]);
        system.reset_tracking();
        assert!(factors(&system).is_empty());
    }

    #[test]
    fn a_relocalization_jump_breaks_the_wheel_chain() {
        let mut system = system();
        system.state.relocalization_jump = Some(KeyframeGap::Reseeded {
            sigma_m: 1.0,
            sigma_rad: 0.1,
        });
        assert!(system.insert_keyframe(&frame(4), 0.2, 0, &[]));
        assert!(factors(&system).is_empty());
    }

    #[test]
    fn an_anchor_keeps_the_wheel_chain_like_the_imu_edge() {
        let mut system = system();
        assert!(system.insert_anchor(&frame(4), 0.2));
        assert!(system.insert_keyframe(&frame(8), 0.4, 0, &[]));
        assert_eq!(factors(&system), [(0, 8)]);
    }

    /// The seed keyframe starts the chain, so the first tracked keyframe
    /// after it gets a factor.
    #[test]
    fn a_stereo_seed_starts_the_wheel_chain() {
        let config = config(CameraSelection::Stereo, true, LoopClosingMode::Disabled);
        let rig = stereo_imu_rig().with_wheels(Pose3d::IDENTITY, DRIVE);
        let mut system = SlamSystem::build(config, rig).unwrap();
        system.process_wheel(&wheel_samples());
        let points: Vec<Vec3F64> = (0..60)
            .map(|i| {
                Vec3F64::new(
                    (i % 10) as f64 * 0.1 - 0.45,
                    (i / 10) as f64 * 0.1 - 0.25,
                    2.0,
                )
            })
            .collect();
        let mut seed = frame_seeing_points(0, Pose3d::IDENTITY, &points);
        seed.depth = vec![2.0; points.len()];
        let booted = system.bootstrap_step(seed, 0.0);
        assert_eq!(booted.status, TrackingStatus::KeyframeAccepted);
        assert!(system.insert_keyframe(&frame(4), 0.2, 0, &[]));
        assert_eq!(factors(&system), [(0, 4)]);
    }
}
