//! The `#[non_exhaustive]` types a downstream crate builds (cu-kornia-vio
//! does each of these) can be built from outside this crate: a struct
//! literal of one is E0639 here, so every value below goes through a
//! constructor, `Default` or a public field assignment.

use kornia_3d::pose::Pose3d;
use kornia_image::ImageSize;
use kornia_slam::frame::RigFeatures;
use kornia_slam::mapping::culling::KeyframeCullingConfig;
use kornia_slam::mapping::map::{StillNeighbour, StillSide};
use kornia_slam::planar::{PlanarConfig, PlanarOdometry, PlanarScan, PlanarStatus};
use kornia_slam::tracking::{KeyframeEvidence, KeyframePolicy};
use kornia_slam::{Features, Frame, RBrief};

#[test]
fn keyframe_evidence_and_culling_config_from_outside() {
    let e = KeyframeEvidence::new(10, Some(4), 120, 200).with_median_parallax_px(Some(7.5));
    assert_eq!(e.median_parallax_px, Some(7.5));
    let mut set = KeyframeEvidence::new(10, Some(4), 120, 200);
    set.median_parallax_px = Some(7.5);
    assert_eq!(set, e);
    // KeyframePolicy is exhaustive: functional update still works.
    let policy = KeyframePolicy {
        max_frames_between: usize::MAX,
        ..KeyframePolicy::default()
    };
    let _ = policy.should_insert_with(&e);

    let mut cfg = KeyframeCullingConfig::default();
    cfg.min_keyframes = 4;
    cfg.max_removals = 1;
    cfg.protect_newest = 5;
    cfg.max_merged_imu_span_sec = 11.0;
    cfg.merge_imu_edges = false;
    let copy = cfg.clone();
    assert_eq!(
        (copy.min_keyframes, copy.max_removals, copy.protect_newest),
        (4, 1, 5)
    );
}

#[test]
fn planar_odometry_from_outside() -> Result<(), kornia_slam::planar::PlanarError> {
    let mut config = PlanarConfig::new([0.3, 0.0, 0.0]);
    config.min_travel = 0.1;
    let mut odometry = PlanarOdometry::new(config)?;
    let scan = PlanarScan::new(0.0, vec![[1.0, 0.0], [0.0, 1.0]], 360);
    let update = odometry.process(&scan, &kornia_sensors::wheel::PlanarMotion::IDENTITY)?;
    assert_eq!(update.status, PlanarStatus::Tracked);
    assert!(odometry.front_end_update(&update).keyframe.is_some());
    Ok(())
}

#[test]
fn still_neighbour_from_outside() {
    let n = StillNeighbour::new(42, StillSide::After, 3.5);
    assert_eq!(
        (n.keyframe_idx, n.side, n.span_s),
        (42, StillSide::After, 3.5)
    );
    assert_eq!(n, StillNeighbour::new(42, StillSide::After, 3.5));
    assert_ne!(n, StillNeighbour::new(42, StillSide::Before, 3.5));
}

#[test]
fn frame_from_outside() {
    let mut frame = Frame::<RBrief>::new(
        7,
        Features {
            keypoints_xy: vec![[3.0, 4.0]],
            ..Features::<RBrief>::default()
        },
        Pose3d::IDENTITY,
        ImageSize {
            width: 640,
            height: 480,
        },
    );
    frame.keypoint_colors = vec![[1, 2, 3]];
    frame.u_right = vec![-1.0];
    frame.depth = vec![-1.0];
    frame.keypoints_undist = vec![[3.0, 4.0]];
    frame.rig = RigFeatures::default();

    assert_eq!(frame.idx, 7);
    assert_eq!(frame.features.keypoints_xy, vec![[3.0, 4.0]]);
    assert_eq!(frame.image_size.width, 640);
    assert_eq!(frame.keypoint_colors.len(), 1);
}
