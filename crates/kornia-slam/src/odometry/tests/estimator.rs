//! The estimator around the window: resets, segments and refused input.

use std::collections::BTreeSet;

use kornia_algebra::Vec3F64;
use kornia_image::{Image, ImageSize};
use kornia_sensors::imu::{ImuBias, ImuMeasurement, PreintegratedImu};

use super::frontend::image;
use super::window::datasheet;
use crate::odometry::SlidingWindowOdometry;
use crate::odometry::config::VioTuning;
use crate::odometry::corners_per_frame;
use crate::odometry::keyframes::{KeyframeCounts, plan_marginalization};
use crate::odometry::linearize::{Order, VarKind};
use crate::odometry::marginalize::{Fate, marginalize_system};
use crate::odometry::state::FrameId;
use crate::odometry::synthetic::{
    BASELINE_M, HEIGHT, StereoWalk, WIDTH, camera_to_body, gravity, stereo_views,
};
use crate::odometry::window::{FrameInput, Window};
use crate::solver::dense_system::DenseSystem;

pub(super) fn estimator(tuning: &VioTuning) -> SlidingWindowOdometry {
    let size = kornia_image::ImageSize {
        width: WIDTH as usize,
        height: HEIGHT as usize,
    };
    let corners = corners_per_frame(size, tuning.detection_grid_px);
    SlidingWindowOdometry::from_views(
        tuning,
        stereo_views(),
        camera_to_body(),
        datasheet(),
        Some(corners),
    )
    .unwrap()
}

/// A plane moves two pixels left per frame at 12 px stereo disparity.
/// After six intervals the camera has moved right by one baseline.
#[test]
fn process_pair_tracks_a_moving_stereo_stream() {
    let mut odo = estimator(&VioTuning::default());
    let mut next_imu = 0;
    let mut step = |k: usize| {
        let timestamp = k as f64 / 20.0;
        // Only feed the 200 Hz samples up to this pair. At constant velocity
        // and fixed attitude, the only specific force is opposite gravity.
        while next_imu <= 10 * k {
            odo.push_imu(&[ImuMeasurement {
                timestamp: next_imu as f64 / 200.0,
                gyro: Vec3F64::ZERO,
                accel: -gravity(),
            }]);
            next_imu += 1;
        }
        let dx = -2.0 * k as f64;
        let left = image(dx, 0.0, None);
        let right = image(dx - 12.0, 0.0, None);
        let frame = odo.process_pair(timestamp, &left, &right).unwrap();
        assert_eq!(frame.timestamp_sec, timestamp);
        assert_eq!(frame.segment, 0);
        assert!(frame.observations.iter().all(|&n| n > 0));
        frame
    };
    let first = step(0);
    for k in 1..6 {
        step(k);
    }
    let last = step(6);
    assert!(last.optimized && last.rows.iter().all(|&n| n > 0));
    assert_eq!(odo.counters().poses, 7);
    assert_eq!(odo.counters().resets, 0);

    // T_last_from_first translates the scene left. Allow one pixel of flow error.
    let motion = last
        .pose_world_to_cam
        .compose(&first.pose_world_to_cam.inverse());
    let expected = Vec3F64::new(-BASELINE_M, 0.0, 0.0);
    assert!(
        (motion.translation - expected).length() < BASELINE_M / 12.0,
        "{motion:?}"
    );
}

/// Frame `k` of `walk` through the estimator's window step.
fn feed(
    odo: &mut SlidingWindowOdometry,
    walk: &StereoWalk,
    k: usize,
) -> Result<crate::odometry::window::FrameReport, crate::odometry::OdometryError> {
    let t = StereoWalk::time(k);
    let pim = odo.preintegrate(t);
    odo.add_frame(t, pim, &walk.observations(k, None))
}

/// A frame the marginalization refuses (a prior variable outside the
/// window) restarts the window at that frame instead of leaving its state
/// behind for the next frame to integrate onto.
#[test]
fn a_prior_outside_the_window_restarts_at_the_frame() {
    let tuning = VioTuning {
        max_states: 2,
        min_states_to_optimize: 0,
        ..VioTuning::default()
    };
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&tuning);
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 0).unwrap();
    odo.window.prior.order[0].id = -7;
    let result = feed(&mut odo, &walk, 1);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(odo.counters.resets, 1);
    assert_eq!(odo.window.states.len(), 1);
    assert_eq!(odo.segment, 1);
}

/// A frame with no IMU interval restarts the window.
#[test]
fn a_frame_without_imu_interval_restarts_the_window() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 0).unwrap();
    feed(&mut odo, &walk, 1).unwrap();
    let empty = PreintegratedImu::new(ImuBias::default(), datasheet());
    odo.add_frame(
        StereoWalk::time(2),
        Some(empty),
        &walk.observations(2, None),
    )
    .unwrap();
    assert_eq!(odo.counters.resets, 1);
    assert_eq!(odo.window.states.len(), 1);
    assert_eq!(odo.segment, 1);
}

/// A restart that fails (no accelerometer sample) empties the window; the
/// next frame with IMU starts a new segment.
#[test]
fn a_failed_restart_empties_the_window() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 0).unwrap();
    odo.imu.clear();
    assert!(feed(&mut odo, &walk, 1).is_err());
    assert!(odo.window.newest().is_none());
    assert!(odo.last.is_none());
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 2).unwrap();
    assert_eq!(odo.segment, 1);
    assert_eq!(odo.window.states.len(), 1);
}

/// Keyframes are never dropped at or after `last_state_to_marg`, the
/// state the prior keeps.
#[test]
fn no_keyframe_at_or_after_the_last_state_to_marginalize_is_dropped() {
    let tuning = VioTuning {
        max_states: 4,
        max_keyframes: 2,
        keyframe_min_frames: 0,
        ..VioTuning::default()
    };
    let states: [FrameId; 4] = [10, 20, 30, 40];
    let keyframes: BTreeSet<FrameId> = states.into();
    let plan = plan_marginalization(
        &states,
        &keyframes,
        &KeyframeCounts::default(),
        |_| None,
        true,
        &tuning,
    )
    .unwrap();
    assert!(
        plan.keyframes_to_marg
            .iter()
            .all(|id| *id < plan.last_state_to_marg),
        "{plan:?}"
    );
}

/// A non-finite timestamp is refused before anything changes.
#[test]
fn a_non_finite_timestamp_is_refused() {
    let mut odo = estimator(&VioTuning::default());
    let size = ImageSize {
        width: 64,
        height: 48,
    };
    let image = Image::<u8, 1>::new(size, vec![0; size.width * size.height]).unwrap();
    assert!(matches!(
        odo.process_pair(f64::NAN, &image, &image),
        Err(crate::odometry::OdometryError::NonFiniteTimestamp)
    ));
    assert_eq!(odo.counters.frames, 0);
    assert!(odo.last.is_none());
}

/// A frame with the newest frame's id and an IMU interval is refused, not
/// added without its interval.
#[test]
fn a_repeated_frame_id_is_an_imu_gap() {
    let mut window = Window::new(
        &VioTuning::default(),
        stereo_views(),
        camera_to_body(),
        gravity(),
    );
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    window.initialize(0, walk.accel_at(0.0)).unwrap();
    let pim = PreintegratedImu::from_measurements(
        ImuBias::default(),
        datasheet(),
        walk.samples(0.0, 0.05),
        0.0,
        0.05,
    );
    let result = window.add_frame(FrameInput {
        id: 0,
        imu: Some(pim),
        observations: &[],
    });
    assert!(
        matches!(result, Err(crate::odometry::OdometryError::ImuGap)),
        "{result:?}"
    );
}

/// A marginalized block that is indefinite gives no prior.
#[test]
fn an_indefinite_marginal_block_is_refused() {
    let mut order = Order::default();
    order.push(1, VarKind::State);
    order.push(2, VarKind::State);
    let mut system = DenseSystem::default();
    system.reset(order.dim());
    for i in 0..order.dim() {
        system.h[(i, i)] = 1.0;
    }
    system.h[(0, 0)] = -1.0;
    let fate = |id: FrameId| if id == 1 { Fate::Drop } else { Fate::Keep };
    assert!(marginalize_system(&system, &order, fate).is_err());
}

/// A NaN in the prior's information is caught like one in its gradient.
#[test]
fn a_non_finite_prior_information_is_not_finite() {
    let mut window = Window::new(
        &VioTuning::default(),
        stereo_views(),
        camera_to_body(),
        gravity(),
    );
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    window.initialize(0, walk.accel_at(0.0)).unwrap();
    assert!(window.is_finite());
    window.prior.h[(3, 4)] = f64::NAN;
    assert!(!window.is_finite());
}

/// Basalt's grid on EuRoC's 752×480: 15 · 9 whole 50 px cells.
#[test]
fn the_corner_count_follows_basalts_grid() {
    let size = |width, height| kornia_image::ImageSize { width, height };
    assert_eq!(corners_per_frame(size(752, 480), 50), 135);
    assert_eq!(corners_per_frame(size(640, 480), 50), 108);
    assert_eq!(corners_per_frame(size(49, 480), 50), 0);
}

/// IMU pushed seconds ahead of the frames (a reader that drains each topic
/// in chunks) keeps the samples the next frames need: no restart.
#[test]
fn imu_pushed_ahead_of_the_frames_is_kept() {
    let walk = StereoWalk::new(3.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(&walk.readings);
    for k in 0..4 {
        feed(&mut odo, &walk, k).unwrap();
    }
    assert_eq!(odo.counters.resets, 0);
    assert_eq!(odo.window.states.len(), 4);
}

/// A frame with no IMU sample after the previous frame gets no factor
/// extrapolated from the last stale reading: it restarts the window.
#[test]
fn a_frame_without_a_new_imu_sample_restarts_the_window() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    let t0 = StereoWalk::time(1);
    let until_t0: Vec<_> = walk
        .readings
        .iter()
        .filter(|r| r.timestamp <= t0 + 1e-9)
        .copied()
        .collect();
    odo.push_imu(&until_t0);
    feed(&mut odo, &walk, 1).unwrap();
    feed(&mut odo, &walk, 2).unwrap();
    assert_eq!(odo.counters.resets, 1);
    assert_eq!(odo.window.states.len(), 1);
}
