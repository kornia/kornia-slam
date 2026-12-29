//! The estimator around the window: resets, segments and refused input.

use std::collections::BTreeSet;
use std::ops::Range;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{SO3F64, Vec3F64};
use kornia_factors::inertial::preintegration::body_frame;
use kornia_image::{Image, ImageSize};
use kornia_sensors::imu::{ImuBias, ImuMeasurement, PreintegratedImu};

use super::frontend::image;
use super::window::datasheet;
use crate::inertial::nav_state::FrameNavState;
use crate::odometry::config::VioTuning;
use crate::odometry::corners_per_frame;
use crate::odometry::keyframes::{KeyframeCounts, plan_marginalization};
use crate::odometry::linearize::{Order, VarKind};
use crate::odometry::marginalize::{Fate, marginalize_system};
use crate::odometry::motion::coast;
use crate::odometry::state::{FrameId, StateWithLin};
use crate::odometry::synthetic::{
    BASELINE_M, HEIGHT, StereoWalk, WIDTH, camera_to_body, gravity, stereo_views,
};
use crate::odometry::window::{FrameInput, ImuInterval, Window};
use crate::odometry::{MAX_HOLD_SEC, OdometryError, SlidingWindowOdometry, longest_hold};
use crate::solver::dense_system::DenseSystem;

pub(super) fn estimator(tuning: &VioTuning) -> SlidingWindowOdometry {
    estimator_on(tuning, Some(camera_to_body()))
}

fn estimator_on(tuning: &VioTuning, t_bc: Option<Pose3d>) -> SlidingWindowOdometry {
    let size = kornia_image::ImageSize {
        width: WIDTH as usize,
        height: HEIGHT as usize,
    };
    let corners = corners_per_frame(size, tuning.detection_grid_px);
    SlidingWindowOdometry::from_views(tuning, stereo_views(), t_bc, datasheet(), corners).unwrap()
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

/// The same stream without an IMU: the images alone give the motion, no speed
/// or bias is reported, and pushed samples change nothing.
#[test]
fn process_pair_tracks_a_moving_stereo_stream_without_an_imu() {
    let mut odo = estimator_on(&VioTuning::default(), None);
    let mut last = None;
    for k in 0..7 {
        odo.push_imu(&[ImuMeasurement {
            timestamp: k as f64 / 20.0,
            gyro: Vec3F64::new(1.0, 1.0, 1.0),
            accel: Vec3F64::ZERO,
        }]);
        let dx = -2.0 * k as f64;
        let left = image(dx, 0.0, None);
        let right = image(dx - 12.0, 0.0, None);
        let frame = odo.process_pair(k as f64 / 20.0, &left, &right).unwrap();
        assert_eq!(frame.optimized, k > 0, "frame {k}");
        assert!(frame.velocity_world.is_none() && frame.bias.is_none());
        last = Some(frame);
    }
    assert!(odo.imu.is_empty());
    assert_eq!((odo.counters().poses, odo.counters().resets), (7, 0));
    // The world is the first left camera.
    let pose = last.unwrap().pose_world_to_cam;
    let expected = Vec3F64::new(-BASELINE_M, 0.0, 0.0);
    assert!(
        (pose.translation - expected).length() < BASELINE_M / 12.0,
        "{pose:?}"
    );
}

/// Without an IMU, the last motion carries the pose over a short blind
/// stretch; a longer one ends the segment, and the window starts again at the
/// next frame that sees landmarks.
#[test]
fn without_an_imu_a_long_blind_stretch_ends_the_segment() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let tuning = VioTuning::default();
    let mut odo = estimator_on(&tuning, None);
    for k in 0..4 {
        feed(&mut odo, &walk, k).unwrap();
    }
    let blind = |k| StereoWalk::time(k) - StereoWalk::time(3) <= tuning.max_coast_sec + 1e-6;
    let mut k = 4;
    while blind(k) {
        odo.add_frame(StereoWalk::time(k), None, &[]).unwrap();
        k += 1;
    }
    assert!(k > 5, "no frame was carried");
    assert_eq!((odo.counters.resets, odo.segment), (0, 0));
    assert!(matches!(
        odo.add_frame(StereoWalk::time(k), None, &[]),
        Err(OdometryError::TooFewLandmarks)
    ));
    assert_eq!((odo.counters.resets, odo.segment), (1, 0));
    assert!(odo.window.newest().is_none());
    feed(&mut odo, &walk, k + 1).unwrap();
    feed(&mut odo, &walk, k + 2).unwrap();
    assert_eq!((odo.counters.resets, odo.segment), (1, 1));
}

/// Frame `k` of `walk` through the estimator's window step.
pub(super) fn feed(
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

/// The newest state of every frame of `walk`, whose IMU has no samples inside
/// `gap`, and the estimator.
fn states_over(walk: &StereoWalk, gap: Range<f64>) -> (Vec<FrameNavState>, SlidingWindowOdometry) {
    let mut odo = estimator(&VioTuning::default());
    // The walk's first sample comes after its first frame.
    let states = (1..walk.frames())
        .map(|k| {
            let new = walk.samples(StereoWalk::time(k - 1), StereoWalk::time(k));
            let kept = new.iter().filter(|s| !gap.contains(&s.timestamp));
            odo.push_imu(&kept.copied().collect::<Vec<_>>());
            feed(&mut odo, walk, k).unwrap();
            odo.window.newest_state().unwrap().value()
        })
        .collect();
    (states, odo)
}

/// A second without IMU samples does not restart the window: the images hold
/// the poses, and the samples after it find the speed and the bias again.
#[test]
fn a_gap_in_the_imu_keeps_the_window() {
    let bias = ImuBias {
        gyro: Vec3F64::new(0.01, -0.02, 0.015),
        accel: Vec3F64::new(0.05, 0.08, -0.04),
    };
    let walk = StereoWalk::new(8.0, bias, None);
    let (whole, odo) = states_over(&walk, 0.0..0.0);
    assert_eq!(odo.counters.imu_gaps, 0);
    let (cut, odo) = states_over(&walk, 4.0005..5.0005);
    assert_eq!((odo.counters.resets, odo.segment), (0, 0));
    assert_eq!(odo.counters.imu_gaps, 20);
    let apart = |a: &FrameNavState, b: &FrameNavState| {
        let position = a.pose_cw.camera_centre() - b.pose_cw.camera_centre();
        (position.length(), (a.velocity - b.velocity).length())
    };
    let worst = whole.iter().zip(&cut).map(|(a, b)| apart(a, b).0);
    let worst = worst.fold(0.0, f64::max);
    assert!(worst < 0.03, "{worst} m");
    // The second frame with samples again.
    let (_, speed) = apart(&whole[101], &cut[101]);
    assert!(speed < 0.01, "{speed} m/s");
}

/// A second without a single track does not restart the window: the IMU holds
/// the pose, also when none of the old tracks comes back.
#[test]
fn a_blind_second_with_an_imu_keeps_the_window() {
    let walk = StereoWalk::new(6.0, ImuBias::default(), None);
    let run = |blind: Range<usize>| {
        let mut odo = estimator(&VioTuning::default());
        odo.push_imu(walk.samples(0.0, 6.0));
        let states: Vec<_> = (0..walk.frames())
            .map(|k| {
                let mut observations = walk.observations(k, None);
                if blind.contains(&k) {
                    observations.clear();
                } else if k >= blind.end {
                    // The front end gives a point that it finds again a new id.
                    observations.iter_mut().for_each(|o| o.landmark += 100_000);
                }
                let t = StereoWalk::time(k);
                let imu = odo.preintegrate(t);
                odo.add_frame(t, imu, &observations).unwrap();
                odo.window.newest_state().unwrap().value()
            })
            .collect();
        (states, odo)
    };
    let (whole, _) = run(0..0);
    let (cut, odo) = run(60..80);
    assert_eq!((odo.counters.resets, odo.segment), (0, 0));
    let apart = |a: &FrameNavState, b: &FrameNavState| {
        (a.pose_cw.camera_centre() - b.pose_cw.camera_centre()).length()
    };
    let worst = whole.iter().zip(&cut).map(|(a, b)| apart(a, b));
    let worst = worst.fold(0.0, f64::max);
    assert!(worst < 0.03, "{worst} m");
    assert!(odo.window.landmark_count() > 0);
}

/// A gap that the images do not bridge either restarts the window.
#[test]
fn a_blind_gap_in_the_imu_restarts_the_window() {
    let walk = StereoWalk::new(3.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(walk.samples(0.0, 1.0));
    for k in 0..=20 {
        feed(&mut odo, &walk, k).unwrap();
    }
    let mut blind = 0;
    let error = loop {
        blind += 1;
        let t = StereoWalk::time(20 + blind);
        let imu = odo.preintegrate(t);
        if let Err(error) = odo.add_frame(t, imu, &[]) {
            break error;
        }
    };
    let carried = StereoWalk::time(blind);
    let limit = VioTuning::default().max_coast_sec;
    assert!(carried > limit && carried < limit + 0.1, "{carried} s");
    assert!(matches!(error, OdometryError::NoGravity), "{error:?}");
    assert_eq!(odo.counters.resets, 1);
}

/// While the images are blind, a turning body keeps its velocity: gravity turns
/// in the body frame as the body does.
#[test]
fn coasting_through_a_turn_keeps_the_velocity() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 0).unwrap();
    feed(&mut odo, &walk, 1).unwrap();
    let mut before = walk.truth(1);
    before.velocity = Vec3F64::new(0.4, -0.3, 0.2);
    let mut newest = before;
    let turn = SO3F64::exp(Vec3F64::new(0.1, 0.05, -0.02)).matrix();
    newest.pose_cw.rotation = turn * newest.pose_cw.rotation;
    for (k, state) in [(0, before), (1, newest)] {
        let id = StereoWalk::id(k);
        odo.window.states.insert(id, StateWithLin::new(state));
    }
    let pim = coast(&odo.window, 0.05, datasheet()).unwrap();
    let (r_bw, t_wb) = body_frame(&newest.pose_cw, Some(&camera_to_body()));
    let (_, velocity, position) =
        pim.predict(&r_bw.transpose(), &newest.velocity, &t_wb, &gravity());
    let gained = (velocity - newest.velocity).length();
    let off = (position - t_wb - newest.velocity * 0.05).length();
    assert!(gained < 1e-9 && off < 1e-9, "{gained} m/s, {off} m");
}

/// Frames that come faster than the IMU: the last sample stands for an interval
/// without one of its own as long as it is fresh, then the window coasts.
#[test]
fn a_fresh_sample_covers_a_short_interval_without_one() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(walk.samples(0.0, 0.05));
    feed(&mut odo, &walk, 1).unwrap();
    for (t, measured) in [(0.066, true), (0.082, false)] {
        let imu = odo.preintegrate(t).unwrap();
        assert_eq!(imu.measured, measured, "{t} s");
        assert!((imu.pim.dt - 0.016).abs() < 1e-9, "{} s", imu.pim.dt);
        odo.add_frame(t, Some(imu), &[]).unwrap();
    }
    assert_eq!((odo.counters.resets, odo.counters.imu_gaps), (0, 1));
}

/// A window starts only from a reading near its first frame.
#[test]
fn gravity_comes_from_a_reading_near_the_frame() {
    let mut odo = estimator(&VioTuning::default());
    odo.push_imu(&[reading(1.0)]);
    for (t, found) in [(0.9, false), (0.98, true), (1.02, true), (1.1, false)] {
        assert_eq!(odo.accel_at(t).is_some(), found, "{t} s");
    }
}

fn reading(timestamp: f64) -> ImuMeasurement {
    ImuMeasurement {
        timestamp,
        gyro: Vec3F64::ZERO,
        accel: Vec3F64::ZERO,
    }
}

#[test]
fn the_longest_hold_counts_both_ends_of_the_interval() {
    let hold = |times: &[f64]| longest_hold(&times.iter().map(|&t| reading(t)).collect(), 1.0, 2.0);
    assert_eq!(hold(&[]), f64::INFINITY);
    assert_eq!(hold(&[2.5]), f64::INFINITY);
    assert_eq!(hold(&[0.5, 1.0, 2.5]), 1.0);
    assert_eq!(hold(&[0.5, 2.5]), 1.5);
    assert_eq!(hold(&[1.5, 2.0]), 0.5);
    assert_eq!(hold(&[1.25, 1.5]), 0.5);
    assert_eq!(hold(&[1.75, 2.0]), 0.75);
}

/// The last sample stands for the time on both sides of it, up to 40 ms at
/// 50 Hz, and is never farther than 20 ms from any of it.
#[test]
fn a_steady_50_hz_imu_has_no_gap_at_any_offset() {
    for offset_ms in 0..20 {
        let samples = (0..100)
            .map(|k| reading(f64::from(20 * k + offset_ms) * 1e-3))
            .collect();
        for frame in 1..30 {
            let t0 = f64::from(frame) * 0.05;
            assert!(longest_hold(&samples, t0, t0 + 0.05) <= MAX_HOLD_SEC);
        }
    }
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
    let blind = odo.preintegrate(StereoWalk::time(11));
    assert!(odo.add_frame(StereoWalk::time(11), blind, &[]).is_err());
    assert!(odo.window.newest().is_none());
    assert!(odo.last.is_none());
    odo.push_imu(&walk.readings);
    feed(&mut odo, &walk, 12).unwrap();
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

/// An image that is not of the calibrated size, left or right, is refused
/// before anything changes.
#[test]
fn an_image_of_another_size_is_refused() {
    let mut odo = estimator(&VioTuning::default());
    let image = |width, height| {
        Image::<u8, 1>::new(ImageSize { width, height }, vec![0; width * height]).unwrap()
    };
    let calibrated = image(WIDTH as usize, HEIGHT as usize);
    let other = image(64, 48);
    for (left, right) in [(&calibrated, &other), (&other, &calibrated)] {
        assert!(matches!(
            odo.process_pair(0.0, left, right),
            Err(crate::odometry::OdometryError::ImageSize { image, .. }) if image == other.size()
        ));
    }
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
        imu: Some(ImuInterval {
            pim,
            measured: true,
        }),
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
/// extrapolated from the last stale reading: the window coasts.
#[test]
fn a_frame_without_a_new_imu_sample_coasts() {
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
    assert_eq!((odo.counters.resets, odo.counters.imu_gaps), (0, 1));
    let edge = odo.window.imu.values().next().unwrap();
    assert!(edge.pim.calib.accel_noise > 100.0 * datasheet().accel_noise);
    assert_eq!(
        edge.pim.calib.accel_bias_noise,
        datasheet().accel_bias_noise
    );
}
