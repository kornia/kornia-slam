//! Track dump and inject: the window estimates the same from the tracks a
//! frontend gave as from that frontend.

use kornia_sensors::imu::ImuBias;

use super::estimator::estimator;
use super::frontend::image;
use super::window::datasheet;
use crate::odometry::config::VioTuning;
use crate::odometry::synthetic::{StereoWalk, camera_to_body, stereo_views};
use crate::odometry::{Observation, OdometryError, SlidingWindowOdometry};

fn injected_estimator() -> SlidingWindowOdometry {
    SlidingWindowOdometry::from_views(
        &VioTuning::default(),
        stereo_views(),
        camera_to_body(),
        datasheet(),
        None,
    )
    .unwrap()
}

/// The flow frontend's tracks of a textured pair sequence, replayed into a
/// window without a frontend, give the same estimate on every frame.
#[test]
fn replayed_flow_tracks_reproduce_the_flow_estimates() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let mut flow = estimator(&VioTuning::default());
    let mut injected = injected_estimator();
    flow.push_imu(&walk.readings);
    injected.push_imu(&walk.readings);
    assert!(flow.tracks().is_none());
    let mut estimates = 0;
    for k in 0..12 {
        let t = StereoWalk::time(k);
        let dx = 1.5 * k as f64;
        let left = image(dx, 0.5 * k as f64, None);
        let right = image(dx - 12.0, 0.5 * k as f64, None);
        let from_flow = flow.process_pair(t, &left, &right);
        let Some(tracks) = flow.tracks().map(<[Observation]>::to_vec) else {
            panic!("frame {k}: the flow frontend gave no tracks: {from_flow:?}");
        };
        assert!(tracks.iter().any(|o| o.camera == 1), "frame {k}");
        let from_tracks = injected.process_tracks(t, &tracks);
        // Equal debug text means equal bits of every pose, velocity and bias.
        assert_eq!(
            format!("{from_flow:?}"),
            format!("{from_tracks:?}"),
            "frame {k}"
        );
        assert_eq!(injected.tracks(), Some(tracks.as_slice()));
        estimates += usize::from(from_flow.is_ok());
    }
    assert!(estimates >= 10, "{estimates} estimates");
    assert_eq!(injected.counters().frames, flow.counters().frames);
    assert_eq!(injected.counters().poses, flow.counters().poses);
}

/// Exact walk tracks, injected, keep one segment with an estimate on
/// every frame.
#[test]
fn injected_walk_tracks_give_an_estimate_per_frame() {
    let walk = StereoWalk::new(2.0, ImuBias::default(), None);
    let mut odo = injected_estimator();
    odo.push_imu(&walk.readings);
    for k in 0..walk.frames() {
        let output = odo
            .process_tracks(StereoWalk::time(k), &walk.observations(k, None))
            .unwrap();
        assert_eq!(output.segment, 0, "frame {k}");
    }
    assert_eq!(odo.counters().poses, walk.frames() as u64);
    assert_eq!(odo.counters().resets, 0);
    assert_eq!(odo.counters().stereo_links, 0);
}

/// Each frontend takes only its own input; a refused frame changes nothing.
#[test]
fn each_frontend_refuses_the_other_input() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let tracks = walk.observations(0, None);
    let mut flow = estimator(&VioTuning::default());
    assert!(matches!(
        flow.process_tracks(0.0, &tracks),
        Err(OdometryError::ImagesExpected)
    ));
    let mut injected = injected_estimator();
    let pair = image(0.0, 0.0, None);
    assert!(matches!(
        injected.process_pair(0.0, &pair, &pair),
        Err(OdometryError::TracksExpected)
    ));
    assert_eq!(flow.counters().frames, 0);
    assert_eq!(injected.counters().frames, 0);
    assert!(injected.tracks().is_none());
}

/// Tracks out of (camera, track) order, repeated, in a third camera or at
/// a non-finite pixel are refused before the window sees them.
#[test]
fn malformed_tracks_are_refused() {
    let walk = StereoWalk::new(1.0, ImuBias::default(), None);
    let tracks = walk.observations(0, None);
    assert!(tracks.len() > 2);
    let mut reversed = tracks.clone();
    reversed.reverse();
    let mut repeated = tracks.clone();
    repeated.insert(1, tracks[0]);
    let mut third = tracks.clone();
    if let Some(last) = third.last_mut() {
        last.camera = 2;
    }
    let mut nan = tracks.clone();
    nan[0].pixel[1] = f64::NAN;
    let mut odo = injected_estimator();
    odo.push_imu(&walk.readings);
    for bad in [reversed, repeated, third, nan] {
        assert!(matches!(
            odo.process_tracks(0.0, &bad),
            Err(OdometryError::InvalidTracks)
        ));
    }
    assert_eq!(odo.counters().frames, 0);
    assert!(odo.tracks().is_none());
    assert!(odo.process_tracks(0.0, &tracks).is_ok());
    assert_eq!(odo.tracks(), Some(tracks.as_slice()));
    // A refused frame has no tracks to dump, not the frame before's.
    let mut late = walk.observations(1, None);
    late.reverse();
    assert!(matches!(
        odo.process_tracks(StereoWalk::time(1), &late),
        Err(OdometryError::InvalidTracks)
    ));
    assert!(odo.tracks().is_none());
}
