//! Checks that the inertial state has diverged: a runaway coast, and an
//! attitude whose measured up is tilted from world up.

use std::collections::VecDeque;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec3F64};

use super::ImuWindowStats;
use super::initialization::rotation_from_to;
use crate::pose_conversion::rigid;

/// Seconds of trajectory the runaway speed is averaged over.
pub(crate) const RUNAWAY_WINDOW_SEC: f64 = 10.0;
/// Most camera centres the runaway check holds: 10 s at 100 Hz. A faster
/// camera averages over a shorter window instead of growing the queue.
const RUNAWAY_MAX_SAMPLES: usize = 1000;
/// Largest angle, degrees, between the mean measured specific force and
/// world up at a give-up before the seed is levelled: about 3 deg is
/// walking noise, and 10 deg leaks 1.7 m/s^2 into the coast.
pub(crate) const MAX_TILT_DEG: f64 = 10.0;

/// Shortest stretch of trajectory a runaway speed is averaged over: over less,
/// tracking jitter alone can look fast.
const MIN_RUNAWAY_SPAN_SEC: f64 = 1.0;

/// Average speed of the camera over the last `window_sec` of trajectory.
///
/// The visloc-rs `runaway` check (a walking track averaging more than 4 m/s
/// over 10 s has diverged), measured online: coasted poses beyond it come
/// from a diverged inertial state, and a keyframe placed there poisons the
/// map.
#[derive(Debug, Clone)]
pub(crate) struct RunawayDetector {
    window_sec: f64,
    max_speed_mps: f64,
    track: VecDeque<(f64, Vec3F64)>,
}

impl RunawayDetector {
    pub(crate) fn new(window_sec: f64, max_speed_mps: f64) -> Self {
        Self {
            window_sec,
            max_speed_mps,
            track: VecDeque::new(),
        }
    }

    /// Adds the camera centre at `timestamp_sec`, dropping what left the
    /// window or overflows [`RUNAWAY_MAX_SAMPLES`].
    pub(crate) fn record(&mut self, timestamp_sec: f64, centre: Vec3F64) {
        self.track.push_back((timestamp_sec, centre));
        while self.track.len() > RUNAWAY_MAX_SAMPLES
            || self
                .track
                .front()
                .is_some_and(|&(t, _)| t < timestamp_sec - self.window_sec)
        {
            self.track.pop_front();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.track.clear();
    }

    /// Average speed over the window, m/s, over at least
    /// [`MIN_RUNAWAY_SPAN_SEC`]; infinite for a non-finite centre, `None` before
    /// two centres are recorded.
    pub(crate) fn speed_mps(&self) -> Option<f64> {
        if self.track.len() < 2 {
            return None;
        }
        let (&(t0, first), &(t1, last)) = (self.track.front()?, self.track.back()?);
        let travelled = (last - first).length();
        if !travelled.is_finite() {
            return Some(f64::INFINITY);
        }
        Some(travelled / (t1 - t0).max(MIN_RUNAWAY_SPAN_SEC))
    }

    pub(crate) fn runaway(&self) -> bool {
        self.speed_mps()
            .is_some_and(|speed| speed > self.max_speed_mps)
    }
}

/// Seconds of specific force the tilt check averages: one sample is a
/// footstep, 2 s of walking averages it out (VINS `initFirstIMUPose` averages
/// its window too).
const TILT_WINDOW_SEC: f64 = 2.0;
/// Most frames the tilt check holds: 2 s at 100 Hz.
const TILT_MAX_FRAMES: usize = 200;

/// The mean bias-corrected specific force over the last
/// [`TILT_WINDOW_SEC`], rotated to the world frame by the attitude of each
/// frame it was measured in. At rest it points up, against gravity; an
/// attitude error shows as the angle between them.
#[derive(Debug, Clone, Default)]
pub(crate) struct TiltMonitor {
    /// Per frame: stamp, world specific force summed over its samples, and
    /// how many samples.
    frames: VecDeque<(f64, Vec3F64, usize)>,
}

impl TiltMonitor {
    /// Adds one frame's IMU window, measured in the body at `body_to_world`.
    pub(crate) fn record(
        &mut self,
        timestamp_sec: f64,
        stats: &ImuWindowStats,
        accel_bias: Vec3F64,
        body_to_world: &Mat3F64,
    ) {
        let force_world = *body_to_world * (stats.mean_accel - accel_bias);
        self.frames.push_back((
            timestamp_sec,
            force_world * stats.samples as f64,
            stats.samples,
        ));
        while self.frames.len() > TILT_MAX_FRAMES
            || self
                .frames
                .front()
                .is_some_and(|&(t, _, _)| t < timestamp_sec - TILT_WINDOW_SEC)
        {
            self.frames.pop_front();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.frames.clear();
    }

    /// The mean world specific force over the window, m/s^2, or `None` when
    /// empty.
    pub(crate) fn mean_force(&self) -> Option<Vec3F64> {
        let (sum, n) = self
            .frames
            .iter()
            .fold((Vec3F64::ZERO, 0usize), |(sum, n), &(_, f, k)| {
                (sum + f, n + k)
            });
        (n > 0).then(|| sum / n as f64)
    }

    /// The measured up direction over the window, or `None` when empty.
    pub(crate) fn measured_up(&self) -> Option<Vec3F64> {
        self.mean_force()
            .filter(|force| force.length() > 0.0)
            .map(Vec3F64::normalize)
    }
}

/// Whether `mean_force` reads gravity alone, so its direction measures the
/// tilt. A sustained horizontal acceleration `a` turns it by `atan(a / g)` and
/// lengthens it to `g / cos`, so one that reads past [`MAX_TILT_DEG`] is longer
/// than `g / cos(MAX_TILT_DEG)`: the band `g (sec(MAX_TILT_DEG) - 1)`, 0.151
/// m/s^2, refuses it by construction.
pub(crate) fn reads_gravity(mean_force: Vec3F64, gravity_world: Vec3F64) -> bool {
    let g = gravity_world.length();
    let band = g * (1.0 / MAX_TILT_DEG.to_radians().cos() - 1.0);
    (mean_force.length() - g).abs() <= band
}

/// Angle, degrees, between `measured_up` and world up (against
/// `gravity_world`).
pub(crate) fn tilt_deg(measured_up: Vec3F64, gravity_world: Vec3F64) -> f64 {
    let up = -gravity_world.normalize();
    measured_up
        .normalize()
        .dot(up)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// `pose_world_to_cam` turned so that `measured_up` becomes world up, about
/// its own camera centre; the smallest such turn, so the heading stays. A
/// re-alignment of the whole world about the origin instead moves a far
/// keyframe by metres.
pub(crate) fn leveled(
    pose_world_to_cam: &Pose3d,
    measured_up: Vec3F64,
    gravity_world: Vec3F64,
) -> Pose3d {
    let correction = rotation_from_to(measured_up, -gravity_world).matrix();
    let cam_to_world = pose_world_to_cam.inverse();
    let rotation = (correction * cam_to_world.rotation).transpose();
    rigid(Pose3d::new(
        rotation,
        -(rotation * cam_to_world.translation),
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use kornia_sensors::imu::ImuMeasurement;

    fn walk(detector: &mut RunawayDetector, from_sec: f64, to_sec: f64, speed: f64) {
        let mut t = from_sec;
        while t <= to_sec + 1e-9 {
            detector.record(t, Vec3F64::new(speed * t, 0.0, 0.0));
            t += 0.05;
        }
    }

    #[test]
    fn a_walk_is_no_runaway_and_a_fast_coast_over_the_window_is() {
        let mut detector = RunawayDetector::new(10.0, 4.0);
        assert_eq!(detector.speed_mps(), None, "nothing recorded");
        walk(&mut detector, 0.0, 30.0, 1.4);
        let speed = detector.speed_mps().unwrap();
        assert!((speed - 1.4).abs() < 1e-9 && !detector.runaway(), "{speed}");

        // A coast that runs off at 9 m/s for 5 s averages 5.2 m/s over the
        // window: (5 * 9 + 5 * 1.4) / 10.
        for i in 1..=100 {
            let t = 30.0 + i as f64 * 0.05;
            detector.record(t, Vec3F64::new(42.0 + 9.0 * (t - 30.0), 0.0, 0.0));
        }
        assert!(detector.runaway(), "{:?}", detector.speed_mps());
    }

    #[test]
    fn a_short_span_is_averaged_over_a_second_and_a_divergence_always_runs_away() {
        let mut detector = RunawayDetector::new(10.0, 4.0);
        walk(&mut detector, 0.0, 0.5, 6.0);
        assert!(!detector.runaway(), "3 m of jitter in half a second");
        detector.record(0.55, Vec3F64::new(-8.1e57, 0.0, 0.0));
        assert!(detector.runaway());
        detector.record(0.6, Vec3F64::new(f64::NAN, 0.0, 0.0));
        assert!(detector.runaway());
        detector.clear();
        assert!(!detector.runaway() && detector.speed_mps().is_none());
    }

    #[test]
    fn the_window_forgets_what_is_older_than_it() {
        let mut detector = RunawayDetector::new(10.0, 4.0);
        detector.record(0.0, Vec3F64::new(-1e6, 0.0, 0.0));
        walk(&mut detector, 1.0, 20.0, 1.0);
        assert!(!detector.runaway(), "the jump at t=0 left the window");
    }

    /// Frames stamped closer than the window allows (or with one stamp
    /// repeated) cannot grow the queues past their caps.
    #[test]
    fn the_queues_stay_bounded_whatever_the_stamps() {
        let mut detector = RunawayDetector::new(10.0, 4.0);
        let mut tilt = TiltMonitor::default();
        let window = still_window(-gravity());
        for _ in 0..5 * RUNAWAY_MAX_SAMPLES {
            detector.record(1.0, Vec3F64::ZERO);
            tilt.record(1.0, &window, Vec3F64::ZERO, &Mat3F64::IDENTITY);
        }
        assert_eq!(detector.track.len(), RUNAWAY_MAX_SAMPLES);
        assert_eq!(tilt.frames.len(), TILT_MAX_FRAMES);
    }

    /// World gravity as the inertial initialization leaves it: along +Y.
    fn gravity() -> Vec3F64 {
        Vec3F64::new(0.0, 9.81, 0.0)
    }

    /// A second of samples reading the specific force `accel` in the body.
    fn still_window(accel: Vec3F64) -> ImuWindowStats {
        let samples: Vec<ImuMeasurement> = (0..=200)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.005,
                gyro: Vec3F64::ZERO,
                accel,
            })
            .collect();
        ImuWindowStats::from_samples(&samples).unwrap()
    }

    pub(crate) fn rotation(axis_angle: Vec3F64) -> Mat3F64 {
        kornia_algebra::SO3F64::exp(axis_angle).matrix()
    }

    #[test]
    fn a_level_still_window_reads_no_tilt_and_a_tilted_attitude_reads_its_angle() {
        // At rest the body measures the negative of gravity.
        let window = still_window(-gravity());
        let mut level = TiltMonitor::default();
        level.record(1.0, &window, Vec3F64::ZERO, &Mat3F64::IDENTITY);
        let tilt = tilt_deg(level.measured_up().unwrap(), gravity());
        assert!(tilt < 1e-6, "{tilt}");

        let mut tilted = TiltMonitor::default();
        let attitude = rotation(Vec3F64::new(0.0, 0.0, 15f64.to_radians()));
        tilted.record(1.0, &window, Vec3F64::ZERO, &attitude);
        let tilt = tilt_deg(tilted.measured_up().unwrap(), gravity());
        assert!((tilt - 15.0).abs() < 0.5, "{tilt}");
    }

    #[test]
    fn the_tilt_check_subtracts_the_accel_bias_and_forgets_old_frames() {
        let bias = Vec3F64::new(0.3, 0.0, 0.0);
        let mut monitor = TiltMonitor::default();
        monitor.record(
            1.0,
            &still_window(-gravity() + bias),
            bias,
            &Mat3F64::IDENTITY,
        );
        assert!(tilt_deg(monitor.measured_up().unwrap(), gravity()) < 1e-6);

        let attitude = rotation(Vec3F64::new(30f64.to_radians(), 0.0, 0.0));
        monitor.record(10.0, &still_window(-gravity()), Vec3F64::ZERO, &attitude);
        let tilt = tilt_deg(monitor.measured_up().unwrap(), gravity());
        assert!(
            (tilt - 30.0).abs() < 1e-6,
            "the frame at 1 s left the window: {tilt}"
        );
        monitor.clear();
        assert!(monitor.measured_up().is_none());
    }

    #[test]
    fn only_a_force_as_long_as_gravity_reads_a_tilt() {
        let g = gravity();
        let up = -g;
        // A 10 deg tilt at rest keeps |g|; the band is 9.81 * (sec 10 deg - 1).
        let tilted = rotation(Vec3F64::new(0.0, 0.0, 10f64.to_radians())) * up;
        assert!(reads_gravity(tilted, g));
        assert!(reads_gravity(up * (1.0 + 0.15 / 9.81), g));
        assert!(!reads_gravity(up * (1.0 + 0.16 / 9.81), g));
        assert!(!reads_gravity(up * (1.0 - 0.16 / 9.81), g));
        // The horizontal acceleration that reads exactly 10 deg sits on the band's edge.
        let a = 9.81 * 10f64.to_radians().tan();
        assert!(!reads_gravity(up + Vec3F64::new(a * 1.01, 0.0, 0.0), g));
    }

    /// Heading of a camera-to-world rotation: the azimuth of its optical
    /// axis in the plane normal to gravity (+Y), degrees.
    fn heading_deg(cam_to_world: &Mat3F64) -> f64 {
        let forward = *cam_to_world * Vec3F64::new(0.0, 0.0, 1.0);
        forward.x.atan2(forward.z).to_degrees()
    }

    #[test]
    fn leveled_removes_the_tilt_about_the_camera_centre_and_keeps_the_heading() {
        let truth_cam_to_world = rotation(Vec3F64::new(0.0, 40f64.to_radians(), 0.0));
        // 15 deg of attitude error about a horizontal axis between x and z.
        let axis = Vec3F64::new(1.0, 0.0, 1.0).normalize();
        let error = rotation(axis * 15f64.to_radians());
        let estimate_cam_to_world = error * truth_cam_to_world;
        let centre = Vec3F64::new(120.0, -3.0, 85.0);
        let pose = Pose3d::new(
            estimate_cam_to_world.transpose(),
            -(estimate_cam_to_world.transpose() * centre),
        );
        // What the tilt check measures through the erroneous attitude.
        let measured_up = error * (-gravity()).normalize();
        assert!((tilt_deg(measured_up, gravity()) - 15.0).abs() < 1e-6);

        let level = leveled(&pose, measured_up, gravity());

        let level_cam_to_world = level.inverse().rotation;
        let up_after = level_cam_to_world * (truth_cam_to_world.transpose() * (-gravity()));
        let tilt = tilt_deg(up_after, gravity());
        assert!(tilt < 0.5, "{tilt}");
        assert!((level.camera_centre() - centre).length() < 1e-9);
        let heading = heading_deg(&level_cam_to_world) - heading_deg(&truth_cam_to_world);
        assert!(heading.abs() < 1.0, "{heading}");
    }
}
