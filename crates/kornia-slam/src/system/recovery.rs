//! Recovery after a give-up: what of the inertial state survives it, where the
//! next map starts, and how the IMU bridges the gap.

use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_sensors::imu::ImuNoise;

use crate::pose_conversion::rigid;

/// What survives a give-up of a metric, inertially initialized map.
///
/// Gravity, the biases and the metric scale belong to the device and the
/// world frame, not to the landmarks that were lost, so the next map can
/// start in the same world without a new inertial initialization. The
/// defaults are the behaviour before these settings existed: every give-up
/// starts cold.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct RecoveryConfig {
    /// Keep the inertial state across a give-up when the capture is metric
    /// (stereo or a rig), the map is inertially initialized and an accepted
    /// VIBA2 refined it (ORB-SLAM3 `Tracking.cc:2149` resets before it);
    /// otherwise the next map starts from scratch.
    pub keep_inertial: bool,
    /// Relocalize once lost (after a give-up) even with the IMU kept, against
    /// any older segment of the map whatever the jump. Tried only on the
    /// frames of a kept re-seed, up to 5 candidate solves each. Needs loop
    /// closing's vocabulary and `keep_inertial`.
    pub relocalize_when_lost: bool,
    /// Fewest stereo points that start a map while the inertial state is
    /// kept; at least 1.
    pub min_seed_points: usize,
    /// Fewest stereo points that seed a map from a cold start; at least 1.
    pub min_cold_start_points: usize,
    /// Where a re-seed that keeps the inertial state starts.
    pub seed: SeedPlacement,
    /// With `N > 0`, a re-seeded segment tracks and grows only against its
    /// own keyframes until it holds `N` of them (ORB-SLAM3 starts a new
    /// Atlas map when lost). `0` is off; otherwise in `[2, 100]` (the seed
    /// is the first of the `N`), and needs `keep_inertial`.
    pub own_window_keyframes: usize,
    /// Fastest average speed, m/s, a coast may imply and still be trusted,
    /// over the gap and over the runaway window: a platform speed (a walker
    /// does not hold 4 m/s; a car or a fast drone does).
    pub max_coast_speed_mps: f64,
    /// The bias error a bridge edge adds over the gap.
    pub bridge_bias: BridgeBias,
}

/// What the give-ups of `tracking_loss.reseed` did; zero without a give-up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReseedCounters {
    /// Give-ups that kept the inertial state, and that started cold.
    pub reseeds_kept: u64,
    pub reseeds_cold: u64,
    /// Give-ups that would have kept it but came before VIBA2.
    pub reseeds_refused_before_viba2: u64,
    /// Kept re-seeds held at the last tracked position: at the give-up, or
    /// later for a runaway or starved coast.
    pub reseeds_held: u64,
    /// Kept seeds levelled to the measured gravity.
    pub reseed_tilt_relevels: u64,
    /// Kept seeds whose bias was zeroed for leaving the envelope.
    pub reseeds_bias_reset: u64,
    /// Frames of a re-seed skipped while its map waits for stereo points.
    pub reseed_stall_frames: u64,
    /// Re-seeded maps joined to the old one by an IMU bridge, and bridges refused.
    pub reseed_bridges: u64,
    pub reseed_bridges_rejected: u64,
    /// Own windows opened by a re-seed, and closed full.
    pub own_windows_opened: u64,
    pub own_windows_filled: u64,
}

/// Relocalization tries and what came of them; zero without a vocabulary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RelocalizationCounters {
    /// Frames a relocalization was tried on.
    pub relocalization_attempts: u64,
    /// Place-recognition candidates those frames were solved against.
    pub relocalization_candidates: u64,
    /// Solved poses refused for jumping too far.
    pub relocalization_refused_jump: u64,
    /// Relocalized poses adopted.
    pub relocalizations_adopted: u64,
}

/// A re-seeded segment's own window: its first keyframe and how many
/// keyframes it holds, counted at insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OwnWindow {
    pub start_kf: usize,
    pub keyframes: usize,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            keep_inertial: false,
            relocalize_when_lost: false,
            min_seed_points: crate::initialization::bootstrap::MIN_STEREO_POINTS,
            min_cold_start_points: crate::initialization::bootstrap::MIN_STEREO_POINTS,
            seed: SeedPlacement::CoastedIfPlausible,
            own_window_keyframes: 0,
            max_coast_speed_mps: 4.0,
            bridge_bias: BridgeBias::Fixed,
        }
    }
}

/// One-sigma bias error a bridge is integrated at.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BridgeBias {
    /// 0.2 m/s^2 and 0.08 rad/s, EuRoC's ground-truth bias bounds: the error
    /// of the kept estimate, not drift over the gap.
    #[default]
    Fixed,
    /// The rig's bias random walk over the gap, `bias_noise * sqrt(gap)`:
    /// drift alone, about 21x (accel) and 1300x (gyro) tighter than `Fixed`
    /// for the EuRoC IMU at 10 s. Not scored on datasets.
    ImuRandomWalk,
}

impl BridgeBias {
    /// `(accel m/s^2, gyro rad/s)` bias sigmas over `gap_sec`.
    pub(crate) fn sigmas(self, noise: &ImuNoise, gap_sec: f64) -> (f64, f64) {
        match self {
            Self::Fixed => (BRIDGE_ACCEL_BIAS_SIGMA, BRIDGE_GYRO_BIAS_SIGMA),
            Self::ImuRandomWalk => {
                let root = gap_sec.max(0.0).sqrt();
                (noise.accel_bias_noise * root, noise.gyro_bias_noise * root)
            }
        }
    }
}

/// Where a re-seed with the inertial state kept places the next map.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SeedPlacement {
    /// At the coasted pose with its velocity and an IMU bridge when the coast
    /// is plausible, else held at the last tracked position.
    #[default]
    CoastedIfPlausible,
    /// Always held: the gyro's attitude at the last tracked position, at
    /// rest, with no bridge.
    Held,
}

/// Factor on the covariance of the IMU edge that bridges a give-up: the
/// coast it spans had no visual support.
pub(crate) const BRIDGE_COVARIANCE_SCALE: f64 = 100.0;
/// One-sigma error, m/s, of the anchor keyframe's velocity a bridge starts
/// from: a VI-BA velocity on a tracked map, which the preintegrated covariance
/// does not hold.
pub(crate) const BRIDGE_VELOCITY_SIGMA_MPS: f64 = 0.1;
/// One-sigma error, m/s^2, of the accelerometer bias a bridge is integrated
/// at: EuRoC ground-truth biases stay under 0.2, so a kept estimate is at
/// least that close.
pub(crate) const BRIDGE_ACCEL_BIAS_SIGMA: f64 = 0.2;
/// One-sigma error, rad/s, of the gyroscope bias a bridge is integrated at,
/// by the same rule: EuRoC ground-truth gyro biases stay under 0.08.
pub(crate) const BRIDGE_GYRO_BIAS_SIGMA: f64 = 0.08;
/// Longest gap, seconds, a bridge edge spans; within the IMU buffer, or the
/// edge would be integrated from a truncated one.
pub(crate) const MAX_BRIDGE_SEC: f64 = 10.0;
const _: () = assert!(MAX_BRIDGE_SEC <= crate::inertial::MAX_BUFFERED_SEC);

/// A segment of the map: the keyframes from one seed on, a cold start or a
/// re-seed after a give-up.
pub(crate) type SegmentId = u32;

/// The segments of the map: a new one begins at each seed, and an older one
/// resumes after a lost relocalization into it (a light Atlas: one map, one
/// world, the keyframes tagged by the segment they were built in).
#[derive(Debug, Clone, Default)]
pub(crate) struct Segments {
    /// Ascending first keyframes, each with the segment the keyframes from it
    /// on belong to. One entry per seed or rejoin, 8 bytes each, never sized
    /// by input.
    starts: Vec<(usize, SegmentId)>,
    /// Segments begun so far.
    begun: SegmentId,
}

impl Segments {
    pub(crate) fn begin(&mut self, first_kf_idx: usize) {
        self.starts.push((first_kf_idx, self.begun));
        self.begun = self.begun.saturating_add(1);
    }

    /// Keyframes from `first_kf_idx` on belong to `segment` again.
    pub(crate) fn resume(&mut self, first_kf_idx: usize, segment: SegmentId) {
        self.starts.push((first_kf_idx, segment));
    }

    /// The segment keyframe `kf_idx` belongs to.
    pub(crate) fn of(&self, kf_idx: usize) -> SegmentId {
        let after = self.starts.partition_point(|&(start, _)| start <= kf_idx);
        after.checked_sub(1).map_or(0, |i| self.starts[i].1)
    }

    /// The newest segment: the one being tracked, or the one just given up.
    pub(crate) fn latest(&self) -> SegmentId {
        self.starts.last().map_or(0, |&(_, segment)| segment)
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }
}

/// Whether a relocalization against keyframe `kf_idx`, `jump_m` away from the
/// motion model, is adopted. Within the latest segment the pose must stay
/// near the prediction, or a drifted part of the map would teleport the
/// trajectory. Once lost, an older segment is another map to merge into
/// (ORB-SLAM3's Atlas): its drift against the coast is unknown, so any jump is.
pub(crate) fn relocalization_adopted(
    segments: &Segments,
    kf_idx: usize,
    jump_m: f64,
    max_jump_m: f64,
    lost: bool,
) -> bool {
    jump_m <= max_jump_m || (lost && segments.of(kf_idx) != segments.latest())
}

/// The keyframe a bridge edge starts from: the last one before a give-up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BridgeAnchor {
    pub kf_idx: usize,
    pub timestamp_sec: f64,
}

/// Whether moving the camera centre from `before` to `after` in `gap_sec`
/// stays under `max_speed_mps` on average. A non-finite pose never does.
pub(crate) fn coast_is_plausible(
    before: &Pose3d,
    after: &Pose3d,
    gap_sec: f64,
    max_speed_mps: f64,
) -> bool {
    let travelled = (after.camera_centre() - before.camera_centre()).length();
    if !travelled.is_finite() {
        return false;
    }
    gap_sec <= 0.0 || travelled / gap_sec <= max_speed_mps
}

/// `noise` with every density scaled so the preintegrated covariance, and the
/// bias walk, grow by `covariance_scale`. Kept in the edge's calibration, the
/// inflation survives re-preintegration.
pub(crate) fn inflated_noise(noise: ImuNoise, covariance_scale: f64) -> ImuNoise {
    let k = covariance_scale.max(1.0).sqrt();
    ImuNoise {
        gyro_noise: noise.gyro_noise * k,
        accel_noise: noise.accel_noise * k,
        gyro_bias_noise: noise.gyro_bias_noise * k,
        accel_bias_noise: noise.accel_bias_noise * k,
    }
}

/// The attitude of `attitude` at the camera centre of `position`: a held
/// re-seed keeps the gyro's attitude but not the coast's translation.
pub(crate) fn held_at(attitude: &Pose3d, position: &Pose3d) -> Pose3d {
    let rotation = attitude.rotation;
    rigid(Pose3d::new(
        rotation,
        -(rotation * position.camera_centre()),
    ))
}

/// The world velocity after the camera's world-to-camera pose jumps from
/// `before` to `after`, with the camera-frame velocity kept:
/// `R_after v_after = R_before v_before`, as the loop closer rotates it.
pub(crate) fn velocity_across_jump(
    before: &Pose3d,
    after: &Pose3d,
    velocity_world: Vec3F64,
) -> Vec3F64 {
    after.rotation.transpose() * before.rotation * velocity_world
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inertial::divergence::tests::rotation;
    use kornia_sensors::imu::{ImuBias, ImuMeasurement, PreintegratedImu};

    /// World-to-camera pose of a camera centred at `(x, 0, 0)`.
    fn centred_at(x: f64) -> Pose3d {
        let mut pose = Pose3d::IDENTITY;
        pose.translation = Vec3F64::new(-x, 0.0, 0.0);
        pose
    }

    /// `scaled == scale * base`, to rounding relative to the largest entry.
    pub(crate) fn assert_scaled(base: &[f64], scaled: &[f64], scale: f64) {
        let largest = base.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (a, b) in base.iter().zip(scaled) {
            assert!((b - scale * a).abs() <= 1e-9 * scale * largest, "{a} {b}");
        }
    }

    #[test]
    fn a_coast_faster_than_the_limit_or_non_finite_is_implausible() {
        let before = centred_at(0.0);
        assert!(coast_is_plausible(&before, &centred_at(3.9), 1.0, 4.0));
        assert!(!coast_is_plausible(&before, &centred_at(4.1), 1.0, 4.0));
        assert!(coast_is_plausible(&before, &centred_at(100.0), 0.0, 4.0));
        assert!(!coast_is_plausible(
            &before,
            &centred_at(f64::NAN),
            1.0,
            4.0
        ));
    }

    #[test]
    fn a_held_pose_takes_one_attitude_and_the_other_position() {
        let attitude = Pose3d::new(
            rotation(Vec3F64::new(0.1, 0.4, -0.2)),
            Vec3F64::new(5.0, 6.0, 7.0),
        );
        let position = centred_at(3.0);
        let held = held_at(&attitude, &position);
        assert_eq!(held.rotation, rigid(attitude).rotation);
        assert!((held.camera_centre() - Vec3F64::new(3.0, 0.0, 0.0)).length() < 1e-12);
    }

    #[test]
    fn keyframes_belong_to_the_segment_they_were_seeded_in() {
        let mut segments = Segments::default();
        segments.begin(0);
        segments.begin(131);
        segments.begin(6866);
        assert_eq!(
            [0, 130, 131, 6000, 6866, 9000].map(|kf| segments.of(kf)),
            [0, 0, 1, 1, 2, 2]
        );
        assert_eq!(segments.latest(), 2);
    }

    /// After a give-up, a relocalization into segment 0 makes the keyframes
    /// from the next keyframe on segment 0's, not the given-up one's.
    #[test]
    fn keyframes_after_a_lost_relocalization_join_the_older_segment() {
        let mut segments = Segments::default();
        segments.begin(0);
        segments.begin(131);
        segments.resume(140, 0);
        assert_eq!(
            [130, 131, 139, 140, 200].map(|kf| segments.of(kf)),
            [0, 1, 1, 0, 0]
        );
        assert_eq!(segments.latest(), 0);
        segments.begin(300);
        assert_eq!(
            (segments.of(300), segments.latest()),
            (2, 2),
            "a new seed is new"
        );
    }

    #[test]
    fn a_lost_camera_adopts_any_jump_into_an_older_segment_only() {
        let mut segments = Segments::default();
        segments.begin(0);
        segments.begin(131);
        let adopted = |kf, jump, lost| relocalization_adopted(&segments, kf, jump, 0.5, lost);
        assert!(adopted(200, 0.4, false) && adopted(50, 0.4, false));
        assert!(!adopted(50, 30.0, false), "tracking or recently lost");
        assert!(!adopted(200, 30.0, true), "the segment just lost");
        assert!(adopted(50, 30.0, true), "an older segment, once lost");
    }

    #[test]
    fn inflated_noise_scales_the_preintegrated_covariance() {
        let noise = ImuNoise {
            gyro_noise: 1e-3,
            accel_noise: 1e-2,
            gyro_bias_noise: 1e-5,
            accel_bias_noise: 1e-4,
        };
        let samples: Vec<ImuMeasurement> = (0..=100)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * 0.01,
                gyro: Vec3F64::new(0.1, -0.2, 0.05),
                accel: Vec3F64::new(0.3, 0.1, 9.81),
            })
            .collect();
        let integrate = |noise| {
            PreintegratedImu::from_measurements(ImuBias::default(), noise, &samples, 0.0, 1.0)
        };
        let base = integrate(noise);
        let inflated = integrate(inflated_noise(noise, 100.0));
        assert_scaled(
            base.covariance.as_slice(),
            inflated.covariance.as_slice(),
            100.0,
        );
        assert_scaled(
            base.bias_covariance.as_slice(),
            inflated.bias_covariance.as_slice(),
            100.0,
        );
        assert_eq!(inflated.delta_position, base.delta_position);
    }
}
