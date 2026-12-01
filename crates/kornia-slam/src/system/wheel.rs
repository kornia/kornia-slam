//! Wheel odometry between keyframes: encoder samples are buffered and each
//! keyframe interval becomes one [`WheelOdomFactor`] for local VI-BA.

use std::collections::VecDeque;

use kornia_3d::pose::Pose3d;
use kornia_factors::wheel_odometry::{WheelOdomFactor, WheelOdomMeasurement};
use kornia_sensors::rig::WheelCalibration;
use kornia_sensors::wheel::{PlanarMotion, WheelError, WheelMeasurement, WheelPreintegration};

/// Longest time, seconds, an interval may go without a wheel sample: between
/// two samples, or from the newest sample to a keyframe past it.
pub(crate) const MAX_GAP_SEC: f64 = 0.5;
/// Huber threshold of a wheel factor: the 95 % chi² quantile at 6 DOF, so a
/// slipping or lifted wheel does not pull the window quadratically.
const WHEEL_HUBER_CHI2: f64 = 12.59;
/// Samples held ahead of the next keyframe; the oldest are dropped beyond it,
/// and the gap check then refuses the interval they belonged to.
const MAX_PENDING_SAMPLES: usize = 4096;
/// Factors kept for the local window; far more keyframes than any window holds.
const MAX_HELD_FACTORS: usize = 256;

/// What a keyframe did to the wheel chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WheelInterval {
    /// A factor from the previous keyframe was built.
    Factor,
    /// The samples did not cover the interval; no factor.
    Uncovered,
    /// No chain to extend: the first keyframe, or one after a break.
    Started,
}

/// The keyframe an open interval starts at.
#[derive(Debug, Clone, Copy)]
struct IntervalStart {
    keyframe_idx: usize,
    /// The integration reached the keyframe's stamp, so the interval starts
    /// exactly there.
    aligned: bool,
}

pub(crate) struct WheelOdometry {
    preintegration: WheelPreintegration,
    base_to_camera: Pose3d,
    pending: VecDeque<WheelMeasurement>,
    start: Option<IntervalStart>,
    largest_gap_sec: f64,
    factors: VecDeque<WheelOdomFactor>,
}

impl WheelOdometry {
    pub(crate) fn new(calibration: &WheelCalibration) -> Result<Self, WheelError> {
        Ok(Self {
            preintegration: WheelPreintegration::new(calibration.kinematics, calibration.noise)?,
            base_to_camera: calibration.base_to_camera,
            pending: VecDeque::new(),
            start: None,
            largest_gap_sec: 0.0,
            factors: VecDeque::new(),
        })
    }

    /// Buffers `samples` for the keyframes to come; a non-finite stamp is
    /// dropped, as it can never be placed in an interval.
    pub(crate) fn push(&mut self, samples: &[WheelMeasurement]) {
        self.pending
            .extend(samples.iter().filter(|s| s.timestamp.is_finite()));
        let excess = self.pending.len().saturating_sub(MAX_PENDING_SAMPLES);
        self.pending.drain(..excess);
    }

    /// Closes the interval at keyframe `idx`, stamped `stamp_sec`, and opens the
    /// next. A factor is built only when `previous` is the keyframe the open
    /// interval starts at: `None` breaks the chain, as it does the IMU edge.
    pub(crate) fn keyframe(
        &mut self,
        previous: Option<usize>,
        idx: usize,
        stamp_sec: f64,
    ) -> WheelInterval {
        let aligned = self.integrate_to(stamp_sec);
        let outcome = match self.start {
            Some(start) if previous == Some(start.keyframe_idx) => {
                if self.covers(start, aligned) {
                    self.hold(interval_factor(
                        start.keyframe_idx,
                        idx,
                        self.preintegration.motion(),
                        self.base_to_camera,
                    ));
                    WheelInterval::Factor
                } else {
                    WheelInterval::Uncovered
                }
            }
            _ => WheelInterval::Started,
        };
        self.restart(Some(IntervalStart {
            keyframe_idx: idx,
            aligned,
        }));
        outcome
    }

    /// The newest `count` factors, oldest first: enough for a local window of
    /// `count - 1` active keyframes, as factors chain consecutive keyframes.
    pub(crate) fn recent_factors(&self, count: usize) -> Vec<WheelOdomFactor> {
        let skip = self.factors.len().saturating_sub(count);
        self.factors.iter().skip(skip).copied().collect()
    }

    /// Forgets the factors and the open interval of a map that was dropped;
    /// the buffered samples are kept.
    pub(crate) fn reset_map(&mut self) {
        self.factors.clear();
        self.restart(None);
    }

    /// Integrates the samples up to `stamp_sec`, then the sample interval
    /// around it up to the stamp, which the next interval finishes: the
    /// factor then spans the keyframe stamps, not the samples beside them.
    /// Returns whether the integration reached the stamp.
    fn integrate_to(&mut self, stamp_sec: f64) -> bool {
        while let Some(sample) = self.pending.front().copied() {
            if sample.timestamp > stamp_sec {
                break;
            }
            self.pending.pop_front();
            let previous = self.preintegration.last().map(|s| s.timestamp);
            // A rejected sample is skipped: the next interval spans it, and the
            // gap check refuses it if that leaves too long a hole.
            if self.preintegration.integrate(&sample).is_ok()
                && let Some(previous) = previous
            {
                self.note_gap(sample.timestamp - previous);
            }
        }
        let Some(last) = self.preintegration.last().map(|s| s.timestamp) else {
            return false;
        };
        // With no sample past the stamp yet, the last rates are held to it.
        let next = self.pending.front().copied();
        self.note_gap(next.map_or(stamp_sec, |s| s.timestamp) - last);
        self.preintegration
            .integrate_until(stamp_sec, next.as_ref())
            .is_ok()
            && self.preintegration.integrated_until() == Some(stamp_sec)
    }

    fn note_gap(&mut self, gap_sec: f64) {
        self.largest_gap_sec = self.largest_gap_sec.max(gap_sec);
    }

    fn covers(&self, start: IntervalStart, end_aligned: bool) -> bool {
        start.aligned
            && end_aligned
            && self.preintegration.dt() > 0.0
            && self.largest_gap_sec <= MAX_GAP_SEC
    }

    fn hold(&mut self, factor: WheelOdomFactor) {
        if self.factors.len() == MAX_HELD_FACTORS {
            self.factors.pop_front();
        }
        self.factors.push_back(factor);
    }

    fn restart(&mut self, start: Option<IntervalStart>) {
        self.preintegration.restart();
        self.largest_gap_sec = 0.0;
        self.start = start;
    }
}

/// The factor for the base motion between keyframes `from` and `to`.
///
/// `motion`'s covariance stays in the start base's axes: the factor rotates
/// it into the residual's axes itself, so rotating it here too would swap
/// the along- and across-track uncertainty on a 90° turn.
fn interval_factor(
    from: usize,
    to: usize,
    motion: &PlanarMotion,
    base_to_camera: Pose3d,
) -> WheelOdomFactor {
    WheelOdomFactor::new(
        from,
        to,
        WheelOdomMeasurement::new(*motion),
        base_to_camera,
        base_to_camera,
        Some(WHEEL_HUBER_CHI2),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, Vec3F64};
    use kornia_sensors::wheel::DifferentialDrive;
    use std::f64::consts::FRAC_PI_2;

    fn odometry() -> WheelOdometry {
        let calibration = WheelCalibration::new(
            Pose3d::IDENTITY,
            DifferentialDrive {
                wheel_radius: 0.05,
                track_width: 0.3,
                ticks_per_revolution: 1000.0,
            },
        );
        WheelOdometry::new(&calibration).unwrap()
    }

    /// Straight driving at 100 Hz over `[from, to]`, one tick per sample.
    fn samples(from: f64, to: f64) -> Vec<WheelMeasurement> {
        let n = ((to - from) * 100.0).round() as i64;
        (0..=n)
            .map(|i| WheelMeasurement::ticks(from + i as f64 * 0.01, [i, i]))
            .collect()
    }

    #[test]
    fn the_factor_rotates_the_covariance_exactly_once() {
        let motion = PlanarMotion {
            delta: [0.0, 0.0, FRAC_PI_2],
            covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-4, 1e-2, 1e-3)),
        };
        let factor = interval_factor(0, 1, &motion, Pose3d::IDENTITY);
        let info = factor.measurement.information().unwrap();
        // Rᵀ Σ⁻¹ R with R a quarter turn: x reads Σ's y variance and y its x.
        assert!((info[(0, 0)] - 1e2).abs() < 1e-9 * 1e2, "{}", info[(0, 0)]);
        assert!((info[(1, 1)] - 1e4).abs() < 1e-9 * 1e4, "{}", info[(1, 1)]);
        assert!((info[(5, 5)] - 1e3).abs() < 1e-9 * 1e3, "{}", info[(5, 5)]);
    }

    #[test]
    fn a_factor_spans_the_keyframe_stamps_not_the_samples_around_them() {
        // 10 Hz at 1 m/s: the samples around the stamps are 1 and 9 cm off.
        let mut wheel = odometry();
        let samples: Vec<_> = (0..=10)
            .map(|i| WheelMeasurement::angular_velocity(i as f64 * 0.1, [20.0, 20.0]))
            .collect();
        wheel.push(&samples);
        wheel.keyframe(None, 0, 0.01);
        assert_eq!(wheel.keyframe(Some(0), 1, 0.59), WheelInterval::Factor);
        let dx = wheel.recent_factors(1)[0].measurement.motion.delta[0];
        assert!((dx - 0.58).abs() < 1e-9, "{dx}");
    }

    #[test]
    fn consecutive_covered_keyframes_chain_factors() {
        let mut wheel = odometry();
        wheel.push(&samples(0.0, 1.0));
        assert_eq!(wheel.keyframe(None, 0, 0.0), WheelInterval::Started);
        assert_eq!(wheel.keyframe(Some(0), 3, 0.5), WheelInterval::Factor);
        assert_eq!(wheel.keyframe(Some(3), 7, 1.0), WheelInterval::Factor);
        let factors = wheel.recent_factors(8);
        let ends: Vec<_> = factors.iter().map(|f| (f.from_idx, f.to_idx)).collect();
        assert_eq!(ends, [(0, 3), (3, 7)]);
        assert!(factors[0].measurement.motion.delta[0] > 0.0);
        assert_eq!(wheel.recent_factors(1).len(), 1);
    }

    #[test]
    fn an_uncovered_interval_builds_no_factor_and_the_next_one_does() {
        // The newest sample is 0.6 s before the keyframe.
        let mut wheel = odometry();
        wheel.push(&samples(0.0, 0.4));
        wheel.keyframe(None, 0, 0.0);
        assert_eq!(wheel.keyframe(Some(0), 1, 1.0), WheelInterval::Uncovered);
        wheel.push(&samples(1.0, 1.5));
        assert_eq!(wheel.keyframe(Some(1), 2, 1.5), WheelInterval::Uncovered);
        wheel.push(&samples(1.51, 2.0));
        assert_eq!(wheel.keyframe(Some(2), 3, 2.0), WheelInterval::Factor);

        // A 0.6 s hole between two samples inside the interval.
        let mut wheel = odometry();
        let mut gappy = samples(0.0, 0.2);
        gappy.extend(samples(0.8, 1.0).into_iter().map(|mut s| {
            if let kornia_sensors::wheel::WheelReading::Ticks(t) = &mut s.reading {
                t.iter_mut().for_each(|v| *v += 20);
            }
            s
        }));
        wheel.push(&gappy);
        wheel.keyframe(None, 0, 0.0);
        assert_eq!(wheel.keyframe(Some(0), 1, 1.0), WheelInterval::Uncovered);

        // The interval's first sample is 0.6 s before its start keyframe.
        let mut wheel = odometry();
        wheel.push(&samples(0.0, 0.0));
        wheel.keyframe(None, 0, 0.6);
        wheel.push(&samples(0.61, 1.0));
        assert_eq!(wheel.keyframe(Some(0), 1, 1.0), WheelInterval::Uncovered);
        assert!(wheel.recent_factors(8).is_empty());
    }

    #[test]
    fn a_keyframe_off_the_chain_builds_no_factor() {
        let mut wheel = odometry();
        wheel.push(&samples(0.0, 1.0));
        wheel.keyframe(None, 0, 0.0);
        assert_eq!(wheel.keyframe(Some(5), 6, 0.5), WheelInterval::Started);
        assert_eq!(wheel.keyframe(None, 7, 0.7), WheelInterval::Started);
        assert!(wheel.recent_factors(8).is_empty());
    }

    #[test]
    fn reset_map_drops_the_factors_and_the_open_interval() {
        let mut wheel = odometry();
        wheel.push(&samples(0.0, 1.0));
        wheel.keyframe(None, 0, 0.0);
        wheel.keyframe(Some(0), 1, 0.5);
        wheel.reset_map();
        assert!(wheel.recent_factors(8).is_empty());
        assert_eq!(wheel.keyframe(Some(1), 2, 1.0), WheelInterval::Started);
    }
}
