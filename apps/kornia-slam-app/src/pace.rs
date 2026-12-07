//! `--pace-timestamps`: frames handed to the system no earlier than their
//! source time after the first frame's, as a live sensor would deliver them.

use std::time::{Duration, Instant};

/// Holds each frame until as much wall time has passed since the first frame
/// as source time, and refuses a frame that is already too late.
#[derive(Default)]
pub struct TimestampPacer {
    /// The first frame's timestamp (s) and wall time.
    start: Option<(f64, Instant)>,
    /// The previous frame's timestamp (s), for the frame period.
    previous_sec: Option<f64>,
}

impl TimestampPacer {
    /// How long to wait at `now` before processing the frame at `timestamp_sec`.
    pub fn delay(&mut self, timestamp_sec: f64, now: Instant) -> Duration {
        let (first_sec, first_wall) = *self.start.get_or_insert((timestamp_sec, now));
        let due = Duration::try_from_secs_f64(timestamp_sec - first_sec).unwrap_or(Duration::ZERO);
        due.saturating_sub(now.duration_since(first_wall))
    }

    /// Whether the frame at `timestamp_sec` is processed at `now`: not when
    /// it is more than one frame period behind its arrival, as a live
    /// pipeline drops a frame it cannot keep up with. A frame without a
    /// positive period (the first, or a repeated or backwards stamp) is
    /// processed, so the repeated-stamp check sees it.
    pub fn admit(&mut self, timestamp_sec: f64, now: Instant) -> bool {
        let period = self
            .previous_sec
            .replace(timestamp_sec)
            .and_then(|previous| Duration::try_from_secs_f64(timestamp_sec - previous).ok())
            .filter(|period| !period.is_zero());
        period.is_none_or(|period| self.lateness(timestamp_sec, now) <= period)
    }

    /// How far `now` lies behind the arrival time of the frame at
    /// `timestamp_sec`; zero before the first frame or when early.
    pub fn lateness(&self, timestamp_sec: f64, now: Instant) -> Duration {
        let Some((first_sec, first_wall)) = self.start else {
            return Duration::ZERO;
        };
        let due = Duration::try_from_secs_f64(timestamp_sec - first_sec).unwrap_or(Duration::ZERO);
        now.duration_since(first_wall).saturating_sub(due)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, sec: f64) -> Instant {
        start + Duration::from_secs_f64(sec)
    }

    /// A repeated or backwards stamp has no period: it is admitted, so the
    /// repeated-stamp check counts it rather than the late-frame count.
    #[test]
    fn a_frame_without_a_positive_period_is_admitted() {
        let start = Instant::now();
        let mut pacer = TimestampPacer::default();
        pacer.delay(0.0, start);
        assert!(pacer.admit(0.0, start));
        assert!(pacer.admit(0.05, at(start, 0.06)));
        assert!(pacer.admit(0.05, at(start, 0.30)));
        assert!(pacer.admit(0.04, at(start, 0.30)));
    }

    #[test]
    fn a_frame_waits_for_its_source_time() {
        let start = Instant::now();
        let mut pacer = TimestampPacer::default();
        assert_eq!(pacer.delay(10.0, start), Duration::ZERO);
        let wait = pacer.delay(10.05, at(start, 0.01));
        assert!((wait.as_secs_f64() - 0.04).abs() < 1e-9, "{wait:?}");
        assert_eq!(pacer.delay(10.1, at(start, 0.2)), Duration::ZERO);
    }

    /// At 20 Hz, a frame two periods behind its arrival is refused; one
    /// less than a period behind, and the first frame, are processed.
    #[test]
    fn a_frame_more_than_a_period_late_is_refused() {
        let start = Instant::now();
        let mut pacer = TimestampPacer::default();
        pacer.delay(0.0, start);
        assert!(pacer.admit(0.0, start));
        assert!(pacer.admit(0.05, at(start, 0.09)));
        assert!(!pacer.admit(0.10, at(start, 0.20)));
        assert!(pacer.admit(0.15, at(start, 0.19)));
    }
}
