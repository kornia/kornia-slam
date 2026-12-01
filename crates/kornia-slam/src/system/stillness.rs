//! The still-device detector behind `keyframes.stillness`.
//!
//! A frame is still when no voter says moving and one voter vouches for
//! rest: the image (pixel-noise displacement against the last keyframe), or
//! a quiet IMU when no image vote exists, once the inertial state is
//! initialized and only inside a run the image vouched for: constancy cannot
//! tell rest from constant velocity, so it only carries rest the image
//! observed forward. Opening
//! is hard and closing easy: a false close costs one keyframe, a false
//! "still" costs accuracy. While still, `Gate` withholds the bound asks up
//! to a heartbeat (ORB-SLAM3 `LocalMapping.cc:1022-1024`: 3 s once the
//! inertial schedule settled, 0.5 s before), so each heartbeat keyframe keeps
//! an ordinary IMU edge.

use kornia_sensors::imu::ImuCalib;

use super::SlamSystem;
use super::counters::StillnessCounters;
use crate::frame::Frame;
use crate::inertial::still::{GyroView, ImuVote, StillRun};
use crate::tracking::KeyframeAsks;
use crate::tracking::parallax::{
    MIN_STILL_PAIRS, NoiseDisplacement, median_normalized_displacement,
};

pub(crate) const HEARTBEAT_SETTLED_SEC: f64 = 3.0;
pub(crate) const HEARTBEAT_UNSETTLED_SEC: f64 = 0.5;

/// A voter that vouched for rest or closed a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Voter {
    Image,
    Imu,
}

impl Voter {
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Imu => "imu",
        }
    }
}

/// Whether a frame is still, and which voter vouched for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Verdict {
    pub(crate) voucher: Option<Voter>,
}

impl Verdict {
    pub(crate) fn still(self) -> bool {
        self.voucher.is_some()
    }
}

/// What a still frame's keyframe ask came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AskOutcome {
    Withheld,
    Heartbeat,
    Quality,
    LostWithheld,
}

impl AskOutcome {
    fn name(self) -> &'static str {
        match self {
            Self::Withheld => "withheld",
            Self::Heartbeat => "heartbeat",
            Self::Quality => "quality",
            Self::LostWithheld => "lost_withheld",
        }
    }
}

/// What [`StillnessState::sync`] did with the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunStart {
    Unchanged,
    Started,
    /// The keyframe was inserted on a frame judged still: the run goes on.
    Carried,
}

/// The run since the last keyframe and the detector's tallies.
#[derive(Debug, Clone, Default)]
pub(crate) struct StillnessState {
    run: Option<StillRun>,
    run_start_sec: f64,
    /// The image said moving: the run stays closed until the next keyframe.
    closed_by: Option<Voter>,
    /// The image vouched for rest in this run, here or before a carry: the
    /// IMU vouches only from then on.
    image_vouched: bool,
    run_counted: bool,
    /// The verdict of the frame judged last, so every caller on a frame gets the same one.
    judged: Option<(usize, Verdict)>,
    /// The stamp of the frame judged last, when it was still.
    last_still_sec: Option<f64>,
    ask_counted: Option<usize>,
    pub(crate) counters: StillnessCounters,
}

impl StillnessState {
    /// Follows the last keyframe: carries the open run when the keyframe was
    /// inserted on a frame judged still, restarts it otherwise; no run
    /// without a keyframe.
    fn sync(&mut self, last_keyframe: Option<(usize, f64)>) -> RunStart {
        let current = self.run.as_ref().map(|r| (r.kf_idx, self.run_start_sec));
        if current == last_keyframe {
            return RunStart::Unchanged;
        }
        self.run_start_sec = last_keyframe.map_or(0.0, |(_, t)| t);
        self.run_counted = false;
        if let Some((idx, t)) = last_keyframe
            && self.last_still_sec == Some(t)
            && self.closed_by.is_none()
            && let Some(run) = self.run.as_mut().filter(|r| r.is_open())
        {
            run.carry_to(idx, t);
            self.counters.runs_carried += 1;
            return RunStart::Carried;
        }
        self.run = last_keyframe.map(|(idx, t)| StillRun::new(idx, t));
        self.closed_by = None;
        self.image_vouched = false;
        if self.run.is_some() {
            RunStart::Started
        } else {
            RunStart::Unchanged
        }
    }

    /// The judged end of a run still open: the samples after it must stay
    /// buffered, or a carried run would close on a hole.
    pub(super) fn unjudged_from(&self) -> Option<f64> {
        self.run
            .as_ref()
            .filter(|r| r.is_open() && self.closed_by.is_none())
            .map(StillRun::end_sec)
    }

    /// Where the next IMU chunk starts, once one is due at `newest_sec`; none
    /// for a run the image closed, which no chunk can reopen.
    fn imu_chunk_from(&self, newest_sec: f64) -> Option<f64> {
        let run = self
            .run
            .as_ref()
            .filter(|r| r.is_open() && self.closed_by.is_none())?;
        (newest_sec >= run.end_sec() + crate::inertial::still::RUN_CHUNK_SEC).then(|| run.end_sec())
    }

    /// Judges a chunk; the closing line when it closed the run.
    fn advance_imu(
        &mut self,
        samples: &[kornia_sensors::imu::ImuMeasurement],
        calib: &ImuCalib,
        view: Option<GyroView>,
    ) -> Option<String> {
        let run = self.run.as_mut()?;
        let was_open = run.is_open();
        run.advance(samples, calib, view);
        let ImuVote::Moving(closer) = run.vote() else {
            return None;
        };
        if !was_open || self.closed_by.is_some() {
            return None;
        }
        self.counters.runs_closed_imu += 1;
        let (stat, threshold) = run.closing().unwrap_or((f64::NAN, f64::NAN));
        let ref_age = run.end_sec() - run.reference_sec().unwrap_or(f64::NAN);
        Some(format!(
            "[still] run kf={} closed by={} at={:.3} stat={stat:.4} threshold={threshold:.4} \
             ref_age={ref_age:.1}",
            run.kf_idx,
            closer.name(),
            run.end_sec()
        ))
    }

    /// The verdict on `frame_idx` at `t`, judged once per frame; `image` is
    /// the frame's image vote, if it has one. The IMU votes only once
    /// `imu_initialized`.
    fn judge(
        &mut self,
        frame_idx: usize,
        t: f64,
        image: Option<NoiseDisplacement>,
        imu_initialized: bool,
    ) -> (Verdict, bool) {
        if let Some((idx, verdict)) = self.judged
            && idx == frame_idx
        {
            return (verdict, false);
        }
        let verdict = match self.vote(t, image, imu_initialized) {
            Ok(voucher) => Verdict { voucher },
            Err(voter) => {
                self.close(voter);
                Verdict::default()
            }
        };
        self.image_vouched |= verdict.voucher == Some(Voter::Image);
        self.count(verdict);
        self.judged = Some((frame_idx, verdict));
        self.last_still_sec = verdict.still().then_some(t);
        (verdict, true)
    }

    /// The vouching voter (`None`: nobody vouched), or the voter that says moving.
    fn vote(
        &self,
        t: f64,
        image: Option<NoiseDisplacement>,
        imu_initialized: bool,
    ) -> Result<Option<Voter>, Voter> {
        let Some(run) = self.run.as_ref() else {
            return Ok(None);
        };
        if self.closed_by.is_some() || !run.is_open() {
            return Ok(None);
        }
        let image = image.map(|d| d.is_still());
        if image == Some(false) {
            return Err(Voter::Image);
        }
        Ok(if image == Some(true) {
            Some(Voter::Image)
        } else if self.image_vouched && imu_initialized && run.quiet_at(t) {
            Some(Voter::Imu)
        } else {
            None
        })
    }

    fn close(&mut self, voter: Voter) {
        self.closed_by = Some(voter);
        match voter {
            Voter::Image => self.counters.runs_closed_image += 1,
            Voter::Imu => self.counters.runs_closed_imu += 1,
        }
    }

    fn count(&mut self, verdict: Verdict) {
        let Some(voucher) = verdict.voucher else {
            return;
        };
        let c = &mut self.counters;
        c.still_frames += 1;
        match voucher {
            Voter::Image => c.vouched_image += 1,
            Voter::Imu => c.vouched_imu += 1,
        }
        if !self.run_counted {
            self.run_counted = true;
            c.still_runs += 1;
        }
    }

    /// Counts a still frame's ask outcome, once per frame.
    fn note_ask(&mut self, frame_idx: usize, outcome: AskOutcome) -> bool {
        if self.ask_counted == Some(frame_idx) {
            return false;
        }
        self.ask_counted = Some(frame_idx);
        let c = &mut self.counters;
        match outcome {
            AskOutcome::Withheld => c.keyframe_asks_withheld += 1,
            AskOutcome::Heartbeat => c.heartbeat_keyframes += 1,
            AskOutcome::Quality => c.still_quality_keyframes += 1,
            AskOutcome::LostWithheld => c.lost_keyframes_withheld += 1,
        }
        true
    }
}

/// The gyro view check's bound: the image bound at the fewest pairs, in
/// radians at focal length `fx` (pixel sigma 1).
fn gyro_view_max_rad(fx: f64) -> f64 {
    (2.0 * NoiseDisplacement::bound(MIN_STILL_PAIRS)).sqrt() / fx
}

impl SlamSystem {
    /// Keeps the run on the last keyframe and judges the IMU samples that
    /// arrived; once per frame stamped `timestamp_sec`, before the keyframe
    /// decision.
    pub(super) fn advance_stillness(&mut self, timestamp_sec: f64) {
        if !self.keyframe_policy.stillness.observes() {
            return;
        }
        let last = self
            .state
            .last_keyframe_idx
            .zip(self.inertial.last_keyframe_timestamp_sec);
        let start = self.stillness.sync(last);
        if let Some((idx, t)) = last {
            match start {
                RunStart::Started => debug_line!(self, "[still] run kf={idx} t={t:.3} started"),
                RunStart::Carried => {
                    let ref_t = self
                        .stillness
                        .run
                        .as_ref()
                        .and_then(StillRun::reference_sec)
                        .unwrap_or(f64::NAN);
                    debug_line!(
                        self,
                        "[still] run kf={idx} t={t:.3} carried ref_t={ref_t:.3}"
                    );
                }
                RunStart::Unchanged => {}
            }
        }
        let Some(imu) = self.rig.imu.as_ref().map(|imu| imu.noise) else {
            return;
        };
        // Samples past the frame stay for later frames: the decision on this
        // one must not see motion that came after it.
        let Some(from) = self
            .inertial
            .newest_sample_sec()
            .and_then(|newest| self.stillness.imu_chunk_from(newest.min(timestamp_sec)))
        else {
            return;
        };
        let mut samples = self.inertial.samples_from(from);
        samples.truncate(samples.partition_point(|m| m.timestamp <= timestamp_sec));
        let view = self.state.imu_initialized.then(|| GyroView {
            bias: self.inertial.bias.gyro,
            max_rad: gyro_view_max_rad(self.camera.fx),
        });
        if let Some(line) = self.stillness.advance_imu(&samples, &imu, view) {
            self.dbg(line);
        }
    }

    /// The image vote of `frame` against the run's keyframe; `None` without
    /// taking the map lock when the detector is off. `matches` are
    /// `(map point, feature of frame)`.
    pub(super) fn image_still_vote(
        &self,
        frame: &Frame,
        matches: &[(usize, usize)],
    ) -> Option<NoiseDisplacement> {
        if !self.keyframe_policy.stillness.observes() {
            return None;
        }
        let last = self.state.last_keyframe_idx?;
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        median_normalized_displacement(&map, last, frame, matches, &self.camera)
    }

    fn still_verdict(
        &mut self,
        frame_idx: usize,
        timestamp_sec: f64,
        image: Option<NoiseDisplacement>,
    ) -> Verdict {
        let (verdict, first) =
            self.stillness
                .judge(frame_idx, timestamp_sec, image, self.state.imu_initialized);
        if first && self.debug {
            let (q, pairs) = image.map_or((f64::NAN, 0), |d| (d.median, d.pairs));
            let bound = if pairs > 0 {
                NoiseDisplacement::bound(pairs)
            } else {
                f64::NAN
            };
            let imu = self
                .stillness
                .run
                .as_ref()
                .map_or("none".to_string(), |r| format!("{:?}", r.vote()));
            debug_line!(
                self,
                "[still] frame={frame_idx} t={timestamp_sec:.3} still={} by={} q={q:.3} \
                 pairs={pairs} bound={bound:.3} imu={imu}",
                u8::from(verdict.still()),
                verdict.voucher.map_or("-", Voter::name),
            );
        }
        verdict
    }

    /// Whether a bound ask is let through: 3 s after the last keyframe once
    /// the inertial schedule settled, 0.5 s before; never without an IMU,
    /// whose edge is the only thing the heartbeat bounds.
    fn heartbeat_due(&self, timestamp_sec: f64) -> bool {
        if self.rig.imu.is_none() {
            return false;
        }
        let settled = self.state.imu_initialized
            && !self.inertial.schedule.refinements_pending(timestamp_sec);
        let interval = if settled {
            HEARTBEAT_SETTLED_SEC
        } else {
            HEARTBEAT_UNSETTLED_SEC
        };
        self.inertial
            .last_keyframe_timestamp_sec
            .is_some_and(|t| timestamp_sec - t >= interval)
    }

    /// The keyframe decision on tracked frame `frame_idx` once the detector
    /// runs: under `Gate` a still frame's bound-only ask waits for the
    /// heartbeat. `image` is the frame's image vote, if it has one.
    pub(super) fn still_gated_decision(
        &mut self,
        asks: KeyframeAsks,
        frame_idx: usize,
        image: Option<NoiseDisplacement>,
        timestamp_sec: f64,
    ) -> bool {
        let verdict = self.still_verdict(frame_idx, timestamp_sec, image);
        if !verdict.still() || !asks.any() {
            return asks.any();
        }
        let outcome = if asks.quality {
            AskOutcome::Quality
        } else if !self.keyframe_policy.stillness.gates() {
            return true;
        } else if self.heartbeat_due(timestamp_sec) {
            AskOutcome::Heartbeat
        } else {
            AskOutcome::Withheld
        };
        self.note_still_ask(frame_idx, outcome);
        outcome != AskOutcome::Withheld
    }

    /// Whether a due lost-interval keyframe is withheld: a still frame under
    /// `Gate`, before the heartbeat. Judges the frame whenever the detector runs.
    pub(super) fn withhold_lost_keyframe(
        &mut self,
        frame_idx: usize,
        timestamp_sec: f64,
        due: bool,
    ) -> bool {
        if !self.keyframe_policy.stillness.observes() {
            return false;
        }
        let verdict = self.still_verdict(frame_idx, timestamp_sec, None);
        let withhold = due
            && verdict.still()
            && self.keyframe_policy.stillness.gates()
            && !self.heartbeat_due(timestamp_sec);
        if withhold {
            self.note_still_ask(frame_idx, AskOutcome::LostWithheld);
        }
        withhold
    }

    fn note_still_ask(&mut self, frame_idx: usize, outcome: AskOutcome) {
        if self.stillness.note_ask(frame_idx, outcome) {
            debug_line!(self, "[still] frame={frame_idx} ask={}", outcome.name());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn still_image() -> Option<NoiseDisplacement> {
        Some(NoiseDisplacement {
            median: 0.5,
            pairs: 100,
        })
    }

    fn moved_image() -> Option<NoiseDisplacement> {
        Some(NoiseDisplacement {
            median: 9.0,
            pairs: 100,
        })
    }

    fn state_on_keyframe() -> StillnessState {
        let mut state = StillnessState::default();
        assert_eq!(state.sync(Some((4, 1.0))), RunStart::Started);
        assert_eq!(state.sync(Some((4, 1.0))), RunStart::Unchanged);
        state
    }

    #[test]
    fn a_keyframe_on_a_still_frame_carries_the_run() {
        let mut state = state_on_keyframe();
        assert!(state.judge(5, 1.05, still_image(), true).0.still());
        assert_eq!(state.sync(Some((5, 1.05))), RunStart::Carried);
        assert_eq!(state.run.as_ref().map(|r| r.kf_idx), Some(5));
        assert_eq!(state.counters.runs_carried, 1);
        assert_eq!(state.unjudged_from(), Some(1.0), "the judged end stays");
        assert!(state.judge(6, 1.1, still_image(), true).0.still());
        assert_eq!(state.counters.still_runs, 2, "a carried run counts again");
    }

    #[test]
    fn a_keyframe_on_a_frame_not_still_restarts_the_run() {
        let mut state = state_on_keyframe();
        assert!(!state.judge(5, 1.05, None, true).0.still());
        assert_eq!(state.sync(Some((5, 1.05))), RunStart::Started);
        assert_eq!(state.unjudged_from(), Some(1.05));
        assert_eq!(state.counters.runs_carried, 0);
    }

    #[test]
    fn a_keyframe_stamped_off_the_still_frame_restarts_the_run() {
        let mut state = state_on_keyframe();
        assert!(state.judge(5, 1.05, still_image(), true).0.still());
        assert_eq!(state.sync(Some((6, 1.1))), RunStart::Started);
        assert_eq!(state.counters.runs_carried, 0);
    }

    #[test]
    fn a_closed_run_restarts_at_the_next_keyframe() {
        let mut state = state_on_keyframe();
        assert!(state.judge(5, 1.05, still_image(), true).0.still());
        state.close(Voter::Image);
        assert_eq!(state.unjudged_from(), None);
        assert_eq!(state.sync(Some((5, 1.05))), RunStart::Started);
        assert_eq!(state.counters.runs_carried, 0);
    }

    #[test]
    fn a_run_the_image_closed_judges_no_chunk() {
        let mut state = state_on_keyframe();
        assert_eq!(state.imu_chunk_from(2.0), Some(1.0));
        state.close(Voter::Image);
        assert_eq!(state.imu_chunk_from(2.0), None);
    }

    #[test]
    fn the_image_vouches_and_a_moving_vote_closes_the_run_until_the_next_keyframe() {
        let mut state = state_on_keyframe();
        let (verdict, first) = state.judge(5, 1.05, still_image(), true);
        assert!(first);
        assert_eq!(verdict.voucher, Some(Voter::Image));
        assert_eq!(state.judge(5, 1.05, moved_image(), true), (verdict, false));
        assert!(!state.judge(6, 1.1, moved_image(), true).0.still());
        assert!(!state.judge(7, 1.15, still_image(), true).0.still());
        assert_eq!(state.counters.runs_closed_image, 1);
        assert_eq!(state.counters.still_frames, 1);
        assert_eq!(state.counters.still_runs, 1);
        state.sync(Some((8, 1.2)));
        assert!(state.judge(9, 1.25, still_image(), true).0.still());
        assert_eq!(state.counters.still_runs, 2);
    }

    #[test]
    fn no_vote_is_not_still() {
        let mut state = state_on_keyframe();
        assert!(!state.judge(6, 1.1, None, true).0.still());
        assert!(
            !StillnessState::default()
                .judge(1, 0.0, still_image(), true)
                .0
                .still()
        );
    }

    #[test]
    fn an_ask_is_counted_once_per_frame() {
        let mut state = state_on_keyframe();
        assert!(state.note_ask(5, AskOutcome::Withheld));
        assert!(!state.note_ask(5, AskOutcome::Heartbeat));
        assert!(state.note_ask(6, AskOutcome::Heartbeat));
        assert_eq!(state.counters.keyframe_asks_withheld, 1);
        assert_eq!(state.counters.heartbeat_keyframes, 1);
    }

    #[test]
    fn the_gyro_view_bound_is_the_image_bound_in_radians() {
        assert!((gyro_view_max_rad(400.0) * 400.0 - 2.35).abs() < 0.01);
    }
}
