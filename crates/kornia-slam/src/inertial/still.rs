//! Stillness from the IMU stream: the still run since a keyframe, judged in
//! chunks against the noise model.
//!
//! Ported from cu-kornia-vio's parked policy, with its hand-set
//! ceilings replaced by statistical tests at one confidence level, after
//! OpenVINS `UpdaterZeroVelocity.cpp:150-152, :206-214`. Each chunk's mean is
//! tested for constancy against the run's first chunk, so no bias is needed;
//! the variance of a mean is the larger of the modelled and the measured
//! sample variance over the sample count, so vibration widens the test
//! instead of failing it. A chunk whose spread is above the model's band is
//! `Unknown`: not moving, but not vouching for rest either.

use kornia_algebra::Vec3F64;
use kornia_sensors::imu::{ImuCalib, ImuMeasurement};

use super::ImuWindowStats;

/// Length of the chunks a run is judged in, seconds (cu-kornia-vio `parked.rs:73`).
pub(crate) const RUN_CHUNK_SEC: f64 = 0.5;

/// Standard normal quantile of the 99.9 % one-sided confidence every
/// stillness test uses.
pub(crate) const Z_999: f64 = 3.09;

/// χ²₃ at 99.9 %: the constancy test of a 3-axis mean.
const CHI2_3_999: f64 = 16.27;

/// Fewest samples in a judged chunk.
const MIN_CHUNK_SAMPLES: usize = 10;

/// A gap longer than this many sample periods ends a run: nothing vouches for it.
const HOLE_PERIODS: f64 = 5.0;

/// What the IMU says about the run so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImuVote {
    /// No chunk judged yet.
    Pending,
    /// Every chunk constant and within the model's spread.
    Quiet,
    /// Constant, but some chunk's spread is above the model (vibration).
    Unknown,
    /// A test failed; the run is closed.
    Moving(ImuCloser),
}

/// The test that closed a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImuCloser {
    GyroMean,
    AccelMean,
    GyroView,
    Hole,
}

impl ImuCloser {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::GyroMean => "imu_gyro",
            Self::AccelMean => "imu_accel",
            Self::GyroView => "gyro_view",
            Self::Hole => "imu_hole",
        }
    }
}

/// The view check that needs the gyro bias: the rotation integrated since
/// the keyframe, bias removed, must stay under `max_rad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GyroView {
    pub(crate) bias: Vec3F64,
    pub(crate) max_rad: f64,
}

/// A chunk's means and the per-axis variance of each mean.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ChunkMean {
    gyro: Vec3F64,
    accel: Vec3F64,
    gyro_var: f64,
    accel_var: f64,
    quiet: bool,
}

impl ChunkMean {
    /// Per-axis sample variance `max(density² · rate, measured)`, over `n` for
    /// the mean. `quiet` when both measured variances sit inside the 99.9 %
    /// band of the model's (3(n-1) degrees of freedom, normal approximation).
    fn new(stats: &ImuWindowStats, calib: &ImuCalib, rate_hz: f64) -> Self {
        let n = stats.samples as f64;
        let band = 1.0 + Z_999 * (2.0 / (3.0 * (n - 1.0))).sqrt();
        let axis_var = |rms_dev: f64, density: f64| {
            let model = density * density * rate_hz;
            let measured = rms_dev * rms_dev / 3.0;
            (model.max(measured) / n, measured <= model * band)
        };
        let (gyro_var, gyro_quiet) = axis_var(stats.gyro_rms_dev, calib.gyro_noise);
        let (accel_var, accel_quiet) = axis_var(stats.accel_rms_dev, calib.accel_noise);
        Self {
            gyro: stats.mean_gyro,
            accel: stats.mean_accel,
            gyro_var,
            accel_var,
            quiet: gyro_quiet && accel_quiet,
        }
    }

    /// The first failing constancy test against `reference`, with its statistic.
    fn moved_from(&self, reference: &Self) -> Option<(ImuCloser, f64)> {
        let stat = |a: Vec3F64, b: Vec3F64, va: f64, vb: f64| {
            let d = a - b;
            d.dot(d) / (va + vb)
        };
        let gyro = stat(self.gyro, reference.gyro, self.gyro_var, reference.gyro_var);
        let accel = stat(
            self.accel,
            reference.accel,
            self.accel_var,
            reference.accel_var,
        );
        if !within(gyro, CHI2_3_999) {
            Some((ImuCloser::GyroMean, gyro))
        } else if !within(accel, CHI2_3_999) {
            Some((ImuCloser::AccelMean, accel))
        } else {
            None
        }
    }
}

/// `x <= max`, false for NaN.
fn within(x: f64, max: f64) -> bool {
    x <= max
}

/// Mean sample rate of `samples`, Hz; `None` for fewer than two or no time.
pub(crate) fn sample_rate_hz(samples: &[ImuMeasurement]) -> Option<f64> {
    let (first, last) = (samples.first()?, samples.last()?);
    let span = last.timestamp - first.timestamp;
    (samples.len() >= 2 && span > 0.0).then(|| (samples.len() - 1) as f64 / span)
}

/// Whether consecutive samples are ever further apart than `max_gap_sec`.
pub(crate) fn has_hole(samples: &[ImuMeasurement], max_gap_sec: f64) -> bool {
    samples.windows(2).any(|w| {
        let gap = w[1].timestamp - w[0].timestamp;
        gap.is_nan() || gap > max_gap_sec
    })
}

/// The still stretch since one keyframe, verified chunk by chunk as samples
/// arrive. Once closed it stays closed; the next keyframe starts a new run,
/// unless it was inserted on a still frame and the run is carried.
#[derive(Debug, Clone)]
pub(crate) struct StillRun {
    /// `Frame::idx` of the keyframe the run starts at.
    pub(crate) kf_idx: usize,
    /// The samples are verified up to here.
    end_sec: f64,
    reference: Option<ChunkMean>,
    /// End stamp of the reference chunk.
    reference_sec: Option<f64>,
    /// Whether the newest judged chunk was within the model's spread.
    newest_quiet: Option<bool>,
    vote: ImuVote,
    /// Sample period of the newest judged chunk, seconds.
    sample_period_sec: f64,
    /// `∫(ω - b̂_g) dt` over the judged chunks, rad; only with a known bias.
    rotation: Vec3F64,
    /// Where `rotation` starts: the run's start, or its latest carry.
    view_from_sec: f64,
    /// The statistic and threshold of the test that closed the run.
    closing: Option<(f64, f64)>,
}

impl StillRun {
    pub(crate) fn new(kf_idx: usize, start_sec: f64) -> Self {
        Self {
            kf_idx,
            end_sec: start_sec,
            reference: None,
            reference_sec: None,
            newest_quiet: None,
            vote: ImuVote::Pending,
            sample_period_sec: 0.0,
            rotation: Vec3F64::ZERO,
            view_from_sec: start_sec,
            closing: None,
        }
    }

    /// Moves the run onto keyframe `kf_idx`, inserted while still. Rest is a
    /// property of the device, and constancy against one reference is
    /// transitive, so the reference and the judged end stay (OpenVINS
    /// `UpdaterZeroVelocity.cpp:93-97, :327-328`). The view rotation restarts
    /// at `carry_sec`, the new keyframe's stamp, and the vote follows the
    /// newest chunk.
    pub(crate) fn carry_to(&mut self, kf_idx: usize, carry_sec: f64) {
        self.kf_idx = kf_idx;
        self.rotation = Vec3F64::ZERO;
        self.view_from_sec = carry_sec;
        self.vote = match self.newest_quiet {
            None => ImuVote::Pending,
            Some(true) => ImuVote::Quiet,
            Some(false) => ImuVote::Unknown,
        };
    }

    /// End stamp of the reference chunk, once one is judged.
    pub(crate) fn reference_sec(&self) -> Option<f64> {
        self.reference_sec
    }

    pub(crate) fn vote(&self) -> ImuVote {
        self.vote
    }

    pub(crate) fn is_open(&self) -> bool {
        !matches!(self.vote, ImuVote::Moving(_))
    }

    /// The newest stamp the samples were judged to; frozen once the run closes.
    pub(crate) fn end_sec(&self) -> f64 {
        self.end_sec
    }

    /// The statistic and threshold that closed the run, if a test did.
    pub(crate) fn closing(&self) -> Option<(f64, f64)> {
        self.closing
    }

    /// Whether the IMU vouches for rest at `t`: every chunk quiet and `t` no
    /// later than the judged end plus the gap a hole allows. Samples past
    /// the end are untested; within a hole's gap a frame can be stamped
    /// ahead of the newest sample the run already tolerates inside a chunk.
    pub(crate) fn quiet_at(&self, t: f64) -> bool {
        let lag = HOLE_PERIODS * self.sample_period_sec;
        self.vote == ImuVote::Quiet && t <= self.end_sec + lag
    }

    /// Judges the samples after the judged end once a chunk's worth has
    /// arrived, one chunk at a time while two chunks' worth are pending.
    /// `samples` must hold every buffered sample from there on, in time
    /// order. `view` is the gyro view check, when the bias is known.
    pub(crate) fn advance(
        &mut self,
        samples: &[ImuMeasurement],
        calib: &ImuCalib,
        view: Option<GyroView>,
    ) {
        let Some(newest) = samples.last().map(|m| m.timestamp) else {
            return;
        };
        while self.is_open() && newest >= self.end_sec + RUN_CHUNK_SEC {
            let from = self.end_sec;
            let start = samples.partition_point(|m| m.timestamp < from);
            // With two chunks pending, a pooled mean would let opposite
            // halves cancel: cut at the first sample a chunk past `from`.
            let end = if newest >= from + 2.0 * RUN_CHUNK_SEC {
                samples.partition_point(|m| m.timestamp < from + RUN_CHUNK_SEC) + 1
            } else {
                samples.len()
            };
            let chunk = &samples[start..end];
            let chunk_end = chunk.last().map_or(newest, |m| m.timestamp);
            match judge_chunk(chunk, from, calib) {
                Some((mean, rate)) => {
                    self.sample_period_sec = 1.0 / rate;
                    self.reference_sec.get_or_insert(chunk_end);
                    let turned =
                        view.map(|view| self.view_turn(chunk, from, chunk_end, &mean, view));
                    self.accept(mean, turned, view);
                }
                None => self.close(ImuCloser::Hole, None),
            }
            self.end_sec = chunk_end;
        }
    }

    /// `∫(ω - b̂_g) dt` over the chunk `(from, chunk_end]`, from the latest
    /// carry on when the chunk holds it: the turn before it is the previous
    /// keyframe's.
    fn view_turn(
        &self,
        chunk: &[ImuMeasurement],
        from: f64,
        chunk_end: f64,
        mean: &ChunkMean,
        view: GyroView,
    ) -> Vec3F64 {
        if self.view_from_sec <= from {
            return (mean.gyro - view.bias) * (chunk_end - from);
        }
        let after = &chunk[chunk.partition_point(|m| m.timestamp <= self.view_from_sec)..];
        if after.is_empty() {
            return Vec3F64::ZERO;
        }
        let gyro = after.iter().fold(Vec3F64::ZERO, |sum, m| sum + m.gyro) / after.len() as f64;
        (gyro - view.bias) * (chunk_end - self.view_from_sec)
    }

    fn accept(&mut self, mean: ChunkMean, turned: Option<Vec3F64>, view: Option<GyroView>) {
        self.newest_quiet = Some(mean.quiet);
        let reference = *self.reference.get_or_insert(mean);
        if let Some((closer, stat)) = mean.moved_from(&reference) {
            return self.close(closer, Some((stat, CHI2_3_999)));
        }
        if let (Some(view), Some(turned)) = (view, turned) {
            self.rotation += turned;
            let rad = self.rotation.length();
            if !within(rad, view.max_rad) {
                return self.close(ImuCloser::GyroView, Some((rad, view.max_rad)));
            }
        }
        self.vote = match (self.vote, mean.quiet) {
            (ImuVote::Pending | ImuVote::Quiet, true) => ImuVote::Quiet,
            _ => ImuVote::Unknown,
        };
    }

    fn close(&mut self, closer: ImuCloser, closing: Option<(f64, f64)>) {
        self.vote = ImuVote::Moving(closer);
        self.closing = closing;
    }
}

/// A chunk's means and sample rate, or `None` when it has too few samples or
/// a hole (a gap over [`HOLE_PERIODS`] sample periods, the start gap included).
fn judge_chunk(chunk: &[ImuMeasurement], from: f64, calib: &ImuCalib) -> Option<(ChunkMean, f64)> {
    if chunk.len() < MIN_CHUNK_SAMPLES {
        return None;
    }
    let rate = sample_rate_hz(chunk)?;
    let max_gap = HOLE_PERIODS / rate;
    let start_gap = chunk.first().map_or(f64::INFINITY, |m| m.timestamp - from);
    if !within(start_gap, max_gap) || has_hole(chunk, max_gap) {
        return None;
    }
    let stats = ImuWindowStats::from_samples(chunk)?;
    Some((ChunkMean::new(&stats, calib, rate), rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 200.0;
    const GRAVITY: f64 = 9.81;

    /// EuRoC's ADIS16448 densities.
    fn calib() -> ImuCalib {
        ImuCalib {
            gyro_noise: 1.6968e-4,
            accel_noise: 2.0e-3,
            gyro_bias_noise: 1.9393e-5,
            accel_bias_noise: 3.0e-3,
        }
    }

    /// Deterministic standard normals (xorshift and Box-Muller).
    struct Normals(u64);

    impl Normals {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn next(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }

        fn vec(&mut self, sigma: f64) -> Vec3F64 {
            Vec3F64::new(self.next(), self.next(), self.next()) * sigma
        }
    }

    /// Model-noise samples at rest over `[from, to)` seconds: gravity on z, a
    /// gyro bias, plus `extra(t)` as (accel, gyro).
    fn imu(
        to: f64,
        gyro_bias: Vec3F64,
        extra: impl Fn(f64) -> (Vec3F64, Vec3F64),
    ) -> Vec<ImuMeasurement> {
        let c = calib();
        let mut normals = Normals(0x9e37_79b9_7f4a_7c15);
        let n = (to * RATE).round() as usize;
        (0..n)
            .map(|k| {
                let t = k as f64 / RATE;
                let (ea, eg) = extra(t);
                ImuMeasurement {
                    timestamp: t,
                    gyro: gyro_bias + normals.vec(c.gyro_noise * RATE.sqrt()) + eg,
                    accel: Vec3F64::new(0.0, 0.0, GRAVITY)
                        + normals.vec(c.accel_noise * RATE.sqrt())
                        + ea,
                }
            })
            .collect()
    }

    fn rest(_: f64) -> (Vec3F64, Vec3F64) {
        (Vec3F64::ZERO, Vec3F64::ZERO)
    }

    /// Feeds the samples in 0.05 s batches, as 20 Hz frames would.
    fn run_over(samples: &[ImuMeasurement], view: Option<GyroView>) -> StillRun {
        let mut run = StillRun::new(1, 0.0);
        for end in (10..=samples.len()).step_by(10) {
            run.advance(&samples[..end], &calib(), view);
        }
        run
    }

    #[test]
    fn model_noise_at_rest_is_quiet() {
        let run = run_over(&imu(10.0, Vec3F64::ZERO, rest), None);
        assert_eq!(run.vote(), ImuVote::Quiet);
        assert!(run.end_sec() > 9.4, "{}", run.end_sec());
        assert!(run.quiet_at(run.end_sec()));
    }

    #[test]
    fn vibration_widens_the_test_and_abstains() {
        let w = std::f64::consts::TAU * 38.0;
        let vibrate = |t: f64| {
            let s = (w * t).sin();
            (
                Vec3F64::new(0.179 * s, 0.0, 0.0),
                Vec3F64::new(0.0, 0.053 * s, 0.0),
            )
        };
        let run = run_over(&imu(10.0, Vec3F64::ZERO, vibrate), None);
        assert_eq!(run.vote(), ImuVote::Unknown);
        assert!(!run.quiet_at(5.0));
    }

    #[test]
    fn a_tilt_and_a_shove_are_moving() {
        let rate = 2f64.to_radians();
        // 2 deg about x over 1 s from t = 3 s: gravity swings in y-z.
        let tilt = |t: f64| {
            let angle = rate * (t - 3.0).clamp(0.0, 1.0);
            let on = (3.0..4.0).contains(&t);
            (
                Vec3F64::new(0.0, GRAVITY * angle.sin(), GRAVITY * (angle.cos() - 1.0)),
                Vec3F64::new(if on { rate } else { 0.0 }, 0.0, 0.0),
            )
        };
        let shove = |t: f64| {
            let on = (3.0..3.2).contains(&t);
            (
                Vec3F64::new(if on { 0.5 } else { 0.0 }, 0.0, 0.0),
                Vec3F64::ZERO,
            )
        };
        for (extra, closer) in [
            (
                &tilt as &dyn Fn(f64) -> (Vec3F64, Vec3F64),
                ImuCloser::GyroMean,
            ),
            (&shove, ImuCloser::AccelMean),
        ] {
            let run = run_over(&imu(10.0, Vec3F64::ZERO, extra), None);
            assert_eq!(run.vote(), ImuVote::Moving(closer));
            assert!((3.0..=4.6).contains(&run.end_sec()), "{}", run.end_sec());
        }
    }

    /// EuRoC MH_01 rests with a 0.082 rad/s gyro bias, which a hand-set mean
    /// ceiling (cu-kornia-vio's 0.02 rad/s) took for a turn.
    #[test]
    fn an_unknown_bias_at_rest_is_not_moving() {
        let bias = Vec3F64::new(0.08, 0.0, 0.0);
        let run = run_over(&imu(10.0, bias, rest), None);
        assert_eq!(run.vote(), ImuVote::Quiet);
    }

    #[test]
    fn a_slow_turn_trips_the_view_check_once_the_bias_is_known() {
        let bias = Vec3F64::new(0.08, -0.01, 0.02);
        let turn = |_: f64| (Vec3F64::ZERO, Vec3F64::new(0.0, 0.0, 0.01));
        let samples = imu(10.0, bias, turn);
        assert!(
            run_over(&samples, None).is_open(),
            "constant: no view check"
        );
        let view = GyroView {
            bias,
            max_rad: 2.35 / 400.0,
        };
        let run = run_over(&samples, Some(view));
        assert_eq!(run.vote(), ImuVote::Moving(ImuCloser::GyroView));
        assert!(run.end_sec() < 1.6, "{}", run.end_sec());
        let (rad, max) = run.closing().expect("statistic recorded");
        assert!(rad > max);
        assert!(run_over(&imu(10.0, bias, rest), Some(view)).is_open());
    }

    /// Feeds `samples` in 0.05 s batches into `run`, from sample `from`.
    fn feed(run: &mut StillRun, samples: &[ImuMeasurement], from: usize) {
        for end in (from + 10..=samples.len()).step_by(10) {
            run.advance(&samples[..end], &calib(), None);
        }
    }

    /// Up to sample `split`, then a carry at a keyframe there, then the rest.
    fn carried_over(samples: &[ImuMeasurement], split: usize) -> StillRun {
        let mut run = StillRun::new(1, 0.0);
        feed(&mut run, &samples[..split], 0);
        run.carry_to(7, samples[split - 1].timestamp);
        feed(&mut run, samples, split);
        run
    }

    #[test]
    fn a_carry_in_mid_chunk_leaves_no_hole_and_stays_quiet() {
        let samples = imu(6.0, Vec3F64::ZERO, rest);
        let mut run = StillRun::new(1, 0.0);
        feed(&mut run, &samples[..550], 0);
        let end = run.end_sec();
        run.carry_to(7, samples[549].timestamp);
        assert_eq!(run.kf_idx, 7);
        assert_eq!(run.end_sec(), end, "the judged end stays");
        assert!(run.quiet_at(end), "right after the carry");
        feed(&mut run, &samples, 550);
        assert_eq!(run.vote(), ImuVote::Quiet);
        assert!(run.end_sec() > 5.4, "{}", run.end_sec());
        assert_eq!(run.reference_sec(), Some(samples[109].timestamp));
    }

    #[test]
    fn an_accel_step_after_a_carry_closes_against_the_carried_reference() {
        // Noise-free, so each statistic is exact: one 0.012 m/s² step is
        // 9 against 16.27 (sigma of a mean difference 0.004), two are 36.
        let samples: Vec<_> = (0..1600)
            .map(|k| {
                let t = k as f64 / RATE;
                let steps = [2.0, 5.0].iter().filter(|&&s| t >= s).count();
                ImuMeasurement {
                    timestamp: t,
                    gyro: Vec3F64::ZERO,
                    accel: Vec3F64::new(0.012 * steps as f64, 0.0, GRAVITY),
                }
            })
            .collect();
        let carried = carried_over(&samples, 700);
        assert_eq!(carried.vote(), ImuVote::Moving(ImuCloser::AccelMean));
        let mut fresh = StillRun::new(7, samples[699].timestamp);
        feed(&mut fresh, &samples, 700);
        assert!(fresh.is_open(), "{:?}", fresh.vote());
    }

    #[test]
    fn the_view_rotation_restarts_at_a_carry() {
        let bias = Vec3F64::new(0.08, -0.01, 0.02);
        let turn = |_: f64| (Vec3F64::ZERO, Vec3F64::new(0.0, 0.0, 0.004));
        let samples = imu(10.0, bias, turn);
        let view = GyroView {
            bias,
            max_rad: 2.35 / 400.0,
        };
        let advance = |run: &mut StillRun, range: std::ops::Range<usize>| {
            for end in range.step_by(10) {
                run.advance(&samples[..end], &calib(), Some(view));
            }
        };
        // 4 mrad/s reaches 5.9 mrad at 1.5 s; a carry each second keeps it under.
        let mut carried = StillRun::new(1, 0.0);
        for second in 0..9 {
            advance(&mut carried, second * 200 + 10..(second + 1) * 200 + 1);
            carried.carry_to(second + 2, samples[(second + 1) * 200 - 1].timestamp);
        }
        assert!(carried.is_open(), "{:?}", carried.vote());
        let mut kept = StillRun::new(1, 0.0);
        advance(&mut kept, 10..1801);
        assert_eq!(kept.vote(), ImuVote::Moving(ImuCloser::GyroView));
    }

    /// A carry inside a chunk: the rotation before the keyframe is not the
    /// new keyframe's. 6 mrad/s against a 5.875 mrad bound, chunks ending at
    /// 0.545, 1.045, 1.545 and 2.045 s, a carry at 0.945 s.
    #[test]
    fn the_view_after_a_mid_chunk_carry_starts_at_the_carry() {
        let bias = Vec3F64::new(0.08, -0.01, 0.02);
        let turn = |_: f64| (Vec3F64::ZERO, Vec3F64::new(0.0, 0.0, 0.006));
        let samples = imu(3.0, bias, turn);
        let view = GyroView {
            bias,
            max_rad: 2.35 / 400.0,
        };
        let mut run = StillRun::new(1, 0.0);
        let advance = |run: &mut StillRun, range: std::ops::RangeInclusive<usize>| {
            for end in range.step_by(10) {
                run.advance(&samples[..end], &calib(), Some(view));
            }
        };
        advance(&mut run, 10..=190);
        let (end, reference) = (run.end_sec(), run.reference_sec());
        run.carry_to(7, samples[189].timestamp);
        assert_eq!((run.end_sec(), run.reference_sec()), (end, reference));
        advance(&mut run, 200..=400);
        assert!(run.is_open(), "{:?} {:?}", run.vote(), run.closing());
        advance(&mut run, 410..=420);
        assert_eq!(run.vote(), ImuVote::Moving(ImuCloser::GyroView));
        let (rad, _) = run.closing().unwrap();
        // 6 mrad/s from the carry to the end of the chunk that closed it.
        assert!((rad - 0.006 * (2.045 - 0.945)).abs() < 3e-4, "{rad}");
    }

    #[test]
    fn the_vote_after_a_carry_follows_the_newest_chunk() {
        let mut run = StillRun::new(1, 0.0);
        run.carry_to(2, 0.0);
        assert_eq!(run.vote(), ImuVote::Pending, "nothing judged yet");
        let w = std::f64::consts::TAU * 38.0;
        // Vibration from 1 s to 2 s only.
        let vibrate = |t: f64| {
            let s = if (1.0..2.0).contains(&t) {
                (w * t).sin()
            } else {
                0.0
            };
            (Vec3F64::new(0.179 * s, 0.0, 0.0), Vec3F64::ZERO)
        };
        let samples = imu(4.0, Vec3F64::ZERO, vibrate);
        feed(&mut run, &samples[..400], 0);
        assert_eq!(run.vote(), ImuVote::Unknown);
        run.carry_to(3, samples[399].timestamp);
        assert_eq!(run.vote(), ImuVote::Unknown, "the newest chunk vibrated");
        feed(&mut run, &samples, 400);
        assert_eq!(run.vote(), ImuVote::Unknown, "Unknown holds within a run");
        run.carry_to(4, samples.last().unwrap().timestamp);
        assert_eq!(run.vote(), ImuVote::Quiet, "the newest chunk is quiet");
    }

    /// A turn of +w then -w over two chunks cancels in a pooled mean: the
    /// vote must not depend on whether the samples came in one call.
    #[test]
    fn two_pending_chunks_are_judged_one_by_one() {
        let w = 0.01;
        let turn = |t: f64| {
            let g = if (1.0..1.5).contains(&t) {
                w
            } else if (1.5..2.0).contains(&t) {
                -w
            } else {
                0.0
            };
            (Vec3F64::ZERO, Vec3F64::new(0.0, 0.0, g))
        };
        let samples = imu(2.2, Vec3F64::ZERO, turn);
        let batched = run_over(&samples, None);
        assert_eq!(batched.vote(), ImuVote::Moving(ImuCloser::GyroMean));
        let mut at_once = StillRun::new(1, 0.0);
        feed(&mut at_once, &samples[..200], 0);
        assert_eq!(at_once.vote(), ImuVote::Quiet);
        at_once.advance(&samples, &calib(), None);
        assert_eq!(at_once.vote(), batched.vote());
    }

    /// Past the judged end the samples are untested: the IMU vouches no
    /// further than the lag a hole allows.
    #[test]
    fn the_imu_vouches_no_further_than_a_hole_past_the_judged_end() {
        let run = run_over(&imu(10.0, Vec3F64::ZERO, rest), None);
        let hole = HOLE_PERIODS / RATE;
        assert!(run.quiet_at(run.end_sec() + 0.9 * hole));
        assert!(!run.quiet_at(run.end_sec() + 1.1 * hole));
        assert!(!run.quiet_at(run.end_sec() + RUN_CHUNK_SEC));
    }

    #[test]
    fn a_sample_hole_closes_the_run() {
        let mut samples = imu(4.0, Vec3F64::ZERO, rest);
        let later = imu(8.0, Vec3F64::ZERO, rest);
        samples.extend(later.into_iter().filter(|m| m.timestamp >= 4.1));
        let run = run_over(&samples, None);
        assert_eq!(run.vote(), ImuVote::Moving(ImuCloser::Hole));
        assert!(!run.quiet_at(4.5));
    }
}
