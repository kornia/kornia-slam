use std::collections::VecDeque;

use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_sensors::imu::{ImuMeasurement, ImuNoise};
use kornia_sensors::wheel::PlanarMotion;

use super::PlanarError;
use crate::config_check::{check_fields, is_not_negative, is_positive};

/// The error of the gyro's scale adds up over one full turn at most, radians: a
/// turn the other way undoes it.
const SCALE_ADDS_UP: f64 = std::f64::consts::TAU;
/// Gyro angles older than this before the newest are dropped, seconds.
const HISTORY: f64 = 10.0;
/// Times closer than this are the same, seconds.
const SAME_TIME: f64 = 1e-6;
/// The gyro's rate over a stand is compared in blocks of this length, seconds:
/// single samples are dominated by the sensor's quantization.
const BLOCK: f64 = 0.1;
/// A stand whose blocks scatter by more than this many times the sensor's
/// noise is the sensor being moved, not bias.
const MAX_BLOCK_SCATTER: f64 = 10.0;
/// A bias this many standard deviations from the estimate has changed, and
/// replaces it.
const BIAS_CHANGE: f64 = 4.0;

/// Configuration of [`GyroHeading`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GyroHeadingConfig {
    /// Noise of the IMU. The accelerometer's is not used.
    pub noise: ImuNoise,
    /// Relative error of the gyro's scale; only widens the covariance.
    pub scale_error: f64,
    /// Time constant of the accelerometer low-pass that gives the vertical,
    /// seconds.
    pub gravity_time_constant: f64,
    /// Longest interval between two samples that is integrated, seconds.
    pub max_gap: f64,
    /// Yaw rate above which the gyro is not trusted, rad/s.
    pub max_rate: f64,
    /// Largest plausible bias, rad/s.
    pub max_bias: f64,
    /// The wheels stand while they report no more than this speed over an
    /// interval, m/s, ...
    pub still_speed: f64,
    /// ... and this yaw rate, rad/s. An encoder that flickers by a tick while
    /// it stands needs both above what a tick reads in one interval, or the
    /// bias is never learnt.
    pub still_yaw_rate: f64,
    /// The base may still settle for this long after the wheels stop, seconds.
    pub settle_time: f64,
    /// The bias is measured over stands of this length, seconds.
    pub bias_window: f64,
}

impl GyroHeadingConfig {
    /// Defaults for a MEMS gyro with this noise.
    pub fn new(noise: ImuNoise) -> Self {
        Self {
            noise,
            scale_error: 0.01,
            gravity_time_constant: 1.0,
            max_gap: 0.05,
            max_rate: 4.0,
            max_bias: 0.02,
            still_speed: 1e-3,
            still_yaw_rate: 2e-3,
            settle_time: 0.5,
            bias_window: 2.0,
        }
    }

    fn validate(&self) -> Result<(), PlanarError> {
        let noise = &self.noise;
        check_fields(&[
            (is_positive(noise.gyro_noise), "noise.gyro_noise"),
            (
                is_not_negative(noise.gyro_bias_noise),
                "noise.gyro_bias_noise",
            ),
            (is_not_negative(self.scale_error), "scale_error"),
            (
                is_positive(self.gravity_time_constant),
                "gravity_time_constant",
            ),
            (is_positive(self.max_gap), "max_gap"),
            (is_positive(self.max_rate), "max_rate"),
            (is_positive(self.max_bias), "max_bias"),
            (is_not_negative(self.still_speed), "still_speed"),
            (is_not_negative(self.still_yaw_rate), "still_yaw_rate"),
            (is_not_negative(self.settle_time), "settle_time"),
            (is_positive(self.bias_window), "bias_window"),
        ])
        .map_err(PlanarError::InvalidConfig)
    }
}

/// Where the heading change of a [`FusedMotion`] comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeadingSource {
    Gyro,
    Wheels(WheelsReason),
}

/// Why the wheels gave the heading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WheelsReason {
    /// The base stands, and an integrated gyro would only drift.
    Still,
    /// The gyro has not been seen at a standstill yet.
    NoBias,
    /// The gyro has no samples over the interval, or a gap in it.
    NoGyro,
    /// The gyro reads more than [`GyroHeadingConfig::max_rate`].
    OutOfRange,
}

/// The motion of one wheel interval with the heading of the better sensor.
///
/// It must not become a `WheelOdomFactor` or an edge of a graph where anything
/// else uses the same gyro, such as an IMU factor: the gyro would count twice.
/// The errors left in bias and scale are the same in consecutive intervals, so
/// as edges of a chain the motions are less sure than their covariances say.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FusedMotion {
    pub motion: PlanarMotion,
    pub source: HeadingSource,
}

/// The gyro's turn about gravity, integrated since the first sample.
#[derive(Debug, Clone, Copy)]
struct Turn {
    time: f64,
    /// Radians, bias included.
    angle: f64,
    rate: f64,
    /// Samples were lost since the one before.
    after_gap: bool,
}

#[derive(Debug, Clone, Copy)]
struct Bias {
    rate: f64,
    variance: f64,
    time: f64,
}

/// The current stand: its length, and the gyro over the bias window in it.
#[derive(Debug, Clone, Default)]
struct Stand {
    duration: f64,
    window: f64,
    turn: f64,
    /// `(seconds, radians)` of the window, in pieces of [`BLOCK`].
    blocks: Vec<(f64, f64)>,
}

/// Replaces the heading change of wheel odometry by a gyro's: wheels slip in
/// turns, while a gyro drifts only by what is left of its bias.
///
/// - The turn is taken about gravity, so how the IMU is mounted does not
///   matter.
/// - The bias is learnt at standstills longer than
///   [`GyroHeadingConfig::settle_time`] and [`GyroHeadingConfig::bias_window`]
///   together, and only there. At a standstill the wheels give the heading.
/// - Where the gyro cannot be used (see [`WheelsReason`]) the wheels give the
///   heading change of that interval. Only changes are ever taken over, so
///   switching does not make the heading jump.
///
/// The clock of the IMU must be the wheels'.
///
/// The output is a prior only: see [`FusedMotion`].
#[derive(Debug, Clone)]
pub struct GyroHeading {
    config: GyroHeadingConfig,
    up: Option<Vec3F64>,
    turns: VecDeque<Turn>,
    bias: Option<Bias>,
    stand: Stand,
    /// End of the last fused interval.
    fused_until: Option<f64>,
    /// Seconds and radians the gyro has carried since the last stand, the
    /// radians up to [`SCALE_ADDS_UP`].
    carried: [f64; 2],
}

impl GyroHeading {
    /// # Errors
    ///
    /// [`PlanarError::InvalidConfig`] if a field is out of range.
    pub fn new(config: GyroHeadingConfig) -> Result<Self, PlanarError> {
        config.validate()?;
        Ok(Self {
            config,
            up: None,
            turns: VecDeque::new(),
            bias: None,
            stand: Stand::default(),
            fused_until: None,
            carried: [0.0; 2],
        })
    }

    /// The gyro's bias about gravity, rad/s; `None` before the first stand.
    pub fn bias(&self) -> Option<f64> {
        self.bias.map(|b| b.rate)
    }

    /// Time of the newest sample, seconds: intervals up to it can be fused.
    pub fn latest(&self) -> Option<f64> {
        self.turns.back().map(|t| t.time)
    }

    /// Adds a sample. One that is not finite, or not later than the last, is
    /// ignored. One much earlier than the last starts the gyro again.
    pub fn push(&mut self, sample: &ImuMeasurement) {
        let time = sample.timestamp;
        let gravity = sample.accel.length();
        let usable = time.is_finite()
            && sample.gyro.length().is_finite()
            && gravity.is_finite()
            && gravity > 1e-3;
        if !usable {
            return;
        }
        // The clock went back, or one sample was far ahead of it.
        if self.latest().is_some_and(|latest| time < latest - HISTORY) {
            self.turns.clear();
        }
        let last = self.turns.back().copied();
        if last.is_some_and(|l| time <= l.time) {
            return;
        }
        let vertical = sample.accel * (1.0 / gravity);
        let dt = last.map_or(0.0, |l| time - l.time);
        let gain = 1.0 - (-dt / self.config.gravity_time_constant).exp();
        let mean = self.up.map_or(vertical, |up| up + (vertical - up) * gain);
        // Opposite directions have no mean.
        let up = if mean.length() > 1e-3 {
            mean.normalize()
        } else {
            vertical
        };
        self.up = Some(up);
        let rate = sample.gyro.dot(up);
        self.turns.push_back(Turn {
            time,
            angle: last.map_or(0.0, |l| l.angle + 0.5 * (l.rate + rate) * dt),
            rate,
            after_gap: dt > self.config.max_gap,
        });
        while self.turns.front().is_some_and(|t| t.time < time - HISTORY) {
            self.turns.pop_front();
        }
    }

    /// The motion `wheels` reported from `start` to `end`, seconds, with the
    /// gyro's heading change where it can be used.
    ///
    /// Call it for consecutive intervals, each once [`Self::latest`] has
    /// passed its end, or once waiting longer costs more than the wheels'
    /// heading. An interval that does not follow the last one ends the stand.
    pub fn fuse(&mut self, start: f64, end: f64, wheels: &PlanarMotion) -> FusedMotion {
        let follows = |until: f64| (start - until).abs() < SAME_TIME;
        if !self.fused_until.is_some_and(follows) {
            self.stand = Stand::default();
        }
        self.fused_until = Some(end);
        let dt = end - start;
        let turn = self.turn_between(start, end);
        let still = self.stands(dt, wheels);
        if still {
            self.learn_bias(end, dt, turn.map(|t| t - wheels.delta[2]));
        } else {
            self.stand = Stand::default();
        }
        let settled = self.stand.duration > self.config.settle_time;
        let source = match (turn, self.bias) {
            _ if still && (settled || self.bias.is_none()) => {
                self.carried = [0.0; 2];
                HeadingSource::Wheels(WheelsReason::Still)
            }
            (None, _) => HeadingSource::Wheels(WheelsReason::NoGyro),
            (Some(turn), _) if turn.abs() > self.config.max_rate * dt => {
                HeadingSource::Wheels(WheelsReason::OutOfRange)
            }
            (Some(_), None) => HeadingSource::Wheels(WheelsReason::NoBias),
            (Some(turn), Some(bias)) => {
                return FusedMotion {
                    motion: self.with_heading(wheels, turn - bias.rate * dt, dt, bias),
                    source: HeadingSource::Gyro,
                };
            }
        };
        FusedMotion {
            motion: *wheels,
            source,
        }
    }

    /// The gyro's turn from `start` to `end`, or `None` if its samples do not
    /// cover it without a gap.
    fn turn_between(&self, start: f64, end: f64) -> Option<f64> {
        let first = self
            .turns
            .partition_point(|t| t.time <= start)
            .checked_sub(1)?;
        let last = self.turns.partition_point(|t| t.time < end);
        if end <= start || last >= self.turns.len() {
            return None;
        }
        if (first + 1..=last).any(|i| self.turns[i].after_gap) {
            return None;
        }
        Some(self.angle_at(end, last) - self.angle_at(start, first + 1))
    }

    /// The angle at `time`, which is between the turns `next - 1` and `next`.
    fn angle_at(&self, time: f64, next: usize) -> f64 {
        let (a, b) = (self.turns[next - 1], self.turns[next]);
        a.angle + (b.angle - a.angle) * (time - a.time) / (b.time - a.time)
    }

    fn stands(&self, dt: f64, wheels: &PlanarMotion) -> bool {
        let [x, y, yaw] = wheels.delta;
        x.hypot(y) <= self.config.still_speed * dt && yaw.abs() <= self.config.still_yaw_rate * dt
    }

    /// Adds `dt` seconds in which the wheels stood and the gyro turned by
    /// `turn` more than they did; a full window updates the bias.
    fn learn_bias(&mut self, end: f64, dt: f64, turn: Option<f64>) {
        let stand = &mut self.stand;
        let settled = stand.duration >= self.config.settle_time;
        stand.duration += dt;
        let Some(turn) = turn.filter(|_| settled) else {
            (stand.window, stand.turn) = (0.0, 0.0);
            stand.blocks.clear();
            return;
        };
        stand.window += dt;
        stand.turn += turn;
        match stand.blocks.last_mut() {
            Some(block) if block.0 < BLOCK => *block = (block.0 + dt, block.1 + turn),
            _ => stand.blocks.push((dt, turn)),
        }
        if stand.window < self.config.bias_window {
            return;
        }
        let (window, rate) = (stand.window, stand.turn / stand.window);
        let density = self.config.noise.gyro_noise.powi(2);
        // Each block's deviation in units of its own noise.
        let scatter = stand
            .blocks
            .iter()
            .map(|(dt, turn)| (turn - rate * dt).powi(2) / (density * dt))
            .sum::<f64>()
            / stand.blocks.len() as f64;
        (stand.window, stand.turn) = (0.0, 0.0);
        stand.blocks.clear();
        if scatter <= MAX_BLOCK_SCATTER.powi(2) && rate.abs() <= self.config.max_bias {
            self.update_bias(end, rate, density / window);
        }
    }

    /// Kalman update of the bias, a random walk, with a measurement of it.
    fn update_bias(&mut self, time: f64, rate: f64, variance: f64) {
        let measured = Bias {
            rate,
            variance,
            time,
        };
        let Some(old) = self.bias else {
            self.bias = Some(measured);
            return;
        };
        let walk = self.config.noise.gyro_bias_noise.powi(2) * (time - old.time);
        let predicted = old.variance + walk;
        let innovation = rate - old.rate;
        self.bias = Some(
            if innovation.powi(2) > BIAS_CHANGE.powi(2) * (predicted + variance) {
                measured
            } else {
                let gain = predicted / (predicted + variance);
                Bias {
                    rate: old.rate + gain * innovation,
                    variance: (1.0 - gain) * predicted,
                    time,
                }
            },
        );
    }

    /// `wheels` turned by `yaw` instead, over `dt` seconds of gyro.
    ///
    /// The errors of bias and scale are the same in every interval, so they add
    /// up as they are and not as their squares. Each interval gets what it adds
    /// to the square of their sum: the variances of a chain of intervals then
    /// sum up to that of the whole.
    fn with_heading(
        &mut self,
        wheels: &PlanarMotion,
        yaw: f64,
        dt: f64,
        bias: Bias,
    ) -> PlanarMotion {
        let [x, y, wheel_yaw] = wheels.delta;
        // The chord of an arc leaves at half of its turn.
        let turn = SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.5 * (yaw - wheel_yaw))).matrix();
        let moved = turn * Vec3F64::new(x, y, 0.0);

        let [seconds, radians] = self.carried;
        self.carried = [seconds + dt, (radians + yaw.abs()).min(SCALE_ADDS_UP)];
        let added = |sum: f64, next: f64| next * (2.0 * sum + next);
        let yaw_variance = self.config.noise.gyro_noise.powi(2) * dt
            + bias.variance * added(seconds, dt)
            + self.config.scale_error.powi(2) * added(radians, yaw.abs());
        // The wheels' heading is gone, and its errors with it.
        let drop_yaw = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, 0.0));
        let position = turn * drop_yaw * wheels.covariance * drop_yaw * turn.transpose();
        PlanarMotion {
            delta: [moved.x, moved.y, yaw],
            covariance: position + Mat3F64::from_diagonal(Vec3F64::new(0.0, 0.0, yaw_variance)),
        }
    }
}
