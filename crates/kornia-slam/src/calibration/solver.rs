use std::f64::consts::{FRAC_PI_2, TAU};

use kornia_3d::ransac::{CauchyKernel, HuberKernel, RobustKernel};
use kornia_algebra::{SE3F64, SMatF64, SVecF64};
use kornia_sensors::wheel::BodyTwist;

use super::{
    CalibrationError, CalibrationParameter, Mat3, MotionPair, Vec3, WheelLidarCalibration,
    planar_adjoint, planar_exp, planar_log, planar_of, planar_pose,
};
use crate::config_check::{check_fields, is_not_negative, is_positive};

type Vec4 = SVecF64<4>;
type Mat4 = SMatF64<4, 4>;
/// Of the three errors of a pair, over the four parameters.
type Jacobian = SMatF64<3, 4>;

/// Median of the squared error of a pair whose information fixes 1, 2 or 3
/// directions (chi-square).
const CHI2_MEDIAN: [f64; 3] = [0.4549, 1.3863, 2.3660];
/// Squared error from which a robust kernel lets go: 95 % point for 3
/// directions.
const CHI2_95: f64 = 7.8147;
/// Keeps the noise scale off zero on motions that agree exactly.
const LEAST_NOISE_SCALE: f64 = 1e-6;
/// Variance above which a parameter only repeats the prior of
/// [`WheelLidarSolver::fit`].
const PRIOR_ONLY: f64 = 0.1;
/// Squared length, in standard deviations, of the step that ends the last fit,
/// and the one that leads to it.
const SETTLED: f64 = 1e-6;
const NEAR: f64 = 1e-2;
/// Radians, ratios or seconds. From a yaw far off, a full step would turn the
/// wheels backwards.
const LONGEST_STEP: f64 = 0.2;
const MAX_ITERATIONS: usize = 100;

/// Configuration of [`WheelLidarSolver`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct WheelLidarSolverConfig {
    /// Lidar in the base frame, `(x, y)`, metres.
    pub lidar_position: [f64; 2],
    /// Middle of the drive axle in the base frame, `(x, y)`, metres.
    pub axle_position: [f64; 2],
    /// Fewer pairs show nothing: their scatter is not known.
    pub min_pairs: usize,
    /// Metres driven before any parameter shows.
    pub min_distance: f64,
    /// Radians between the outermost headings of the drive before the yaw and
    /// the track show. On one heading a match sees the same walls from the
    /// same side, and its bias looks like a mount error.
    pub min_heading_spread: f64,
    /// Largest standard deviation of a value worth taking, in the order of
    /// [`CalibrationParameter`]: radians, ratio, ratio, seconds.
    pub max_sigma: [f64; 4],
}

impl WheelLidarSolverConfig {
    pub fn new(lidar_position: [f64; 2], axle_position: [f64; 2]) -> Self {
        Self {
            lidar_position,
            axle_position,
            min_pairs: 20,
            min_distance: 3.0,
            min_heading_spread: FRAC_PI_2,
            max_sigma: [0.15f64.to_radians(), 0.005, 0.005, 0.01],
        }
    }
}

/// Why a parameter kept the value it started from.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum HeldReason {
    TooFewPairs,
    TooLittleDistance,
    TooLittleTurning,
    /// Not every pair has the wheel rates that show a clock offset.
    NoWheelRates,
    /// The data gives `value`, but less certain than
    /// [`WheelLidarSolverConfig::max_sigma`]. `sigma` is infinite when nothing
    /// tells the parameter from the others.
    TooUncertain {
        value: f64,
        sigma: f64,
    },
    /// The track only shows as a ratio to the wheel radius, which is held.
    WheelScaleHeld,
}

/// What the data said about one parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    Observed { sigma: f64 },
    Held(HeldReason),
}

/// Result of [`WheelLidarSolver::solve`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CalibrationEstimate {
    /// The observed parameters solved, the held ones as they were.
    pub calibration: WheelLidarCalibration,
    /// In the order of [`CalibrationParameter`].
    pub verdicts: [Verdict; 4],
    /// Covariance of the observed parameters, zero for the held ones, in the
    /// order of [`CalibrationParameter`]. The variances hold the square of the
    /// bias that the turn noise of the wheels leaves.
    pub covariance: SMatF64<4, 4>,
    /// Squared scatter of the pairs over what their covariances promise;
    /// already in [`Self::covariance`].
    pub noise_scale: f64,
    /// Metres the pairs drove, by the nominal wheels.
    pub distance: f64,
    /// Radians between their outermost headings, by the lidar.
    pub heading_spread: f64,
}

impl CalibrationEstimate {
    pub fn verdict(&self, parameter: CalibrationParameter) -> Verdict {
        self.verdicts[parameter as usize]
    }

    /// Standard deviation of an observed parameter.
    pub fn sigma(&self, parameter: CalibrationParameter) -> Option<f64> {
        match self.verdict(parameter) {
            Verdict::Observed { sigma } => Some(sigma),
            Verdict::Held(_) => None,
        }
    }
}

/// Finds a [`WheelLidarCalibration`] from motion pairs: the hand-eye problem
/// of a lidar and a differential drive in the plane, with unknown wheel scales
/// (Censi et al., T-RO 2013), as a robust least squares over whole motions.
///
/// Slips all err to one side. The kernel takes most of that away, not all: with a
/// slip in one pair of ten, the wheel scale leans by up to two of the standard
/// deviations that the estimate states.
///
/// The twists at the ends of a pair are held over the clock offset. That is
/// good up to about 50 ms at the accelerations of an ordinary robot. After a
/// larger result, shift the lidar times by it, make the pairs again and solve
/// once more.
#[derive(Debug, Clone)]
pub struct WheelLidarSolver {
    config: WheelLidarSolverConfig,
    axle: SE3F64,
}

impl WheelLidarSolver {
    pub fn new(config: WheelLidarSolverConfig) -> Result<Self, CalibrationError> {
        let finite = |p: [f64; 2]| p.iter().all(|v| v.is_finite());
        let heading_spread = is_not_negative(config.min_heading_spread);
        check_fields(&[
            (finite(config.lidar_position), "lidar_position"),
            (finite(config.axle_position), "axle_position"),
            // Three errors a pair for the four parameters, and some to spare.
            (config.min_pairs >= 3, "min_pairs"),
            (is_not_negative(config.min_distance), "min_distance"),
            (heading_spread, "min_heading_spread"),
            (
                config.max_sigma.iter().all(|&s| is_positive(s)),
                "max_sigma",
            ),
        ])
        .map_err(CalibrationError::InvalidConfig)?;
        let [x, y] = config.axle_position;
        Ok(Self {
            config,
            axle: planar_pose([x, y, 0.0]),
        })
    }

    /// Solves for every parameter that `pairs` show, from `start`. The pairs
    /// are in time order and do not overlap; gaps are fine. A pair in which the
    /// wheels stood, or whose match fixed nothing, does not count.
    ///
    /// The wheel scale also scales the turns. When it is observed and the track is
    /// held, take neither: the distances get better and the turns may get worse.
    ///
    /// # Errors
    ///
    /// Without pairs, with pairs out of order, from a `start` that is not
    /// usable, and when the pairs do not lead to one finite calibration.
    pub fn solve<'a>(
        &self,
        pairs: impl IntoIterator<Item = &'a MotionPair>,
        start: &WheelLidarCalibration,
    ) -> Result<CalibrationEstimate, CalibrationError> {
        if !start.is_usable() {
            return Err(CalibrationError::InvalidStart);
        }
        let course = self.course(pairs)?;
        let mut estimate = CalibrationEstimate {
            calibration: *start,
            verdicts: [Verdict::Held(HeldReason::TooFewPairs); 4],
            covariance: Mat4::zeros(),
            noise_scale: 1.0,
            distance: course.distance,
            heading_spread: course.heading_spread,
        };
        if course.pairs.len() < self.config.min_pairs {
            return Ok(estimate);
        }
        if course.distance < self.config.min_distance {
            estimate.verdicts = [Verdict::Held(HeldReason::TooLittleDistance); 4];
            return Ok(estimate);
        }

        let terms: Vec<Term> = course.pairs.iter().map(|pair| self.term(pair)).collect();
        // Cauchy lets go of the slips, which all err to one side, but only from
        // near the solution. Huber, which no outlier traps, leads there.
        let near = self.fit(&terms, &HuberKernel, NEAR, start, *start)?;
        let fit = self.fit(&terms, &CauchyKernel, SETTLED, start, near.calibration)?;
        let covariance = fit.covariance().ok_or(CalibrationError::NotConverged)?;
        let mut solved = fit.calibration;
        // The short way round from the start.
        solved.lidar_yaw -= TAU * ((solved.lidar_yaw - start.lidar_yaw) / TAU).round();
        estimate.noise_scale = fit.noise_scale;

        for parameter in CalibrationParameter::ALL {
            let i = parameter as usize;
            let sigma = covariance[(i, i)].sqrt();
            estimate.verdicts[i] = match self.held(parameter, &course, &estimate) {
                Some(reason) => Verdict::Held(reason),
                None if sigma <= self.config.max_sigma[i] => Verdict::Observed { sigma },
                None => Verdict::Held(HeldReason::TooUncertain {
                    value: solved.get(parameter),
                    sigma,
                }),
            };
        }
        let observed = estimate
            .verdicts
            .map(|v| matches!(v, Verdict::Observed { .. }));
        let pick = |i: usize| if observed[i] { solved } else { *start }.to_array()[i];
        estimate.calibration = WheelLidarCalibration::from_array(std::array::from_fn(pick));
        estimate.covariance = Mat4::from_fn(|r, c| {
            if observed[r] && observed[c] {
                covariance[(r, c)]
            } else {
                0.0
            }
        });
        Ok(estimate)
    }

    /// Why `parameter` is held whatever its value; `estimate` has the verdicts
    /// of the parameters before it.
    fn held(
        &self,
        parameter: CalibrationParameter,
        course: &Course,
        estimate: &CalibrationEstimate,
    ) -> Option<HeldReason> {
        use CalibrationParameter::{LidarDelay, LidarYaw, TrackScale, WheelScale};
        let turned = course.heading_spread >= self.config.min_heading_spread;
        match parameter {
            LidarYaw | TrackScale if !turned => Some(HeldReason::TooLittleTurning),
            TrackScale if estimate.sigma(WheelScale).is_none() => Some(HeldReason::WheelScaleHeld),
            LidarDelay if !course.rated => Some(HeldReason::NoWheelRates),
            _ => None,
        }
    }

    /// Checks the order of `pairs` and sums up the drive. A match that fixed
    /// nothing is no evidence, and neither is a pair in which the wheels stood:
    /// such a pair only carries the heading on.
    fn course<'a>(
        &self,
        pairs: impl IntoIterator<Item = &'a MotionPair>,
    ) -> Result<Course<'a>, CalibrationError> {
        let mut course = Course {
            pairs: Vec::new(),
            distance: 0.0,
            heading_spread: 0.0,
            rated: true,
        };
        let mut last = None;
        let (mut heading, mut least, mut most) = (0.0f64, f64::INFINITY, f64::NEG_INFINITY);
        for pair in pairs {
            check_order(last.unwrap_or(f64::NEG_INFINITY), pair)?;
            last = Some(pair.end);
            let moved = self.axle_motion(pair);
            let from = heading;
            // Wheels of unequal size see turns on a straight drive.
            let lidar_turned = pair.information[(2, 2)] > 0.0;
            heading += if lidar_turned {
                planar_of(&pair.lidar)[2]
            } else {
                moved.z
            };
            if pair.rank == 0 || pair.stood() {
                continue;
            }
            least = least.min(from).min(heading);
            most = most.max(from).max(heading);
            course.distance += moved.x.hypot(moved.y);
            course.rated &= pair.rates.is_some();
            course.pairs.push(pair);
        }
        if last.is_none() {
            return Err(CalibrationError::NoPairs);
        }
        course.heading_spread = (most - least).max(0.0);
        Ok(course)
    }

    /// Twist of the axle that gives the motion of `pair` by the nominal wheels
    /// as one arc.
    fn axle_motion(&self, pair: &MotionPair) -> Vec3 {
        planar_log(&(self.axle.inverse() * pair.wheels * self.axle))
    }

    pub(super) fn term(&self, pair: &MotionPair) -> Term {
        let to_axle = planar_adjoint(&self.axle.inverse());
        let twist = |t: BodyTwist| to_axle * Vec3::new(t.vx, t.vy, t.wz);
        Term {
            lidar: pair.lidar,
            information: pair.information,
            rank: pair.rank,
            moved: self.axle_motion(pair),
            wheel_root: to_axle * pair.wheel_root,
            twists: pair.rates.map_or([Vec3::zeros(); 2], |r| r.map(twist)),
        }
    }

    /// The motion the lidar measured against the one the wheels predict at
    /// `at`.
    ///
    /// The axle moves by `exp(-d v0) exp(a) exp(d v1)`: the arc `a` of the
    /// wheels with the clock offset `d` taken off its start and added to its
    /// end, at the twists `v0` and `v1` there, all scaled.
    ///
    /// The scales multiply the noise of the wheels too, so plain least squares
    /// would make the wheels small to have less of it. The noise is therefore
    /// scaled in the covariance, and the Jacobian is that of the arc without
    /// it, as far as the error shows it (total least squares).
    pub(super) fn residual(&self, term: &Term, at: &WheelLidarCalibration) -> Residual {
        let delay = at.lidar_delay;
        let [before, after] = term.twists.map(|twist| at.scale_twist(&twist));
        let [first, last] = [before * -delay, after * delay];
        let [first_step, last_step] = [first, last].map(|arc| planar_exp(&arc));
        let [x, y] = self.config.lidar_position;
        let mount = self.axle.inverse() * planar_pose([x, y, at.lidar_yaw]);
        let predict = |step| mount.inverse() * first_step * step * last_step * mount;

        let arc = at.scale_twist(&term.moved);
        let step = planar_exp(&arc);
        let error = Vec3::from(planar_of(&(predict(step).inverse() * term.lidar)));
        let to_lidar = planar_adjoint(&mount.inverse());
        let scales = Mat3::from_diagonal(&at.scale_twist(&Vec3::repeat(1.0)));
        // The error splits into the likely noise of the wheels, `split` of it in
        // their standard deviations, and that of the match, `kept` of it. Their
        // squares add up to the inverse of the summed covariances, without the
        // inverse of an information that may be singular, and with no loss of
        // digits when one of the two is far noisier. A matrix out of range gives
        // NaN, which no fit accepts.
        let wheel_root = scales * term.wheel_root;
        let of_wheels = to_lidar * wheel_root;
        let shared = of_wheels.transpose() * term.information;
        let split = (Mat3::identity() + shared * of_wheels)
            .cholesky()
            .map_or(Mat3::repeat(f64::NAN), |factor| factor.solve(&shared));
        let kept = Mat3::identity() - of_wheels * split;
        let information = kept.transpose() * term.information * kept + split.transpose() * split;

        // The wheels without their likely noise, a small motion at the end.
        let likely = wheel_root * split;
        let step = step * planar_exp(&(likely * error));
        let turn = arc.z;
        let mut arc = planar_log(&step);
        // Not of its turn: on a straight drive the turn of the lidar, which is
        // noise too, would be all that is left, and the track could follow it
        // anywhere. The noise that stays in the column meets itself in the
        // error, and pulls to one side on average.
        arc.z = turn;
        let pull = (likely * to_lidar * Vec3::z()).z;
        let back = [step, last_step].map(|step| step.inverse());
        // Takes a small motion on the right of the arc to one of the lidar, as
        // `to_lidar` does on the right of the last step.
        let from_arc = to_lidar * planar_adjoint(&back[1]);
        // Scaling the arc by `1 + h` moves its end by `h arc`. Scaling only its
        // length moves it by `h` times its chord, seen from the end; the rest
        // of `h arc` is the turn. The steps of the clock offset scale too, but
        // that is left to the offset, which moves the prediction the same way.
        let turned = arc + Vec3::new(back[0].t.x, back[0].t.y, 0.0);
        let yaw = Vec3::z();
        let lidar = predict(step).inverse();
        // A small motion of the prediction moves the error the other way.
        let jacobian = -Jacobian::from_columns(&[
            yaw - planar_adjoint(&lidar) * yaw,
            from_arc * arc / at.wheel_scale,
            from_arc * turned / -at.track_scale,
            to_lidar * after - from_arc * planar_adjoint(&back[0]) * before,
        ]);
        Residual {
            error,
            jacobian,
            information,
            rank: term.rank,
            pull: Vec4::new(0.0, -pull / at.wheel_scale, pull / at.track_scale, 0.0),
            squared: error.dot(&(information * error)),
        }
    }

    /// Reweighted least squares from `at` until a step is shorter than
    /// `settled`; the noise scale and the weights follow each step.
    ///
    /// A prior holds each parameter at `start` with a standard deviation of one
    /// radian, ratio or second. That is far too weak to pull on a value worth
    /// taking, and keeps one that the drive does not show from running away and
    /// bending the others.
    fn fit(
        &self,
        terms: &[Term],
        kernel: &dyn RobustKernel,
        settled: f64,
        start: &WheelLidarCalibration,
        mut at: WheelLidarCalibration,
    ) -> Result<Fit, CalibrationError> {
        for _ in 0..MAX_ITERATIONS {
            let residuals: Vec<_> = terms.iter().map(|term| self.residual(term, &at)).collect();
            let noise_scale = noise_scale(&residuals);
            let mut hessian = Mat4::identity();
            let mut downhill = Vec4::from(start.to_array()) - Vec4::from(at.to_array());
            for residual in &residuals {
                let weighted = residual.weighted(kernel, noise_scale);
                downhill -= weighted * residual.error;
                hessian += weighted * residual.jacobian;
            }
            let Some(factor) = hessian.cholesky() else {
                break;
            };
            let step = factor.solve(&downhill);
            if step.dot(&downhill) < settled {
                return Ok(Fit {
                    calibration: at,
                    residuals,
                    noise_scale,
                    model: factor.inverse(),
                });
            }
            let step = step * (LONGEST_STEP / step.amax()).min(1.0);
            let next = Vec4::from(at.to_array()) + step;
            at = WheelLidarCalibration::from_array(next.into());
            if !at.is_usable() {
                break;
            }
        }
        Err(CalibrationError::NotConverged)
    }
}

/// Where a fit ended.
struct Fit {
    calibration: WheelLidarCalibration,
    residuals: Vec<Residual>,
    /// Squared scatter of the pairs over what their covariances promise.
    noise_scale: f64,
    /// Covariance if that scale holds for every pair.
    model: Mat4,
}

impl Fit {
    /// The covariance of a Cauchy fit, each parameter widened where the scatter
    /// of the pairs themselves shows more (Huber's sandwich): the pairs that it
    /// hangs on may be noisier than the others. The square of the bias adds to
    /// each variance: more pairs do not make it smaller. A variance is infinite
    /// where the pairs say nothing. `None` when a value is out of range.
    fn covariance(&self) -> Option<Mat4> {
        let mut curvature = Mat4::identity();
        let mut scatter = Mat4::zeros();
        let mut pull = Vec4::zeros();
        for residual in &self.residuals {
            let weighted = residual.weighted(&CauchyKernel, self.noise_scale);
            let score = weighted * residual.error;
            scatter += score * score.transpose();
            // The weight falls as the error grows, so on average the score
            // rises less than the weight says.
            let weight = CauchyKernel.weight(residual.squared / self.noise_scale, CHI2_95);
            let slope = 1.0 - 2.0 * (1.0 - weight) / residual.rank as f64;
            curvature += weighted * residual.jacobian * slope.max(0.0);
            pull += residual.pull * weight;
        }
        let bread = curvature.cholesky()?.inverse();
        let shown = bread * scatter * bread;
        let model = &self.model;
        let bias = model * pull;
        let widen = Vec4::from_fn(|i, _| (shown[(i, i)] / model[(i, i)]).max(1.0).sqrt());
        Some(Mat4::from_fn(|r, c| {
            if r == c && model[(r, r)] > PRIOR_ONLY {
                f64::INFINITY
            } else {
                let squared = if r == c { bias[r] * bias[r] } else { 0.0 };
                model[(r, c)] * widen[r] * widen[c] + squared
            }
        }))
    }
}

/// Squared scatter over what the information promises, from the median, which
/// slips do not move much.
fn noise_scale(residuals: &[Residual]) -> f64 {
    let ratio = |r: &Residual| r.squared / CHI2_MEDIAN[r.rank - 1];
    let mut ratios: Vec<f64> = residuals.iter().map(ratio).collect();
    let middle = ratios.len() / 2;
    let (_, median, _) = ratios.select_nth_unstable_by(middle, f64::total_cmp);
    median.max(LEAST_NOISE_SCALE)
}

/// `OutOfOrder` when `pair` starts before `last`, the end of the one before.
pub(super) fn check_order(last: f64, pair: &MotionPair) -> Result<(), CalibrationError> {
    if pair.start < last {
        return Err(CalibrationError::OutOfOrder {
            start: pair.start,
            last,
        });
    }
    Ok(())
}

/// A drive.
struct Course<'a> {
    /// Those that say something.
    pairs: Vec<&'a MotionPair>,
    /// By the nominal wheels.
    distance: f64,
    /// By the lidar.
    heading_spread: f64,
    /// Every pair has its wheel rates.
    rated: bool,
}

/// A pair, as the solve sees it.
pub(super) struct Term {
    lidar: SE3F64,
    information: Mat3,
    rank: usize,
    /// Twist of the axle over the pair, by the nominal wheels.
    moved: Vec3,
    /// `R` with the covariance `R Rᵀ` of `moved`, over a small motion of the
    /// axle at the end.
    wheel_root: Mat3,
    /// Twists of the axle at both ends, by the nominal wheels.
    twists: [Vec3; 2],
}

pub(super) struct Residual {
    /// `(x, y, yaw)`.
    pub(super) error: Vec3,
    pub(super) jacobian: Jacobian,
    pub(super) information: Mat3,
    rank: usize,
    /// Mean of the pull that `jacobian` gives on the parameters from the turn
    /// noise of the wheels in it.
    pull: Vec4,
    /// `error` squared, in standard deviations.
    pub(super) squared: f64,
}

impl Residual {
    /// Takes an error to its pull on the parameters.
    fn weighted(&self, kernel: &dyn RobustKernel, noise_scale: f64) -> SMatF64<4, 3> {
        let weight = kernel.weight(self.squared / noise_scale, CHI2_95);
        self.jacobian.transpose() * self.information * (weight / noise_scale)
    }
}
