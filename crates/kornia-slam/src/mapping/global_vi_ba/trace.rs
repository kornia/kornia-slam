//! Report-only diagnostics of the LM loop, on when `trace` is set: per
//! accepted step its size by state block and the robust kernel's share, and
//! every [`PROBE_EVERY`] iterations the steps the same linearization gives
//! at lower damping, solved and costed but never applied. The solve's path
//! is the same with or without them.

use kornia_algebra::{SO3F64, Vec3F64};
use kornia_sensors::imu::PreintegratedImu;

use super::Solve;
use super::problem::State;
use super::reduced::{Linearization, Pattern};

/// Iterations between damping probes.
pub(super) const PROBE_EVERY: usize = 25;

/// Dampings a probe solves at besides the loop's own; 0 is Gauss-Newton.
const PROBE_LAMBDAS: [f64; 3] = [1e-12, 1e-15, 0.0];

/// One accepted LM step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct IterationTrace {
    pub iteration: usize,
    pub lambda: f64,
    pub gain: f64,
    /// Cost decrease of the step, and the decrease the damped model predicted.
    pub actual_decrease: f64,
    pub model_decrease: f64,
    pub step: StepSize,
    /// Cosine between this step's keyframe position changes and the last
    /// step's: near 1 when the loop creeps along one direction.
    pub position_cos_previous: f64,
    /// Active observations after the step, those past the kernel's knee, and
    /// the past-knee share of the visual cost.
    pub active_observations: usize,
    pub past_knee_observations: usize,
    pub past_knee_cost_share: f64,
}

/// The step one linearization gives at one damping, not applied.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StepProbe {
    pub iteration: usize,
    pub lambda: f64,
    /// Whether the damped system factorised; the rest is zero when not.
    pub factorised: bool,
    pub step: StepSize,
    pub model_decrease: f64,
    pub actual_decrease: f64,
}

/// Size of a step by state block: keyframe position (m) and rotation (°),
/// velocity (m/s), gyro (rad/s) and accel (m/s²) bias, landmark (m); RMS
/// over the keyframes or landmarks, and the largest.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StepSize {
    pub position_rms_m: f64,
    pub position_max_m: f64,
    pub rotation_rms_deg: f64,
    pub rotation_max_deg: f64,
    pub velocity_rms: f64,
    pub bias_gyro_rms: f64,
    pub bias_accel_rms: f64,
    pub landmark_rms_m: f64,
    pub landmark_max_m: f64,
}

/// World position of each keyframe.
fn positions(state: &State) -> Vec<Vec3F64> {
    state
        .keyframes
        .iter()
        .map(|kf| kf.pose_bw.inverse().translation)
        .collect()
}

fn rms_max(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut sum, mut max, mut n) = (0.0, 0.0f64, 0usize);
    for v in values {
        sum += v * v;
        max = max.max(v);
        n += 1;
    }
    ((sum / n.max(1) as f64).sqrt(), max)
}

/// The change from `from` to `to`, and the keyframe position changes.
pub(super) fn step_size(from: &State, to: &State) -> (StepSize, Vec<Vec3F64>) {
    let moves: Vec<Vec3F64> = positions(to)
        .iter()
        .zip(positions(from))
        .map(|(b, a)| *b - a)
        .collect();
    let (position_rms_m, position_max_m) = rms_max(moves.iter().map(|d| d.length()));
    let pairs = || from.keyframes.iter().zip(&to.keyframes);
    let (rotation_rms, rotation_max) = rms_max(pairs().map(|(a, b)| {
        SO3F64::from_matrix(&(a.pose_bw.rotation.transpose() * b.pose_bw.rotation))
            .log()
            .length()
    }));
    let (landmark_rms_m, landmark_max_m) = rms_max(
        from.landmarks
            .iter()
            .zip(&to.landmarks)
            .map(|(a, b)| (*b - *a).length()),
    );
    let size = StepSize {
        position_rms_m,
        position_max_m,
        rotation_rms_deg: rotation_rms.to_degrees(),
        rotation_max_deg: rotation_max.to_degrees(),
        velocity_rms: rms_max(pairs().map(|(a, b)| (b.velocity - a.velocity).length())).0,
        bias_gyro_rms: rms_max(pairs().map(|(a, b)| (b.bias.gyro - a.bias.gyro).length())).0,
        bias_accel_rms: rms_max(pairs().map(|(a, b)| (b.bias.accel - a.bias.accel).length())).0,
        landmark_rms_m,
        landmark_max_m,
    };
    (size, moves)
}

/// Cosine of two stacked position-change vectors; NaN when either is empty
/// or zero.
pub(super) fn cosine(a: &[Vec3F64], b: &[Vec3F64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += x.dot(*y);
        aa += x.dot(*x);
        bb += y.dot(*y);
    }
    ab / (aa * bb).sqrt()
}

impl Solve<'_, '_> {
    /// Active observations, those past the kernel's knee and their share of
    /// the visual cost at `state`.
    pub(super) fn knee_share(&self, state: &State) -> (usize, usize, f64) {
        let (mut active, mut past, mut past_cost, mut total) = (0, 0, 0.0, 0.0);
        for o in (0..self.problem.observations.len()).filter(|&o| self.problem.is_active(o)) {
            let (cost, past_knee) = self.problem.observation_cost_split(o, state, self.layout);
            active += 1;
            total += cost;
            if past_knee {
                past += 1;
                past_cost += cost;
            }
        }
        (active, past, past_cost / total)
    }

    /// The steps `linearization` gives at the loop's damping `lambda` and at
    /// each of [`PROBE_LAMBDAS`]: size, model and actual cost decrease.
    pub(super) fn probe(
        &self,
        linearization: &Linearization<'_>,
        pattern: &Pattern,
        pims: &[PreintegratedImu],
        cost: f64,
        lambda: f64,
        iteration: usize,
    ) {
        let mut probes = self.probes.borrow_mut();
        for lambda in std::iter::once(lambda).chain(PROBE_LAMBDAS) {
            let system = linearization.assemble(pattern, lambda);
            let Ok((dx, dc)) = system.solve(pattern) else {
                probes.push(StepProbe {
                    iteration,
                    lambda,
                    factorised: false,
                    ..StepProbe::default()
                });
                continue;
            };
            let (dl, landmark_model) = linearization.landmark_steps(lambda, &dx, &dc);
            let candidate = linearization.state.retracted(&dx, &dl, &dc);
            // The integrations the loop would judge the step with.
            let candidate_pims = if self.imu.reintegrates() {
                Some(self.imu.integrate_all(self.edges, &candidate, self.layout))
            } else {
                self.imu
                    .refreshed(self.edges, pims, &candidate)
                    .map(|(p, _)| p)
            };
            let candidate_cost = self.cost(&candidate, candidate_pims.as_deref().unwrap_or(pims));
            probes.push(StepProbe {
                iteration,
                lambda,
                factorised: true,
                step: step_size(linearization.state, &candidate).0,
                model_decrease: 0.5 * (system.model_decrease(lambda, &dx, &dc) + landmark_model),
                actual_decrease: cost - candidate_cost,
            });
        }
    }
}
