//! Levenberg-Marquardt over the window, landmarks eliminated by their 3×3
//! Schur complement, the reduced system factored by a dense Cholesky on the
//! calling thread (Basalt `sqrt_keypoint_vio.cpp:1012-1396`).

use kornia_algebra::SVecF64;
use kornia_factors::reprojection::AnchoredLandmark;

use super::landmarks::{LandmarkId, LandmarkStore};
use super::linearize::{Linearization, VarKind, linearize, reduce, trial_cost};
use super::state::{FrameId, POSE_DOF, PoseWithLin, STATE_DOF, StateWithLin};
use super::window::Window;
use crate::solver::lm::{DampedScratch, damped_solve, lambda_after_accept, lambda_after_reject};

/// How one solve went.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct SolveReport {
    /// Steps tried, accepted or rejected (at most `lm_iterations + 1`).
    pub attempts: usize,
    pub rejected: usize,
    pub converged: bool,
    /// The damped system would not factor: the states keep the prediction.
    pub failed: bool,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub landmarks_fixed: usize,
    /// Visual rows per camera and their Huber cost, at the final values.
    pub rows: [usize; 2],
    pub vision_cost: f64,
}

/// Buffers a solve reuses from frame to frame.
#[derive(Default)]
pub(crate) struct SolveScratch {
    lin: Linearization,
    damped: DampedScratch,
    increment: Vec<f64>,
    /// Each block's landmark step for `increment`.
    landmark_steps: Vec<SVecF64<3>>,
    /// The prior's deltas of each trial cost.
    delta: Vec<f64>,
    backup: Snapshot,
    start: Snapshot,
}

/// A copy of everything a step moves.
#[derive(Clone, Default)]
struct Snapshot {
    states: Vec<(FrameId, StateWithLin)>,
    poses: Vec<(FrameId, PoseWithLin)>,
    landmarks: Vec<(LandmarkId, AnchoredLandmark)>,
}

impl Snapshot {
    fn save(&mut self, window: &Window) {
        self.states.clear();
        self.states
            .extend(window.states.iter().map(|(k, v)| (*k, *v)));
        self.poses.clear();
        self.poses
            .extend(window.poses.iter().map(|(k, v)| (*k, *v)));
        self.landmarks.clear();
        self.landmarks
            .extend(window.landmarks.iter().map(|(id, lm)| (*id, lm.value)));
    }

    fn restore(&self, window: &mut Window) {
        for (id, state) in &self.states {
            window.states.insert(*id, *state);
        }
        for (id, pose) in &self.poses {
            window.poses.insert(*id, *pose);
        }
        for (id, value) in &self.landmarks {
            if let Some(lm) = window.landmarks.get_mut(*id) {
                lm.value = *value;
            }
        }
    }
}

/// Applies the pose step `inc` (in `lin.order`) and each landmark's step.
fn apply_step(window: &mut Window, lin: &Linearization, inc: &[f64], steps: &[SVecF64<3>]) {
    for entry in lin.order.entries() {
        let o = entry.offset;
        match entry.kind {
            VarKind::State => {
                if let Some(state) = window.states.get_mut(&entry.id) {
                    state.apply_increment(&SVecF64::<STATE_DOF>::from_fn(|r, _| inc[o + r]));
                }
            }
            VarKind::Pose => {
                if let Some(pose) = window.poses.get_mut(&entry.id) {
                    pose.apply_increment(&SVecF64::<POSE_DOF>::from_fn(|r, _| inc[o + r]));
                }
            }
        }
    }
    for ((id, _), step) in lin.blocks[..lin.used_blocks].iter().zip(steps) {
        apply_landmark_step(&mut window.landmarks, *id, step);
    }
}

pub(super) fn apply_landmark_step(store: &mut LandmarkStore, id: LandmarkId, step: &SVecF64<3>) {
    if let Some(lm) = store.get_mut(id) {
        lm.value.bearing[0] += step[0];
        lm.value.bearing[1] += step[1];
        // ρ < 0 has no rows and would hold the landmark fixed (Basalt clamps
        // the same way).
        lm.value.inverse_distance = (lm.value.inverse_distance + step[2]).max(0.0);
    }
}

/// The decrease `l = −gᵀδ − ½ δᵀHδ` the undamped quadratic model predicts
/// for the pose step `inc` and the landmark steps (`imu_block.hpp:210-222`):
/// prior and IMU from `lin.base`, each landmark's rows from its block.
fn model_decrease(lin: &Linearization, inc: &[f64], steps: &[SVecF64<3>]) -> f64 {
    let n = inc.len();
    let h = &lin.base.h;
    let quadratic: f64 = (0..n)
        .map(|r| inc[r] * (0..n).map(|c| h[(r, c)] * inc[c]).sum::<f64>())
        .sum();
    let linear: f64 = (0..n).map(|r| lin.base.b[r] * inc[r]).sum();
    let landmarks: f64 = lin.blocks[..lin.used_blocks]
        .iter()
        .zip(steps)
        .map(|((_, block), step)| block.model_decrease(inc, step))
        .sum();
    -linear - 0.5 * quadratic + landmarks
}

/// The damped pose step at λ, the landmarks eliminated with the same
/// damping; λ rises as on a reject up to 3 times when the damped system does
/// not factor (`:1207-1227`). `false` when it never does.
fn damped_step(
    scratch: &mut SolveScratch,
    lambda: &mut f64,
    vee: &mut f64,
    lambda_min: f64,
) -> bool {
    for _ in 0..=3 {
        reduce(&mut scratch.lin, *lambda, lambda_min);
        if damped_solve(
            &scratch.lin.system,
            &mut scratch.damped,
            &mut scratch.increment,
            *lambda,
            lambda_min,
        ) {
            let lin = &scratch.lin;
            scratch.landmark_steps.clear();
            scratch.landmark_steps.extend(
                lin.blocks[..lin.used_blocks]
                    .iter()
                    .map(|(_, block)| block.back_substitute(&scratch.increment)),
            );
            return true;
        }
        (*lambda, *vee) = lambda_after_reject(*lambda, *vee);
    }
    false
}

/// After a rejected step: `Some(converged)` to stop. Past `λ_max` the solve
/// gave up, which is never convergence.
pub(super) fn stop_after_reject(lambda: f64, lambda_max: f64, max_step: f64) -> Option<bool> {
    if lambda > lambda_max {
        Some(false)
    } else if max_step < 1e-4 {
        Some(true)
    } else {
        None
    }
}

/// The LM loop: Basalt's step acceptance and stopping rules. A landmark
/// none of whose rows could be formed in the last linearization leaves the
/// window: it has no information and would stay fixed until its host goes.
pub(crate) fn optimize(window: &mut Window, scratch: &mut SolveScratch) -> SolveReport {
    let report = levenberg_marquardt(window, scratch);
    let lin = &scratch.lin;
    for (id, block) in &lin.blocks[..lin.used_blocks] {
        if block.rows() == 0 {
            window.landmarks.remove(*id);
        }
    }
    report
}

fn levenberg_marquardt(window: &mut Window, scratch: &mut SolveScratch) -> SolveReport {
    let tuning = window.tuning;
    let mut report = SolveReport::default();
    let mut lambda = tuning.lm_lambda_initial;
    let mut vee = 2.0;
    scratch.start.save(window);
    if linearize(window, &mut scratch.lin).is_err() {
        report.failed = true;
        return report;
    }
    let mut current = scratch.lin.cost.total();
    let (initial_rows, initial_vision) = (scratch.lin.cost.rows, scratch.lin.cost.vision);
    report.rows = initial_rows;
    report.vision_cost = initial_vision;
    report.initial_cost = current;
    report.landmarks_fixed = scratch.lin.fixed_landmarks;
    let mut iteration = 0;
    while iteration <= tuning.lm_iterations {
        if !damped_step(scratch, &mut lambda, &mut vee, tuning.lm_lambda_min) {
            // The states go back to the prediction, and so do the visual
            // diagnostics of an accepted step.
            scratch.start.restore(window);
            report.failed = true;
            report.final_cost = report.initial_cost;
            report.rows = initial_rows;
            report.vision_cost = initial_vision;
            return report;
        }
        let max_step = scratch
            .increment
            .iter()
            .chain(scratch.landmark_steps.iter().flat_map(|s| s.iter()))
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let decrease = model_decrease(&scratch.lin, &scratch.increment, &scratch.landmark_steps);
        scratch.backup.save(window);
        apply_step(
            window,
            &scratch.lin,
            &scratch.increment,
            &scratch.landmark_steps,
        );
        let evaluated = trial_cost(window, &scratch.lin, &mut scratch.delta);
        let next = evaluated.total();
        let actual = current - next;
        let quality = actual / decrease;
        report.attempts += 1;
        iteration += 1;
        if decrease > 0.0 && quality > 0.0 && next.is_finite() {
            lambda = lambda_after_accept(lambda, quality, tuning.lm_lambda_min);
            vee = 2.0;
            current = next;
            report.rows = evaluated.rows;
            report.vision_cost = evaluated.vision;
            if (actual > 0.0 && actual < 1e-6) || max_step < 1e-4 {
                report.converged = true;
                break;
            }
            if iteration > tuning.lm_iterations {
                break;
            }
            if linearize(window, &mut scratch.lin).is_err() {
                break;
            }
            // The new linearization may keep other rows: compare against it.
            current = scratch.lin.cost.total();
            report.landmarks_fixed = report.landmarks_fixed.max(scratch.lin.fixed_landmarks);
        } else {
            scratch.backup.restore(window);
            report.rejected += 1;
            (lambda, vee) = lambda_after_reject(lambda, vee);
            if let Some(converged) = stop_after_reject(lambda, tuning.lm_lambda_max, max_step) {
                report.converged = converged;
                break;
            }
        }
    }
    report.final_cost = current;
    report
}
