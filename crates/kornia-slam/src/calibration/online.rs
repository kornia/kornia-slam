use std::collections::VecDeque;

use super::solver::check_order;
use super::{
    CalibrationError, CalibrationEstimate, CalibrationParameter, MotionPair, WheelLidarCalibration,
    WheelLidarSolver, WheelLidarSolverConfig,
};
use crate::config_check::{check_fields, is_positive};

/// Configuration of [`OnlineCalibration`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct OnlineCalibrationConfig {
    pub solver: WheelLidarSolverConfig,
    /// Most pairs kept, the latest ones.
    pub window: usize,
    /// Pairs between two solves.
    pub solve_every: usize,
    /// Most a value moves at one keyframe, in the order of
    /// [`CalibrationParameter`]: radians, ratio, ratio, seconds. A step must
    /// stay below what a scan match absorbs without a seam in the map.
    pub max_step: [f64; 4],
}

impl OnlineCalibrationConfig {
    pub fn new(solver: WheelLidarSolverConfig) -> Self {
        Self {
            solver,
            window: 300,
            solve_every: 5,
            max_step: [0.25f64.to_radians(), 0.005, 0.005, 0.005],
        }
    }
}

/// One value that moved, for the log.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationChange {
    pub parameter: CalibrationParameter,
    pub from: f64,
    pub to: f64,
    /// Where the bounded steps lead.
    pub target: f64,
}

/// What one pair did.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CalibrationUpdate {
    /// End of the pair, seconds: the keyframe from which the changes hold.
    pub time: f64,
    /// Every value that moved at this keyframe; empty when none did.
    pub changes: Vec<CalibrationChange>,
    /// The solve, when one was due. After an error the values stay.
    pub solve: Option<Result<CalibrationEstimate, CalibrationError>>,
}

/// Keeps a [`WheelLidarCalibration`] true during a drive, from the latest
/// pairs. A value moves only when the drive showed it, by a bounded step, at a
/// keyframe.
///
/// A solve is due every [`OnlineCalibrationConfig::solve_every`] pairs, and
/// runs inside [`Self::push`]: call it from a background thread.
#[derive(Debug, Clone)]
pub struct OnlineCalibration {
    pub(super) config: OnlineCalibrationConfig,
    solver: WheelLidarSolver,
    current: WheelLidarCalibration,
    pub(super) target: WheelLidarCalibration,
    pub(super) pairs: VecDeque<MotionPair>,
    /// End of the last pair, also of one not kept.
    last_end: f64,
    since_solve: usize,
}

impl OnlineCalibration {
    pub fn new(
        config: OnlineCalibrationConfig,
        start: WheelLidarCalibration,
    ) -> Result<Self, CalibrationError> {
        let solver = WheelLidarSolver::new(config.solver)?;
        check_fields(&[
            (config.window >= config.solver.min_pairs, "window"),
            (config.solve_every > 0, "solve_every"),
            (config.max_step.iter().all(|&s| is_positive(s)), "max_step"),
        ])
        .map_err(CalibrationError::InvalidConfig)?;
        if !start.is_usable() {
            return Err(CalibrationError::InvalidStart);
        }
        Ok(Self {
            config,
            solver,
            current: start,
            target: start,
            pairs: VecDeque::new(),
            last_end: f64::NEG_INFINITY,
            since_solve: 0,
        })
    }

    pub fn calibration(&self) -> &WheelLidarCalibration {
        &self.current
    }

    /// Adds the pair that ends at the newest keyframe. A pair in which the
    /// wheels stood is not kept and moves no value. A refused pair leaves
    /// everything as it was.
    ///
    /// # Errors
    ///
    /// When `pair` starts before the last one ended. A time far in the future
    /// so refuses every later pair: then start a new [`OnlineCalibration`] from
    /// [`Self::calibration`].
    pub fn push(&mut self, pair: MotionPair) -> Result<CalibrationUpdate, CalibrationError> {
        check_order(self.last_end, &pair)?;
        self.last_end = pair.end;
        let time = pair.end;
        if pair.stood() {
            return Ok(CalibrationUpdate {
                time,
                changes: Vec::new(),
                solve: None,
            });
        }
        if self.pairs.len() == self.config.window {
            self.pairs.pop_front();
        }
        self.pairs.push_back(pair);
        self.since_solve += 1;
        let solve = (self.since_solve == self.config.solve_every).then(|| {
            self.since_solve = 0;
            self.solver.solve(&self.pairs, &self.current)
        });
        if let Some(Ok(estimate)) = &solve {
            self.aim(estimate);
        }
        Ok(CalibrationUpdate {
            time,
            changes: self.step(),
            solve,
        })
    }

    /// Takes the observed values of `estimate` as the new target.
    pub(super) fn aim(&mut self, estimate: &CalibrationEstimate) {
        // On one heading a match along a corridor reads short, which looks like
        // a wheel radius or a delay.
        if estimate.heading_spread < self.config.solver.min_heading_spread {
            return;
        }
        // The radius also scales the turn, which it would spoil without the
        // track.
        let turn = estimate.sigma(CalibrationParameter::TrackScale);
        let observed = CalibrationParameter::ALL
            .into_iter()
            .filter(|p| turn.is_some() || *p != CalibrationParameter::WheelScale)
            .filter_map(|p| Some((p as usize, estimate.sigma(p)?)));
        let mut target = self.target.to_array();
        let solved = estimate.calibration.to_array();
        // A difference within the uncertainty is noise. The values belong
        // together, so one that moved takes the others with it.
        if observed
            .clone()
            .any(|(i, sigma)| (solved[i] - target[i]).abs() > sigma)
        {
            observed.for_each(|(i, _)| target[i] = solved[i]);
            self.target = WheelLidarCalibration::from_array(target);
        }
    }

    /// Moves every value towards its target, by one bounded step.
    fn step(&mut self) -> Vec<CalibrationChange> {
        let mut values = self.current.to_array();
        let mut changes = Vec::new();
        for parameter in CalibrationParameter::ALL {
            let i = parameter as usize;
            let (from, target) = (values[i], self.target.get(parameter));
            let most = self.config.max_step[i];
            values[i] = if (target - from).abs() <= most {
                target
            } else {
                from + most.copysign(target - from)
            };
            if values[i] != from {
                changes.push(CalibrationChange {
                    parameter,
                    from,
                    to: values[i],
                    target,
                });
            }
        }
        self.current = WheelLidarCalibration::from_array(values);
        changes
    }
}
