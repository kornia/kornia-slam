//! The local VI-BA with online calibration states: the states' columns
//! border the reduced keyframe system (offline: visloc's drift states,
//! VINS-Fusion's extrinsic). The keyframe part of every linearization is
//! [`build_reduced_system`] on the inputs under the current calibration, so
//! the plain solve's code is not touched; this module adds the border, the
//! LM loop over keyframes, points and states, and the gate.

#[cfg(test)]
use std::cell::Cell;

use kornia_algebra::SO3F64;

use super::*;
use crate::mapping::ba::calibration_states::{
    Calibration, GYRO_STEP, GyroIntrinsics, Layout, PriorRow, ROTATION_STEP_RAD, corrected_samples,
    imu_t_bc_with_offset, online_prior_rows,
};
use crate::mapping::ba::online_calibration::{
    CalibrationStamp, OnlineCalibrationConfig, OnlineCalibrationInput, OnlineCalibrationState,
    SolveLog, gate_open,
};
use crate::mapping::map::ImuFactor as MapImuFactor;

const KF_DOF: usize = 15;

#[cfg(test)]
thread_local! {
    /// Calibrated solves run on this thread, for the test that the default
    /// path never reaches them.
    pub(crate) static CALIBRATED_SOLVES: Cell<usize> = const { Cell::new(0) };
}

/// What a calibrated solve returns besides [`ViBaResult`].
#[derive(Debug, Clone)]
pub(crate) struct CalibratedOutcome {
    /// The estimate the next solve starts from: the input's when gated.
    pub(crate) next: OnlineCalibrationState,
    /// The gate held the states: no column, the carried values as constants.
    pub(crate) gated: bool,
    /// Columns the states added to the reduced system.
    pub(crate) columns: usize,
    /// With the gyro state on, IMU edges without raw samples; any holds the
    /// gyro state out of the solve.
    pub(crate) edges_without_samples: usize,
}

/// [`visual_inertial_bundle_adjust`] with the calibration states of `input`:
/// the result, and the state the next solve starts from (the input's when
/// the gate held the states).
///
/// # Errors
/// As [`visual_inertial_bundle_adjust`]. The rig is at most the 256 cameras
/// an observation's camera index can name (`validate_rig`), so the border
/// is at most `4 · 256 + 6` columns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn visual_inertial_bundle_adjust_calibrated(
    keyframes: &[ViBaKeyframe],
    points: &[Vec3F64],
    observations: &[BaObservation],
    imu_edges: &[ImuFactor],
    wheel_edges: &[WheelOdomFactor],
    stationary_edges: &[StationaryFactor],
    camera: &PinholeCamera,
    params: &ViBaParams,
    input: &OnlineCalibrationInput<'_>,
) -> Result<(ViBaResult, CalibratedOutcome), ViBaError> {
    #[cfg(test)]
    CALIBRATED_SOLVES.with(|count| count.set(count.get() + 1));
    let kf_local = free_keyframe_slots(
        keyframes,
        observations,
        imu_edges,
        wheel_edges,
        stationary_edges,
    );
    let solve = CalibratedSolve::new(keyframes, &kf_local, params, input);
    solve_calibrated(
        keyframes,
        points,
        observations,
        (imu_edges, wheel_edges, stationary_edges),
        (camera, params),
        input,
        (&solve, &kf_local),
    )
}

/// The calibrated solve with its states and gate decided; `kf_local` as
/// [`free_keyframe_slots`] numbers the keyframes.
fn solve_calibrated(
    keyframes: &[ViBaKeyframe],
    points: &[Vec3F64],
    observations: &[BaObservation],
    (imu_edges, wheel_edges, stationary_edges): (
        &[ImuFactor],
        &[WheelOdomFactor],
        &[StationaryFactor],
    ),
    (camera, params): (&PinholeCamera, &ViBaParams),
    input: &OnlineCalibrationInput<'_>,
    (solve, kf_local): (&CalibratedSolve<'_>, &[i64]),
) -> Result<(ViBaResult, CalibratedOutcome), ViBaError> {
    validate_inputs(keyframes.len(), observations, imu_edges, params)?;
    let at_focal = solve.depths_at_applied_focal(observations, params);
    let observations = at_focal.as_deref().unwrap_or(observations);
    let n_kf = keyframes.len();
    let point_local = free_point_slots(observations, points.len());
    let n_free_kf = kf_local.iter().filter(|&&x| x >= 0).count();
    let n_free_pts = point_local.iter().filter(|&&x| x >= 0).count();
    let wheel_info = wheel_information(wheel_edges, n_kf)?;
    let stationary_info = stationary_information(stationary_edges, n_kf)?;
    if n_free_kf == 0 {
        return Err(ViBaError::NoFreeVariables);
    }

    let mut xyz: Vec<Vec3F64> = points.to_vec();
    let rows = stereo_rows(
        solve,
        keyframes,
        &mut xyz,
        observations,
        &point_local,
        params,
    );
    let window = Window {
        observations,
        depth_on: &rows.depth_on,
        kf_local,
        point_local: &point_local,
        n_free_kf,
        n_free_pts,
        wheel_edges,
        wheel_info: &wheel_info,
        stationary_edges,
        stationary_info: &stationary_info,
        prior: prior_slot(params, imu_edges, kf_local).zip(params.prior.as_ref()),
    };
    let mut iterate = Iterate::start(solve, keyframes, xyz, imu_edges, (params, camera));
    let report = levenberg_marquardt(solve, &window, &mut iterate, imu_edges, (params, camera))?;
    Ok(finish(
        solve,
        &window,
        &iterate,
        (keyframes, points, imu_edges),
        (params, camera, input),
        (report, &rows),
    ))
}

/// The input checks of the plain solve.
fn validate_inputs(
    n_kf: usize,
    observations: &[BaObservation],
    imu_edges: &[ImuFactor],
    params: &ViBaParams,
) -> Result<(), ViBaError> {
    if params.depth_gate_factor.is_nan() || params.depth_gate_factor <= 0.0 {
        return Err(ViBaError::InvalidDepthGateFactor(params.depth_gate_factor));
    }
    let sigmas = &params.observation_sigma_px;
    if !sigmas.is_empty()
        && (sigmas.len() != observations.len()
            || !sigmas
                .iter()
                .all(|s| s.is_finite() && *s >= MIN_OBSERVATION_SIGMA_PX))
    {
        return Err(ViBaError::InvalidObservationSigma {
            len: sigmas.len(),
            observations: observations.len(),
        });
    }
    for edge in imu_edges {
        if edge.from_idx >= n_kf || edge.to_idx >= n_kf {
            return Err(ViBaError::ImuFactorOutOfRange(edge.from_idx, edge.to_idx));
        }
    }
    Ok(())
}

/// Which stereo depth rows enter the solve, after the landmark re-seed.
struct StereoRows {
    depth_on: Vec<bool>,
    /// Rows the depth gate held out, and those dropped for the focal state.
    depth_rows_gated: usize,
    points_reseeded: usize,
}

/// The re-seed and the depth gate of the plain solve, with every row out
/// while the focal state is estimated.
fn stereo_rows(
    solve: &CalibratedSolve<'_>,
    keyframes: &[ViBaKeyframe],
    xyz: &mut [Vec3F64],
    observations: &[BaObservation],
    point_local: &[i64],
    params: &ViBaParams,
) -> StereoRows {
    let point_free: Vec<bool> = point_local.iter().map(|&j| j >= 0).collect();
    // The re-seed moves landmarks onto stereo depths: without their rows
    // nothing in the solve would check that move.
    let points_reseeded = if solve.drops_depth_rows() {
        0
    } else {
        reseed_walked_landmarks(
            keyframes,
            xyz,
            observations,
            &point_free,
            params.depth_gate_factor,
        )
    };
    let (mut depth_on, mut depth_rows_gated) =
        depth_gate(keyframes, xyz, observations, params.depth_gate_factor);
    if solve.drops_depth_rows() {
        depth_rows_gated += depth_on.iter().filter(|&&on| on).count();
        depth_on.fill(false);
    }
    StereoRows {
        depth_on,
        depth_rows_gated,
        points_reseeded,
    }
}

/// One state of the LM loop: the window's keyframes and points, the
/// calibration, and what the calibration makes of the inputs.
struct Iterate {
    kfs: Vec<ViBaKeyframe>,
    se3s: Vec<SE3F32>,
    xyz: Vec<Vec3F64>,
    calib: Calibration,
    /// The IMU edges re-integrated at `calib`, when the layout re-integrates.
    cal_edges: Option<Vec<ImuFactor>>,
    /// Boxed: the LM loop swaps it with a spare without copying it.
    applied: Box<Applied>,
}

impl Iterate {
    fn start(
        solve: &CalibratedSolve<'_>,
        keyframes: &[ViBaKeyframe],
        xyz: Vec<Vec3F64>,
        imu_edges: &[ImuFactor],
        (params, camera): (&ViBaParams, &PinholeCamera),
    ) -> Self {
        let kfs = keyframes.to_vec();
        let se3s = kfs.iter().map(|kf| pose_to_se3(&kf.pose)).collect();
        let calib = solve.previous.clone();
        let cal_edges = solve.reintegrated_edges(imu_edges, &kfs, &calib);
        let mut applied = Box::new(Applied::new(params, camera));
        solve.apply(params, camera, &calib, &mut applied);
        Self {
            kfs,
            se3s,
            xyz,
            calib,
            cal_edges,
            applied,
        }
    }

    fn state(&self) -> SystemState<'_> {
        SystemState {
            kfs: &self.kfs,
            se3s: &self.se3s,
            xyz: &self.xyz,
        }
    }

    /// The window's inputs under this calibration.
    fn inputs<'b>(
        &'b self,
        window: &'b Window<'_>,
        imu_edges: &'b [ImuFactor],
    ) -> SystemInputs<'b> {
        window.inputs(
            &self.applied,
            self.cal_edges.as_deref().unwrap_or(imu_edges),
        )
    }
}

/// What the LM loop reports besides the state it leaves.
struct LmReport {
    iterations: usize,
    converged: bool,
    final_cost: f64,
    initial_cost: f64,
    cheirality_rejections: usize,
    cheirality_points_held: usize,
}

/// A trial the loop does not score: λ grows as for a rising cost.
enum Refused {
    Calibration,
    Cheirality,
}

/// Levenberg-Marquardt over keyframes, points and calibration states from
/// `iterate`, as the plain solve iterates; `iterate` is left at the last
/// accepted state.
fn levenberg_marquardt(
    solve: &CalibratedSolve<'_>,
    window: &Window<'_>,
    iterate: &mut Iterate,
    imu_edges: &[ImuFactor],
    (params, camera): (&ViBaParams, &PinholeCamera),
) -> Result<LmReport, ViBaError> {
    let mut report = LmReport {
        iterations: 0,
        converged: false,
        final_cost: f64::MAX,
        initial_cost: f64::MAX,
        cheirality_rejections: 0,
        cheirality_points_held: 0,
    };
    let mut lambda = params.initial_lambda;
    let mut vis_inlier = vec![false; window.observations.len()];
    let mut spare = iterate.applied.clone();
    // As the plain solve: faer's global parallelism, buffers reused.
    let mut dense = DenseLlt::new(
        window.n_free_kf * KF_DOF + solve.columns(),
        faer::get_global_parallelism(),
    );
    for _iter in 0..params.max_iterations {
        report.iterations += 1;
        let is_first_iter = report.iterations == 1;
        let (system, border) = solve.build(
            &iterate.inputs(window, imu_edges),
            &iterate.state(),
            (params, camera, &iterate.calib),
            lambda,
            (&mut vis_inlier, is_first_iter),
            &[],
        );
        if report.initial_cost == f64::MAX {
            report.initial_cost = system.cost;
        }
        let cost = system.cost as f32;
        let d_full = match damped_step(&mut dense, system.m_mat, &system.m_vec, lambda) {
            Ok(d_full) => d_full,
            Err(e) => {
                lambda *= 10.0;
                if lambda > 1e10 {
                    return Err(ViBaError::CholeskyFailed(e));
                }
                continue;
            }
        };
        let d_point = back_substitute(
            &system.vis,
            &system.c_inv,
            border.as_ref(),
            &d_full,
            window.n_free_pts,
        );
        let trial = trial_step(
            solve,
            window,
            iterate,
            (&d_full, &d_point),
            (&vis_inlier, spare),
            imu_edges,
            (params, camera),
        );
        let trial = match trial {
            Ok((trial, held)) => {
                report.cheirality_points_held += held;
                trial
            }
            Err((refused, held, applied)) => {
                spare = applied;
                report.cheirality_points_held += held;
                if matches!(refused, Refused::Cheirality) {
                    report.cheirality_rejections += 1;
                }
                lambda *= 10.0;
                if lambda > 1e10 {
                    break;
                }
                continue;
            }
        };
        let mut new_cost_f64 = system_cost(&trial.inputs(window, imu_edges), &trial.state());
        if solve.columns() > 0 {
            new_cost_f64 += prior_cost(solve, &trial.calib);
        }
        let new_cost = new_cost_f64 as f32;

        if new_cost < cost {
            let rel = if window.prior.is_some() {
                // As the plain solve: without its constant a prior's cost can
                // be zero or negative.
                (cost - new_cost) as f64 / (cost as f64).abs().max(1.0)
            } else if cost > 1e-12 {
                (cost - new_cost) as f64 / cost as f64
            } else {
                0.0
            };
            spare = std::mem::replace(iterate, trial).applied;
            report.final_cost = new_cost as f64;
            lambda = (lambda / 3.0).max(1e-8);
            if rel < params.cost_tolerance {
                report.converged = true;
                break;
            }
        } else {
            spare = trial.applied;
            lambda *= 10.0;
            if lambda > 1e10 {
                break;
            }
        }
    }
    Ok(report)
}

/// The step of the reduced system with Marquardt damping and symmetrization
/// as the plain solve, over the calibration columns too.
fn damped_step(
    dense: &mut DenseLlt,
    mut m_mat: Mat<f64>,
    m_vec: &[f64],
    lambda: f64,
) -> Result<Vec<f64>, String> {
    let dim = m_vec.len();
    for d in 0..dim {
        let diag = m_mat[(d, d)].max(MIN_DAMPING_FLOOR);
        m_mat[(d, d)] += lambda * diag;
    }
    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = 0.5 * (m_mat[(i, j)] + m_mat[(j, i)]);
            m_mat[(i, j)] = avg;
            m_mat[(j, i)] = avg;
        }
    }
    dense
        .factor(&m_mat)
        .and_then(|()| dense.solve_column(m_vec))
        .map(<[f64]>::to_vec)
        .map_err(|e| format!("{e:?}"))
}

/// `iterate` moved by the keyframe and state steps `d_full` and the point
/// steps `d_point`, under the trial calibration (applied into the spare
/// `applied`, handed back on a refusal), with its landmarks held in front of
/// their cameras; refused when the calibration is not admissible or a Huber
/// inlier still flips. Also returns the landmarks the cheirality check held.
#[allow(clippy::type_complexity)]
fn trial_step(
    solve: &CalibratedSolve<'_>,
    window: &Window<'_>,
    iterate: &Iterate,
    (d_full, d_point): (&[f64], &[SVecF64<3>]),
    (vis_inlier, mut applied): (&[bool], Box<Applied>),
    imu_edges: &[ImuFactor],
    (params, camera): (&ViBaParams, &PinholeCamera),
) -> Result<(Iterate, usize), (Refused, usize, Box<Applied>)> {
    let (kfs, se3s) = retract_keyframes(&iterate.kfs, &iterate.se3s, window.kf_local, d_full);
    let mut xyz = iterate.xyz.clone();
    for (i, &xli) in window.point_local.iter().enumerate() {
        if let Ok(x) = usize::try_from(xli) {
            let dp = d_point[x];
            xyz[i].x += dp[0];
            xyz[i].y += dp[1];
            xyz[i].z += dp[2];
        }
    }
    let calib = if solve.columns() > 0 {
        iterate
            .calib
            .retracted(&d_full[window.n_free_kf * KF_DOF..])
    } else {
        iterate.calib.clone()
    };
    if !calib.is_admissible(&solve.layout) {
        return Err((Refused::Calibration, 0, applied));
    }
    solve.apply(params, camera, &calib, &mut applied);
    let cheirality = trial_cheirality(
        window.observations,
        (&iterate.applied, &applied),
        (vis_inlier, window.point_local),
        (&iterate.kfs, &iterate.xyz),
        &kfs,
        &mut xyz,
    );
    if cheirality.refuse {
        return Err((Refused::Cheirality, cheirality.points_held, applied));
    }
    let cal_edges = solve.reintegrated_edges(imu_edges, &kfs, &calib);
    Ok((
        Iterate {
            kfs,
            se3s,
            xyz,
            calib,
            cal_edges,
            applied,
        },
        cheirality.points_held,
    ))
}

/// The result at `iterate`: the free keyframes and points it moved, the
/// newest marginal and residuals the plain solve reports, and the state the
/// next solve starts from.
fn finish(
    solve: &CalibratedSolve<'_>,
    window: &Window<'_>,
    iterate: &Iterate,
    (keyframes, points, imu_edges): (&[ViBaKeyframe], &[Vec3F64], &[ImuFactor]),
    (params, camera, input): (&ViBaParams, &PinholeCamera, &OnlineCalibrationInput<'_>),
    (report, rows): (LmReport, &StereoRows),
) -> (ViBaResult, CalibratedOutcome) {
    let kf_local = window.kf_local;
    let inputs = iterate.inputs(window, imu_edges);
    let state = iterate.state();
    let newest_marginal = if params.newest_marginal {
        kf_local
            .last()
            .and_then(|&newest| usize::try_from(newest).ok())
            .and_then(|newest| {
                let information =
                    solve.undamped_information(&inputs, &state, (params, camera, &iterate.calib));
                newest_marginal_covariance(&information, newest * KF_DOF)
            })
    } else {
        None
    };
    let residuals = if params.report_residuals {
        final_residuals(&inputs, &state)
    } else {
        Vec::new()
    };
    let out_kfs: Vec<ViBaKeyframe> = keyframes
        .iter()
        .zip(kf_local)
        .zip(&iterate.kfs)
        .map(|((given, &l), solved)| if l >= 0 { solved } else { given }.clone())
        .collect();
    let out_pts: Vec<Vec3F64> = points
        .iter()
        .zip(window.point_local)
        .zip(&iterate.xyz)
        .map(|((&given, &x), &solved)| if x >= 0 { solved } else { given })
        .collect();

    let gated = !solve.free;
    let next = input
        .start
        .advanced(&input.config, &solve.layout, &iterate.calib, gated);
    debug_eprintln!(
        "{}",
        SolveLog {
            gated,
            speed: solve.oldest_free_speed,
            free: solve.free_keyframes,
            layout: &solve.layout,
            values: &iterate.calib,
            ba_norm: (0..out_kfs.len())
                .rev()
                .find(|&i| kf_local[i] >= 0)
                .map_or(f64::NAN, |i| out_kfs[i].bias.accel.length()),
            reintegrated: iterate.cal_edges.as_ref().map_or(0, Vec::len),
        }
        .line(next.solves())
    );
    let result = ViBaResult {
        keyframes: out_kfs,
        points: out_pts,
        iterations: report.iterations,
        converged: report.converged,
        final_cost: report.final_cost,
        initial_cost: report.initial_cost,
        depth_rows_gated: rows.depth_rows_gated,
        points_reseeded: rows.points_reseeded,
        cheirality_rejections: report.cheirality_rejections,
        cheirality_points_held: report.cheirality_points_held,
        newest_marginal,
        residuals,
    };
    (
        result,
        CalibratedOutcome {
            next,
            gated,
            columns: solve.columns(),
            edges_without_samples: solve.edges_without_samples,
        },
    )
}

/// The boundary edge as a calibrated solve reads it, for the marginal prior
/// that stands in for it.
pub(crate) struct CalibratedBoundary {
    /// The solve's parameters with the calibrated extrinsic.
    pub(crate) params: ViBaParams,
    pub(crate) edge: ImuFactor,
    /// The calibration a prior formed from them is stamped with.
    pub(crate) stamp: CalibrationStamp,
    /// The solve re-integrates its IMU edges (the gyro state).
    pub(crate) reintegrates: bool,
}

/// `params` and the boundary `edge` (entry `e` of the solve's IMU edges)
/// under the calibration `input.start` carries: the extrinsic with its
/// primary rotation offset, the edge re-integrated at its gyro state when the
/// solve re-integrates (`gate_open`, see [`CalibratedSolve::reintegrates`]).
/// A calibrated solve reads the edge there, so the marginal prior that stands
/// in for it is formed there too.
pub(crate) fn boundary_under_calibration(
    params: &ViBaParams,
    input: &OnlineCalibrationInput<'_>,
    (e, edge): (usize, &ImuFactor),
    bias: ImuBias,
    gate_open: bool,
) -> CalibratedBoundary {
    let mut solve = CalibratedSolve::new(&[], &[], params, input);
    solve.free = gate_open;
    let values = &solve.previous;
    let preintegrated = input
        .map_edges
        .get(e)
        .filter(|_| solve.reintegrates())
        .and_then(|map_edge| solve.reintegrate(map_edge, bias, values))
        .unwrap_or_else(|| edge.preintegrated.clone());
    CalibratedBoundary {
        params: ViBaParams {
            imu_t_bc: solve.imu_t_bc(values, params),
            ..params.clone()
        },
        edge: ImuFactor::new(edge.from_idx, edge.to_idx, preintegrated),
        stamp: CalibrationStamp::of(&solve.layout, values),
        reintegrates: solve.reintegrates(),
    }
}

/// Whether the calibrated solve of this window will estimate its states, as
/// [`visual_inertial_bundle_adjust_calibrated`] decides it.
pub(crate) fn calibration_gate_open(
    keyframes: &[ViBaKeyframe],
    observations: &[BaObservation],
    (imu_edges, wheel_edges, stationary_edges): (
        &[ImuFactor],
        &[WheelOdomFactor],
        &[StationaryFactor],
    ),
    params: &ViBaParams,
    input: &OnlineCalibrationInput<'_>,
) -> bool {
    let kf_local = free_keyframe_slots(
        keyframes,
        observations,
        imu_edges,
        wheel_edges,
        stationary_edges,
    );
    CalibratedSolve::new(keyframes, &kf_local, params, input).free
}

/// [`enforce_cheirality`] with each state under its own calibration: the
/// trial's secondary cameras are turned by the trial's offsets, so a flip
/// the offset step causes is seen.
fn trial_cheirality(
    observations: &[BaObservation],
    (current, trial): (&Applied, &Applied),
    links: (&[bool], &[i64]),
    before: (&[ViBaKeyframe], &[Vec3F64]),
    after_kfs: &[ViBaKeyframe],
    after_xyz: &mut [Vec3F64],
) -> CheiralityOutcome {
    enforce_cheirality_across(
        observations,
        (
            ObservationViews::new(&current.params),
            ObservationViews::new(&trial.params),
        ),
        links,
        before,
        after_kfs,
        after_xyz,
    )
}

/// Slot of each free keyframe among the free ones, `-1` for a fixed one, as
/// the plain solve numbers them: free if not fixed and in at least one
/// observation or edge.
fn free_keyframe_slots(
    keyframes: &[ViBaKeyframe],
    observations: &[BaObservation],
    imu_edges: &[ImuFactor],
    wheel_edges: &[WheelOdomFactor],
    stationary_edges: &[StationaryFactor],
) -> Vec<i64> {
    let n_kf = keyframes.len();
    let mut touched = vec![false; n_kf];
    let pairs = imu_edges
        .iter()
        .map(|e| (e.from_idx, e.to_idx))
        .chain(wheel_edges.iter().map(|e| (e.from_idx, e.to_idx)))
        .chain(stationary_edges.iter().map(|e| (e.from_idx, e.to_idx)));
    for idx in observations
        .iter()
        .map(|o| o.pose_idx)
        .chain(pairs.flat_map(|(from, to)| [from, to]))
    {
        if idx < n_kf {
            touched[idx] = true;
        }
    }
    let mut next = 0i64;
    (0..n_kf)
        .map(|i| {
            if touched[i] && !keyframes[i].fixed {
                next += 1;
                next - 1
            } else {
                -1
            }
        })
        .collect()
}

/// Slot of each free point in first-observation order, `-1` for a fixed or
/// unobserved one, as the plain solve numbers them.
fn free_point_slots(observations: &[BaObservation], n_pts: usize) -> Vec<i64> {
    let mut slots = vec![-1i64; n_pts];
    let mut next = 0i64;
    for obs in observations {
        if obs.point_idx < n_pts && !obs.fixed_point && slots[obs.point_idx] < 0 {
            slots[obs.point_idx] = next;
            next += 1;
        }
    }
    slots
}

/// The window's fixed part of every [`SystemInputs`].
struct Window<'a> {
    observations: &'a [BaObservation],
    depth_on: &'a [bool],
    kf_local: &'a [i64],
    point_local: &'a [i64],
    n_free_kf: usize,
    n_free_pts: usize,
    wheel_edges: &'a [WheelOdomFactor],
    wheel_info: &'a [Mat6F64],
    stationary_edges: &'a [StationaryFactor],
    stationary_info: &'a [StationaryInfo],
    prior: Option<(usize, &'a MarginalPrior)>,
}

impl<'a> Window<'a> {
    /// The inputs under one calibration: its extrinsic, cameras and edges.
    fn inputs<'b>(&self, applied: &'b Applied, imu_edges: &'b [ImuFactor]) -> SystemInputs<'b>
    where
        'a: 'b,
    {
        SystemInputs {
            observations: self.observations,
            depth_on: self.depth_on,
            views: ObservationViews::new(&applied.params),
            camera: &applied.camera,
            params: &applied.params,
            kf_local: self.kf_local,
            point_local: self.point_local,
            n_free_kf: self.n_free_kf,
            n_free_pts: self.n_free_pts,
            imu_edges,
            wheel_edges: self.wheel_edges,
            wheel_info: self.wheel_info,
            stationary_edges: self.stationary_edges,
            stationary_info: self.stationary_info,
            prior: self.prior,
        }
    }
}

/// The solve's parameters and primary camera with a calibration applied.
#[derive(Clone)]
struct Applied {
    params: ViBaParams,
    camera: PinholeCamera,
}

impl Applied {
    fn new(params: &ViBaParams, camera: &PinholeCamera) -> Self {
        Self {
            params: params.clone(),
            camera: camera.clone(),
        }
    }
}

/// The calibration states of one solve: their layout and priors, the
/// estimate they start from and the gate's verdict.
struct CalibratedSolve<'a> {
    layout: Layout,
    config: OnlineCalibrationConfig,
    /// The carried estimate: the start, and the mean of the step priors.
    previous: Calibration,
    /// The gate is open: the states are columns of the system. Closed, the
    /// carried estimate enters as constants.
    free: bool,
    oldest_free_speed: Option<f64>,
    free_keyframes: usize,
    /// The map edge of each IMU edge of the solve.
    map_edges: &'a [&'a MapImuFactor],
    edges_without_samples: usize,
}

impl<'a> CalibratedSolve<'a> {
    fn new(
        keyframes: &[ViBaKeyframe],
        kf_local: &[i64],
        params: &ViBaParams,
        input: &'a OnlineCalibrationInput<'a>,
    ) -> Self {
        // An edge without samples keeps `ω_m − b` beside its neighbours'
        // `(I + S) ω_m − b`: the gyro state stays out, every edge as stored.
        let edges_without_samples = if input.config.gyro_intrinsics.is_some() {
            input
                .map_edges
                .iter()
                .filter(|edge| edge.raw_samples.is_empty())
                .count()
        } else {
            0
        };
        let config = OnlineCalibrationConfig {
            gyro_intrinsics: input
                .config
                .gyro_intrinsics
                .filter(|_| edges_without_samples == 0),
            ..input.config
        };
        let layout = Layout::online(&config, 1 + params.rig_views.len());
        let oldest_free_speed = kf_local
            .iter()
            .position(|&l| l >= 0)
            .map(|i| keyframes[i].velocity.length());
        let free_keyframes = kf_local.iter().filter(|&&l| l >= 0).count();
        let previous = Some(input.start.start(&layout))
            .filter(|start| start.is_admissible(&layout))
            .unwrap_or_else(|| Calibration::zero(&layout));
        Self {
            previous,
            free: gate_open(oldest_free_speed, free_keyframes, input.active_keyframes),
            layout,
            config,
            oldest_free_speed,
            free_keyframes,
            map_edges: &input.map_edges,
            edges_without_samples,
        }
    }

    /// The stereo depth rows stay out: the focal state is estimated. A gated
    /// solve estimates nothing, so its depth rows stay as the plain solve's.
    fn drops_depth_rows(&self) -> bool {
        self.free && self.layout.focal_states()
    }

    /// The observations with each stereo depth and its sigma read at the
    /// applied focal: `f·B/d` measured under the factory focal is
    /// `(1 + s) z` under `(1 + s) f`. `None` (the inputs as given) while the
    /// rows are out or every carried scale is the factory one.
    fn depths_at_applied_focal(
        &self,
        observations: &[BaObservation],
        params: &ViBaParams,
    ) -> Option<Vec<BaObservation>> {
        let scale = |o: usize| {
            let camera = params
                .observation_views
                .get(o)
                .map_or(0, |&k| usize::from(k));
            self.layout
                .focal(camera)
                .map_or(0.0, |at| self.previous.values[at])
        };
        let applies = !self.drops_depth_rows()
            && (0..self.layout.cameras())
                .filter_map(|camera| self.layout.focal(camera))
                .any(|at| self.previous.values[at] != 0.0);
        applies.then(|| {
            observations
                .iter()
                .enumerate()
                .map(|(o, obs)| {
                    let s = scale(o);
                    match obs.depth_meas.filter(|_| s != 0.0) {
                        Some(depth) => BaObservation {
                            depth_meas: Some((f64::from(depth) * (1.0 + s)) as f32),
                            depth_sigma: (f64::from(obs.depth_sigma) * (1.0 + s)) as f32,
                            ..*obs
                        },
                        None => *obs,
                    }
                })
                .collect()
        })
    }

    /// Columns the states add to the reduced system: none while gated.
    fn columns(&self) -> usize {
        if self.free { self.layout.len } else { 0 }
    }

    /// `params.imu_t_bc` with the primary camera's rotation offset of
    /// `values`; the extrinsic itself without that state.
    fn imu_t_bc(&self, values: &Calibration, params: &ViBaParams) -> Option<Pose3d> {
        match self.layout.rotation(0) {
            Some(at) => imu_t_bc_with_offset(params.imu_t_bc.as_ref(), values.vec3(at)),
            None => params.imu_t_bc,
        }
    }

    /// `out` as `params` and `camera` under `values`: the extrinsic with
    /// camera 0's offset, each camera's focal scaled by `1 + s_k`, and each
    /// secondary camera's `T_CP` turned by `Exp(φ_k)` on the left.
    fn apply(
        &self,
        params: &ViBaParams,
        camera: &PinholeCamera,
        values: &Calibration,
        out: &mut Applied,
    ) {
        let scaled = |camera: &PinholeCamera, k: usize| {
            let scale = self
                .layout
                .focal(k)
                .map_or(1.0, |at| 1.0 + values.values[at]);
            let mut scaled = camera.clone();
            scaled.fx *= scale;
            scaled.fy *= scale;
            scaled
        };
        out.params.imu_t_bc = self.imu_t_bc(values, params);
        out.camera = scaled(camera, 0);
        for (k, (view, factory)) in out
            .params
            .rig_views
            .iter_mut()
            .zip(&params.rig_views)
            .enumerate()
            .map(|(i, pair)| (i + 1, pair))
        {
            view.camera = scaled(&factory.camera, k);
            view.camera_from_primary = match self.layout.rotation(k) {
                Some(at) => Pose3d::new(SO3F64::exp(values.vec3(at)).matrix(), Vec3F64::ZERO)
                    .compose(&factory.camera_from_primary),
                None => factory.camera_from_primary,
            };
        }
    }

    /// `edge` re-integrated from its raw samples at `bias` with the gyro
    /// correction of `values`; `None` for an edge without samples.
    fn reintegrate(
        &self,
        edge: &MapImuFactor,
        bias: ImuBias,
        values: &Calibration,
    ) -> Option<PreintegratedImu> {
        if edge.raw_samples.is_empty() {
            return None;
        }
        let samples = corrected_samples(&edge.raw_samples, &values.gyro(&self.layout));
        let mut preintegrated = PreintegratedImu::from_measurements(
            bias,
            edge.preintegrated.calib,
            &samples,
            edge.t0,
            edge.t1,
        );
        preintegrated.widen_bias_walk(edge.bias_walk_extra_s);
        Some(preintegrated)
    }

    /// The IMU edges are re-integrated: the gyro state is laid out, and it is
    /// estimated or carries a correction. Gated at zero there is no gyro
    /// derivative to take, so the edges keep their preintegration and its
    /// first-order bias correction, as the plain solve's.
    fn reintegrates(&self) -> bool {
        self.layout.imu_reintegrates()
            && (self.free || self.previous.gyro(&self.layout) != GyroIntrinsics::IDENTITY)
    }

    /// Every edge re-integrated at its from-keyframe's bias in `kfs` and at
    /// `values`, when the solve re-integrates (ORB-SLAM3
    /// `Preintegrated::Reintegrate`); an edge without samples keeps its
    /// preintegration.
    fn reintegrated_edges(
        &self,
        edges: &[ImuFactor],
        kfs: &[ViBaKeyframe],
        values: &Calibration,
    ) -> Option<Vec<ImuFactor>> {
        self.reintegrates().then(|| {
            edges
                .iter()
                .enumerate()
                .map(|(e, edge)| {
                    let preintegrated = self
                        .map_edges
                        .get(e)
                        .and_then(|map_edge| {
                            self.reintegrate(map_edge, kfs[edge.from_idx].bias, values)
                        })
                        .unwrap_or_else(|| edge.preintegrated.clone());
                    ImuFactor::new(edge.from_idx, edge.to_idx, preintegrated)
                })
                .collect()
        })
    }

    /// The derivative of edge `e`'s residual along each calibration column it
    /// reads, by central differences: the primary rotation on `edge`'s
    /// preintegration (it enters only the extrinsic), the gyro on
    /// re-integrations of its map edge.
    fn imu_columns(
        &self,
        e: usize,
        edge: &ImuFactor,
        kfs: &[ViBaKeyframe],
        values: &Calibration,
        params: &ViBaParams,
    ) -> Vec<(usize, Vec15F64)> {
        let residual = |preintegrated: &PreintegratedImu, values: &Calibration| {
            preintegration::residual_and_jacobians(
                kfs[edge.from_idx].nav_state(),
                kfs[edge.to_idx].nav_state(),
                preintegrated,
                &params.gravity,
                self.imu_t_bc(values, params).as_ref(),
            )
            .0
        };
        let shifted = |column: usize, h: f64| {
            let mut values = values.clone();
            values.values[column] += h;
            values
        };
        let mut columns = Vec::new();
        if let Some(at) = self.layout.rotation(0) {
            let h = ROTATION_STEP_RAD;
            for column in at..at + 3 {
                let plus = residual(&edge.preintegrated, &shifted(column, h));
                let minus = residual(&edge.preintegrated, &shifted(column, -h));
                columns.push((column, (plus - minus) / (2.0 * h)));
            }
        }
        let (Some(at), Some(map_edge)) = (self.layout.gyro(), self.map_edges.get(e)) else {
            return columns;
        };
        let bias = kfs[edge.from_idx].bias;
        for column in at..at + 6 {
            let (plus, minus) = (shifted(column, GYRO_STEP), shifted(column, -GYRO_STEP));
            let (Some(pim_plus), Some(pim_minus)) = (
                self.reintegrate(map_edge, bias, &plus),
                self.reintegrate(map_edge, bias, &minus),
            ) else {
                break;
            };
            columns.push((
                column,
                (residual(&pim_plus, &plus) - residual(&pim_minus, &minus)) / (2.0 * GYRO_STEP),
            ));
        }
        columns
    }

    /// The reduced system at `state` under `calib`, with the border when the
    /// gate is open. `inputs` carry the calibration applied; `factory` is the
    /// solve's own parameters, camera and `calib`.
    fn build(
        &self,
        inputs: &SystemInputs<'_>,
        state: &SystemState<'_>,
        factory: (&ViBaParams, &PinholeCamera, &Calibration),
        lambda: f64,
        inliers: (&mut [bool], bool),
        dropped_points: &[bool],
    ) -> (ReducedSystem, Option<Border>) {
        let (vis_inlier, is_first_iter) = inliers;
        let system = build_reduced_system(
            inputs,
            state,
            lambda,
            vis_inlier,
            is_first_iter,
            dropped_points,
        );
        if self.columns() == 0 {
            return (system, None);
        }
        let (params, camera, calib) = factory;
        let base = inputs.n_free_kf * KF_DOF;
        let dim = base + self.columns();
        let mut m_mat = Mat::<f64>::zeros(dim, dim);
        for c in 0..base {
            for r in 0..base {
                m_mat[(r, c)] = system.m_mat[(r, c)];
            }
        }
        let mut m_vec = system.m_vec;
        m_vec.resize(dim, 0.0);
        let mut border = Border::new(base, inputs.n_free_pts);
        self.add_visual_border(
            &mut border,
            (&mut m_mat, &mut m_vec),
            inputs,
            state,
            (params, camera, calib),
            dropped_points,
        );
        for (x, ((b_for_j, ci), g_point)) in system
            .vis
            .b_by_point
            .iter()
            .zip(&system.c_inv)
            .zip(&system.vis.g_point)
            .enumerate()
        {
            if let Some(ci) = ci {
                border.eliminate_point(&mut m_mat, &mut m_vec, x, ci, g_point, b_for_j);
            }
        }
        self.add_imu_border(
            &border,
            (&mut m_mat, &mut m_vec),
            inputs,
            state,
            calib,
            params,
        );
        let rows = online_prior_rows(&self.layout, &self.config, calib, &self.previous);
        let cost = system.cost + border.add_priors(&mut m_mat, &mut m_vec, &rows);
        (
            ReducedSystem {
                m_mat,
                m_vec,
                vis: system.vis,
                c_inv: system.c_inv,
                cost,
            },
            Some(border),
        )
    }

    /// The observations' calibration columns, whitened and Huber-weighted
    /// as [`build_reduced_system`] weights their rows.
    fn add_visual_border(
        &self,
        border: &mut Border,
        (m_mat, m_vec): (&mut Mat<f64>, &mut [f64]),
        inputs: &SystemInputs<'_>,
        state: &SystemState<'_>,
        (params, camera, calib): (&ViBaParams, &PinholeCamera, &Calibration),
        dropped_points: &[bool],
    ) {
        let SystemState { se3s, xyz, .. } = *state;
        let (n_kf, n_pts) = (se3s.len(), xyz.len());
        for (o, obs) in inputs.observations.iter().enumerate() {
            if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
                continue;
            }
            let xli = usize::try_from(inputs.point_local[obs.point_idx]).ok();
            if xli.is_some_and(|x| dropped_points.get(x) == Some(&true)) {
                continue;
            }
            let point = &xyz[obs.point_idx];
            let (obs_camera, obs_pose) =
                inputs
                    .views
                    .camera_pose(o, inputs.camera, &se3s[obs.pose_idx]);
            let (r_f32, jp_f32, jx_f32) =
                residual_and_jacobians(&obs_pose, point, obs.pixel, obs_camera);
            let inv_sigma = inputs
                .params
                .observation_sigma_px
                .get(o)
                .map(|&sigma| 1.0 / f64::from(sigma));
            let whiten = |v: f32| inv_sigma.map_or(f64::from(v), |w| f64::from(v) * w);
            let r_raw = SVecF64::<2>::from_fn(|i, _| whiten(r_f32[i]));
            let (hw_vis, _) = visual_huber(r_raw.norm_squared(), params.huber_reproj_px_sq);
            let sqrt_hw = hw_vis.sqrt();
            let jp = SMatF64::<2, 6>::from_fn(|i, k| whiten(jp_f32[i * 6 + k]) * sqrt_hw);
            let jx = SMatF64::<2, 3>::from_fn(|i, k| whiten(jx_f32[i * 3 + k]) * sqrt_hw);
            let k = inputs.views.of.get(o).map_or(0, |&k| usize::from(k));
            let factory_camera = k
                .checked_sub(1)
                .and_then(|v| params.rig_views.get(v))
                .map_or(camera, |view| &view.camera);
            let columns = view_columns(
                &self.layout,
                calib,
                k,
                (obs_camera, factory_camera),
                &obs_pose,
                point,
                inv_sigma.unwrap_or(1.0) * sqrt_hw,
            );
            let pli = usize::try_from(inputs.kf_local[obs.pose_idx]).ok();
            border.add_observation(
                m_mat,
                m_vec,
                &columns,
                pli,
                xli,
                &jp,
                &jx,
                &(r_raw * sqrt_hw),
            );
        }
    }

    /// Each IMU edge's calibration columns with the edge's weighted
    /// information, as [`build_reduced_system`] weights it.
    fn add_imu_border(
        &self,
        border: &Border,
        (m_mat, m_vec): (&mut Mat<f64>, &mut [f64]),
        inputs: &SystemInputs<'_>,
        state: &SystemState<'_>,
        calib: &Calibration,
        params: &ViBaParams,
    ) {
        let kf_local = inputs.kf_local;
        let applied = inputs.params;
        for (e, edge) in inputs.imu_edges.iter().enumerate() {
            let (i, j) = (edge.from_idx, edge.to_idx);
            let (li, lj) = (kf_local[i], kf_local[j]);
            let skipped = replaced_by_prior(edge, kf_local, inputs.prior.map(|(i, _)| i));
            if (li < 0 && lj < 0) || skipped {
                continue;
            }
            let (res, ji, jj) = preintegration::residual_and_jacobians(
                state.kfs[i].nav_state(),
                state.kfs[j].nav_state(),
                &edge.preintegrated,
                &applied.gravity,
                applied.imu_t_bc.as_ref(),
            );
            let mut omega = imu_information_matrix(&edge.preintegrated, applied.imu_weight);
            if li < 0 && lj >= 0 {
                for x in omega.iter_mut() {
                    *x *= applied.boundary_imu_info_scale;
                }
            }
            let (hw, _) = preintegration::weight_and_cost(&res, &omega, applied.huber_imu_chi2);
            let mut nav = omega.fixed_view_mut::<9, 9>(0, 0);
            nav *= hw;
            let columns = self.imu_columns(e, edge, state.kfs, calib, params);
            border.add_imu(m_mat, m_vec, &columns, &res, &omega, [(li, &ji), (lj, &jj)]);
        }
    }

    /// The undamped bordered system at `state`, the system whose inverse is
    /// the marginal covariance (the states marginalized too); a free point
    /// whose undamped block is rank-deficient is left out, as the plain
    /// solve does.
    fn undamped_information(
        &self,
        inputs: &SystemInputs<'_>,
        state: &SystemState<'_>,
        factory: (&ViBaParams, &PinholeCamera, &Calibration),
    ) -> Mat<f64> {
        let mut inliers = vec![false; inputs.observations.len()];
        let (system, _) = self.build(inputs, state, factory, 0.0, (&mut inliers, false), &[]);
        let rank_deficient: Vec<bool> = system.vis.c.iter().map(left_out_of_marginal).collect();
        if !rank_deficient.contains(&true) {
            return system.m_mat;
        }
        let (system, _) = self.build(
            inputs,
            state,
            factory,
            0.0,
            (&mut inliers, false),
            &rank_deficient,
        );
        system.m_mat
    }
}

/// Cost of the prior rows of `solve` at `values`.
fn prior_cost(solve: &CalibratedSolve<'_>, values: &Calibration) -> f64 {
    online_prior_rows(&solve.layout, &solve.config, values, &solve.previous)
        .iter()
        .map(|row| 0.5 * row.residual * row.residual)
        .sum()
}

/// The pixel rows' derivatives along the calibration columns of an
/// observation from camera `k`, whitened by `w`, from the camera-frame point
/// (after the offset; the projection is f32, the columns f64 from its
/// `p_c`). The rotation offset of a secondary camera reads
/// `J_l(φ)ᵀ (p_c × a)` with `a = ∂r/∂p_c`, the focal scale
/// `(fx x/z, fy y/z)` at the factory focal. Camera 0's rotation enters only
/// the IMU residual.
fn view_columns(
    layout: &Layout,
    values: &Calibration,
    k: usize,
    (camera, factory): (&PinholeCamera, &PinholeCamera),
    pose: &SE3F32,
    point_w: &Vec3F64,
    w: f64,
) -> Vec<(usize, [f64; 2])> {
    let pc = *pose * vec3_to_f32(*point_w);
    let z = if pc.z.abs() < MIN_Z {
        if pc.z >= 0.0 { MIN_Z } else { -MIN_Z }
    } else {
        pc.z
    };
    let p = Vec3F64::new(f64::from(pc.x), f64::from(pc.y), f64::from(z));
    let mut rows = Vec::with_capacity(4);
    if let Some(at) = layout.rotation(k).filter(|_| k > 0) {
        let (fx, fy) = (camera.fx, camera.fy);
        let a_u = Vec3F64::new(fx / p.z, 0.0, -fx * p.x / (p.z * p.z)) * w;
        let a_v = Vec3F64::new(0.0, fy / p.z, -fy * p.y / (p.z * p.z)) * w;
        let jl_t = SO3F64::left_jacobian(values.vec3(at)).transpose();
        let (g_u, g_v) = (jl_t * p.cross(a_u), jl_t * p.cross(a_v));
        rows.push((at, [g_u.x, g_v.x]));
        rows.push((at + 1, [g_u.y, g_v.y]));
        rows.push((at + 2, [g_u.z, g_v.z]));
    }
    if let Some(at) = layout.focal(k) {
        rows.push((at, [factory.fx * p.x / p.z * w, factory.fy * p.y / p.z * w]));
    }
    rows
}

/// The point steps from the keyframe and calibration steps `d_full`.
fn back_substitute(
    vis: &VisualBlocks,
    c_inv: &[Option<SMatF64<3, 3>>],
    border: Option<&Border>,
    d_full: &[f64],
    n_free_pts: usize,
) -> Vec<SVecF64<3>> {
    let mut d_point = vec![SVecF64::<3>::zeros(); n_free_pts];
    for (x, (((b_for_j, ci), g_point), dx)) in vis
        .b_by_point
        .iter()
        .zip(c_inv)
        .zip(&vis.g_point)
        .zip(&mut d_point)
        .enumerate()
    {
        let Some(ci) = ci else {
            continue;
        };
        let mut rhs = *g_point;
        for (i_loc, b_block) in b_for_j {
            let base = i_loc * KF_DOF;
            let d_pose = Vec6F64::from_column_slice(&d_full[base..base + 6]);
            rhs -= b_block.transpose() * d_pose;
        }
        if let Some(border) = border {
            for (c, b_c) in &border.by_point[x] {
                rhs -= b_c * d_full[border.base + c];
            }
        }
        *dx = ci * rhs;
    }
    d_point
}

/// The keyframes retracted by their slots of `d_full`, as the plain solve
/// retracts them.
fn retract_keyframes(
    kfs: &[ViBaKeyframe],
    se3s: &[SE3F32],
    kf_local: &[i64],
    d_full: &[f64],
) -> (Vec<ViBaKeyframe>, Vec<SE3F32>) {
    let mut kfs_trial = kfs.to_vec();
    let mut se3s_trial = se3s.to_vec();
    for (i, &li) in kf_local.iter().enumerate() {
        let Ok(l) = usize::try_from(li) else {
            continue;
        };
        let d = &d_full[l * KF_DOF..(l + 1) * KF_DOF];
        let pose_delta: [f32; 6] = std::array::from_fn(|k| d[k] as f32);
        se3s_trial[i] = se3s[i].retract(&pose_delta);
        let kf = &mut kfs_trial[i];
        kf.pose = se3_to_pose(&se3s_trial[i]);
        kf.velocity.x += d[6];
        kf.velocity.y += d[7];
        kf.velocity.z += d[8];
        kf.bias.gyro.x += d[9];
        kf.bias.gyro.y += d[10];
        kf.bias.gyro.z += d[11];
        kf.bias.accel.x += d[12];
        kf.bias.accel.y += d[13];
        kf.bias.accel.z += d[14];
    }
    (kfs_trial, se3s_trial)
}

/// The robust cost of the window at `state`, the sum [`build_reduced_system`]
/// returns, without building the system.
fn system_cost(inputs: &SystemInputs<'_>, state: &SystemState<'_>) -> f64 {
    let SystemInputs {
        observations,
        depth_on,
        views,
        camera,
        params,
        kf_local,
        imu_edges,
        wheel_edges,
        wheel_info,
        stationary_edges,
        stationary_info,
        prior,
        ..
    } = *inputs;
    let SystemState { kfs, se3s, xyz } = *state;
    let (n_kf, n_pts) = (kfs.len(), xyz.len());
    let mut cost_vis = 0.0f64;
    for (o, (obs, &depth_row)) in observations.iter().zip(depth_on).enumerate() {
        if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
            continue;
        }
        let (obs_camera, obs_pose) = views.camera_pose(o, camera, &se3s[obs.pose_idx]);
        let (r, _, _) =
            residual_and_jacobians(&obs_pose, &xyz[obs.point_idx], obs.pixel, obs_camera);
        let mut chi2 = f64::from(r[0] * r[0] + r[1] * r[1]);
        if let Some(&sigma) = params.observation_sigma_px.get(o) {
            chi2 /= f64::from(sigma).powi(2);
        }
        cost_vis += visual_huber(chi2, params.huber_reproj_px_sq).1;
        if let Some(d_meas) = obs.depth_meas.filter(|_| depth_row) {
            let sigma = (obs.depth_sigma as f64).max(1e-6);
            let (r_z, _, _) = depth_residual_and_jacobian(
                &se3s[obs.pose_idx],
                &xyz[obs.point_idx],
                d_meas as f64,
                sigma,
            );
            cost_vis += visual_huber(r_z * r_z, params.huber_depth_sigma_sq).1;
        }
    }
    let mut cost_imu = 0.0f64;
    for edge in imu_edges {
        let (i, j) = (edge.from_idx, edge.to_idx);
        let skipped = replaced_by_prior(edge, kf_local, prior.map(|(i, _)| i));
        if (kf_local[i] < 0 && kf_local[j] < 0) || skipped {
            continue;
        }
        let (res, _, _) = preintegration::residual_and_jacobians(
            kfs[i].nav_state(),
            kfs[j].nav_state(),
            &edge.preintegrated,
            &params.gravity,
            params.imu_t_bc.as_ref(),
        );
        let mut omega = imu_information_matrix(&edge.preintegrated, params.imu_weight);
        if kf_local[i] < 0 && kf_local[j] >= 0 {
            for x in omega.iter_mut() {
                *x *= params.boundary_imu_info_scale;
            }
        }
        cost_imu += preintegration::weight_and_cost(&res, &omega, params.huber_imu_chi2).1;
    }
    let mut cost_bias_prior = 0.0f64;
    if params.accel_bias_prior_weight > 0.0 {
        let w = params.accel_bias_prior_weight;
        for (kf, _) in kfs.iter().zip(kf_local).filter(|(_, l)| **l >= 0) {
            let ba = &kf.bias.accel;
            cost_bias_prior += 0.5 * w * (ba.x * ba.x + ba.y * ba.y + ba.z * ba.z);
        }
    }
    cost_vis
        + cost_imu
        + cost_bias_prior
        + wheel_cost(kfs, kf_local, wheel_edges, wheel_info)
        + stationary_cost(kfs, kf_local, stationary_edges, stationary_info)
        + prior.map_or(0.0, |(i, p)| p.quadratic_cost(&kfs[i]))
}

/// Each observation's residual at the final state under the solved
/// calibration, as the plain solve reports it.
fn final_residuals(
    inputs: &SystemInputs<'_>,
    state: &SystemState<'_>,
) -> Vec<Option<ObservationResidual>> {
    let SystemState { se3s, xyz, .. } = *state;
    let (n_kf, n_pts) = (se3s.len(), xyz.len());
    let params = inputs.params;
    inputs
        .observations
        .iter()
        .zip(inputs.depth_on)
        .enumerate()
        .map(|(o, (obs, &depth_row))| {
            if obs.pose_idx >= n_kf || obs.point_idx >= n_pts {
                return None;
            }
            let (obs_camera, obs_pose) =
                inputs
                    .views
                    .camera_pose(o, inputs.camera, &se3s[obs.pose_idx]);
            let point = &xyz[obs.point_idx];
            let (r, _, _) = residual_and_jacobians(&obs_pose, point, obs.pixel, obs_camera);
            let mut reprojection_chi2 = f64::from(r[0] * r[0] + r[1] * r[1]);
            if let Some(&sigma) = params.observation_sigma_px.get(o) {
                reprojection_chi2 /= f64::from(sigma).powi(2);
            }
            let depth_chi2 = obs.depth_meas.filter(|_| depth_row).map(|d_meas| {
                let sigma = (obs.depth_sigma as f64).max(1e-6);
                let (r_z, _, _) =
                    depth_residual_and_jacobian(&se3s[obs.pose_idx], point, d_meas as f64, sigma);
                r_z * r_z
            });
            let in_camera = obs_pose * vec3_to_f32(*point);
            Some(ObservationResidual {
                reprojection_chi2,
                depth_chi2,
                depth_m: f64::from(in_camera.z),
                range_m: f64::from(in_camera.length()),
            })
        })
        .collect()
}

/// The calibration columns of the reduced system, from `base = 15 P` on.
/// The system is dense already, so their keyframe and calibration blocks go
/// straight into it; their point couplings wait for the Schur elimination.
struct Border {
    base: usize,
    /// Per free point, `Jcᵀ Jx` of each calibration column its observations
    /// read, one entry per column.
    by_point: Vec<Vec<(usize, SVecF64<3>)>>,
}

impl Border {
    fn new(base: usize, n_free_pts: usize) -> Self {
        Self {
            base,
            by_point: vec![Vec::new(); n_free_pts],
        }
    }

    /// One observation's whitened rows: `columns` from [`view_columns`],
    /// `jp`, `jx` and `r` as the visual blocks take them.
    #[allow(clippy::too_many_arguments)]
    fn add_observation(
        &mut self,
        m_mat: &mut Mat<f64>,
        m_vec: &mut [f64],
        columns: &[(usize, [f64; 2])],
        pose: Option<usize>,
        point: Option<usize>,
        jp: &SMatF64<2, 6>,
        jx: &SMatF64<2, 3>,
        r: &SVecF64<2>,
    ) {
        for &(c, jc) in columns {
            let row = self.base + c;
            m_vec[row] -= jc[0] * r[0] + jc[1] * r[1];
            for &(d, jd) in columns {
                m_mat[(row, self.base + d)] += jc[0] * jd[0] + jc[1] * jd[1];
            }
            if let Some(p) = pose {
                let base = p * KF_DOF;
                for a in 0..6 {
                    let h = jp[(0, a)] * jc[0] + jp[(1, a)] * jc[1];
                    m_mat[(base + a, row)] += h;
                    m_mat[(row, base + a)] += h;
                }
            }
            if let Some(x) = point {
                let b = SVecF64::<3>::from_fn(|k, _| jc[0] * jx[(0, k)] + jc[1] * jx[(1, k)]);
                match self.by_point[x].iter_mut().find(|(e, _)| *e == c) {
                    Some((_, sum)) => *sum += b,
                    None => self.by_point[x].push((c, b)),
                }
            }
        }
    }

    /// The calibration part of eliminating free point `x`: `M −= B C⁻¹ Bᵀ`
    /// and `m −= B C⁻¹ g` over its calibration-calibration and
    /// keyframe-calibration blocks; `b_for_j` are its keyframe couplings.
    fn eliminate_point(
        &self,
        m_mat: &mut Mat<f64>,
        m_vec: &mut [f64],
        x: usize,
        ci: &SMatF64<3, 3>,
        g_point: &SVecF64<3>,
        b_for_j: &[(usize, SMatF64<6, 3>)],
    ) {
        let columns = &self.by_point[x];
        for (c, b_c) in columns {
            // (b_c C⁻¹)ᵀ.
            let bc = ci.transpose() * b_c;
            let row = self.base + c;
            m_vec[row] -= bc.dot(g_point);
            for (d, b_d) in columns {
                m_mat[(row, self.base + d)] -= bc.dot(b_d);
            }
            for (i_loc, b) in b_for_j {
                let base = i_loc * KF_DOF;
                for (a, &v) in (b * bc).iter().enumerate() {
                    m_mat[(base + a, row)] -= v;
                    m_mat[(row, base + a)] -= v;
                }
            }
        }
    }

    /// One IMU edge's calibration columns `j_c`, with the edge's weighted
    /// information and residual, coupled to both endpoint keyframes (`l < 0`
    /// is a fixed one).
    fn add_imu(
        &self,
        m_mat: &mut Mat<f64>,
        m_vec: &mut [f64],
        columns: &[(usize, Vec15F64)],
        res: &Vec15F64,
        omega: &Mat15F64,
        endpoints: [(i64, &Mat15F64); 2],
    ) {
        for (c, j_c) in columns {
            let row = self.base + c;
            let oc = omega * j_c;
            m_vec[row] -= oc.dot(res);
            for (d, j_d) in columns {
                m_mat[(row, self.base + d)] += j_d.dot(&oc);
            }
            for (l, j) in endpoints {
                let Ok(l) = usize::try_from(l) else {
                    continue;
                };
                let base = l * KF_DOF;
                for (a, &v) in (j.transpose() * oc).iter().enumerate() {
                    m_mat[(base + a, row)] += v;
                    m_mat[(row, base + a)] += v;
                }
            }
        }
    }

    /// The linear prior rows; returns their cost.
    fn add_priors(&self, m_mat: &mut Mat<f64>, m_vec: &mut [f64], rows: &[PriorRow]) -> f64 {
        let mut cost = 0.0;
        for row in rows {
            cost += 0.5 * row.residual * row.residual;
            for &(a, wa) in &row.terms {
                m_vec[self.base + a] -= wa * row.residual;
                for &(b, wb) in &row.terms {
                    m_mat[(self.base + a, self.base + b)] += wa * wb;
                }
            }
        }
        cost
    }
}

#[cfg(test)]
#[path = "tests/calibrated.rs"]
mod tests;
