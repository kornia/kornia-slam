//! The first state of a window that starts in motion: velocity, gravity and
//! biases from the first tracked frames and the IMU between them.
//!
//! The solve conditions on the preintegrated motion. Its uncertainty
//! therefore excludes IMU noise and integration error. With `v` and `g` in the first
//! body frame, frame `k` is at
//!
//! ```text
//!     R_k = ΔR_k(b_g)      p_k = v t_k + g t_k² / 2 + Δp_k(b_g, b_a)
//! ```
//!
//! so all the frames together have twelve unknowns, whatever their number,
//! and every track is a point seen from them. No depth is needed in advance:
//! a stereo track brings the scale, a track in the left image alone finds it
//! from the accelerometer once the body accelerates.
//!
//! The solve is Levenberg-Marquardt over the twelve and the points, these
//! eliminated as in the window. Its one difficulty is the basin: from a start
//! at rest the points collapse onto the camera. With every point at one
//! assumed depth, `v` and `g` are linear instead ([`MovingStart::at_depth`]);
//! a few depths are tried and the one that fits best is kept.

#[cfg(test)]
#[path = "tests/start_solver.rs"]
mod tests;

use std::collections::BTreeMap;

use faer::Par;
use kornia_3d::linalg::dense_llt::DenseLlt;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{SMatF64, SO3F64, SVecF64, Vec3F64};
use kornia_factors::reprojection::{
    AnchoredLandmark, anchored_residual, anchored_residual_and_jacobians,
};
use kornia_sensors::imu::{GRAVITY_MAGNITUDE, ImuBias, ImuMeasurement, ImuNoise, PreintegratedImu};

use super::config::VioTuning;
use super::init::attitude_from_accel;
use super::integrate;
use super::landmarks::{Landmark, LandmarkStore};
use super::linearize::MIN_DEPTH_M;
use super::solve::{apply_landmark_step, stop_after_reject};
use super::state::FrameId;
use super::window::{Observation, StereoView};
use crate::inertial::nav_state::FrameNavState;
use crate::solver::dense_system::DenseSystem;
use crate::solver::landmark_schur::{LandmarkBlock, huber};
use crate::solver::lm::{DampedScratch, damped_solve, lambda_after_reject};
use crate::solver::triangulation::triangulate_from_host;

/// Scene depths the solve starts from, m. A stereo depth beyond the last is
/// noise and starts from the assumed one too.
const SCENE_DEPTHS_M: [f64; 4] = [1.5, 3.0, 6.0, 12.0];
/// Least observations of a track (host included) to carry information, and
/// least tracks to solve from.
const MIN_OBSERVATIONS: usize = 3;
const MIN_TRACKS: usize = 10;
/// Most LM steps from each depth, and from the best one at its own biases.
const MAX_STEPS: usize = 40;
/// Competing depth seeds within this fraction of the minimum cost must
/// agree on velocity to the same tolerance as the uncertainty check.
const COST_MARGIN: f64 = 0.02;
/// Relative decrease of the cost that ends the solve.
const MIN_DECREASE: f64 = 1e-5;
/// Residual that a point behind its camera counts as, px.
const HIDDEN_POINT_PX: f64 = 10.0;
/// Standard deviation of gravity's length, m/s².
const GRAVITY_SIGMA: f64 = 0.02;
/// Residual within which an observation supports the solution, px, and the
/// share of them that must.
const MAX_SUPPORT_PX: f64 = 3.0;
const MIN_SUPPORT: f64 = 0.5;
/// Standard deviation of the first velocity that ends the wait, m/s.
const MAX_VELOCITY_SIGMA: f64 = 0.05;
/// Distance of the window's velocity from the solved one, in the latter's
/// standard deviations, that refutes the window: the errors of real tracks
/// are several times what independent pixels give. At the last frame a less
/// certain velocity may refute it too.
const REFUTING_SIGMAS: f64 = 5.0;

/// Why the frames gave no first state.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StartError {
    #[error("the IMU has a gap between the frames")]
    ImuGap,
    #[error("{tracks} tracks over the frames, {needed} needed")]
    TooFewTracks { tracks: usize, needed: usize },
    #[error("no motion fits the tracks")]
    NoSolution,
    #[error("only {:.0} % of the pixels fit one motion", support * 100.0)]
    Inconsistent { support: f64 },
    #[error("motions with similar costs disagree on velocity")]
    Ambiguous,
    #[error("the motion refinement did not converge")]
    NotConverged,
    #[error("the estimated velocity uncertainty is {sigma:.2} m/s")]
    Unobservable { sigma: f64 },
}

/// A tracked stereo frame, its observations sorted by (camera, landmark).
#[derive(Debug, Clone)]
pub(crate) struct StartFrame {
    pub id: FrameId,
    pub timestamp_sec: f64,
    pub observations: Vec<Observation>,
}

/// The state at the first frame, and how well it is known.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SolvedStart {
    pub state: FrameNavState,
    /// Standard deviation of the velocity vector, m/s.
    pub velocity_sigma: f64,
    /// Whether the running window's velocity contradicts it.
    pub refutes_window: bool,
}

/// What the solve reads: consecutive frames and the IMU over them.
pub(crate) struct MovingStart<'a> {
    pub frames: &'a [StartFrame],
    pub imu: &'a [ImuMeasurement],
    pub noise: ImuNoise,
    pub cameras: &'a [StereoView; 2],
    pub t_bc: Pose3d,
    pub tuning: &'a VioTuning,
    /// The running window's velocity at the newest frame, in its body frame.
    pub window_velocity: Vec3F64,
}

/// The unknowns the frames share, in the first body frame.
#[derive(Debug, Clone, Copy)]
struct Motion {
    velocity: Vec3F64,
    gravity: Vec3F64,
    bias: ImuBias,
}

/// Offsets of `[v g]` and `[b_g b_a]` in the system.
const MOTION: usize = 0;
const BIAS: usize = 6;

/// One frame under a [`Motion`]: camera 0's pose, and the world-side
/// increment `T_cw · Exp(ξ)` per unit of `[v g]` and of `[b_g b_a]`.
struct FramePose {
    pose_cw: Pose3d,
    d_motion: SMatF64<6, 6>,
    d_bias: SMatF64<6, 6>,
}

/// A motion and the points it was solved with.
#[derive(Clone)]
struct Solution {
    motion: Motion,
    points: LandmarkStore,
    cost: f64,
}

impl Solution {
    fn ambiguous(&self, candidates: &[(f64, Vec3F64)]) -> bool {
        candidates.iter().any(|&(cost, velocity)| {
            cost <= self.cost * (1.0 + COST_MARGIN)
                && (velocity - self.motion.velocity).length() > MAX_VELOCITY_SIGMA
        })
    }
}

type Preintegrated = BTreeMap<FrameId, PreintegratedImu>;

impl MovingStart<'_> {
    /// The state at the first frame, its body at the world origin. With
    /// `last` no more frames will come, and the alternative is to leave the
    /// window as it is.
    ///
    /// # Errors
    ///
    /// [`StartError`] when the frames do not determine it.
    pub(crate) fn solve(&self, last: bool) -> Result<SolvedStart, StartError> {
        let pims = self.preintegrate(ImuBias::default());
        let mut candidates = Vec::with_capacity(SCENE_DEPTHS_M.len());
        let best = SCENE_DEPTHS_M
            .iter()
            .filter_map(|&depth| {
                let points = self.points(depth);
                (points.len() >= MIN_TRACKS)
                    .then(|| self.at_depth(&pims, points))
                    .flatten()
            })
            .map(|start| self.optimize(&pims, start).0)
            .filter(|solution| solution.cost.is_finite())
            .inspect(|s| candidates.push((s.cost, s.motion.velocity)))
            .min_by(|a, b| a.cost.total_cmp(&b.cost));
        let Some(best) = best else {
            let tracks = self.points(SCENE_DEPTHS_M[0]).len();
            return Err(if tracks < MIN_TRACKS {
                StartError::TooFewTracks {
                    tracks,
                    needed: MIN_TRACKS,
                }
            } else {
                StartError::NoSolution
            });
        };
        // The bias steps were first order: once more about the solved bias.
        let pims = self.preintegrate(best.motion.bias);
        let ambiguous = best.ambiguous(&candidates);
        let (best, converged) = self.optimize(&pims, best);
        let (_, support) = self.cost(&pims, &best.motion, &best.points, None);
        if support < MIN_SUPPORT {
            return Err(StartError::Inconsistent { support });
        }
        // Singular information: any velocity fits.
        let sigma = self.velocity_sigma(&pims, &best).unwrap_or(f64::INFINITY);
        let apart = (self.newest_velocity(&pims, &best.motion) - self.window_velocity).length();
        let refutes_window = apart > (REFUTING_SIGMAS * sigma).max(MAX_VELOCITY_SIGMA);
        if sigma > MAX_VELOCITY_SIGMA && !(last && refutes_window) {
            return Err(StartError::Unobservable { sigma });
        }
        if !converged {
            return Err(StartError::NotConverged);
        }
        if ambiguous {
            return Err(StartError::Ambiguous);
        }
        let r_wb = attitude_from_accel(-best.motion.gravity).ok_or(StartError::NoSolution)?;
        let pose_bw = Pose3d::new(r_wb.transpose(), Vec3F64::ZERO);
        Ok(SolvedStart {
            state: FrameNavState {
                pose_cw: self.t_bc.inverse().compose(&pose_bw),
                velocity: r_wb * best.motion.velocity,
                bias: best.motion.bias,
            },
            velocity_sigma: sigma,
            refutes_window,
        })
    }

    /// The velocity at the newest frame under `motion`, in its body frame.
    fn newest_velocity(&self, pims: &Preintegrated, motion: &Motion) -> Vec3F64 {
        let pim = &pims[&self.frames[self.frames.len() - 1].id];
        let velocity =
            motion.velocity + motion.gravity * pim.dt + pim.delta_velocity_with_bias(&motion.bias);
        pim.delta_rotation_with_bias(&motion.bias).transpose() * velocity
    }

    /// The IMU from the first frame to each, at `bias`.
    fn preintegrate(&self, bias: ImuBias) -> Preintegrated {
        let t0 = self.frames[0].timestamp_sec;
        // from_measurements holds the sample at the end over the preceding
        // interval. Use the mean of its endpoints for the start solve only.
        let begin = self
            .imu
            .partition_point(|s| s.timestamp <= t0)
            .saturating_sub(1);
        let end = self
            .imu
            .partition_point(|s| s.timestamp <= self.frames[self.frames.len() - 1].timestamp_sec);
        let mut samples = self.imu[begin..end].to_vec();
        samples.dedup_by(|a, b| a.timestamp == b.timestamp);
        for i in (1..samples.len()).rev() {
            let (a, b) = (samples[i - 1], samples[i]);
            let half = 0.5 * (b.timestamp - t0.max(a.timestamp));
            let fraction = half / (b.timestamp - a.timestamp);
            let gyro = b.gyro + (a.gyro - b.gyro) * fraction;
            let accel = b.accel + (a.accel - b.accel) * fraction;
            // integrate rotates force with the attitude at the beginning
            // of the step. Express the midpoint force in that frame.
            let turn = SO3F64::exp((gyro - bias.gyro) * half).matrix();
            samples[i].gyro = gyro;
            samples[i].accel = bias.accel + turn * (accel - bias.accel);
        }
        let to = |f: &StartFrame| integrate(&samples, bias, self.noise, t0, f.timestamp_sec);
        self.frames.iter().map(|f| (f.id, to(f))).collect()
    }

    /// Every track with [`MIN_OBSERVATIONS`], hosted by the first left image
    /// it is in: at its stereo depth there, or else at `depth`.
    fn points(&self, depth: f64) -> LandmarkStore {
        let mut tracks: BTreeMap<_, Landmark> = BTreeMap::new();
        for frame in self.frames {
            for o in &frame.observations {
                if let Some(track) = tracks.get_mut(&o.landmark) {
                    track.observations.insert((frame.id, o.camera), o.pixel);
                } else if o.camera == 0
                    && let Some(value) = self.point_at(o.pixel, depth)
                {
                    let track = Landmark {
                        host: frame.id,
                        value,
                        observations: BTreeMap::from([((frame.id, 0), o.pixel)]),
                    };
                    tracks.insert(o.landmark, track);
                }
            }
        }
        let mut points = LandmarkStore::default();
        for (id, mut track) in tracks {
            if track.observations.len() < MIN_OBSERVATIONS {
                continue;
            }
            let (left, right) = ((track.host, 0), (track.host, 1));
            if let Some(&pixel) = track.observations.get(&right)
                && let Some(stereo) = triangulate_from_host(
                    &Pose3d::IDENTITY,
                    track.observations[&left],
                    [(self.cameras[1].camera_from_primary, pixel)],
                    &self.cameras[0].camera,
                    self.tuning.min_triangulation_m,
                    self.tuning.max_inverse_distance,
                )
                && stereo.inverse_distance * SCENE_DEPTHS_M[SCENE_DEPTHS_M.len() - 1] > 1.0
            {
                track.value = stereo;
            }
            points.insert(id, track);
        }
        points
    }

    /// The point `depth` metres along the axis of camera 0 behind `pixel`.
    fn point_at(&self, pixel: [f64; 2], depth: f64) -> Option<AnchoredLandmark> {
        AnchoredLandmark::from_host_point(&(self.ray(0, pixel) * depth))
    }

    /// The ray of `pixel` with a unit part along the axis.
    fn ray(&self, camera: u8, pixel: [f64; 2]) -> Vec3F64 {
        let k = &self.cameras[usize::from(camera)].camera;
        Vec3F64::new((pixel[0] - k.cx) / k.fx, (pixel[1] - k.cy) / k.fy, 1.0)
    }

    /// `T_b,c` of a camera.
    fn body_from_camera(&self, camera: u8) -> Pose3d {
        let view = &self.cameras[usize::from(camera)];
        self.t_bc.compose(&view.camera_from_primary.inverse())
    }

    /// The velocity and gravity that fit the pixels best with the points held
    /// where they are: two linear equations per pixel, `a · (X − c_k) = 0`
    /// for the image axes `a` across its ray and the camera centre `c_k`.
    fn at_depth(&self, pims: &Preintegrated, points: LandmarkStore) -> Option<Solution> {
        let mut h = SMatF64::<6, 6>::identity() * 1e-9;
        let mut b = SVecF64::<6>::zeros();
        // The camera's centre and attitude at v = g = 0.
        let camera = |frame: FrameId, camera: u8| {
            let (pim, t_bc) = (&pims[&frame], self.body_from_camera(camera));
            let center = pim.delta_position + pim.delta_rotation * t_bc.translation;
            (pim.dt, center, pim.delta_rotation * t_bc.rotation)
        };
        for (_, point) in points.iter() {
            let (t_h, center_h, r_h) = camera(point.host, 0);
            let rho = point.value.inverse_distance;
            let x = center_h + r_h * point.value.bearing_vector() * (1.0 / rho);
            for (&(frame, c), &pixel) in &point.observations {
                if frame == point.host {
                    continue;
                }
                let (t, center, r) = camera(frame, c);
                let ray = self.ray(c, pixel);
                let half = 0.5 * (t_h * t_h - t * t);
                for axis in [
                    Vec3F64::new(1.0, 0.0, -ray.x),
                    Vec3F64::new(0.0, 1.0, -ray.y),
                ] {
                    let a = r * axis * rho;
                    let (dv, dg) = (a * (t_h - t), a * half);
                    let row = SVecF64::<6>::new(dv.x, dv.y, dv.z, dg.x, dg.y, dg.z);
                    h += row * row.transpose();
                    b -= row * a.dot(x - center);
                }
            }
        }
        let y = h.cholesky()?.solve(&b);
        Some(Solution {
            motion: Motion {
                velocity: Vec3F64::new(y[0], y[1], y[2]),
                gravity: Vec3F64::new(y[3], y[4], y[5]),
                bias: ImuBias::default(),
            },
            points,
            cost: f64::INFINITY,
        })
    }

    /// Every frame's pose under `motion`, to first order in the change of the
    /// bias since `pims`.
    fn poses(&self, pims: &Preintegrated, motion: &Motion) -> BTreeMap<FrameId, FramePose> {
        let t_cb = self.t_bc.inverse();
        let pose = |pim: &PreintegratedImu| {
            let (t, half) = (pim.dt, 0.5 * pim.dt * pim.dt);
            let r = pim.delta_rotation_with_bias(&motion.bias);
            let p = motion.velocity * t
                + motion.gravity * half
                + pim.delta_position_with_bias(&motion.bias);
            // T_wb' = Exp(−ξ) T_wb: a turn R Exp(φ) is ω = −Rφ and moves the
            // origin's image by ρ = −dp − ω × p.
            let turn = r * pim.d_rotation_d_bias_gyro;
            let mut d_motion = SMatF64::<6, 6>::zeros();
            d_motion.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(-t);
            d_motion.fixed_view_mut::<3, 3>(0, 3).fill_diagonal(-half);
            let mut d_bias = SMatF64::<6, 6>::zeros();
            let by_gyro = (pim.d_position_d_bias_gyro + SO3F64::hat(p) * turn) * -1.0;
            d_bias
                .fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&by_gyro.into());
            d_bias
                .fixed_view_mut::<3, 3>(0, 3)
                .copy_from(&(pim.d_position_d_bias_accel * -1.0).into());
            d_bias
                .fixed_view_mut::<3, 3>(3, 0)
                .copy_from(&(turn * -1.0).into());
            FramePose {
                pose_cw: t_cb.compose(&Pose3d::new(r, p).inverse()),
                d_motion,
                d_bias,
            }
        };
        pims.iter().map(|(&id, pim)| (id, pose(pim))).collect()
    }

    /// The robust cost of `motion` and `points`; with `blocks`, also the
    /// points' normal equations.
    fn cost(
        &self,
        pims: &Preintegrated,
        motion: &Motion,
        points: &LandmarkStore,
        mut blocks: Option<&mut Vec<LandmarkBlock>>,
    ) -> (f64, f64) {
        let (mut near, mut total) = (0usize, 0usize);
        let (sigma, knee) = (self.tuning.pixel_sigma, self.tuning.huber_px);
        let hidden = huber(&SVecF64::<2>::new(HIDDEN_POINT_PX, 0.0), sigma, knee).1;
        let poses = self.poses(pims, motion);
        let mut cost = 0.0;
        for (i, (_, point)) in points.iter().enumerate() {
            let host = &poses[&point.host];
            let mut block = blocks.as_deref_mut().map(|b| &mut b[i]);
            if let Some(block) = block.as_mut() {
                block.begin([MOTION, BIAS]);
            }
            for (&(frame, camera), &pixel) in &point.observations {
                let target = &poses[&frame];
                let view = &self.cameras[usize::from(camera)];
                let target_cw = view.camera_from_primary.compose(&target.pose_cw);
                let (h, lm, k) = (&host.pose_cw, &point.value, &view.camera);
                let Some(block) = block.as_mut() else {
                    let r = anchored_residual(h, &target_cw, lm, pixel, k, MIN_DEPTH_M);
                    if (frame, camera) != (point.host, 0) {
                        total += 1;
                        near += usize::from(r.is_some_and(|r| r.norm() < MAX_SUPPORT_PX));
                    }
                    cost += r.map_or(hidden, |r| huber(&r, sigma, knee).1);
                    continue;
                };
                let row = anchored_residual_and_jacobians(h, &target_cw, lm, pixel, k, MIN_DEPTH_M);
                let Some(row) = row else {
                    cost += hidden;
                    continue;
                };
                let (weight, row_cost) = huber(&row.residual, sigma, knee);
                cost += row_cost;
                let d_motion = row.d_target * (target.d_motion - host.d_motion);
                let d_bias = row.d_target * (target.d_bias - host.d_bias);
                block.add_row(
                    Some((MOTION, &d_motion)),
                    Some((BIAS, &d_bias)),
                    &row.d_landmark,
                    &row.residual,
                    weight,
                );
            }
        }
        let (gravity, gyro, accel) = self.priors(motion);
        cost += 0.5 * (gravity * gravity + gyro.dot(gyro) + accel.dot(accel));
        (cost, near as f64 / total.max(1) as f64)
    }

    /// Gravity's length and the biases against what is known of them, in
    /// standard deviations.
    fn priors(&self, motion: &Motion) -> (f64, Vec3F64, Vec3F64) {
        (
            (motion.gravity.length() - GRAVITY_MAGNITUDE) / GRAVITY_SIGMA,
            motion.bias.gyro * (1.0 / self.tuning.initial_gyro_bias_sigma),
            motion.bias.accel * (1.0 / self.tuning.initial_accel_bias_sigma),
        )
    }

    /// The system of the twelve unknowns: the priors and `blocks` eliminated
    /// at damping `lambda`.
    fn reduce(&self, motion: &Motion, blocks: &mut [LandmarkBlock], lambda: f64) -> DenseSystem {
        let mut system = DenseSystem::default();
        system.reset(12);
        let (gravity, gyro, accel) = self.priors(motion);
        let up = motion.gravity * (1.0 / (motion.gravity.length() * GRAVITY_SIGMA));
        let row = SVecF64::<3>::new(up.x, up.y, up.z);
        system.add_block(3, 3, &(row * row.transpose()));
        system.add_gradient(3, &(row * gravity));
        for (offset, r, sigma) in [
            (BIAS, gyro, self.tuning.initial_gyro_bias_sigma),
            (BIAS + 3, accel, self.tuning.initial_accel_bias_sigma),
        ] {
            let information = SMatF64::<3, 3>::identity() * sigma.powi(-2);
            system.add_block(offset, offset, &information);
            system.add_gradient(offset, &SVecF64::<3>::new(r.x, r.y, r.z).unscale(sigma));
        }
        for block in blocks {
            block.eliminate_into(&mut system, lambda, lambda * 1e-3);
        }
        system
    }

    /// Levenberg-Marquardt over the motion and the points.
    fn optimize(&self, pims: &Preintegrated, start: Solution) -> (Solution, bool) {
        let mut best = start;
        let mut blocks = vec![LandmarkBlock::default(); best.points.len()];
        let (mut lambda, mut vee) = (self.tuning.lm_lambda_initial, 2.0);
        let (mut scratch, mut step) = (DampedScratch::default(), Vec::new());
        best.cost = self
            .cost(pims, &best.motion, &best.points, Some(&mut blocks))
            .0;
        for block in &mut blocks {
            block.prepare();
        }
        for _ in 0..MAX_STEPS {
            let system = self.reduce(&best.motion, &mut blocks, lambda);
            let mut next = best.clone();
            next.cost = f64::INFINITY;
            let mut max_step = f64::INFINITY;
            if damped_solve(&system, &mut scratch, &mut step, lambda, 0.0) {
                let d = |o: usize| Vec3F64::new(step[o], step[o + 1], step[o + 2]);
                next.motion.velocity += d(MOTION);
                next.motion.gravity += d(MOTION + 3);
                next.motion.bias.gyro += d(BIAS);
                next.motion.bias.accel += d(BIAS + 3);
                max_step = step.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                for ((id, _), block) in best.points.iter().zip(&blocks) {
                    let delta = block.back_substitute(&step);
                    max_step = max_step.max(delta.amax());
                    apply_landmark_step(&mut next.points, *id, &delta);
                }
                next.cost = self.cost(pims, &next.motion, &next.points, None).0;
            }
            if next.cost >= best.cost || !next.cost.is_finite() {
                (lambda, vee) = lambda_after_reject(lambda, vee);
                if let Some(done) = stop_after_reject(lambda, self.tuning.lm_lambda_max, max_step) {
                    return (best, done && next.cost.is_finite());
                }
                continue;
            }
            if best.cost - next.cost <= MIN_DECREASE * best.cost {
                return (next, true);
            }
            (lambda, vee) = (lambda / 3.0, 2.0);
            best = next;
            best.cost = self
                .cost(pims, &best.motion, &best.points, Some(&mut blocks))
                .0;
            for block in &mut blocks {
                block.prepare();
            }
        }
        (best, false)
    }

    /// Standard deviation of the solved velocity, from the inverse of the
    /// undamped information, scaled by the pixels' spread where that is
    /// larger than assumed.
    fn velocity_sigma(&self, pims: &Preintegrated, solution: &Solution) -> Option<f64> {
        let mut blocks = vec![LandmarkBlock::default(); solution.points.len()];
        let cost = self
            .cost(pims, &solution.motion, &solution.points, Some(&mut blocks))
            .0;
        let rows: usize = blocks.iter().map(LandmarkBlock::rows).sum();
        for block in &mut blocks {
            block.prepare();
        }
        let system = self.reduce(&solution.motion, &mut blocks, 0.0);
        let mut llt = DenseLlt::new(system.dim(), Par::Seq);
        llt.factor(&system.h).ok()?;
        let mut variance = 0.0;
        for axis in 0..3 {
            let mut unit = vec![0.0; system.dim()];
            unit[axis] = 1.0;
            variance += llt.solve_column(&unit).ok()?[axis];
        }
        let freedom = 2 * rows.max(1) - 3 * blocks.len().min(rows / 2);
        let spread = (2.0 * cost / freedom as f64).max(1.0);
        (variance >= 0.0).then(|| (variance * spread).sqrt())
    }
}
