//! The edge between consecutive frames of a window without an IMU: the motion
//! goes on at constant velocity, as loosely as the acceleration it leaves out.
//! It stands where the IMU edge does, so every pose the prior takes in is
//! observed in all six directions and a frame that sees few landmarks is held.

use std::collections::BTreeSet;

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat6F64, SE3F64, SO3F64, Vec6F64};
use kornia_factors::relative_pose;
use kornia_factors::reprojection::{AnchoredRow, anchored_residual_and_jacobians};

use super::config::VioTuning;
use super::landmarks::LandmarkId;
use super::linearize::MIN_DEPTH_M;
use super::state::FrameId;
use super::window::Window;
use crate::solver::landmark_schur::huber;

/// Before a window's first motion the speed is unknown: what an acceleration
/// from rest reaches in this time, s.
const UNKNOWN_SPEED_SEC: f64 = 1.0;

/// Gauss-Newton steps of [`align_newest`], as Basalt takes.
const ALIGN_STEPS: usize = 2;

/// A constant-velocity constraint from one frame to the next, `to`.
pub(crate) struct MotionEdge {
    pub to: FrameId,
    /// Predicted `T_from · T_to⁻¹`, camera 0 of `to` in camera 0 of `from`.
    delta: Pose3d,
    omega: Mat6F64,
}

impl MotionEdge {
    /// The edge from the pose `from` over `dt` seconds, and the pose it
    /// predicts. `before` is the previous pose and the seconds since it;
    /// without one the camera is taken to stay.
    pub(crate) fn predict(
        from: &Pose3d,
        before: Option<(Pose3d, f64)>,
        to: FrameId,
        dt: f64,
        tuning: &VioTuning,
    ) -> (Self, Pose3d) {
        let motion = before.map_or(Pose3d::IDENTITY, |(pose, since)| {
            scaled_motion(&from.compose(&pose.inverse()), dt / since)
        });
        let since = before.map_or(UNKNOWN_SPEED_SEC, |(_, since)| since);
        // What a constant acceleration adds to the last interval's mean speed.
        let reach = 0.5 * dt * (dt + since);
        let information = |sigma: f64| (sigma * reach).powi(-2);
        let mut omega = Mat6F64::zeros();
        for d in 0..3 {
            omega[(d, d)] = information(tuning.motion_accel_sigma);
            omega[(3 + d, 3 + d)] = information(tuning.motion_angular_accel_sigma);
        }
        let edge = Self {
            to,
            delta: motion.inverse(),
            omega,
        };
        (edge, motion.compose(from))
    }

    pub(crate) fn omega(&self) -> &Mat6F64 {
        &self.omega
    }
}

/// The edge's cost, residual at the current values and Jacobian on `from` at
/// the linearization points; the one on `edge.to` is its negation.
pub(crate) fn motion_edge(
    window: &Window,
    from: FrameId,
    edge: &MotionEdge,
) -> Option<(f64, Vec6F64, Mat6F64)> {
    let (i, j) = (window.poses.get(&from)?, window.poses.get(&edge.to)?);
    let at = |i: &Pose3d, j: &Pose3d| {
        let same = Pose3d::IDENTITY;
        relative_pose::residual_and_jacobian(i, j, &same, &same, &edge.delta)
    };
    let (mut residual, jacobian) = at(&i.jacobian_point(), &j.jacobian_point());
    if i.is_linearized() || j.is_linearized() {
        residual = at(&i.value(), &j.value()).0;
    }
    let cost = 0.5 * residual.dot(&(edge.omega * residual));
    Some((cost, residual, jacobian))
}

/// Moves the newest pose, `edge.to`, alone onto the landmarks it sees, its
/// motion edge from `from` holding what they leave free
/// (`ba_base.cpp`, `optimize_single_frame_pose`). A prediction without an IMU
/// is too coarse to triangulate new landmarks from.
pub(crate) fn align_newest(window: &mut Window, from: FrameId) {
    for _ in 0..ALIGN_STEPS {
        let Some((to, step)) = newest_step(window, from) else {
            return;
        };
        if let Some(pose) = window.poses.get_mut(&to) {
            pose.apply_increment(&step);
        }
    }
}

/// The newest pose and its Gauss-Newton step, every other variable fixed.
fn newest_step(window: &Window, from: FrameId) -> Option<(FrameId, Vec6F64)> {
    let edge = window.motions.get(&from)?;
    let (_, residual, j_from) = motion_edge(window, from, edge)?;
    let mut h = j_from.transpose() * edge.omega * j_from;
    let mut b = -(j_from.transpose() * (edge.omega * residual));
    for (_, row) in rows_of(window, edge.to) {
        let tuning = &window.tuning;
        let (weight, _) = huber(&row.residual, tuning.pixel_sigma, tuning.huber_px);
        let jt = row.d_target.transpose() * weight;
        h += jt * row.d_target;
        b += jt * row.residual;
    }
    Some((edge.to, -h.cholesky()?.solve(&b)))
}

/// How many landmarks of older frames `frame` sees in front of a camera, so
/// that they hold its pose.
pub(crate) fn landmarks_holding(window: &Window, frame: FrameId) -> usize {
    let seen: BTreeSet<LandmarkId> = rows_of(window, frame).map(|(id, _)| id).collect();
    seen.len()
}

/// The rows of `frame` on the landmarks that other frames host, at the
/// current values.
fn rows_of(window: &Window, frame: FrameId) -> impl Iterator<Item = (LandmarkId, AnchoredRow)> {
    let pose = window.frame_pose(frame);
    let observations = window.frame_observations.get(&frame).into_iter().flatten();
    observations.filter_map(move |o| {
        let lm = window.landmarks.get(o.landmark)?;
        let view = window.cameras.get(usize::from(o.camera))?;
        if lm.host == frame {
            return None;
        }
        let row = anchored_residual_and_jacobians(
            &window.frame_pose(lm.host)?,
            &view.camera_from_primary.compose(&pose?),
            &lm.value,
            o.pixel,
            &view.camera,
            MIN_DEPTH_M,
        )?;
        Some((o.landmark, row))
    })
}

/// The rigid motion `motion` at constant twist over `intervals` times its
/// duration.
pub(super) fn scaled_motion(motion: &Pose3d, intervals: f64) -> Pose3d {
    let (rho, omega) = SE3F64::new(SO3F64::from_matrix(&motion.rotation), motion.translation).log();
    let scaled = SE3F64::exp(rho * intervals, omega * intervals);
    Pose3d::new(scaled.r.matrix(), scaled.t)
}
