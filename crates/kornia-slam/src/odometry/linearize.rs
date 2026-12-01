//! The window's linear system: the variable order, the IMU edges and the
//! landmark rows, each landmark eliminated by its 3×3 Schur block.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, Vec15F64};
use kornia_factors::inertial::preintegration::residual_and_jacobians;
use kornia_factors::reprojection::{anchored_residual, anchored_residual_and_jacobians};

use super::config::VisualJacobians;
use super::landmarks::{Landmark, LandmarkId};
use super::marginalize::MissingVariable;
use super::state::{FrameId, POSE_DOF, STATE_DOF};
use super::window::{ImuEdge, Window};
use crate::solver::dense_system::DenseSystem;
use crate::solver::landmark_schur::{LandmarkBlock, huber};

/// Rows of points closer than this to the target camera are skipped, m.
const MIN_DEPTH_M: f64 = 1e-3;

/// What a frame contributes to the order: its 6-DOF pose or its 15-DOF state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VarKind {
    Pose,
    State,
}

impl VarKind {
    pub(crate) fn dim(self) -> usize {
        match self {
            Self::Pose => POSE_DOF,
            Self::State => STATE_DOF,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OrderEntry {
    pub id: FrameId,
    pub kind: VarKind,
    pub offset: usize,
}

/// Variable order of a system: keyframe poses by time, then frame states by
/// time (`sqrt_keypoint_vio.cpp:1033-1055`).
#[derive(Debug, Clone, Default)]
pub(crate) struct Order {
    entries: Vec<OrderEntry>,
    dim: usize,
}

impl Order {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.dim = 0;
    }

    pub(crate) fn push(&mut self, id: FrameId, kind: VarKind) {
        self.entries.push(OrderEntry {
            id,
            kind,
            offset: self.dim,
        });
        self.dim += kind.dim();
    }

    pub(crate) fn entries(&self) -> &[OrderEntry] {
        &self.entries
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn find(&self, id: FrameId) -> Option<&OrderEntry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    /// Offset of `id`'s pose block, when it is in the order.
    pub(crate) fn pose_offset(&self, id: FrameId) -> Option<usize> {
        self.find(id).map(|entry| entry.offset)
    }
}

/// Cost of the window: Huber vision, IMU with its bias walk, and the prior
/// at the current deltas (`sqrt_keypoint_vio.cpp:1269-1291`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Cost {
    pub vision: f64,
    pub imu: f64,
    pub prior: f64,
    /// Visual rows used, per camera, and rows skipped for cheirality.
    pub rows: [usize; 2],
    pub skipped: usize,
}

impl Cost {
    pub(crate) fn total(&self) -> f64 {
        self.vision + self.imu + self.prior
    }
}

/// Which frames a landmark's rows may use.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rows<'a> {
    /// Every window frame (optimization).
    All,
    /// Only frames in this order (marginalization).
    In(&'a Order),
}

/// The rows of landmark `lm` into `block`, pose blocks at their offsets in
/// `order`: residual at the current values, Jacobians at the first-estimate
/// poses. A row whose poses are one variable (host
/// and stereo rows) has no pose columns. Returns the rows' cost, or `None`
/// when the host is not in the order.
pub(crate) fn landmark_rows(
    window: &Window,
    lm: &Landmark,
    order: &Order,
    rows: Rows<'_>,
    block: &mut LandmarkBlock,
    cost: &mut Cost,
) -> Option<()> {
    let host_offset = order.pose_offset(lm.host)?;
    let host = window.frame_pose(lm.host)?;
    let current = window.tuning.visual_jacobians == VisualJacobians::Current;
    let jacobian_pose = |id: FrameId| {
        if current {
            window.frame_pose(id)
        } else {
            window.frame_jacobian_pose(id)
        }
    };
    let host_lin = jacobian_pose(lm.host)?;
    let allowed = |frame: FrameId| match rows {
        Rows::All => true,
        Rows::In(o) => o.find(frame).is_some(),
    };
    block.begin(
        lm.observations
            .keys()
            .filter(|(frame, _)| allowed(*frame))
            .filter_map(|(frame, _)| order.pose_offset(*frame)),
    );
    let tuning = &window.tuning;
    for (&(frame, camera), &pixel) in &lm.observations {
        if !allowed(frame) {
            continue;
        }
        let Some(view) = window.cameras.get(usize::from(camera)) else {
            continue;
        };
        let (Some(target), Some(target_lin)) = (window.frame_pose(frame), jacobian_pose(frame))
        else {
            continue;
        };
        let to_camera = |pose: &Pose3d| view.camera_from_primary.compose(pose);
        let residual = anchored_residual(
            &host,
            &to_camera(&target),
            &lm.value,
            pixel,
            &view.camera,
            MIN_DEPTH_M,
        );
        let jacobians = anchored_residual_and_jacobians(
            &host_lin,
            &to_camera(&target_lin),
            &lm.value,
            pixel,
            &view.camera,
            MIN_DEPTH_M,
        );
        let (Some(residual), Some(row)) = (residual, jacobians) else {
            cost.skipped += 1;
            continue;
        };
        let (weight, row_cost) = huber(&residual, tuning.pixel_sigma, tuning.huber_px);
        cost.vision += row_cost;
        cost.rows[usize::from(camera).min(1)] += 1;
        let (t, h) = if frame == lm.host {
            (None, None)
        } else {
            (order.pose_offset(frame), Some(host_offset))
        };
        block.add_row(t, h, &row.d_target, &row.d_landmark, &residual, weight);
    }
    Some(())
}

/// The cost of landmark `lm`'s rows at the current values.
fn landmark_cost(window: &Window, lm: &Landmark, cost: &mut Cost) {
    let Some(host) = window.frame_pose(lm.host) else {
        return;
    };
    let tuning = &window.tuning;
    for (&(frame, camera), &pixel) in &lm.observations {
        let (Some(view), Some(target)) = (
            window.cameras.get(usize::from(camera)),
            window.frame_pose(frame),
        ) else {
            continue;
        };
        let target = view.camera_from_primary.compose(&target);
        match anchored_residual(&host, &target, &lm.value, pixel, &view.camera, MIN_DEPTH_M) {
            Some(residual) => {
                cost.vision += huber(&residual, tuning.pixel_sigma, tuning.huber_px).1;
                cost.rows[usize::from(camera).min(1)] += 1;
            }
            None => cost.skipped += 1,
        }
    }
}

/// The IMU edge from `from` into `system`: Jacobians from one call with
/// every state at its linearization point, the residual from a second call
/// at the current values when either is linearized (`imu_block.hpp:44-54`).
/// Returns `(cost, residual, J_from, J_to)`; `None` when a state is missing.
pub(crate) fn imu_edge(
    window: &Window,
    from: FrameId,
    edge: &ImuEdge,
) -> Option<(f64, Vec15F64, Mat15F64, Mat15F64)> {
    let (i, j) = (window.states.get(&from)?, window.states.get(&edge.to)?);
    let (li, lj) = (i.jacobian_point(), j.jacobian_point());
    let (mut residual, j_i, j_j) = residual_and_jacobians(
        li.nav_state(),
        lj.nav_state(),
        &edge.pim,
        &window.gravity,
        Some(&window.t_bc),
    );
    if i.is_linearized() || j.is_linearized() {
        let (vi, vj) = (i.value(), j.value());
        residual = residual_and_jacobians(
            vi.nav_state(),
            vj.nav_state(),
            &edge.pim,
            &window.gravity,
            Some(&window.t_bc),
        )
        .0;
    }
    let cost = 0.5 * residual.dot(&(edge.omega * residual));
    Some((cost, residual, j_i, j_j))
}

/// Everything one linearization leaves for the solve.
#[derive(Debug, Default)]
pub(crate) struct Linearization {
    pub order: Order,
    pub system: DenseSystem,
    pub blocks: Vec<(LandmarkId, LandmarkBlock)>,
    pub used_blocks: usize,
    /// `½ Σ b_lᵀ H_ll⁻¹ b_l`, the landmarks' share of the model decrease.
    pub landmark_model: f64,
    pub fixed_landmarks: usize,
    pub cost: Cost,
}

/// Linearizes the whole window at its current values ; the cost is `lin.cost`.
pub(crate) fn linearize(window: &Window, lin: &mut Linearization) -> Result<(), MissingVariable> {
    window.order(&mut lin.order);
    lin.system.reset(lin.order.dim());
    lin.cost = Cost::default();
    lin.landmark_model = 0.0;
    lin.fixed_landmarks = 0;
    lin.used_blocks = 0;
    lin.cost.prior = window.prior.accumulate(
        &window.prior_delta(&window.prior),
        &lin.order,
        &mut lin.system,
    )?;
    for (&from, edge) in &window.imu {
        let (Some((cost, residual, j_i, j_j)), Some(oi), Some(oj)) = (
            imu_edge(window, from, edge),
            lin.order.pose_offset(from),
            lin.order.pose_offset(edge.to),
        ) else {
            continue;
        };
        lin.cost.imu += cost;
        lin.system
            .add_pair(Some((oi, &j_i)), Some((oj, &j_j)), &edge.omega, &residual);
    }
    for (&id, lm) in window.landmarks.iter() {
        if lin.used_blocks == lin.blocks.len() {
            lin.blocks.push((id, LandmarkBlock::default()));
        }
        let (slot_id, block) = &mut lin.blocks[lin.used_blocks];
        *slot_id = id;
        if landmark_rows(window, lm, &lin.order, Rows::All, block, &mut lin.cost).is_none() {
            continue;
        }
        match block.eliminate_into(&mut lin.system) {
            Some(model) => lin.landmark_model += model,
            None => lin.fixed_landmarks += 1,
        }
        lin.used_blocks += 1;
    }
    Ok(())
}

/// The window's cost at its current values.
pub(crate) fn cost(window: &Window) -> Cost {
    let mut cost = Cost {
        prior: window.prior.cost(&window.prior_delta(&window.prior)),
        ..Cost::default()
    };
    for (&from, edge) in &window.imu {
        if let Some((c, ..)) = imu_edge(window, from, edge) {
            cost.imu += c;
        }
    }
    for (_, lm) in window.landmarks.iter() {
        landmark_cost(window, lm, &mut cost);
    }
    cost
}
