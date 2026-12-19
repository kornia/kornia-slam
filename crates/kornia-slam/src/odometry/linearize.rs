//! The window's linear system: the variable order, the IMU edges and the
//! landmark rows, each landmark eliminated by its 3×3 Schur block.

use kornia_3d::camera::Camera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat15F64, SE3F64, SMatF64, Vec3F64, Vec15F64};
use kornia_factors::inertial::preintegration::residual_and_jacobians;
use kornia_factors::reprojection::{
    AnchoredLandmark, AnchoredProjection, AnchoredRow, UndistortedPinhole, anchored_residual,
    anchored_residual_and_jacobians, anchored_residual_and_jacobians_split,
};

use super::config::VisualJacobians;
use super::landmarks::{Landmark, LandmarkId, ObservationKey};
use super::marginalize::MissingVariable;
use super::state::{FrameId, POSE_DOF, STATE_DOF};
use super::window::{ImuEdge, PinholeView, Window, WindowCamera};
use crate::solver::dense_system::DenseSystem;
use crate::solver::landmark_schur::{LandmarkBlock, huber};

trait CameraView {
    type Lens: AnchoredProjection;

    fn lens(&self) -> &Self::Lens;
    fn camera_from_primary(&self) -> &Pose3d;
}

impl CameraView for WindowCamera {
    type Lens = Camera;

    #[inline]
    fn lens(&self) -> &Camera {
        &self.model
    }

    #[inline]
    fn camera_from_primary(&self) -> &Pose3d {
        &self.camera_from_primary
    }
}

impl CameraView for PinholeView {
    type Lens = UndistortedPinhole;

    #[inline]
    fn lens(&self) -> &UndistortedPinhole {
        &self.camera
    }

    #[inline]
    fn camera_from_primary(&self) -> &Pose3d {
        &self.camera_from_primary
    }
}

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
/// `order`: residual at the current values, Jacobians where
/// [`VisualJacobians`] says. A row whose poses are one variable (host and
/// stereo rows) has no pose columns. Returns `None` when the host is not in
/// the order.
#[cfg(test)]
pub(crate) fn landmark_rows(
    window: &Window,
    lm: &Landmark,
    order: &Order,
    rows: Rows<'_>,
    block: &mut LandmarkBlock,
    cost: &mut Cost,
) -> Option<()> {
    landmark_rows_keyed(window, lm, order, rows, block, cost, None)
}

struct WindowViews<'a, V> {
    window: &'a Window,
    views: &'a [V],
}

/// [`landmark_rows`], appending the key of every row that entered to `keys`.
pub(crate) fn landmark_rows_keyed(
    window: &Window,
    lm: &Landmark,
    order: &Order,
    rows: Rows<'_>,
    block: &mut LandmarkBlock,
    cost: &mut Cost,
    keys: Option<&mut Vec<ObservationKey>>,
) -> Option<()> {
    match window.pinhole_views() {
        Some(views) => landmark_rows_with(
            WindowViews { window, views },
            lm,
            order,
            rows,
            block,
            cost,
            keys,
        ),
        None => landmark_rows_with(
            WindowViews {
                window,
                views: &window.cameras,
            },
            lm,
            order,
            rows,
            block,
            cost,
            keys,
        ),
    }
}

fn landmark_rows_with<V: CameraView>(
    ctx: WindowViews<'_, V>,
    lm: &Landmark,
    order: &Order,
    rows: Rows<'_>,
    block: &mut LandmarkBlock,
    cost: &mut Cost,
    mut keys: Option<&mut Vec<ObservationKey>>,
) -> Option<()> {
    let WindowViews { window, views } = ctx;
    let host_offset = order.pose_offset(lm.host)?;
    let host = window.frame_pose(lm.host)?;
    let arm = window.tuning.visual_jacobians;
    let host_lin = window.frame_jacobian_pose(lm.host)?;
    let host_tangent = tangent_jacobian(window, arm, lm.host);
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
        let Some(view) = views.get(usize::from(camera)) else {
            continue;
        };
        let (Some(target), Some(target_lin)) =
            (window.frame_pose(frame), window.frame_jacobian_pose(frame))
        else {
            continue;
        };
        let to_camera = |pose: &Pose3d| view.camera_from_primary().compose(pose);
        let residual = anchored_residual(
            &host,
            &view.camera_from_primary().compose(&target),
            &lm.value,
            pixel,
            view.lens(),
            MIN_DEPTH_M,
        );
        let (target_cam, target_cam_lin) = (to_camera(&target), to_camera(&target_lin));
        let jacobians = jacobians_of(
            arm,
            (&host, &target_cam),
            (&host_lin, &target_cam_lin),
            &lm.value,
            pixel,
            view.lens(),
        );
        let (Some(residual), Some(row)) = (residual, jacobians) else {
            cost.skipped += 1;
            continue;
        };
        let (weight, row_cost) = huber(&residual, tuning.pixel_sigma, tuning.huber_px);
        cost.vision += row_cost;
        cost.rows[usize::from(camera).min(1)] += 1;
        if let Some(keys) = keys.as_deref_mut() {
            keys.push((frame, camera));
        }
        if frame == lm.host {
            block.add_row(None, None, &row.d_landmark, &residual, weight);
            continue;
        }
        let mut d_host = -row.d_target;
        let mut d_target = row.d_target;
        if let Some(j_r) = host_tangent {
            d_host *= j_r;
        }
        if let Some(j_r) = tangent_jacobian(window, arm, frame) {
            d_target *= j_r;
        }
        block.add_row(
            order.pose_offset(frame).map(|o| (o, &d_target)),
            Some((host_offset, &d_host)),
            &row.d_landmark,
            &residual,
            weight,
        );
    }
    Some(())
}

/// One row's Jacobians under `arm`, from the current and first-estimate
/// `(host, target camera)` poses.
fn jacobians_of<C: AnchoredProjection>(
    arm: VisualJacobians,
    current: (&Pose3d, &Pose3d),
    first: (&Pose3d, &Pose3d),
    lm: &AnchoredLandmark,
    pixel: [f64; 2],
    camera: &C,
) -> Option<AnchoredRow> {
    match arm {
        VisualJacobians::FirstEstimate => {
            anchored_residual_and_jacobians(first.0, first.1, lm, pixel, camera, MIN_DEPTH_M)
        }
        VisualJacobians::Current => {
            anchored_residual_and_jacobians(current.0, current.1, lm, pixel, camera, MIN_DEPTH_M)
        }
        VisualJacobians::BasaltHybrid => {
            anchored_residual_and_jacobians_split(current, first, lm, pixel, camera, MIN_DEPTH_M)
        }
    }
}

/// `J_r(δ)` of frame `id`'s pose under `Current`, when the pose is
/// linearized: the solver adds its step `Δ` to `δ`, and
/// `lin · Exp(δ + Δ) ≈ lin · Exp(δ) · Exp(J_r(δ) Δ)`, so a Jacobian for a
/// right perturbation of the current value maps to the step through
/// `J_r(δ)`. The other arms take the absolute-pose chain at the first
/// estimate, where the step is the perturbation (Basalt applies no `J_r`
/// there), which keeps the prior's gauge nullspace. `None` means identity.
fn tangent_jacobian(window: &Window, arm: VisualJacobians, id: FrameId) -> Option<SMatF64<6, 6>> {
    if arm != VisualJacobians::Current {
        return None;
    }
    let delta = window.frame_linearized_delta(id)?;
    Some(SE3F64::right_jacobian(
        Vec3F64::new(delta[0], delta[1], delta[2]),
        Vec3F64::new(delta[3], delta[4], delta[5]),
    ))
}

/// The cost of landmark `lm`'s rows at the current values.
#[cfg(test)]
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
        match anchored_residual(&host, &target, &lm.value, pixel, &view.model, MIN_DEPTH_M) {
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
    /// Prior and IMU edges, before any landmark is eliminated.
    pub base: DenseSystem,
    /// `base` with every landmark eliminated at the last [`reduce`]'s λ.
    pub system: DenseSystem,
    pub blocks: Vec<(LandmarkId, LandmarkBlock)>,
    pub used_blocks: usize,
    pub fixed_landmarks: usize,
    pub cost: Cost,
    /// The rows that entered, per used block: the trial cost counts these.
    row_keys: Vec<Vec<ObservationKey>>,
    /// Scratch: the prior's deltas and its system offsets.
    delta: Vec<f64>,
    offsets: Vec<usize>,
}

/// Linearizes the whole window at its current values ; the cost is `lin.cost`.
pub(crate) fn linearize(window: &Window, lin: &mut Linearization) -> Result<(), MissingVariable> {
    window.order(&mut lin.order);
    lin.base.reset(lin.order.dim());
    lin.cost = Cost::default();
    lin.fixed_landmarks = 0;
    lin.used_blocks = 0;
    window.prior_delta_into(&window.prior, &mut lin.delta);
    lin.cost.prior =
        window
            .prior
            .accumulate(&lin.delta, &lin.order, &mut lin.base, &mut lin.offsets)?;
    for (&from, edge) in &window.imu {
        let (Some((cost, residual, j_i, j_j)), Some(oi), Some(oj)) = (
            imu_edge(window, from, edge),
            lin.order.pose_offset(from),
            lin.order.pose_offset(edge.to),
        ) else {
            continue;
        };
        lin.cost.imu += cost;
        lin.base
            .add_pair(Some((oi, &j_i)), Some((oj, &j_j)), &edge.omega, &residual);
    }
    match window.pinhole_views() {
        Some(views) => linearize_landmarks(window, views, lin),
        None => linearize_landmarks(window, &window.cameras, lin),
    }
    reduce(lin, 0.0, 0.0);
    Ok(())
}

fn linearize_landmarks<V: CameraView>(window: &Window, views: &[V], lin: &mut Linearization) {
    for (&id, lm) in window.landmarks.iter() {
        if lin.used_blocks == lin.blocks.len() {
            lin.blocks.push((id, LandmarkBlock::default()));
            lin.row_keys.push(Vec::new());
        }
        let (slot_id, block) = &mut lin.blocks[lin.used_blocks];
        *slot_id = id;
        let keys = &mut lin.row_keys[lin.used_blocks];
        keys.clear();
        let rows = Rows::All;
        if landmark_rows_with(
            WindowViews { window, views },
            lm,
            &lin.order,
            rows,
            block,
            &mut lin.cost,
            Some(keys),
        )
        .is_none()
        {
            continue;
        }
        if !block.prepare() {
            lin.fixed_landmarks += 1;
        }
        lin.used_blocks += 1;
    }
}

/// `lin.system`: `lin.base` with every landmark eliminated, `H_ll` damped
/// by `max(λ · diag, λ_min)` (undamped at zero).
pub(crate) fn reduce(lin: &mut Linearization, lambda: f64, lambda_min: f64) {
    lin.system.copy_from(&lin.base);
    for (_, block) in &mut lin.blocks[..lin.used_blocks] {
        block.eliminate_into(&mut lin.system, lambda, lambda_min);
    }
}

/// The window's cost at its current values, every observation counted.
#[cfg(test)]
pub(crate) fn cost(window: &Window) -> Cost {
    cost_with(window, &mut Vec::new())
}

/// The cost at the current values of the factors `lin` linearized: prior,
/// IMU edges and exactly the visual rows that entered, so LM compares a
/// trial with its baseline on one objective. A row that now fails the
/// depth gate makes the cost infinite, which rejects the step. `delta` is
/// scratch for the prior's deltas.
pub(crate) fn trial_cost(window: &Window, lin: &Linearization, delta: &mut Vec<f64>) -> Cost {
    window.prior_delta_into(&window.prior, delta);
    let mut cost = Cost {
        prior: window.prior.cost(delta),
        ..Cost::default()
    };
    for (&from, edge) in &window.imu {
        if let Some((c, ..)) = imu_edge(window, from, edge) {
            cost.imu += c;
        }
    }
    match window.pinhole_views() {
        Some(views) => trial_vision_cost(window, views, lin, &mut cost),
        None => trial_vision_cost(window, &window.cameras, lin, &mut cost),
    }
    cost
}

fn trial_vision_cost<V: CameraView>(
    window: &Window,
    views: &[V],
    lin: &Linearization,
    cost: &mut Cost,
) {
    let tuning = &window.tuning;
    for ((id, _), keys) in lin.blocks[..lin.used_blocks].iter().zip(&lin.row_keys) {
        let (Some(lm), true) = (window.landmarks.get(*id), !keys.is_empty()) else {
            continue;
        };
        let Some(host) = window.frame_pose(lm.host) else {
            continue;
        };
        for &(frame, camera) in keys {
            let (Some(view), Some(target), Some(pixel)) = (
                views.get(usize::from(camera)),
                window.frame_pose(frame),
                lm.observations.get(&(frame, camera)),
            ) else {
                continue;
            };
            let target = view.camera_from_primary().compose(&target);
            match anchored_residual(&host, &target, &lm.value, *pixel, view.lens(), MIN_DEPTH_M) {
                Some(residual) => {
                    cost.vision += huber(&residual, tuning.pixel_sigma, tuning.huber_px).1;
                    cost.rows[usize::from(camera).min(1)] += 1;
                }
                None => {
                    cost.skipped += 1;
                    cost.vision = f64::INFINITY;
                }
            }
        }
    }
}

/// [`cost`] with `delta` as scratch for the prior's deltas.
#[cfg(test)]
pub(crate) fn cost_with(window: &Window, delta: &mut Vec<f64>) -> Cost {
    window.prior_delta_into(&window.prior, delta);
    let mut cost = Cost {
        prior: window.prior.cost(delta),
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
