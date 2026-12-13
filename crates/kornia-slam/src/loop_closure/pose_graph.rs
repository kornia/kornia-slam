use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use thiserror::Error;

/// Configuration for pose-graph optimization.
#[derive(Debug, Clone)]
pub struct PgoConfig {
    pub loop_edge_weight: f32,
    pub max_iterations: usize,
    pub cost_tolerance: f32,
    pub gradient_tolerance: f32,
    pub initial_lambda: f32,
}

impl Default for PgoConfig {
    fn default() -> Self {
        Self {
            loop_edge_weight: 0.5,
            max_iterations: 30,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
            initial_lambda: 1e-3,
        }
    }
}

/// Runtime inertial frame needed by gravity-preserving PGO.
#[derive(Debug, Clone, Copy)]
pub struct InertialPgoContext {
    pub gravity_world: Vec3F64,
}

/// Pose snapshot and optimized poses required for safe live-map writeback.
#[derive(Debug, Clone)]
pub struct PgoResult {
    pub keyframe_indices: Vec<usize>,
    pub original_poses: Vec<Pose3d>,
    pub optimized_poses: Vec<Pose3d>,
    pub iterations: usize,
    pub usable: bool,
    /// Why the solve is not usable, set exactly when `usable` is false.
    pub unusable_reason: Option<String>,
    /// Usable although it stopped at the iteration cap.
    pub capped: bool,
}

/// Why a finished solve must not be written back, or `None` when it may: it converged, its costs
/// are finite, gravity kept its direction (within 1e-4 rad), the cost fell and the new loop's
/// residual did not grow. A solve stopped at `max_iterations` counts as converged when its cost
/// and the new loop's residual both fell.
pub(super) fn unusable_reason(
    converged: bool,
    iterations: usize,
    max_iterations: usize,
    (cost_before, cost_after): (f64, f64),
    (loop_before, loop_after): (f64, f64),
    gravity_error_rad: Option<f64>,
) -> Option<String> {
    let mut reasons = Vec::new();
    // The f32 solve reaches its optimum in a few iterations, then trades about 1e-5 relative cost
    // noise against the 1e-6 stop rule until the cap; such a stop is not divergence.
    let capped_improved =
        iterations >= max_iterations && cost_after < cost_before && loop_after < loop_before;
    if !converged && !capped_improved {
        reasons.push(format!("not converged after {iterations} iterations"));
    }
    if ![cost_before, cost_after, loop_before, loop_after]
        .into_iter()
        .all(f64::is_finite)
    {
        reasons.push("non-finite cost or loop residual".to_string());
    }
    if let Some(error) = gravity_error_rad
        && !(error.is_finite() && error <= 1e-4)
    {
        reasons.push(format!("gravity moved by {error:.2e} rad"));
    }
    if cost_after >= cost_before {
        reasons.push(format!(
            "cost did not fall ({cost_before:.4e} -> {cost_after:.4e})"
        ));
    }
    if loop_after > loop_before {
        reasons.push(format!(
            "loop residual grew ({loop_before:.4} -> {loop_after:.4})"
        ));
    }
    (!reasons.is_empty()).then(|| format!("unusable solve: {}", reasons.join("; ")))
}

/// Pose-graph construction or solve failure.
#[derive(Debug, Error)]
pub enum PgoError {
    #[error("pose graph needs at least two keyframes")]
    TooFewKeyframes,
    #[error("loop edge references a keyframe outside the map snapshot")]
    MissingLoopKeyframe,
    #[error("invalid pose graph: {0}")]
    InvalidGraph(String),
    #[error("pose graph optimization failed: {0}")]
    Solver(String),
}

pub(super) fn max_gravity_alignment_error(
    original_poses: &[Pose3d],
    optimized_poses: &[Pose3d],
    gravity_world: Vec3F64,
) -> f64 {
    let gravity_axis = gravity_world.normalize();
    original_poses
        .iter()
        .zip(optimized_poses)
        .map(|(before, after)| {
            let before_camera = (before.rotation * gravity_axis).normalize();
            let after_camera = (after.rotation * gravity_axis).normalize();
            before_camera.dot(after_camera).clamp(-1.0, 1.0).acos()
        })
        .fold(0.0, f64::max)
}
