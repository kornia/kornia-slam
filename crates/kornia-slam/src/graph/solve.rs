//! The f64 solve: Gauss-Newton with exact Jacobians, damped only while an
//! undamped step fails to lower the cost.

use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernel;
use kornia_algebra::{Mat6F64, SE3F64, SO3F64, Vec3F64, Vec6F64};
use kornia_factors::relative_pose::residual_and_jacobian;

use super::information::Whitening;
use super::manifold::Basis;
use super::observability::{Freedom, freedom};
use super::system::{BlockMatrix, Pattern};
use super::{EdgeKernel, GraphError};
use crate::solver::lm::{lambda_after_accept, lambda_after_reject};

/// A step whose model promises less than this share of `1 + cost` moves no
/// pose by a measurable part of its own sigma: the solve has converged.
const DECREASE_TOLERANCE: f64 = 1e-12;
/// Damping after the first undamped step that fails, relative to the diagonal.
const FIRST_LAMBDA: f64 = 1e-4;
/// Damping below this is dropped, so that the last steps are undamped.
const LAMBDA_MIN: f64 = 1e-8;
const LAMBDA_MAX: f64 = 1e12;

/// An edge as the solve sees it, between indices into the pose list.
#[derive(Debug, Clone)]
pub(super) struct Constraint {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) relative: Pose3d,
    pub(super) whitening: Whitening,
    pub(super) kernel: EdgeKernel,
}

/// An edge's whitened error at a set of poses.
pub(super) struct Error {
    pub(super) whitened: Vec6F64,
    /// Whitened change per right perturbation of the poses at `from` and `to`.
    pub(super) jacobians: [Mat6F64; 2],
}

impl Constraint {
    /// The same, for the poses of its two ends alone.
    pub(super) fn between(self) -> Self {
        Self {
            from: 0,
            to: 1,
            ..self
        }
    }

    pub(super) fn error(&self, poses: &[Pose3d]) -> Error {
        // In the frame of the body at `from`: the residual depends on the
        // relative pose alone, and world coordinates would only cost digits.
        let identity = Pose3d::IDENTITY;
        let relative = poses[self.from].inverse().compose(&poses[self.to]);
        let (residual, per_from) = residual_and_jacobian(
            &identity,
            &relative.inverse(),
            &identity,
            &identity,
            &self.relative,
        );
        // That Jacobian perturbs world-to-body poses; a body moved by `Exp(ξ)`
        // moves its world-to-body pose by `Exp(-ξ)` on the other side.
        let per_from = self.whitening.rows * per_from;
        Error {
            whitened: self.whitening.rows * residual,
            jacobians: [-per_from, per_from * adjoint(&relative)],
        }
    }

    pub(super) fn squared(&self, poses: &[Pose3d]) -> f64 {
        self.error(poses).whitened.norm_squared()
    }
}

/// Moves a small motion of the body at `pose` to the frame `pose` is in.
pub(super) fn adjoint(pose: &Pose3d) -> Mat6F64 {
    let rotation = SO3F64::from_matrix(&pose.rotation);
    SE3F64::new(rotation, pose.translation).adjoint()
}

/// `½ Σ ρ(|W r|²)`.
pub(super) fn cost(constraints: &[Constraint], poses: &[Pose3d]) -> f64 {
    constraints
        .iter()
        .map(|constraint| constraint.kernel.rho(constraint.squared(poses)))
        .sum::<f64>()
        * 0.5
}

pub(super) struct Solved {
    pub(super) poses: Vec<Pose3d>,
    pub(super) iterations: usize,
    pub(super) cost_before: f64,
    pub(super) cost_after: f64,
}

/// Minimises [`cost`] over every pose but the first.
pub(super) fn solve(
    basis: &Basis,
    mut poses: Vec<Pose3d>,
    constraints: &[Constraint],
    max_iterations: usize,
) -> Result<Result<Solved, Freedom>, GraphError> {
    if let Some(freedom) = freedom(basis, &poses, constraints.iter())? {
        return Ok(Err(freedom));
    }
    let cost_before = cost(constraints, &poses);
    if !cost_before.is_finite() {
        return Err(GraphError::NonFinite);
    }
    let solved = |poses, iterations, cost_after| Solved {
        poses,
        iterations,
        cost_before,
        cost_after,
    };
    if poses.len() < 2 {
        return Ok(Ok(solved(poses, 0, cost_before)));
    }
    let pairs = constraints
        .iter()
        .filter_map(|c| Some((block_of(c.from)?, block_of(c.to)?)));
    let pattern = Pattern::new(basis.dof, poses.len() - 1, pairs)?;
    let mut factor_values = Vec::new();
    let mut current = cost_before;
    let (mut lambda, mut growth) = (0.0, 2.0);
    // The undamped step does not lower the cost at these poses.
    let mut undamped_failed = false;
    let mut system = linearise(basis, &pattern, constraints, &poses);
    for iteration in 0..max_iterations {
        if system.rejected > 0 {
            // A kernel that gives an edge no weight at all takes it out.
            let kept = constraints
                .iter()
                .filter(|c| c.kernel.weight(c.squared(&poses)) > 0.0);
            if let Some(freedom) = freedom(basis, &poses, kept)? {
                return Ok(Err(freedom));
            }
        }
        let diagonal = system.hessian.diagonal();
        let step = step(&pattern, &system, &diagonal, lambda, &mut factor_values)?;
        let Some(step) = step else {
            (lambda, growth) = raise(lambda, growth);
            if lambda > LAMBDA_MAX {
                return Err(GraphError::NotConverged(iteration));
            }
            continue;
        };
        // Madsen, Nielsen and Tingleff, Methods for Non-Linear Least Squares
        // Problems, eq. 3.14.
        let promised: f64 = 0.5
            * step
                .iter()
                .zip(&diagonal)
                .zip(&system.gradient)
                .map(|((h, d), g)| h * (lambda * d * h - g))
                .sum::<f64>();
        if promised <= DECREASE_TOLERANCE * (1.0 + current) {
            // Damping alone can make a step small. But where the undamped step
            // failed, and every shorter one down to here, what they promise is
            // below the rounding of the cost.
            if lambda == 0.0 || undamped_failed {
                return Ok(Ok(solved(poses, iteration, current)));
            }
            (lambda, growth) = (0.0, 2.0);
            continue;
        }
        let trial = moved(basis, &poses, &step);
        let trial_cost = cost(constraints, &trial);
        if trial_cost < current {
            let quality = (current - trial_cost) / promised;
            lambda = lambda_after_accept(lambda, quality, 0.0);
            if lambda < LAMBDA_MIN {
                lambda = 0.0;
            }
            growth = 2.0;
            undamped_failed = false;
            poses = trial;
            current = trial_cost;
            system = linearise(basis, &pattern, constraints, &poses);
        } else {
            undamped_failed |= lambda == 0.0;
            (lambda, growth) = raise(lambda, growth);
            if lambda > LAMBDA_MAX {
                return Err(GraphError::NotConverged(iteration));
            }
        }
    }
    Err(GraphError::NotConverged(max_iterations))
}

fn raise(lambda: f64, growth: f64) -> (f64, f64) {
    if lambda == 0.0 {
        (FIRST_LAMBDA, growth)
    } else {
        lambda_after_reject(lambda, growth)
    }
}

/// The first pose is fixed; the others are blocks in order.
fn block_of(node: usize) -> Option<usize> {
    node.checked_sub(1)
}

fn moved(basis: &Basis, poses: &[Pose3d], step: &[f64]) -> Vec<Pose3d> {
    let mut moved = poses.to_vec();
    for (pose, step) in moved.iter_mut().skip(1).zip(step.chunks(basis.dof)) {
        *pose = basis.retract(pose, step);
    }
    moved
}

struct System<'a> {
    hessian: BlockMatrix<'a>,
    gradient: Vec<f64>,
    /// Edges whose kernel gives them no weight.
    rejected: usize,
}

fn linearise<'a>(
    basis: &Basis,
    pattern: &'a Pattern,
    constraints: &[Constraint],
    poses: &[Pose3d],
) -> System<'a> {
    let mut hessian = BlockMatrix::zeros(pattern);
    let mut gradient = vec![0.0; pattern.dim()];
    let mut rejected = 0;
    for constraint in constraints {
        let error = constraint.error(poses);
        let weight = constraint.kernel.weight(error.whitened.norm_squared());
        if weight <= 0.0 {
            rejected += 1;
            continue;
        }
        let nodes = [constraint.from, constraint.to];
        let blocks = nodes.map(block_of);
        let jacobians: [Mat6F64; 2] = std::array::from_fn(|end| {
            let body = basis.in_body(&poses[nodes[end]].rotation, Vec3F64::ZERO);
            error.jacobians[end] * body
        });
        for (block, jacobian) in blocks.iter().zip(&jacobians) {
            let Some(block) = *block else { continue };
            let weighted = jacobian.transpose() * weight;
            hessian.add(block, block, &(weighted * jacobian));
            let slope = weighted * error.whitened;
            for col in 0..basis.dof {
                gradient[block * basis.dof + col] += slope[col];
            }
        }
        if let [Some(from), Some(to)] = blocks {
            let coupling = jacobians[0].transpose() * jacobians[1] * weight;
            hessian.add(from, to, &coupling);
        }
    }
    System {
        hessian,
        gradient,
        rejected,
    }
}

/// `-(H + λ diag H)⁻¹ g`, `None` when that matrix does not factor.
fn step(
    pattern: &Pattern,
    system: &System<'_>,
    diagonal: &[f64],
    lambda: f64,
    factor: &mut Vec<f64>,
) -> Result<Option<Vec<f64>>, GraphError> {
    let damped = system.hessian.damped(|col| lambda * diagonal[col]);
    let Some(factor) = pattern.factor(&damped, factor)? else {
        return Ok(None);
    };
    let mut step: Vec<f64> = system.gradient.iter().map(|value| -value).collect();
    Ok(pattern.solve(&factor, &mut step)?.then_some(step))
}

impl EdgeKernel {
    pub(super) fn weight(&self, squared: f64) -> f64 {
        self.kind.weight(squared, self.scale * self.scale)
    }

    pub(super) fn rho(&self, squared: f64) -> f64 {
        self.kind.rho(squared, self.scale * self.scale)
    }
}
