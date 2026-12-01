//! Dense solver pieces shared by the estimators: the information-form
//! system, the per-landmark 3×3 Schur block, Levenberg-Marquardt damping and
//! the gated two-view triangulation.

pub(crate) mod dense_system;
pub(crate) mod landmark_schur;
pub(crate) mod lm;
pub(crate) mod triangulation;
