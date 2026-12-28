//! Planar lidar odometry: a 2D laser scan matched against the recent scans,
//! starting from a motion prior such as the wheel odometry.
//!
//! [`PlanarOdometry`] follows Karto's sequential scan matcher (Olson, ICRA
//! 2009; Konolige et al., IROS 2010) on the kornia-3d correlative matcher. It
//! has no loop closing: the pose drifts slowly with the distance travelled.
//! After a slip or a push it searches wider, and says [`PlanarStatus::Lost`]
//! when that finds nothing.
//!
//! It reports keyframes, the edges between them and its health in the terms of
//! [`crate::fusion`]. The edges come from the scans alone: the motion prior is
//! not in them. [`LoopCloser`] finds the edges to keyframes of an earlier visit.
//!
//! [`GyroHeading`] makes a better prior: the distance of the wheels with the
//! heading change of a gyro. Its output is a prior only, never a wheel factor.

mod closer;
#[cfg(test)]
mod closer_tests;
mod gyro;
#[cfg(test)]
mod gyro_tests;
pub(crate) mod information;
#[cfg(test)]
mod information_tests;
pub(crate) mod odometry;
pub(crate) mod recovery;
#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod world;

pub use closer::{LoopCloser, LoopConfig, LoopMatch, LoopRefusal, LoopSearch, LoopView};
pub use gyro::{FusedMotion, GyroHeading, GyroHeadingConfig, HeadingSource, WheelsReason};
pub use odometry::{
    PlanarConfig, PlanarError, PlanarOdometry, PlanarScan, PlanarStatus, PlanarUpdate,
};
