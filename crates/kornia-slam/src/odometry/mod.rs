//! Sliding-window visual-inertial odometry: a Basalt-style fixed-lag
//! smoother over the rectified stereo pair.

mod config;
mod init;
mod keyframes;
mod landmarks;
mod linearize;
mod marginalize;
mod solve;
mod state;
#[cfg(test)]
mod synthetic;
#[cfg(test)]
mod tests;
mod window;

pub use config::{OdometryImuNoise, VioPipeline, VioTuning, VisualJacobians};

use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::optical_flow::TrackSetError;

/// Why a frame got no estimate.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OdometryError {
    #[error("the window is not initialized")]
    NotInitialized,
    #[error("no finite accelerometer sample to start from")]
    NoGravity,
    #[error("no IMU interval between the frames")]
    ImuGap,
    #[error("a state or the prior is not finite")]
    NonFinite,
    #[error("a prior variable is not in the window")]
    PriorOutsideWindow,
    #[error("the marginal prior is not finite")]
    Marginalization,
    #[error(transparent)]
    Flow(#[from] FlowPoolError),
    #[error(transparent)]
    Tracks(#[from] TrackSetError),
}
