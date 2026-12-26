//! Frame-to-map tracking: pose estimation, optical flow, the motion model and
//! the keyframe and loss-recovery policies, relocalization, and the parallax
//! measure the keyframe policy can key off.

pub(crate) mod flow_config;
pub(crate) mod flow_counters;
pub(crate) mod flow_first;
pub(crate) mod flow_pool;
pub(crate) mod flow_tracker;
pub mod local_map;
pub(crate) mod motion;
pub mod optical_flow;
pub(crate) mod parallax;
mod policy;
pub mod pose_estimation;
pub mod pose_gate;
pub mod relocalization;
pub mod timings;
pub(crate) mod tracker;

pub use flow_pool::FlowPoolError;
pub use local_map::{
    LocalMapRules, LocalMapSelection, LocalMapSelectionConfig, select_local_map_points,
};
pub use parallax::{median_compensated_parallax_px, median_parallax_px};
pub use policy::{
    KeyframeAsks, KeyframeEvidence, KeyframeInsertionStrategy, KeyframePolicy, KeyframeRules,
    KeyframesWhileLost, Stillness, TrackingLossRecoveryPolicy,
};
pub use pose_estimation::MapProjectionEstimator;
pub use timings::TrackingTimings;
