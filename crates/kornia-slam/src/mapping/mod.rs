//! Mapping: the map itself, plus the algorithms and worker that operate on it.
//!
//! [`map`] owns the stored entities, structural queries, and the canonical
//! mutation and correction operations. Growth, culling, bundle adjustment and
//! scheduling are mapping algorithms layered on top; they read the map
//! immutably and write only through its operations.
//!
//! `keyframe_mapping` coordinates the optional work an accepted keyframe
//! earns — neighbour selection, pair growth, forward fusion — so the system
//! keeps admission, core publication and the tracker/IMU lifecycle.
//!
//! [`ba`] is bundle adjustment: window selection and the local solves.
//! [`ba::schur`] is the visual-inertial solver behind it; its IMU,
//! wheel-odometry and parked-robot factors come from `kornia_factors`.

pub mod ba;
pub mod culling;
pub mod global_vi_ba;
pub mod growth;
#[cfg(test)]
mod growth_reference_tests;
pub(crate) mod keyframe_mapping;
pub mod local_mapping;
pub mod map;
pub mod session;

pub use keyframe_mapping::{GrowthNeighbours, KeyframeGrowth};
pub use local_mapping::{
    BaWritebackCounters, GrowthQueueCounters, KeyframeJob, LocalMapping, LocalMappingMode,
};
pub use map::{Keyframe, Map, MapPoint};
