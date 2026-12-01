//! Knobs of the `WindowedU8` flow step, shared by the tracking config and
//! the flow tracker.

/// The search for `WindowedU8` tracks that failed at the first level.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KltRetry {
    #[default]
    Off,
    /// Re-run the failed tracks over levels `0..=max_level` after the join
    /// (VINS-Fusion's retry, `feature_tracker.cpp:118-133`).
    CoarseLevel { max_level: usize },
}

/// Round-trip check of `WindowedU8` flow: each track is solved back into the
/// previous frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ForwardBackward {
    #[default]
    Off,
    /// Drop a track whose round trip exceeds `max_round_trip_px`, checked on
    /// frames whose index is a multiple of `every_n_frames`.
    Enabled {
        max_round_trip_px: f32,
        max_iter: usize,
        every_n_frames: usize,
    },
}

/// Shi-Tomasi refill of a camera's `WindowedU8` tracks, one camera per frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrackRefill {
    #[default]
    Off,
    /// Refill to `per_camera` tracks when fewer than `refill_below` of them
    /// are left, `min_spacing_px` apart and `border_px` from the edge. It
    /// runs inside a flow step, so a rig with no track left waits for ORB.
    Enabled {
        per_camera: usize,
        min_spacing_px: f32,
        refill_below: f32,
        border_px: usize,
    },
}

/// Start pixel of a track with no map-point prediction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GyroGuess {
    /// The previous pixel.
    #[default]
    Off,
    /// The previous ray rotated by the preintegrated gyro rotation. The
    /// full-pyramid kernels read it on the trusted predicted search only, so
    /// they need `klt_prediction`.
    RotatedRay,
}
