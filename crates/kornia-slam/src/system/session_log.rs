//! What a session recording keeps beyond the map: a stamp per tracked frame
//! (a keyframe holds none of its own) and the seeds the map was built from.

use super::recovery::{SegmentId, Segments};

/// Kept only while [`super::SlamSystem::set_session_recording`] is on.
#[derive(Debug, Default)]
pub(super) struct SessionLog {
    /// `(frame idx, timestamp)`, ascending in idx.
    frame_stamps: Vec<(usize, f64)>,
    /// Its own copy: the system keeps segments only to relocalize while lost.
    segments: Segments,
}

impl SessionLog {
    pub(super) fn record_frame(&mut self, frame_idx: usize, timestamp_sec: f64) {
        self.frame_stamps.push((frame_idx, timestamp_sec));
    }

    pub(super) fn begin_segment(&mut self, first_kf_idx: usize) {
        self.segments.begin(first_kf_idx);
    }

    /// NaN for a frame tracked before recording began.
    pub(super) fn timestamp_of(&self, frame_idx: usize) -> f64 {
        self.frame_stamps
            .binary_search_by_key(&frame_idx, |&(idx, _)| idx)
            .ok()
            .and_then(|at| self.frame_stamps.get(at))
            .map_or(f64::NAN, |&(_, t)| t)
    }

    pub(super) fn segment_of(&self, kf_idx: usize) -> SegmentId {
        self.segments.of(kf_idx)
    }
}
