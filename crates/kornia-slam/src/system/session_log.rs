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
    /// Per segment, in begin order: whether its world is the inertially
    /// aligned one. One entry per seed.
    initialized: Vec<bool>,
}

impl SessionLog {
    pub(super) fn record_frame(&mut self, frame_idx: usize, timestamp_sec: f64) {
        self.frame_stamps.push((frame_idx, timestamp_sec));
    }

    /// A seed that keeps the inertial state begins `imu_initialized`.
    pub(super) fn begin_segment(&mut self, first_kf_idx: usize, imu_initialized: bool) {
        self.segments.begin(first_kf_idx);
        self.initialized.push(imu_initialized);
    }

    /// A lost relocalization into the keyframe `found_kf`: keyframes from
    /// `first_kf_idx` on rejoin its segment, read from this copy, which is
    /// kept whatever the recovery settings.
    pub(super) fn rejoin(&mut self, first_kf_idx: usize, found_kf: usize) {
        let found = self.segments.of(found_kf);
        if found != self.segments.latest() {
            self.segments.resume(first_kf_idx, found);
        }
    }

    /// An inertial alignment scales and rotates the whole map for the latest
    /// segment's data alone: every other segment leaves the aligned world.
    pub(super) fn note_alignment(&mut self) {
        let latest = self.segments.latest() as usize;
        for (segment, initialized) in self.initialized.iter_mut().enumerate() {
            *initialized = segment == latest;
        }
    }

    /// NaN for a frame tracked before recording began.
    pub(super) fn timestamp_of(&self, frame_idx: usize) -> f64 {
        self.frame_stamps
            .binary_search_by_key(&frame_idx, |&(idx, _)| idx)
            .ok()
            .and_then(|at| self.frame_stamps.get(at))
            .map_or(f64::NAN, |&(_, t)| t)
    }

    /// The keyframe's segment and whether that segment is IMU-initialised.
    pub(super) fn segment_of(&self, kf_idx: usize) -> (SegmentId, bool) {
        let segment = self.segments.of(kf_idx);
        let initialized = self.initialized.get(segment as usize).copied();
        (segment, initialized.unwrap_or(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An alignment applied while segment 1 is the latest moves the whole
    /// map: segment 1 joins the aligned world and segment 0 leaves it.
    #[test]
    fn an_alignment_marks_the_latest_segment_alone() {
        let mut log = SessionLog::default();
        log.begin_segment(0, false);
        log.note_alignment();
        assert_eq!(log.segment_of(3), (0, true));
        log.begin_segment(10, false);
        assert_eq!(log.segment_of(12), (1, false));
        log.note_alignment();
        assert_eq!(log.segment_of(3), (0, false));
        assert_eq!(log.segment_of(12), (1, true));
        log.begin_segment(20, true);
        assert_eq!(log.segment_of(25), (2, true));
    }
}
