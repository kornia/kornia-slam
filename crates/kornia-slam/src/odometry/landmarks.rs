//! Window-owned landmarks, host-anchored in one camera of a keyframe, after
//! Basalt's landmark database (`landmark_database.h`, `.cpp:70-93`); they are
//! never shared with the map.

use std::collections::BTreeMap;

use kornia_factors::reprojection::AnchoredLandmark;

use super::state::FrameId;

/// A landmark's identity: the flow track it was created from.
pub(crate) type LandmarkId = u64;

/// Where an observation was made: frame and camera (0 left, 1 right).
pub(crate) type ObservationKey = (FrameId, u8);

#[derive(Debug, Clone)]
pub(crate) struct Landmark {
    pub host: FrameId,
    /// The host frame's camera the landmark is anchored in.
    pub host_camera: u8,
    pub value: AnchoredLandmark,
    /// Rectified pixels by (frame, camera), the host's own included.
    pub observations: BTreeMap<ObservationKey, [f64; 2]>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LandmarkStore {
    landmarks: BTreeMap<LandmarkId, Landmark>,
}

impl LandmarkStore {
    pub(crate) fn len(&self) -> usize {
        self.landmarks.len()
    }

    pub(crate) fn contains(&self, id: LandmarkId) -> bool {
        self.landmarks.contains_key(&id)
    }

    pub(crate) fn get(&self, id: LandmarkId) -> Option<&Landmark> {
        self.landmarks.get(&id)
    }

    pub(crate) fn get_mut(&mut self, id: LandmarkId) -> Option<&mut Landmark> {
        self.landmarks.get_mut(&id)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&LandmarkId, &Landmark)> {
        self.landmarks.iter()
    }

    pub(crate) fn insert(&mut self, id: LandmarkId, landmark: Landmark) {
        self.landmarks.insert(id, landmark);
    }

    pub(crate) fn remove(&mut self, id: LandmarkId) {
        self.landmarks.remove(&id);
    }

    /// Drops every observation made in a frame of `removed` and every
    /// landmark left with fewer than two (`landmark_database.cpp:70-93`).
    pub(crate) fn remove_frames(&mut self, removed: &[FrameId]) {
        self.landmarks.retain(|_, landmark| {
            landmark
                .observations
                .retain(|(frame, _), _| !removed.contains(frame));
            landmark.observations.len() >= 2
        });
    }

    /// Ids of the landmarks no observation of `frame` refers to.
    pub(crate) fn lost_in(&self, frame: FrameId) -> Vec<LandmarkId> {
        self.landmarks
            .iter()
            .filter(|(_, lm)| {
                !lm.observations.contains_key(&(frame, 0))
                    && !lm.observations.contains_key(&(frame, 1))
            })
            .map(|(id, _)| *id)
            .collect()
    }
}
