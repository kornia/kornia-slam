//! Observations brought back between outlier rounds. The first stage judges
//! an observation at the solve's start, so a poor start drops good ones for
//! good; a later round judges all of them again at the solved states.

use kornia_3d::pose::{Pose3d, triangulate_n_view_linear};
use kornia_algebra::{SO3F64, Vec2F64, Vec3F64};

use super::fisheye_focal;
use super::problem::{Observation, Problem, State};
use crate::mapping::ba::calibration_states::Layout;

/// Observations a landmark needs for its position to follow the solve.
const MIN_VIEWS: usize = 2;

/// Views the triangulation of one landmark uses at most, spread over its
/// track: the memory of its SVD grows with the square of the views (32 MB
/// here).
const MAX_VIEWS: usize = 1000;

impl Problem<'_> {
    /// Restores every dropped observation whose reprojection error at
    /// `state` is at most `threshold_px`, and returns how many. A landmark
    /// with fewer than two active observations did not follow the solve, so
    /// it is first triangulated again from all of its observations; when that
    /// fails it stays as it is.
    pub(super) fn readmit(&self, state: &mut State, layout: &Layout, threshold_px: f64) -> usize {
        let mut readmitted = 0;
        for (landmark, list) in self.by_landmark.iter().enumerate() {
            let active = list.iter().filter(|&&o| self.is_active(o)).count();
            if active == list.len() {
                continue;
            }
            if active < MIN_VIEWS {
                match self.triangulated(list, state, layout) {
                    Some(point) => state.landmarks[landmark] = point,
                    None => continue,
                }
            }
            for &o in list {
                if !self.is_active(o) && self.pixel_error(o, state, layout) <= threshold_px {
                    self.observations[o].active.set(true);
                    readmitted += 1;
                }
            }
        }
        readmitted
    }

    /// The world point of the observations `list` by N-view DLT, solved in
    /// the first one's camera frame; `None` when degenerate or behind a view.
    fn triangulated(&self, list: &[usize], state: &State, layout: &Layout) -> Option<Vec3F64> {
        if list.len() < MIN_VIEWS {
            return None;
        }
        let first = self.observations.get(*list.first()?)?;
        let world_from_first = self.view_pose(first, state, layout).inverse();
        let (pixels, projections): (Vec<Vec2F64>, Vec<[f64; 12]>) = spread(list, MAX_VIEWS)
            .map(|&o| {
                let obs = &self.observations[o];
                let pose = self
                    .view_pose(obs, state, layout)
                    .compose(&world_from_first);
                let pixel = self.pinhole_pixel(obs, state, layout);
                (pixel, self.projection_matrix(obs, &pose, state, layout))
            })
            .unzip();
        let point =
            world_from_first.transform_point(&triangulate_n_view_linear(&pixels, &projections)?);
        let finite = point.to_array().iter().all(|v| v.is_finite());
        let in_front = |&o: &usize| {
            let pose = self.view_pose(&self.observations[o], state, layout);
            pose.transform_point(&point).z > 0.0
        };
        (finite && list.iter().all(in_front)).then_some(point)
    }

    /// The pixel of `obs` as the factory lens would have it.
    fn pinhole_pixel(&self, obs: &Observation, state: &State, layout: &Layout) -> Vec2F64 {
        let Some(s) = self.fisheye_focal(obs, state, layout) else {
            return Vec2F64::new(obs.pixel[0], obs.pixel[1]);
        };
        let camera = &self.cameras[obs.camera];
        let [x, y] = fisheye_focal::unseen(
            s,
            (obs.pixel[0] - camera.cx) / camera.fx,
            (obs.pixel[1] - camera.cy) / camera.fy,
        );
        Vec2F64::new(camera.fx * x + camera.cx, camera.fy * y + camera.cy)
    }

    /// World to the camera that made `obs`, its rotation offset included.
    fn view_pose(&self, obs: &Observation, state: &State, layout: &Layout) -> Pose3d {
        let pose_cw = self.cameras[obs.camera]
            .camera_from_body
            .compose(&state.keyframes[obs.keyframe].pose_bw);
        match layout.rotation_at(obs.camera, self.slices[obs.keyframe]) {
            Some(column) => {
                let offset = SO3F64::exp(state.calibration.vec3(column)).matrix();
                Pose3d::new(offset, Vec3F64::ZERO).compose(&pose_cw)
            }
            None => pose_cw,
        }
    }

    /// `K [R | t]` of `pose`, row-major, under the solved focal scale.
    fn projection_matrix(
        &self,
        obs: &Observation,
        pose: &Pose3d,
        state: &State,
        layout: &Layout,
    ) -> [f64; 12] {
        let camera = &self.cameras[obs.camera];
        let scale = self.focal_scale(obs, state, layout);
        let r = pose.rotation.to_cols_array();
        let t = pose.translation.to_array();
        let row = |i: usize| [r[i], r[3 + i], r[6 + i], t[i]];
        let (x, y, z) = (row(0), row(1), row(2));
        let mut p = [0.0; 12];
        for c in 0..4 {
            p[c] = scale * camera.fx * x[c] + camera.cx * z[c];
            p[4 + c] = scale * camera.fy * y[c] + camera.cy * z[c];
            p[8 + c] = z[c];
        }
        p
    }
}

/// Every element of `list`, or at most `max` spread evenly from its first on.
fn spread<T>(list: &[T], max: usize) -> impl Iterator<Item = &T> {
    list.iter().step_by(list.len().div_ceil(max).max(1))
}

#[cfg(test)]
mod tests {
    use super::spread;

    #[test]
    fn a_long_track_is_thinned_evenly_and_a_short_one_kept() {
        let views: Vec<usize> = (0..2500).collect();
        assert!(spread(&views[..1000], 1000).eq(&views[..1000]));
        let thinned: Vec<usize> = spread(&views, 1000).copied().collect();
        assert_eq!(thinned.len(), 834);
        assert!(thinned.iter().enumerate().all(|(i, &v)| v == 3 * i));
        assert_eq!(spread(&views[..0], 1000).count(), 0);
    }
}
