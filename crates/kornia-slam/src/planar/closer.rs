//! Loop closing for the planar lidar: where a scan lies on the map of an
//! earlier visit.

use std::ops::Range;
use std::sync::Arc;

use kornia_3d::pose::Pose3d;
use kornia_3d::registration::{
    CorrelativeParams, CorrelativeRefineScratch, LikelihoodGrid2d, correlative_match,
};
use kornia_algebra::{Mat3F64, Mat6F64, SE3F64, Vec3F64};

use super::information::{
    Refined, base_information, edge_between, laser_motion, planar_of, planar_part, refine, se3,
    squared_error, with_shared_error, yaw_matrix,
};
use super::odometry::{MapGrid, MapScan, RESPONSE_BAND, exact_motion};
use super::recovery::{Window, is_on_border, is_one_place, wide_grid, wide_params};
use super::{PlanarError, PlanarScan};
use crate::config_check::{check_fields, is_not_negative};
use crate::fusion::{Edge, EdgeKind, Keyframe};

/// Settings of a [`LoopCloser`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LoopConfig {
    /// Laser in the base frame, `(x, y, yaw)`, metres and radians: as in
    /// [`super::PlanarConfig::laser_mount`].
    pub laser_mount: [f64; 3],
    /// Farthest the laser may be from an old keyframe that it is matched to,
    /// metres, before the uncertainty between the two is added.
    pub max_distance: f64,
    /// Keyframes on each side of the old one, in time, that make its map.
    pub neighbours: usize,
    /// Half-width of the widest search, metres on each axis. A pose more
    /// uncertain than this closes no loop: a place that looks the same could
    /// lie outside of the search.
    pub max_linear_window: f64,
    /// The same for the angle, radians. Below 45 degrees a room with walls at
    /// right angles cannot match in two ways.
    pub max_angular_window: f64,
    /// Least mean likelihood of the map under the returns, 0 to 1.
    pub min_response: f64,
    /// Largest squared error, in sigmas, between the match and the pose the
    /// graph expects: chi-squared with 3 degrees of freedom, or 2 for a scan
    /// that leaves the way along a corridor open.
    pub max_squared_error: f64,
    /// Standard deviation of what is wrong with a scan as a whole, metres on
    /// each axis and radians: its stamp, and the motion while it was taken. The
    /// match cannot see it, as it takes the errors of the points as independent.
    pub scan_error: [f64; 2],
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            laser_mount: [0.0; 3],
            max_distance: 3.0,
            neighbours: 10,
            max_linear_window: 4.0,
            max_angular_window: 40f64.to_radians(),
            min_response: 0.6,
            max_squared_error: CHI_SQUARED_3,
            scan_error: [0.0; 2],
        }
    }
}

/// Most points in the wide search.
const MAX_GROUP_POINTS: usize = 720;

/// 99.9 % of chi-squared with 3 degrees of freedom.
const CHI_SQUARED_3: f64 = 16.27;

impl LoopConfig {
    /// The defaults with the laser at `laser_mount` on the base.
    pub fn new(laser_mount: [f64; 3]) -> Self {
        Self {
            laser_mount,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), PlanarError> {
        let scan_error = self.scan_error.iter().all(|&v| is_not_negative(v));
        check_fields(&[
            (
                self.laser_mount.iter().all(|v| v.is_finite()),
                "laser_mount",
            ),
            (is_not_negative(self.max_distance), "max_distance"),
            (is_not_negative(self.max_linear_window), "max_linear_window"),
            (
                is_not_negative(self.max_angular_window),
                "max_angular_window",
            ),
            (is_not_negative(self.min_response), "min_response"),
            (is_not_negative(self.max_squared_error), "max_squared_error"),
            (scan_error, "scan_error"),
        ])
        .map_err(PlanarError::InvalidConfig)
    }
}

/// An old keyframe as the graph sees it.
#[derive(Debug, Clone, Copy)]
pub struct LoopView<'a> {
    pub keyframe: &'a Keyframe<Arc<PlanarScan>>,
    /// Corrected base in the world.
    pub pose: Pose3d,
    /// Covariance of the current base relative to this keyframe, as
    /// [`crate::graph::PoseGraph::uncertainty_of`] gives it. `None` when the
    /// graph does not tie the two: such a keyframe closes no loop.
    pub uncertainty: Option<Mat6F64>,
}

/// A loop found.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LoopMatch {
    /// From the old keyframe to the current one, with the information of the
    /// scan alone.
    pub edge: Edge,
    /// Mean likelihood of the old map under the returns, 0 to 1.
    pub response: f64,
    /// Squared error in sigmas against the pose the graph expected.
    pub squared_error: f64,
}

/// Why a scan closed no loop.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LoopRefusal {
    /// No old keyframe is within reach.
    NoCandidate,
    /// The pose is more uncertain than the widest search.
    TooUncertain,
    /// Too few returns lie on the old map.
    LowResponse(f64),
    /// The scan fits in more than one place.
    Ambiguous,
    /// The scan fits best on the border of the search: the right place may lie
    /// past it.
    OnBorder,
    /// The match leaves more than one direction open.
    NotFixed,
    /// The match lies too far from where the graph expects it, by this squared
    /// error in sigmas.
    Inconsistent(f64),
}

/// Result of [`LoopCloser::search`].
// One per search and short-lived: a box would only cost it `Copy`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub enum LoopSearch {
    Closed(LoopMatch),
    Refused(LoopRefusal),
}

/// Finds a scan on the map of an earlier visit.
///
/// It looks at every place the pose may be at by the graph's uncertainty, with
/// no preference for the expected one, and takes a match only if one place alone
/// explains the last few scans, most returns lie on the old map there, and it is
/// as near to the expected place as the uncertainty says.
///
/// It cannot know of a place that looks the same and was never visited. Only
/// the uncertainty keeps such a place apart, so it must be honest.
#[derive(Debug, Clone)]
pub struct LoopCloser {
    config: LoopConfig,
    /// Laser on the base.
    mount: Pose3d,
    matcher: CorrelativeParams,
    grid: MapGrid,
    wide_grid: MapGrid,
}

/// Consecutive old keyframes within reach.
struct Pass {
    /// The one nearest to the expected pose.
    at: usize,
    distance: f64,
    /// Of the current base relative to it, over `(x, y, yaw)`.
    uncertainty: Mat3F64,
    /// Where the current laser may be.
    window: Window,
}

/// Where a scan lies on the map of one old keyframe.
struct Place {
    fine: Refined,
    response: f64,
    /// Base in the world.
    base: Pose3d,
}

impl LoopCloser {
    /// `resolution` and `sigma` are those of the odometry's grid, metres.
    ///
    /// # Errors
    ///
    /// [`PlanarError::InvalidConfig`] or [`PlanarError::Matcher`] if a value is
    /// out of range.
    pub fn new(config: LoopConfig, resolution: f64, sigma: f64) -> Result<Self, PlanarError> {
        config.validate()?;
        let matcher = CorrelativeParams::default();
        let closer = Self {
            grid: MapGrid::new(LikelihoodGrid2d::new(&[], resolution, sigma, [0.0; 2])?),
            wide_grid: MapGrid::new(wide_grid(resolution)?),
            mount: exact_motion(config.laser_mount).delta_pose(),
            matcher,
            config,
        };
        // The matcher checks its windows only when it runs.
        let widest = wide_params(&closer.matcher, closer.widest());
        correlative_match(
            &closer.wide_grid.cells,
            &[[0.0; 2]],
            &SE3F64::IDENTITY,
            &widest,
        )?;
        correlative_match(&closer.grid.cells, &[[0.0; 2]], &SE3F64::IDENTITY, &matcher)?;
        Ok(closer)
    }

    fn widest(&self) -> Window {
        Window {
            linear: self.config.max_linear_window,
            angular: self.config.max_angular_window,
        }
    }

    /// Looks for `current`, whose corrected base pose is `pose`, on the maps of
    /// `old`: keyframes of the same laser, in time order, up to the one before
    /// `current`.
    ///
    /// Those from index `held` on are in the map that the front end matched
    /// `current` against. They close no loop, as the graph would count the same
    /// scans twice, but they help to know the place.
    ///
    /// # Errors
    ///
    /// [`PlanarError`] if a pose or a scan is not usable.
    pub fn search(
        &mut self,
        current: &Keyframe<Arc<PlanarScan>>,
        pose: Pose3d,
        old: &[LoopView<'_>],
        held: usize,
    ) -> Result<LoopSearch, PlanarError> {
        let refused = |reason| Ok(LoopSearch::Refused(reason));
        let points = &current.data.points;
        let (old, recent) = old.split_at(held.min(old.len()));
        let mut passes = self.passes(pose, old);
        if passes.is_empty() || points.is_empty() {
            return refused(LoopRefusal::NoCandidate);
        }
        passes.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.at.cmp(&b.at)));
        let Some(nearest) = passes.iter().find(|pass| self.widest().holds(pass.window)) else {
            return refused(LoopRefusal::TooUncertain);
        };
        let group = self.group(&current.data, pose, recent);
        let place = match self.find(&current.data, &group, pose, old, nearest)? {
            Ok(place) => place,
            Err(reason) => return refused(reason),
        };
        // Past the ordinary window the pose may be on another pass too: in a
        // second room like this one.
        let is_wide = !Window::of(&self.matcher).holds(nearest.window);
        for other in passes
            .iter()
            .filter(|pass| is_wide && pass.at != nearest.at)
        {
            let other = Pass {
                window: nearest.window,
                ..*other
            };
            if let Ok(elsewhere) = self.find(&current.data, &group, pose, old, &other)?
                && !self.is_same_place(&place.base, &elsewhere.base)
            {
                return refused(LoopRefusal::Ambiguous);
            }
        }

        let view = &old[nearest.at];
        let [far, turned] = self.config.scan_error.map(|sigma| sigma.powi(2));
        let information = base_information(
            &with_shared_error(&place.fine.information, Vec3F64::new(far, far, turned)),
            self.config.laser_mount,
            planar_of(&place.base)[2],
        );
        // On the base's axes at the place found, as the information is.
        let off = place.base.inverse().compose(&pose);
        let uncertainty = off.rotation * nearest.uncertainty * off.rotation.transpose();
        let error = Vec3F64::from_array(planar_of(&off));
        let squared_error = squared_error(error, &information, &uncertainty);
        if squared_error.is_nan() || squared_error > self.config.max_squared_error {
            return refused(LoopRefusal::Inconsistent(squared_error));
        }
        let relative = view.pose.inverse().compose(&place.base);
        Ok(LoopSearch::Closed(LoopMatch {
            edge: edge_between(
                view.keyframe.id,
                current.id,
                relative,
                &information,
                EdgeKind::Loop,
            ),
            response: place.response,
            squared_error,
        }))
    }

    /// The runs of keyframes in `old` the current laser may be near to.
    fn passes(&self, pose: Pose3d, old: &[LoopView<'_>]) -> Vec<Pass> {
        let laser = pose.compose(&self.mount).translation;
        let turn = yaw_matrix(planar_of(&pose)[2]) * laser_motion(self.config.laser_mount);
        let mut passes: Vec<Pass> = Vec::new();
        let mut in_run = false;
        for (at, view) in old.iter().enumerate() {
            let distance = (laser - view.pose.compose(&self.mount).translation).length();
            let near = view.uncertainty.and_then(|uncertainty| {
                let uncertainty = planar_part(&uncertainty);
                let spread = Window::of_covariance(&(turn * uncertainty * turn.transpose()));
                (distance <= self.config.max_distance + spread.linear).then(|| Pass {
                    at,
                    distance,
                    uncertainty,
                    window: spread.max(Window::of(&self.matcher)),
                })
            });
            match (near, passes.last_mut()) {
                (Some(pass), Some(last)) if in_run => {
                    if pass.distance < last.distance {
                        *last = pass;
                    }
                }
                (Some(pass), _) => {
                    passes.push(pass);
                    in_run = true;
                }
                (None, _) => in_run = false,
            }
        }
        passes
    }

    /// The points of `scan` and of the keyframes just before it, in its frame.
    /// Along a corridor one scan sees too little to know its place; the last
    /// metres together do.
    fn group(&self, scan: &PlanarScan, pose: Pose3d, recent: &[LoopView<'_>]) -> Vec<[f64; 2]> {
        let from_world = pose.compose(&self.mount).inverse();
        let first = recent.len().saturating_sub(2 * self.config.neighbours);
        let mut points = scan.points.clone();
        for view in &recent[first..] {
            let laser = from_world.compose(&view.pose.compose(&self.mount));
            let laser = se3(planar_of(&laser));
            points.extend(MapScan::new(&laser, &view.keyframe.data.points).points);
        }
        let stride = points.len().div_ceil(MAX_GROUP_POINTS).max(1);
        points.into_iter().step_by(stride).collect()
    }

    /// Matches `group` against the map around the old keyframe of `pass`, over
    /// all of its window, and `scan` alone at the place found.
    fn find(
        &mut self,
        scan: &PlanarScan,
        group: &[[f64; 2]],
        pose: Pose3d,
        old: &[LoopView<'_>],
        pass: &Pass,
    ) -> Result<Result<Place, LoopRefusal>, PlanarError> {
        let map: Vec<MapScan> = old[self.around(pass.at, old.len())]
            .iter()
            .map(|view| {
                let laser = se3(planar_of(&view.pose.compose(&self.mount)));
                MapScan::new(&laser, &view.keyframe.data.points)
            })
            .collect();
        // The walls are those the old laser saw: the guess may be in the next
        // room.
        let seen_from = old[pass.at].pose.compose(&self.mount).translation;
        let guess = se3(planar_of(&pose.compose(&self.mount)));
        match self.find_group(group, &guess, &map, seen_from, pass.window)? {
            Ok(place) => self.match_scan(scan, &place, &map),
            Err(reason) => Ok(Err(reason)),
        }
    }

    /// Where the laser is by `group`, looked for over all of `window` around
    /// `guess`, if that is one place alone.
    fn find_group(
        &mut self,
        group: &[[f64; 2]],
        guess: &SE3F64,
        map: &[MapScan],
        seen_from: Vec3F64,
        window: Window,
    ) -> Result<Result<SE3F64, LoopRefusal>, PlanarError> {
        let params = CorrelativeParams {
            penalize: false,
            ..wide_params(&self.matcher, window)
        };
        let grid = self.wide_grid.draw(map, seen_from, guess.t)?;
        let coarse = correlative_match(grid, group, guess, &params)?;
        let cell = grid.resolution();
        Ok(if is_on_border(&coarse, guess, &params, cell) {
            Err(LoopRefusal::OnBorder)
        } else if !is_one_place(&coarse, &self.matcher, cell) {
            Err(LoopRefusal::Ambiguous)
        } else {
            Ok(coarse.pose)
        })
    }

    /// Matches `scan` alone around `guess`, the place of its group.
    fn match_scan(
        &mut self,
        scan: &PlanarScan,
        guess: &SE3F64,
        map: &[MapScan],
    ) -> Result<Result<Place, LoopRefusal>, PlanarError> {
        let points = &scan.points;
        let grid = self.grid.draw(map, guess.t, guess.t)?;
        let matched = correlative_match(grid, points, guess, &self.matcher)?;
        let beams = scan.beam_count.max(points.len()) as f64;
        let enough = matched.response * points.len() as f64 / beams > RESPONSE_BAND;
        if !enough || matched.response < self.config.min_response {
            return Ok(Err(LoopRefusal::LowResponse(matched.response)));
        }
        if is_on_border(&matched, guess, &self.matcher, grid.resolution()) {
            return Ok(Err(LoopRefusal::OnBorder));
        }
        let mut scratch = CorrelativeRefineScratch::default();
        // Along a direction that the scan alone leaves open the place is the
        // group's, and the information is zero.
        let fine = refine(grid, points, &matched.pose, guess, &mut scratch)?;
        Ok(match fine {
            Some(fine) if fine.rank >= 2 => Ok(Place {
                base: Pose3d::from(fine.pose).compose(&self.mount.inverse()),
                response: matched.response,
                fine,
            }),
            _ => Err(LoopRefusal::NotFixed),
        })
    }

    fn around(&self, at: usize, len: usize) -> Range<usize> {
        let end = at.saturating_add(self.config.neighbours).saturating_add(1);
        at.saturating_sub(self.config.neighbours)..end.min(len)
    }

    /// Whether two matches are one place, by the width of an ordinary search.
    fn is_same_place(&self, a: &Pose3d, b: &Pose3d) -> bool {
        let [x, y, yaw] = planar_of(&a.inverse().compose(b));
        x.hypot(y) <= self.matcher.linear_window && yaw.abs() <= 0.5 * self.matcher.angular_window
    }
}
