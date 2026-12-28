use std::collections::VecDeque;
use std::sync::Arc;

use kornia_3d::registration::{
    CorrelativeError, CorrelativeParams, CorrelativeRefineScratch, CorrelativeResult,
    LikelihoodGrid2d, MAX_COORD_CELLS, correlative_match, facing_points,
};
use kornia_algebra::{Mat3F64, SE3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use super::information::{Refined, base_information, edge_between, is_finite, refine, se3};
use super::recovery::{
    Widening, Window, is_on_border, is_one_place, position_variances, uniform_variance, wide_grid,
    wide_params,
};
use crate::config_check::{check_fields, is_not_negative};
use crate::fusion::{EdgeKind, FrontEndUpdate, Health, Keyframe, KeyframeId, SourceId};

/// The matcher computes its covariance over the poses whose response is within
/// this of the best (Karto's value), as if they were equally good. A best
/// response no larger is as good as that of a pose where no beam hits the map.
pub(super) const RESPONSE_BAND: f64 = 0.1;

/// Errors of [`PlanarOdometry`].
#[derive(Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PlanarError {
    /// A configuration field is out of range.
    #[error("invalid planar odometry configuration: {0}")]
    InvalidConfig(&'static str),
    /// The scan's time or a point, the prior or what it adds up to, or the
    /// pose of a reset is not finite.
    #[error("the scan, the prior and the pose must be finite")]
    NonFinite,
    /// The scan does not follow the last one in time.
    #[error("scan at {time} s does not follow the last one at {last} s")]
    OutOfOrder { time: f64, last: f64 },
    /// The matcher rejected its parameters or the scan.
    #[error(transparent)]
    Matcher(#[from] CorrelativeError),
}

/// Configuration of [`PlanarOdometry`]. The defaults are Karto's, with the
/// laser at the base, and a wider search for a scan that matches nowhere.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PlanarConfig {
    /// Laser in the base frame, `(x, y, yaw)`, metres and radians.
    pub laser_mount: [f64; 3],
    /// A scan is added to the map once the laser has moved this far since the
    /// last added one, metres ...
    pub min_travel: f64,
    /// ... or turned this much, radians.
    pub min_turn: f64,
    /// Most scans in the map.
    pub buffer_scans: usize,
    /// Farthest the oldest scan of the map may be from the newest, metres.
    pub buffer_length: f64,
    /// Cell of the likelihood grid, metres.
    pub resolution: f64,
    /// Smear of the likelihood grid, standard deviation, metres.
    pub sigma: f64,
    /// Search for the scans that are added to the map. `beam_count` is
    /// ignored: [`PlanarScan::beam_count`] is used.
    pub matcher: CorrelativeParams,
    /// Search for the scans in between, whose prior spans less motion.
    pub between_matcher: CorrelativeParams,
    /// Hold the prior on a weak match (see [`PlanarStatus::HoldingPrior`]).
    /// `false` takes every match, as Karto does: then the search never widens
    /// and the pose is never lost.
    pub hold_weak_matches: bool,
    /// Widest search for a scan whose prior may be wrong, half-width, metres.
    /// The default is the travel of one second at walking pace. No narrower
    /// than the matcher's window.
    pub recovery_linear_window: f64,
    /// The same for the angle, radians. Walls at right angles look alike every
    /// 90 degrees: past the default of 45 the wrong one may be the nearer.
    pub recovery_angular_window: f64,
    /// Marks the keyframes of this laser. Each front end of a graph needs its
    /// own.
    pub source: SourceId,
}

impl Default for PlanarConfig {
    fn default() -> Self {
        let matcher = CorrelativeParams::default();
        Self {
            laser_mount: [0.0; 3],
            min_travel: 0.2,
            min_turn: 0.175,
            buffer_scans: 70,
            buffer_length: 20.0,
            resolution: 0.01,
            sigma: 0.03,
            matcher,
            between_matcher: CorrelativeParams {
                linear_window: 0.04,
                angular_window: 3f64.to_radians(),
                coarse_angle_step: 1f64.to_radians(),
                ..matcher
            },
            hold_weak_matches: true,
            recovery_linear_window: 1.0,
            recovery_angular_window: 45f64.to_radians(),
            source: SourceId(0),
        }
    }
}

impl PlanarConfig {
    /// The defaults with the laser at `laser_mount` on the base, `(x, y, yaw)`,
    /// metres and radians.
    pub fn new(laser_mount: [f64; 3]) -> Self {
        Self {
            laser_mount,
            ..Self::default()
        }
    }

    /// Whether a laser that moved by `(x, y, yaw)` sees enough that is new for
    /// another keyframe.
    pub(crate) fn is_new_place(&self, [x, y, yaw]: [f64; 3]) -> bool {
        x.hypot(y) >= self.min_travel || yaw.abs() >= self.min_turn
    }

    /// Checks every field that the matcher does not check itself.
    fn validate(&self) -> Result<(), PlanarError> {
        let [linear, angular] = [self.recovery_linear_window, self.recovery_angular_window];
        check_fields(&[
            (
                self.laser_mount.iter().all(|v| v.is_finite()),
                "laser_mount",
            ),
            (is_not_negative(self.min_travel), "min_travel"),
            (is_not_negative(self.min_turn), "min_turn"),
            (self.buffer_scans > 0, "buffer_scans"),
            (is_not_negative(self.buffer_length), "buffer_length"),
            (is_not_negative(linear), "recovery_linear_window"),
            (is_not_negative(angular), "recovery_angular_window"),
        ])
        .map_err(PlanarError::InvalidConfig)
    }

    fn widening(&self) -> Widening {
        let base = Window::of(&self.matcher);
        let widest = Window {
            linear: self.recovery_linear_window,
            angular: self.recovery_angular_window,
        };
        Widening {
            base,
            widest: base.max(widest),
        }
    }
}

/// One laser scan, motion compensated to [`Self::time`].
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct PlanarScan {
    /// Time the points are expressed at, seconds.
    pub time: f64,
    /// Returns within the sensor's range, in beam order, laser frame, metres.
    pub points: Vec<[f64; 2]>,
    /// Beams fired, with or without a return: responses are divided by it.
    pub beam_count: usize,
}

impl PlanarScan {
    pub fn new(time: f64, points: Vec<[f64; 2]>, beam_count: usize) -> Self {
        Self {
            time,
            points,
            beam_count,
        }
    }
}

/// What the pose of a [`PlanarUpdate`] rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlanarStatus {
    /// The scan matched the map (or started it).
    Tracked,
    /// The scan is empty or its match is weak, so the pose is the last added
    /// scan's, moved by the prior since then. A match is weak if a tenth of
    /// the beams or fewer agree with the map, or if most returns disagree with
    /// it and the position is not narrowed down either. So is one on the border
    /// of the searched window, as a better one may lie past it.
    HoldingPrior,
    /// As [`Self::HoldingPrior`], but the pose can no longer be trusted: the
    /// widest search found no place for the scan, or the prior is so uncertain
    /// that the base may be outside of it. It ends when a scan matches in one
    /// place only, or with [`PlanarOdometry::reset`].
    Lost,
}

impl From<PlanarStatus> for Health {
    fn from(status: PlanarStatus) -> Self {
        match status {
            PlanarStatus::Tracked => Self::Tracked,
            PlanarStatus::HoldingPrior => Self::Holding,
            PlanarStatus::Lost => Self::Lost,
        }
    }
}

/// Result of [`PlanarOdometry::process`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanarUpdate {
    /// Time of the scan, seconds.
    pub time: f64,
    /// Base in the map frame at the scan's time, `(x, y, yaw)`, metres and
    /// radians.
    pub pose: [f64; 3],
    /// Covariance of `pose`. When tracked it is the matcher's, relative to the
    /// scans in the map: it does not contain their drift.
    ///
    /// It is not information for a graph or a filter. The matcher penalises
    /// poses away from the prior and looks only inside its window, so where the
    /// scan does not fix the pose (along a corridor) the covariance still
    /// claims the window's width. Its inverse would count the prior again.
    pub covariance: Mat3F64,
    /// Information of `pose` from the scan alone: over a small motion of the
    /// base in its own frame, `(x, y, yaw)`, relative to the scans in the map.
    /// Zero along a direction the scan does not fix. `None` when nothing was
    /// matched or the refinement did not settle.
    pub information: Option<Mat3F64>,
    /// Response of the match in `[0, 1]`; `None` when nothing was matched.
    pub response: Option<f64>,
    pub status: PlanarStatus,
    /// The travel gate was open, or the scan was found by the wide search: the
    /// scan is added to the map if it is tracked. The travel gate stays open
    /// until a scan is added.
    pub gate_open: bool,
    /// The scan was added to the map.
    pub added: bool,
    /// The keyframe that the added scan became.
    pub keyframe: Option<KeyframeId>,
}

/// A scan of the map: where the laser was, and its points in the map frame.
pub(super) struct MapScan {
    laser: Vec3F64,
    pub(super) points: Vec<[f64; 2]>,
}

impl MapScan {
    pub(super) fn new(laser: &SE3F64, points: &[[f64; 2]]) -> Self {
        Self {
            laser: laser.t,
            points: transform(laser, points),
        }
    }
}

/// A match and whether it is taken as the pose.
struct Match {
    result: CorrelativeResult,
    /// Where the search that ended in `result` started.
    start: SE3F64,
    accepted: bool,
    search: Search,
}

#[derive(Clone, Copy, PartialEq)]
enum Search {
    /// On the grid for the scans in between.
    Between,
    /// Over the ordinary window.
    Ordinary,
    Wide,
}

impl Match {
    fn new(result: CorrelativeResult, start: SE3F64, accepted: bool, search: Search) -> Self {
        Self {
            result,
            start,
            accepted,
            search,
        }
    }
}

/// Planar lidar odometry: each scan is matched around the pose its motion
/// prior predicts, against a buffer of the scans matched last.
///
/// The map frame is the base frame at the start, `z` up.
///
/// The search covers the matcher's window while the prior is good. It widens
/// with the prior's covariance, and doubles with every scan that matches
/// nowhere, so that the base is found again after a slip or a push. A match
/// that leaves a direction open is checked against the widest window. A match
/// from the wide search is taken only if most returns lie on the map and one
/// place alone explains them. It cannot tell that place from one like it
/// outside the widest window.
///
/// Every scan added to the map is kept as a keyframe; see [`Self::keyframes`].
pub struct PlanarOdometry {
    config: PlanarConfig,
    base_from_laser: PlanarMotion,
    laser_from_base: PlanarMotion,
    /// Base in the map at the last added scan, and its motion since by the
    /// prior.
    anchor: PlanarMotion,
    travel: PlanarMotion,
    last_time: Option<f64>,
    map: VecDeque<MapScan>,
    /// Grids of `map`: one rebuilt at every pose guess, and one built with
    /// every added scan for the scans in between.
    grid: MapGrid,
    between_grid: MapGrid,
    wide_grid: MapGrid,
    refine_scratch: CorrelativeRefineScratch,
    widening: Widening,
    /// Scans in a row that matched nowhere.
    misses: u32,
    /// Stored keyframes, consecutive in index; `next_index` follows the last.
    keyframes: VecDeque<Keyframe<Arc<PlanarScan>>>,
    next_index: u64,
}

impl PlanarOdometry {
    /// # Errors
    ///
    /// [`PlanarError::InvalidConfig`] or [`PlanarError::Matcher`] if a field
    /// is out of range.
    pub fn new(config: PlanarConfig) -> Result<Self, PlanarError> {
        config.validate()?;
        let grid = LikelihoodGrid2d::new(&[], config.resolution, config.sigma, [0.0; 2])?;
        // The matcher checks its parameters, and them against the grid, only
        // when it runs.
        for params in [&config.matcher, &config.between_matcher] {
            let params = CorrelativeParams {
                beam_count: None,
                ..*params
            };
            correlative_match(&grid, &[[0.0; 2]], &SE3F64::IDENTITY, &params)?;
        }
        let widening = config.widening();
        let wide_grid = wide_grid(config.resolution)?;
        let widest = wide_params(&config.matcher, widening.widest);
        correlative_match(&wide_grid, &[[0.0; 2]], &SE3F64::IDENTITY, &widest)?;
        let [x, y, yaw] = config.laser_mount;
        let (s, c) = yaw.sin_cos();
        Ok(Self {
            base_from_laser: exact_motion([x, y, yaw]),
            laser_from_base: exact_motion([-(c * x + s * y), s * x - c * y, -yaw]),
            anchor: PlanarMotion::IDENTITY,
            travel: PlanarMotion::IDENTITY,
            last_time: None,
            map: VecDeque::new(),
            between_grid: MapGrid::new(grid.clone()),
            grid: MapGrid::new(grid),
            wide_grid: MapGrid::new(wide_grid),
            refine_scratch: CorrelativeRefineScratch::default(),
            widening,
            misses: 0,
            keyframes: VecDeque::new(),
            next_index: 0,
            config,
        })
    }

    /// Starts a new map with the base at `pose`, `(x, y, yaw)`, metres and
    /// radians: where it was at the last scan taken, so the next prior goes on
    /// from there.
    ///
    /// The stored keyframes stay, with the poses they had. Scans must still
    /// follow the last one in time, and keyframe indices go on counting.
    ///
    /// # Errors
    ///
    /// [`PlanarError`] if `pose` is not finite or too far for a grid. The
    /// estimate is then unchanged.
    pub fn reset(&mut self, pose: [f64; 3]) -> Result<(), PlanarError> {
        let anchor = PlanarMotion::IDENTITY.compose(&exact_motion(pose));
        self.check_reachable(&anchor)?;
        self.map.clear();
        (self.anchor, self.travel) = (anchor, PlanarMotion::IDENTITY);
        self.misses = 0;
        Ok(())
    }

    /// The scans added to the map, in time order, each with the base pose it
    /// was added at and its points in the laser frame. Scans that have left
    /// the map buffer are still here: a loop closer matches against them, and
    /// a map is rebuilt from them after a correction.
    ///
    /// They are kept until [`Self::forget_keyframes_before`].
    pub fn keyframes(&self) -> impl ExactSizeIterator<Item = &Keyframe<Arc<PlanarScan>>> {
        self.keyframes.iter()
    }

    /// Scans in the map, of the newest keyframes.
    pub(crate) fn map_scans(&self) -> usize {
        self.map.len()
    }

    /// The stored keyframe `id`; `None` if it was never made or is forgotten.
    pub fn keyframe(&self, id: KeyframeId) -> Option<&Keyframe<Arc<PlanarScan>>> {
        let first = self.keyframes.front()?.id;
        let at = id.index.checked_sub(first.index)?;
        let found = self.keyframes.get(usize::try_from(at).ok()?)?;
        (found.id == id).then_some(found)
    }

    /// Drops the stored keyframes with an index below `index`, to bound the
    /// memory. The map does not change. Keep the newest: the next edge starts
    /// from it.
    pub fn forget_keyframes_before(&mut self, index: u64) {
        while self.keyframes.front().is_some_and(|k| k.id.index < index) {
            self.keyframes.pop_front();
        }
    }

    /// `update` in the terms of the pose graph, with the keyframe if the scan
    /// became one.
    ///
    /// The edge from the keyframe before has the information of
    /// [`PlanarUpdate::information`]; there is none without it, as for the
    /// first scan of a map.
    pub fn front_end_update(&self, update: &PlanarUpdate) -> FrontEndUpdate<Arc<PlanarScan>> {
        let pose = exact_motion(update.pose).delta_pose();
        let mut out = FrontEndUpdate::new(update.time, pose, update.status.into());
        out.keyframe = update.keyframe.and_then(|id| self.keyframe(id)).cloned();
        out.edge = out.keyframe.as_ref().and_then(|to| {
            let before = KeyframeId {
                index: to.id.index.checked_sub(1)?,
                ..to.id
            };
            let from = self.keyframe(before)?;
            let relative = from.pose.inverse().compose(&to.pose);
            let information = update.information?;
            Some(edge_between(
                from.id,
                to.id,
                relative,
                &information,
                EdgeKind::Odometry,
            ))
        });
        out
    }

    /// Estimates the base pose at `scan`. `prior` is the base motion since the
    /// previous scan, or since the start for the first one.
    ///
    /// # Errors
    ///
    /// [`PlanarError`] if the scan or the prior is not usable. The estimate is
    /// then unchanged and the scan did not count: the next prior must span its
    /// interval too.
    pub fn process(
        &mut self,
        scan: &PlanarScan,
        prior: &PlanarMotion,
    ) -> Result<PlanarUpdate, PlanarError> {
        self.check_input(scan, prior)?;
        let travel = self.travel.compose(prior);
        let predicted = self.anchor.compose(&travel);
        self.check_reachable(&predicted)?;
        let laser_guess = se3(predicted.compose(&self.base_from_laser).delta);
        let moved = self.map.is_empty() || self.opens_gate(&travel);
        let spread = Window::of_covariance(&travel.compose(&self.base_from_laser).covariance);

        let matched = if scan.points.is_empty() || self.map.is_empty() {
            None
        } else {
            Some(self.find(scan, &laser_guess, moved, spread)?)
        };
        let response = matched.as_ref().map(|m| m.result.response);
        let wide = matched.as_ref().is_some_and(|m| m.search == Search::Wide);
        let accepted = matched.filter(|m| m.accepted);
        // A map of one scan with few returns, as from a covered lidar, may
        // match nothing: a much fuller scan starts it again.
        let restarts_map = accepted.is_none()
            && self.map.len() == 1
            && scan.points.len() > 2 * self.map[0].points.len();
        let starts_map = !scan.points.is_empty() && (self.map.is_empty() || restarts_map);
        let gate_open = moved || wide || restarts_map;
        let refined = match &accepted {
            Some(m) => self.refine_match(m, scan)?,
            None => None,
        };
        let accepted = accepted.map(|m| CorrelativeResult {
            pose: refined.map_or(m.result.pose, |fine| fine.pose),
            ..m.result
        });

        let tracked = accepted.is_some() || starts_map;
        let added = gate_open && tracked;
        let (base, laser) = match accepted {
            Some(m) => (self.base_at(&m), m.pose),
            None => (predicted, laser_guess),
        };
        if added {
            self.add_to_map(scan, &laser, starts_map)?;
            (self.anchor, self.travel) = (base, PlanarMotion::IDENTITY);
        } else {
            self.travel = travel;
            if tracked {
                // The match confirms the travel as far as an added scan does.
                // Without this the noise of wheels that stand would add up.
                self.travel.covariance = Mat3F64::ZERO;
            }
        }
        let information = refined.map(|fine| {
            base_information(&fine.information, self.config.laser_mount, base.delta[2])
        });
        let keyframe = added.then(|| self.store_keyframe(scan, &base));
        self.last_time = Some(scan.time);
        // An empty scan of a base that stands says nothing.
        if tracked {
            self.misses = 0;
        } else if !self.map.is_empty() && (moved || !scan.points.is_empty()) {
            self.misses = self.misses.saturating_add(1);
        }
        Ok(PlanarUpdate {
            time: scan.time,
            pose: base.delta,
            covariance: base.covariance,
            information,
            response,
            status: if tracked {
                PlanarStatus::Tracked
            } else if self.is_lost(spread) {
                PlanarStatus::Lost
            } else {
                PlanarStatus::HoldingPrior
            },
            gate_open,
            added,
            keyframe,
        })
    }

    fn refine_match(
        &mut self,
        matched: &Match,
        scan: &PlanarScan,
    ) -> Result<Option<Refined>, CorrelativeError> {
        let grid = match matched.search {
            Search::Between => &self.between_grid.cells,
            Search::Ordinary | Search::Wide => &self.grid.cells,
        };
        refine(
            grid,
            &scan.points,
            &matched.result.pose,
            &matched.start,
            &mut self.refine_scratch,
        )
    }

    /// Whether the pose of a scan that did not match can still be trusted;
    /// `spread` is where the prior may be wrong by.
    fn is_lost(&self, spread: Window) -> bool {
        self.config.hold_weak_matches
            && !self.map.is_empty()
            && (self.searched_widest() || !self.widening.widest.holds(spread))
    }

    /// Whether so many scans in a row matched nowhere that the widest window
    /// was searched as well.
    fn searched_widest(&self) -> bool {
        self.misses >= self.widening.misses_to_lost()
    }

    fn store_keyframe(&mut self, scan: &PlanarScan, base: &PlanarMotion) -> KeyframeId {
        let id = KeyframeId {
            source: self.config.source,
            index: self.next_index,
        };
        self.next_index += 1;
        let data = Arc::new(scan.clone());
        self.keyframes
            .push_back(Keyframe::new(id, scan.time, base.delta_pose(), data));
        id
    }

    /// Refuses a pose that is not finite or that no grid can be anchored on.
    fn check_reachable(&self, base: &PlanarMotion) -> Result<(), PlanarError> {
        if !is_finite(base) {
            return Err(PlanarError::NonFinite);
        }
        let [x, y, _] = base.delta;
        if x.hypot(y) / self.config.resolution > MAX_COORD_CELLS {
            return Err(CorrelativeError::TooFar.into());
        }
        Ok(())
    }

    fn check_input(&self, scan: &PlanarScan, prior: &PlanarMotion) -> Result<(), PlanarError> {
        let finite = scan.time.is_finite()
            && scan.points.iter().flatten().all(|v| v.is_finite())
            && is_finite(prior);
        if !finite {
            return Err(PlanarError::NonFinite);
        }
        match self.last_time {
            Some(last) if scan.time <= last => Err(PlanarError::OutOfOrder {
                time: scan.time,
                last,
            }),
            _ => Ok(()),
        }
    }

    /// Karto's travel gate, on the laser's motion since the last added scan.
    fn opens_gate(&self, travel: &PlanarMotion) -> bool {
        let laser = self
            .laser_from_base
            .compose(travel)
            .compose(&self.base_from_laser);
        self.config.is_new_place(laser.delta)
    }

    /// Matches `scan` around `guess`, over a window as wide as the prior may
    /// be wrong. `moved`: the travel gate is open.
    fn find(
        &mut self,
        scan: &PlanarScan,
        guess: &SE3F64,
        moved: bool,
        spread: Window,
    ) -> Result<Match, CorrelativeError> {
        let holds = self.config.hold_weak_matches;
        let window = self.widening.window(spread, self.misses);
        let widened = holds && window != self.widening.base;
        if !moved && !widened {
            let result = self.match_between(scan, guess)?;
            // A base that was pushed does not open the gate, so a weak match
            // gets the full search too.
            if !holds || self.is_informative(&result, scan, false) {
                return Ok(Match::new(result, *guess, true, Search::Between));
            }
        }
        if widened {
            let (result, start, unique) = self.match_wide(scan, guess, window)?;
            let accepted = unique && self.lies_on_map(&result, scan);
            // Around an uncertain prior, or a lost pose, a match says nothing
            // of what the ordinary window leaves out.
            if accepted || self.searched_widest() || !self.widening.base.holds(spread) {
                return Ok(Match::new(result, start, accepted, Search::Wide));
            }
        }
        let result = self.match_to_add(scan, guess)?;
        let ends_inside =
            !is_on_border(&result, guess, &self.config.matcher, self.config.resolution);
        let accepted = !holds || ends_inside && self.is_informative(&result, scan, true);
        if holds && accepted && !widened && !self.is_fixed(&result) {
            // The way along a corridor, or a wall that a slip took out of
            // reach: only a wider search can tell.
            let widest = self.widening.widest;
            let (other, start, unique) = self.match_wide(scan, guess, widest)?;
            if unique && self.lies_on_map(&other, scan) && other.response > result.response {
                return Ok(Match::new(other, start, true, Search::Wide));
            }
            if unique {
                // `result` is refined on this grid, drawn around `other` now.
                self.grid.draw(&self.map, guess.t, guess.t)?;
            }
        }
        Ok(Match::new(result, *guess, accepted, Search::Ordinary))
    }

    /// Looks for `scan` over `window` on a coarse grid. Returns the best place
    /// too, and whether it is the only one. If it is, matches the scan as usual
    /// around it.
    fn match_wide(
        &mut self,
        scan: &PlanarScan,
        guess: &SE3F64,
        window: Window,
    ) -> Result<(CorrelativeResult, SE3F64, bool), CorrelativeError> {
        let grid = self.wide_grid.draw(&self.map, guess.t, guess.t)?;
        let params = wide_params(&self.config.matcher, window);
        let coarse = correlative_match(grid, &scan.points, guess, &params)?;
        let cell = grid.resolution();
        let unique = is_one_place(&coarse, &self.config.matcher, cell)
            && !is_on_border(&coarse, guess, &params, cell);
        let place = coarse.pose;
        if !unique {
            return Ok((coarse, place, false));
        }
        Ok((self.match_to_add(scan, &place)?, place, true))
    }

    fn match_to_add(
        &mut self,
        scan: &PlanarScan,
        guess: &SE3F64,
    ) -> Result<CorrelativeResult, CorrelativeError> {
        let grid = self.grid.draw(&self.map, guess.t, guess.t)?;
        let params = with_beam_count(&self.config.matcher, scan);
        correlative_match(grid, &scan.points, guess, &params)
    }

    fn match_between(
        &self,
        scan: &PlanarScan,
        guess: &SE3F64,
    ) -> Result<CorrelativeResult, CorrelativeError> {
        // The grid is not anchored on this guess, and the matcher searches
        // from a cell centre.
        let grid = &self.between_grid.cells;
        let [x, y] = grid.snap([guess.t.x, guess.t.y]);
        let guess = SE3F64::new(guess.r, Vec3F64::new(x, y, 0.0));
        let params = with_beam_count(&self.config.between_matcher, scan);
        correlative_match(grid, &scan.points, &guess, &params)
    }

    /// Whether a match says more about the pose than the prior does. Enough
    /// beams must agree with the map to stand out ([`RESPONSE_BAND`]), and
    /// either sign of a real match must show:
    ///
    /// - Most returns lie on the map: the response per return, the mean map
    ///   likelihood under them, is above one half.
    /// - The match narrows the searched position window `±w` in at least one
    ///   direction: its variance there is below `w² / 3`, that of a position
    ///   anywhere in the window. Chance matches are about as good all over it.
    ///
    /// The first alone fails where much of the view is new; the second where
    /// much of it is blocked, as the variance grows with the beams that miss.
    /// It is not used for the scans in between, whose window is too narrow.
    ///
    /// One narrow direction is enough: along a corridor the refinement keeps the
    /// position of the prior.
    fn is_informative(
        &self,
        matched: &CorrelativeResult,
        scan: &PlanarScan,
        gate_open: bool,
    ) -> bool {
        let [least_variance, _] = position_variances(matched);
        let window_variance = uniform_variance(self.config.matcher.linear_window);
        self.lies_on_map(matched, scan)
            || (matched.response > RESPONSE_BAND && gate_open && least_variance < window_variance)
    }

    /// Whether a match narrows the position down in every direction, by the
    /// measure of [`Self::is_informative`].
    fn is_fixed(&self, matched: &CorrelativeResult) -> bool {
        let [_, greatest_variance] = position_variances(matched);
        greatest_variance < uniform_variance(self.config.matcher.linear_window)
    }

    /// Whether enough beams for a match, and most returns, lie on the map: the
    /// first sign of [`Self::is_informative`].
    fn lies_on_map(&self, matched: &CorrelativeResult, scan: &PlanarScan) -> bool {
        let beams = scan.beam_count.max(scan.points.len()) as f64;
        let response_per_return = matched.response * beams / scan.points.len() as f64;
        matched.response > RESPONSE_BAND && response_per_return > 0.5
    }

    /// The base in the map from a match of the laser.
    fn base_at(&self, matched: &CorrelativeResult) -> PlanarMotion {
        let r = matched.pose.r.matrix();
        PlanarMotion {
            delta: [
                matched.pose.t.x,
                matched.pose.t.y,
                r.x_axis.y.atan2(r.x_axis.x),
            ],
            covariance: Mat3F64::from_cols_array(&std::array::from_fn(|i| {
                matched.covariance[i / 3][i % 3]
            })),
        }
        .compose(&self.laser_from_base)
    }

    /// Adds a scan and drops those out of the buffer, or all if it `starts` the
    /// map. On an error the map is as before: a scan that no grid can hold would
    /// make every later match fail.
    fn add_to_map(
        &mut self,
        scan: &PlanarScan,
        laser: &SE3F64,
        starts: bool,
    ) -> Result<(), CorrelativeError> {
        let added = MapScan::new(laser, &scan.points);
        let too_far = |s: &MapScan| (s.laser - laser.t).length() > self.config.buffer_length;
        let kept = if starts {
            0
        } else {
            self.config.buffer_scans - 1
        };
        let mut dropped = self.map.len().saturating_sub(kept);
        while self.map.get(dropped).is_some_and(too_far) {
            dropped += 1;
        }
        let kept = self.map.iter().skip(dropped).chain([&added]);
        self.between_grid.draw(kept, laser.t, laser.t)?;
        self.map.drain(..dropped);
        self.map.push_back(added);
        Ok(())
    }
}

/// A grid over the scans of a map, drawn anew for every search.
#[derive(Debug, Clone)]
pub(super) struct MapGrid {
    pub(super) cells: LikelihoodGrid2d,
    /// What is drawn on `cells`; kept for its memory.
    points: Vec<[f64; 2]>,
}

impl MapGrid {
    pub(super) fn new(empty: LikelihoodGrid2d) -> Self {
        Self {
            cells: empty,
            points: Vec::new(),
        }
    }

    /// The points of `map` that face `seen_from`, on a grid with a cell centre
    /// on `centre`.
    pub(super) fn draw<'a>(
        &mut self,
        map: impl IntoIterator<Item = &'a MapScan>,
        seen_from: Vec3F64,
        centre: Vec3F64,
    ) -> Result<&LikelihoodGrid2d, CorrelativeError> {
        self.points.clear();
        for scan in map {
            let facing = facing_points(&scan.points, [seen_from.x, seen_from.y]);
            self.points.extend(facing);
        }
        self.cells.rebuild(&self.points, [centre.x, centre.y])?;
        Ok(&self.cells)
    }
}

fn with_beam_count(params: &CorrelativeParams, scan: &PlanarScan) -> CorrelativeParams {
    CorrelativeParams {
        beam_count: Some(scan.beam_count.max(scan.points.len())),
        ..*params
    }
}

pub(crate) fn exact_motion(delta: [f64; 3]) -> PlanarMotion {
    PlanarMotion {
        delta,
        covariance: Mat3F64::ZERO,
    }
}

fn transform(pose: &SE3F64, points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    points
        .iter()
        .map(|p| {
            let q = pose.r * Vec3F64::new(p[0], p[1], 0.0) + pose.t;
            [q.x, q.y]
        })
        .collect()
}
