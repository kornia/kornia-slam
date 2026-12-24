//! How far to look for a scan: over the matcher's own window while the motion
//! prior explains the scans, over a wider one when it may be wrong.

use kornia_3d::registration::{
    CorrelativeError, CorrelativeParams, CorrelativeResult, LikelihoodGrid2d,
};
use kornia_algebra::{Mat3F64, SE3F64};

/// Standard deviations of the prior a search covers: 99.7 % per axis.
const SIGMAS: f64 = 3.0;
/// Cell of the wide grid, in cells of the ordinary one: the ordinary match
/// then starts well inside its window.
const COARSER: f64 = 5.0;
/// Smear of the wide grid, in its cells. The coarse search steps two cells, so
/// the best candidate may lie a cell off on each axis.
const WIDE_SMEAR: f64 = 2.0;

/// Half-widths of a search: metres on each axis, and radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Window {
    pub linear: f64,
    pub angular: f64,
}

impl Window {
    pub fn of(params: &CorrelativeParams) -> Self {
        Self {
            linear: params.linear_window,
            angular: params.angular_window,
        }
    }

    /// The window that holds a motion with this covariance of `(x, y, yaw)`.
    /// A variance that is not positive counts as none.
    pub fn of_covariance(covariance: &Mat3F64) -> Self {
        let [xx, xy, _, _, yy, _, _, _, yaw] = covariance.to_cols_array();
        Self {
            linear: SIGMAS * principal_variances(xx, xy, yy)[1].max(0.0).sqrt(),
            angular: SIGMAS * yaw.max(0.0).sqrt(),
        }
    }

    pub fn max(self, other: Self) -> Self {
        Self {
            linear: self.linear.max(other.linear),
            angular: self.angular.max(other.angular),
        }
    }

    fn min(self, other: Self) -> Self {
        Self {
            linear: self.linear.min(other.linear),
            angular: self.angular.min(other.angular),
        }
    }

    pub fn holds(self, other: Self) -> bool {
        other.linear <= self.linear && other.angular <= self.angular
    }

    fn doubled(self, times: u32) -> Self {
        let factor = f64::from(times).exp2();
        Self {
            linear: self.linear * factor,
            angular: self.angular * factor,
        }
    }
}

/// How the search widens from the matcher's window to the widest one.
#[derive(Debug, Clone, Copy)]
pub(super) struct Widening {
    pub base: Window,
    pub widest: Window,
}

impl Widening {
    /// The window after `misses` scans in a row that matched nowhere. Each of
    /// them says that the base is not where the last search looked, whatever
    /// the prior's covariance claims, so each doubles the window.
    pub fn window(&self, prior: Window, misses: u32) -> Window {
        self.base.max(prior).doubled(misses).min(self.widest)
    }

    /// Misses in a row after which the widest window was searched as well.
    pub fn misses_to_lost(&self) -> u32 {
        let doublings = |from: f64, to: f64| {
            if to <= from {
                0
            } else if from > 0.0 {
                (to / from).log2().ceil() as u32
            } else {
                u32::MAX - 1
            }
        };
        let linear = doublings(self.base.linear, self.widest.linear);
        1 + linear.max(doublings(self.base.angular, self.widest.angular))
    }
}

/// The least and the greatest variance of a match's position over all
/// directions in the plane.
pub(super) fn position_variances(matched: &CorrelativeResult) -> [f64; 2] {
    let [[xx, xy, _], [_, yy, _], _] = matched.covariance;
    principal_variances(xx, xy, yy)
}

/// Whether the poses about as good as the best of a wide search lie, in every
/// direction, as close together as those of one ordinary window of `matcher`.
/// The coarse search steps two cells of `cell`, so it sees such a place up to a
/// cell wider on each side.
pub(super) fn is_one_place(
    coarse: &CorrelativeResult,
    matcher: &CorrelativeParams,
    cell: f64,
) -> bool {
    // The matcher divides its variance by the response.
    let greatest = position_variances(coarse)[1] * coarse.response;
    greatest < uniform_variance(matcher.linear_window + cell)
}

fn principal_variances(xx: f64, xy: f64, yy: f64) -> [f64; 2] {
    let spread = (xx - yy).hypot(2.0 * xy);
    [0.5 * (xx + yy - spread), 0.5 * (xx + yy + spread)]
}

/// Variance along one axis of a position anywhere in `±half_width`.
pub(super) fn uniform_variance(half_width: f64) -> f64 {
    half_width.powi(2) / 3.0
}

/// Whether the best pose lies on the border of the window searched around
/// `guess`, on a grid with cells of `cell`: the response still rose there, so
/// it is no maximum, as when a wall is just out of reach.
pub(super) fn is_on_border(
    matched: &CorrelativeResult,
    guess: &SE3F64,
    params: &CorrelativeParams,
    cell: f64,
) -> bool {
    let shift = matched.pose.t - guess.t;
    let turned = (guess.r.inverse() * matched.pose.r).matrix().x_axis;
    let steps = |window: f64, step: f64| (window / step).round() * step;
    let linear = steps(params.linear_window, cell) - 0.5 * cell;
    let angular = steps(params.angular_window, params.coarse_angle_step);
    shift.x.abs().max(shift.y.abs()) > linear
        || turned.y.atan2(turned.x).abs() > angular - 0.5 * params.fine_angle_step
}

/// An empty grid for the wide search.
pub(super) fn wide_grid(resolution: f64) -> Result<LikelihoodGrid2d, CorrelativeError> {
    let cell = COARSER * resolution;
    LikelihoodGrid2d::new(&[], cell, WIDE_SMEAR * cell, [0.0; 2])
}

/// `matcher` over `window`, its penalty stretched with it. Responses are per
/// return: a scan with few of them would hide a second place in the matcher's
/// fixed response band.
pub(super) fn wide_params(matcher: &CorrelativeParams, window: Window) -> CorrelativeParams {
    let stretch = |to: f64, from: f64| if from > 0.0 { to / from } else { 1.0 };
    let linear = stretch(window.linear, matcher.linear_window);
    let angular = stretch(window.angular, matcher.angular_window);
    CorrelativeParams {
        linear_window: window.linear,
        angular_window: window.angular,
        distance_variance: matcher.distance_variance * linear.powi(2),
        angle_variance: matcher.angle_variance * angular.powi(2),
        beam_count: None,
        ..*matcher
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDENING: Widening = Widening {
        base: Window {
            linear: 0.15,
            angular: 0.35,
        },
        widest: Window {
            linear: 1.0,
            angular: 0.8,
        },
    };

    #[test]
    fn a_confident_prior_keeps_the_matchers_window() {
        let prior = Window::of_covariance(&Mat3F64::from_cols_array(&[
            1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 1e-3,
        ]));
        assert_eq!(WIDENING.window(prior, 0), WIDENING.base);
    }

    #[test]
    fn the_window_follows_the_prior_and_the_misses_up_to_the_widest() {
        let prior = Window::of_covariance(&Mat3F64::from_cols_array(&[
            0.01, 0.01, 0.0, 0.01, 0.01, 0.0, 0.0, 0.0, 0.04,
        ]));
        // The variance along the diagonal is 0.02, not 0.01.
        assert!((prior.linear - 3.0 * 0.02f64.sqrt()).abs() < 1e-12);
        assert_eq!(WIDENING.window(prior, 0), prior);
        assert_eq!(WIDENING.window(prior, 1).linear, 2.0 * prior.linear);
        assert_eq!(WIDENING.window(prior, u32::MAX), WIDENING.widest);
    }

    #[test]
    fn lost_comes_with_the_first_search_of_the_widest_window() {
        let n = WIDENING.misses_to_lost();
        let none = Window {
            linear: 0.0,
            angular: 0.0,
        };
        assert_eq!(WIDENING.window(none, n - 1), WIDENING.widest);
        assert_ne!(WIDENING.window(none, n - 2), WIDENING.widest);
    }

    #[test]
    fn covariances_that_are_none_give_a_window() {
        for v in [f64::MAX, -1.0, f64::MIN, 0.0] {
            let w = Window::of_covariance(&Mat3F64::from_cols_array(&[v; 9]));
            let w = WIDENING.window(w, 0);
            assert!(w.linear.is_finite() && w.angular.is_finite());
            assert!(WIDENING.widest.holds(w));
        }
    }
}
